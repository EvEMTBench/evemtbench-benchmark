# Datasheet — EvEMTBench

A short datasheet (after Gebru et al.) for the dataset this benchmark evaluates on. The dataset
is a separate artifact (see [LICENSES/DATA-LICENSE.md](../LICENSES/DATA-LICENSE.md)); this
documents how the benchmark uses it and its known limitations.

> **Scope.** The benchmark evaluates **all four reference grids** (CigreMV 20 kV MV, DoubleLine
> 110 kV HV, TestGrid110kV 110 kV HV, IEEE-39 345 kV EHV) on **24 task ids** — the fault triad
> FD / FC / FL and the fault attributes (grounded / phase / category) × {local, line, global}
> observability, plus six `global`-only event-scope tasks (event detection / classification /
> state, switch detection / type, fault origin) — under the `held_out` protocol. The three
> `multi_grid` pre-training templates (20 / 110 / 345 kV) feed the `multi_grid_pretrain`,
> `transfer_zeroshot` and `transfer_finetune` protocols at the portable `local` / `line` views (see
> [protocol.md](protocol.md), [grids.md](grids.md), [taxonomy.md](taxonomy.md)).

## Identity

- **EvEMTBench Dataset v0.1** — the data behind every published benchmark 1.x result (CC BY 4.0).
  DOI [10.48742/fau.abpd-r521](https://doi.org/10.48742/fau.abpd-r521).
- **EvEMTBench V1** — the subsequent dataset release, DOI
  [10.48742/fau.3383-vd93](https://doi.org/10.48742/fau.3383-vd93). Benchmark 1.x does not use it.
- **Dataset-generation code** — archived separately, DOI
  [10.5281/zenodo.21624649](https://doi.org/10.5281/zenodo.21624649).

## Motivation
ML for power-system protection lacks shared datasets and reproducible evaluation. EvEMTBench
provides comprehensively labeled, grid-wide point-on-wave (PoW) voltage/current waveforms from
detailed EMT simulations across multiple grids and voltage levels, so methods can be compared
under fixed tasks, splits, and metrics.

## Composition
- **Signals:** three-phase V and I at each measurement cubicle, 9600 Hz; windows (window contract 1.0.0) are 0.05 s
  (480 samples) at 0.005 s stride. Per-cubicle channel order `[Iₐ,I_b,I_c,Vₐ,V_b,V_c]`.
  **Sign convention:** all current measurements are oriented **towards the branch element**
  (producer convention — a model that flips this sign is not evaluating the same quantity).
  Each exported simulation is 4801 samples long (0.5 s × 9600 Hz + 1; both endpoints included).
- **Unit of an episode.** For the reference grids one episode = one simulation (`sample_id` is the
  producer's `sim_idx`). For the `multi_grid` templates the windows are stored in the portable
  two-terminal view, so one episode = **one line of one simulation**
  (`sample_id = sim_idx × 10⁴ + line_idx`). Corpus sizes in both units:
  [design/pretrain_transfer.md](design/pretrain_transfer.md).
- **Grids:** the four reference grids in [grids.md](grids.md). IEEE-39 is the only 60 Hz grid.
- **Event types (~23) in 3 active families** (`event_type` / `event_family` columns):
  - `fault` (9): `flt_1phg_shc`, `flt_2ph_shc`, `flt_2phg_shc`, `flt_3ph_shc`, `flt_1phg_hif`,
    `flt_1phg_incipient`, and `_w_arc` variants of 1PHG SHC / HIF / incipient.
  - `switching` (13): `switch_{load,cap,ohl,cable}_{on,off}`, `switch_inrush_{lv,hv}`,
    `switch_motor_start`, `switch_gen_trip`, `switch_ibr_trip`.
  - `normal` (1): `no_event` (steady state).
  Grid restrictions: [taxonomy.md](taxonomy.md#grid--event-availability-matrix).
- **Dataset families** (orthogonal to event families): `benchmark` (held-out, discrete parameter
  sweep, lean schema, fault-heavy), `adapt_grid` (single grid, continuous random events + operating
  states, balanced), `multi_grid` (many synthetic topologies).
- **Identity:** one simulation = one `sim_idx` → one `result{sim_idx}.csv`; windows carry
  `sample_id` (= the episode). Settings schemas vary by grid (19–130 columns).

## Collection / provenance
Generated with DIgSILENT PowerFactory EMT simulations (10 µs step, 1.5 s; first 1.0 s discarded so
initialisation transients settle; last 0.5 s exported). 22 event types are simulated (13 operating
events + 9 fault types), each event type available at the voltage levels its grid elements support.
Simulations whose load flow or EMT run failed are dropped in post-processing, so the surviving label
file is `settings_clean.csv` (one row per `sim_idx`) — the per-episode counts are therefore
slightly under the nominal 10 000 per dataset. Authoring paths in `general/result_file_path` are
Windows-style provenance metadata only — never resolved by the loader (files are located by
`sim_idx`).

## Preprocessing / labeling
Window labels are derived deterministically by the windowing pipeline from `settings.csv` event
fields; the benchmark's label derivers (`tasks/labels/`) then read the resulting per-window `y`
columns.
One correction is applied on top of the windows since benchmark v1.3.0: the 1.x windows carry no
faulted-phase bit for `flt_1phg_hif_w_arc` (CIGRE MV, Template20kV), and the committed label patch
LP-1 (`src/evemtbench/data/label_patches/`) restores it from `event_phase_select_1ph` for the
`fault_phase` tasks; the window files are unchanged ([known_issues.md](known_issues.md) §4).
Fault resistance is selected by `event_type` (HIF vs SHC), not by null-check (both columns are
populated on fault rows). Splits are at the episode level so no window leaks across partitions.

## Auxiliary artifacts (topology graphs + per-episode settings)

Each per-grid archive also carries a networkx topology graph and the per-episode `settings.csv`.
Layout, extraction and join keys: [DATA_LAYOUT.md](DATA_LAYOUT.md#auxiliary-overlay-additive-never-writes-the-data-root).

## Known limitations (read before claiming results)
- **Synthetic only** — no guarantee of real-world deployment performance; a sim-to-real gap
  remains (noise, unknown controls, measurement error).
- **Balanced ≠ empirical** — `adapt_grid`/`multi_grid` class balance is for controlled comparison,
  not real event frequencies.
- **No dedicated `no_event` episodes** — neither family of any reference grid contains quiescent
  episodes. The `no_event` / `normal` label is carried by the inactive pre- and post-event windows
  of fault and switching episodes, so event-detection negatives are never drawn from separate
  steady-state simulations. Window-level family is derived from `y_event_present`/`y_fault_present`,
  not the episode-level `event_family` column.
- **Operating-point shift (adapt_grid → benchmark)** — the `benchmark` family is simulated at a
  fixed operating point with its own event-parameter sweeps. The median per-window phase-current RMS
  is 0.8–1.0× that of the `adapt_grid` training partition, and its spread is much narrower on the
  110 kV and 345 kV grids (the paper's Supplementary Table S14). Behaviour under this shift depends
  on the grid, the view and the model; always read the per-grid `benchmark` column.
- **Grid-confounded grounding & events** — grounding types and HIF/cable/motor events are
  grid-restricted (IEEE-39 is solid-ground, no MV events), so grounding/event-stratified robustness
  is confounded with grid. The 9-class FC vocabulary includes HIF, which has **zero support** on
  HV/EHV grids.
- **Per-grid target counts differ** — metrics are not comparable when pooled across grids; the
  leaderboard reports **per grid** (and per test_set).
- **Global-view memory** — the `global` view scales with topology (48→420 ch); the widest grids
  (IEEE-39) need careful host-memory handling (chunked projection, per-batch standardization).
- **Observability matters** — `line` / `global` models see more than a `local` single-end relay;
  never compare across observability settings or grids without stating which (fairness rule).

## Intended use
Controlled, reproducible, diagnostic comparison of ML methods for protection tasks under EMT
simulation. **Not** deployment certification, relay validation, or empirical-frequency modeling.
