# P2Y12 recycling and coordinated process retraction in a model of ATP-guided microglial motility

This supplement includes simulations, external experimental summaries and our exploratory measurements of displayed fluorescence in three previously published movies. Simulated lengths, image intensities and receptor assays have different denominators.

## External comparisons in Tables 6–7 and Figure 9

Start from the extracted root with Python 3.11. The first check uses the standard library. The figure requires Matplotlib. Run these commands before any source-data re-extraction.

```sh
python -B manuscript/contact_feedback/external_revision/check_external.py
python -B manuscript/contact_feedback/external_revision/figure_external.py --output figure9
```

The [external data notes](manuscript/contact_feedback/independent_evidence/README.md) give download instructions, sampling windows and dependencies. [The workbook notes](manuscript/contact_feedback/independent_evidence/workbook_notes.md) and [the receptor-return analysis](manuscript/contact_feedback/independent_evidence/zhao_notes.md) describe the biochemical comparisons. The conference abstract supplied a reported range only. The [complete evidence guide](manuscript/contact_feedback/revision/reference_guide.md) identifies the study and its limits.

- In independent_evidence, paired_sectors.csv gives the sector changes for each position and centre placement. same_locations.csv reports intersections by location. Fields are separate. Primary lengths, joint summaries and recycling summaries in this directory are identical copies of the corresponding simulation tables.
- In external_revision, sensitivity.csv reports overlap across both centre placements using different metrics. Measures named 30, 60 and 90 use intensity thresholds for Sun. The other fields use the threshold 96 and normalisation to the local soma. Overlapping time windows and alternative metrics reuse the same observations.
- Input movies and workbooks remain with the source publications. Extract data in a separate copy of the analysis directory. Source scripts write their outputs there. No personal account is required for the archived analyses.

## Reproduce the analyses from the compact tables

Extract the complete ZIP to a short, writable path. Start at its root. The analysis uses Python 3.11, NumPy, SciPy and Matplotlib. The commands below keep the archived results intact. Run Python without `-O` so numerical checks remain enabled.

```sh
python -B verify.py
python -B manuscript/contact_feedback/experimental_comparison/joint.py --output comparison
python -B manuscript/contact_feedback/revision/recycle_analysis.py --output recycling
python -B manuscript/contact_feedback/revision/cross.py --output crossed
```

The first command verifies checksums for every archived file except the manifest itself, then checks the earlier contact results. The remaining commands rebuild the new tables and figures. No simulation or compiler is required for these steps. The [main README](README.md) covers the earlier contact analyses, receptor profiles, branching and stage comparisons.

## How to read the revised analyses

Files for the paper are under `manuscript/contact_feedback/`. Keep the directory structure intact so the scripts can find their inputs.

- In `experimental_comparison/`, [the comparison notes](manuscript/contact_feedback/experimental_comparison/joint_notes.md) explain the published speed measurements, scoring conventions, figure panels and same-cell analysis. The slice images in that comparison supply qualitative direction. Figure 9 analyses different studies. `joint.py` regenerates the five derived tables and `Figure_comparison` from four small CSVs. Only the optional historical extraction and verification step requires the separate original development trajectories.
- In `revision/`, `recycle_analysis.py` reads `runs/recycling_cells.csv` and `runs/recycling_audit.csv`, checks the archived resting-return condition against the matched selective contact simulation in `analysis/uniform_cells.csv`, and creates `recycling_summary.csv`, `recycling_effects.csv` and `Figure_recycling`. The figure uses the 192 cells at 10 mM and 60 µm. The two tables also cover the 64 cells at 3 mM and 40 µm.
- `revision/cross.py` combines the preceding data with `revision/crossed/` to generate `cross_summary.csv`. This comparison restricts all four dose–distance combinations to preparations 245–252 and gives each matched preparation equal weight. Rows at 3 mM and 40 µm and at 10 mM and 60 µm reuse observations from the main analysis. The additional combinations separate nominal pipette concentration from initial distance.

The four conditions differ in the P2Y12 exchange rule. For a given exchange step, the first three rules apply the same incoming amount and vary the state fractions assigned to that amount. Later geometry, signalling and receptor amounts can diverge.

| Mode | Return rule |
| --- | --- |
| `rest` | Incoming receptors take the resting distribution. This is the reference contact model. |
| `half` | The incoming distribution averages the resting and current local state fractions. |
| `local` | Incoming receptors take the local state fractions. |
| `off` | P2Y12 exchange with the reserve is disabled. This also affects receptor supply. |

`dose_um` is the nominal pipette concentration in **µM**. `radius_um` is the initial soma-to-source distance in **µm**. Cell numbers run from 1 to 8 within each preparation (`group`). The 12 core batches comprise four return rules for each of three sets of simulations. The first two sets use 10 mM and 60 µm for preparations 245–252 and 601–616. The third uses 3 mM and 40 µm for preparations 245–252. These are 1,024 cell-condition records. Eight additional batches contribute 512 records at 10 mM and 40 µm or 3 mM and 60 µm.

- `first_step` counts five-second steps to the first primary or live daughter tip within 2 µm of the source. A value of 721 denotes no contact by 60 min. `minute_capped` assigns those nonarrivals 60 min. The `hit` columns count cells reaching the source by each endpoint.
- `candidate` identifies the primary with the greatest gain at minute 8. The `held` columns require a gain of at least 5 µm and a margin of at least 2 µm over every other primary at all five-second samples from minute 8 through the endpoint. `near` denotes the initially closest primary. These labels can differ.
- `area`, `amount` and `density` at 10 and 60 min are ratios to the initial value at the same initially nearest primary tip. At the cell level, relative density times relative area equals relative amount. The plotted error bars for these quantities are SEMs over 24 preparation means. `responsive` is the fraction of P2Y12 in the first two receptor states. `more_dilute` counts cells with increased amount and decreased density at that tip.
- `toward20` and `away20` give the mean change in radial length in µm at 20 min for each cell's initially source-facing and away-facing primaries. The historical comparison and the recycling campaign use different receptor sampling conventions.

Effects compare the indicated condition with `rest`. For binary measures, the scale is percentage points. First-contact differences are in minutes. The paired 95% percentile intervals resample whole preparations together across conditions. The eight-preparation analyses use exact multinomial weights. The 24-preparation analysis uses 20,000 draws with seed 20261221. These intervals describe variation across simulated starting conditions under the specified model.

## Optional simulation rerun

Use the full extracted tree and a C99 compiler that builds shared libraries, such as GCC on Linux or Zig on Windows. Place its executable on PATH or set `CC` to its absolute path. Use a writable local filesystem that supports hard links for the library cache. The scripts generate the required ATP and ADP fields under `model/results/priority60/fields/` and cache compiled kernels locally. The helper `run_compiled.py` calls the original `reproduce.compiler` to compile the signal library and supply the compiler and library paths to the child process. Use new simulation output directories each time.

```sh
python -B run_compiled.py check_return.py
python -B run_compiled.py recycle.py --output rerun_recycle
python -B manuscript/contact_feedback/revision/recycle_analysis.py --input rerun_recycle --new-simulation --output rerun_summary
python -B run_compiled.py cross.py --base rerun_recycle --simulate rerun_crossed --output rerun_cross_summary
```

The first command tests the three return distributions on prescribed inputs, including a cell with a changing daughter branch. The second runs the 12 core batches. The third scores that run. `--new-simulation` omits equality against the archived local trajectory outcomes while retaining internal checks. The final command runs the eight additional batches and scores all four dose–distance combinations. For lower memory use, append `--workers 1` to either simulation command. The default is two workers.

For a shorter check, run `python -B run_compiled.py recycle.py --pilot --output pilot`. This runs all four modes in the first 64 cells at 10 mM and 60 µm. The full analysis requires all 12 batches. Hashes in each audit file identify the initial conditions, trajectory and modified kernel source where applicable. Numerical differences across compilers and platforms can change individual late trajectories. The archived Colab notebooks concern the earlier contact simulations. The new recycling runs use the local Python and C workflow above.

## References

The [reference guide](manuscript/contact_feedback/revision/reference_guide.md) accompanies the [RIS bibliography](manuscript/contact_feedback/revision/references.ris).
