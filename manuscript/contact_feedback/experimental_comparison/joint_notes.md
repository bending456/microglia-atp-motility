# Approach speed and coordinated changes in primary length

## Figure legend

**A and B** show published hippocampal CA1 means ± SEM as filled circles. Open symbols show mean speeds across eight simulated preparations under the two study-specific scoring rules. The panels use different vertical scales. Markers are offset within each dose to separate nearby values. Lines connect dose categories.

**C** shows the number of simulated cells with a positive mean change in length among initially source-facing primaries and a negative mean among away-facing primaries. The full bar gives this count. Green shows the subset with changes greater than 2 µm in both directions. **D** reports mean change in length among away-facing primaries, giving each cell equal weight. Whiskers show 95% percentile bootstrap intervals across eight simulated preparations. Both panels use the same 64 starting cells at 3 mM ATP, a 40 µm source distance and 20 min of stimulation. Their row order is identical.

## Measurements and scope

The reported means, SEMs and sampling units in `published_speeds.csv` come from the results text accompanying [the 2024 APOE3 study, Fig. 3](https://doi.org/10.1186/s13024-024-00714-y) and [the 2019 control study, Fig. 5](https://doi.org/10.1523/ENEURO.0056-19.2019). The reported units are cells in the first study and slices in the second. Multiple units can come from one animal. Each concentration contributes equally to the mean absolute error in `speed_errors.csv`. These published values informed earlier modelling. The comparisons describe fit and cannot establish independent predictive accuracy.

The simulations use primary tip path length per elapsed minute. The 2024 score samples every 20 s through 30 min. The 2019 score samples every 30 s through 20 min. A tip must start more than 2 µm from the source and end closer to it. The scoring code stops each trajectory at its first sampled approach within 2 µm or the window end, whichever occurs first. Stopping on arrival is an assumption for the 2019 comparison. For 2024, each cell with at least three eligible primaries contributes its mean eligible speed to the preparation mean. For 2019, each preparation pools eligible primaries and requires at least three. Both scores average over eligible preparations. All eight qualified for each condition. These rules approximate manual tracking.

The extension and retraction comparison draws on the qualitative images in [the membrane remodelling study, Fig. 1](https://doi.org/10.1002/glia.70193). Panels C and D contain only simulations. The images supply neither a numerical target nor a threshold for changes in length. In each simulation, the positive dot product of the initial soma-to-tip vector with the soma-to-source vector defines the source-facing group. All remaining primaries form the away-facing group. These memberships stay fixed. Within each cell, the analysis averages the 20 min minus initial radial length separately for each group of primaries. It excludes daughters. The comparison of two time points cannot establish simultaneous movements, transfer of membrane or the timing of contact.

## Outputs and uncertainty

- `joint_cells.csv` contains 704 cell-model rows across 11 models. The 64 cells in preparations 245–252 are matched across models. Each cell has six primaries.
- `joint_preparations.csv` contains means and counts for each eight-cell preparation. In `joint_summary.csv`, `both_signs` counts cells with mean changes above zero toward the source and below zero away from it. The stricter `both_gt2` requires changes above +2 µm and below −2 µm. The separate `n_preps_both_means` tests the two preparation averages.
- `joint_contrasts.csv` reports each stage minus its reference, both overall and by preparation. Negative `away_um` contrasts indicate more shortening in the first model. The two `_pp` outcomes are differences in percentage points. Each pair appears once.

The bootstrap resamples eight complete preparations with replacement. For paired contrasts the same preparation indices apply to both stages. The 6,435 possible vectors of preparation counts receive their exact multinomial weights, representing all 8⁸ ordered draws. The reported limits use the inverse cumulative distribution at 2.5% and 97.5%. They quantify variation across simulated starts conditional on this model. They do not account for parameter uncertainty, biological sampling or multiple comparisons.

All models extended the source-facing mean in all 64 cells. Thus the two-sign count was determined by shortening in the away-facing group. The largest change between successive rows in mean away-facing length occurred between the vesicle and competition variants. The stabilisation and contact variants met the stricter criterion in exactly the same 62 cells. Differences between stages cannot identify a molecular pathway.

## Reproduction

Run from this directory with Python 3.11, NumPy and Matplotlib. The script reads only `primary_lengths.csv`, `orientation_summary.csv`, `approach_speeds.csv` and `published_speeds.csv` beside it. It produces the five derived CSVs and `Figure_comparison.png` and `Figure_comparison.pdf`. The output folder is optional.

```sh
python -B joint.py --output regenerated
```

An additional check requires `compare.py` and the full historical simulation archives, including trajectories omitted from the compact supplement. In the development project, the following command verifies the three original tables and independently recalculates all 18 simulation speed scores from tip positions. It keeps the source tables unchanged.

```sh
python -B joint.py --check-archives ../../../model/results --output checked
```
