# Figure source data

The 98 UTF-8 tables in `source_data/` reproduce the plots. They contain simulated trajectories, derived summaries and selected published measurements. No experimental movies or individual experimental tracks are included.

## Redrawing the figures

Keep the scripts beside `source_data/`. Run these commands in the unpacked figure directory with Python 3.12, NumPy, pandas and Matplotlib available. They write PDF and PNG files to `figures/` without running the model.

```text
python figures.py
python plot_signal.py
python plot_grid.py
python plot_supplement.py
python plot_tissue.py
python plot_sensitivity.py
python plot_robustness.py
python plot_priority60.py
python plot_tracking60.py
python plot_wall60.py
python plot_controls.py
python plot_review_observers.py
python plot_review_controls.py
```

| Figures | Plotting script | Source extraction in the full project |
|---|---|---|
| 1–5 | `figures.py` | `extract.py`, `extract_field.py`, `extract_wall.py` |
| S15 | plot_review_observers.py | extract_review_observers.py |
| S16 | plot_review_controls.py | extract_review_checks.py |
| 7, 8, S13, S14 | plot_controls.py | leader_refit, leader_budget and leader_dose scripts in the model release |
| 6, S10 | plot_priority60.py | priority60_score.py and priority60_compare.py |
| S11 | plot_tracking60.py | priority60_tracking.py |
| S12 | plot_wall60.py | plot_wall60.py --extract |
| S1 | `plot_signal.py` | `extract_signal.py` |
| S2 | `plot_grid.py` | `extract_grid.py` |
| S3–S5, S7 | `plot_supplement.py` | `extract_supplement.py` |
| S6 | plot_tissue.py | extract_tissue.py |
| S8 | plot_sensitivity.py | extract_sensitivity.py |
| S9 | plot_robustness.py | extract_robustness.py |

The extraction scripts use the full project tree. Most read archived results under `model/results/mechanism/`. For a refresh, run `manuscript/analysis.py` before `extract.py`, then `extract_supplement.py`. The field and signalling scripts repeat controlled calculations. The latter requires the compiled hierarchy library.

## Focal preparations and published targets

Distances and XY coordinates are in µm, speeds in µm/min, and ATP doses in µM unless labelled mM. `radius` measures soma-centre distance from the source centre. A focal preparation contains eight cells with six tips each. Groups 245–252 are paired across motor rules. Cells, tips and frames share a preparation. Shaded simulation ranges show minima and maxima.

`rise11` denotes the rising motor, `pause11` pausing, `slow10` uniform slowing and `spare11` selective slowing. The latter two reduce proposed steps by at most 38% and 58%, respectively. `slow11` and `spare10` swap these strengths for the matched comparison. The nearest tip is identified geometrically. The motor selects its leader by local ligand history.

| Figures | File | Contents |
|---|---|---|
| 1 | `focal_radial.csv`, `focal_time.csv` | Simulated ATP and ADP at 1, 3 and 10 mM. Radial values average 595–600 s. Traces give consecutive 5 s means at 40 and 60 µm. The figure uses 10 mM and plots interval midpoints. Both conversion capacities are assumed to be 100 times the fitted bath values. Panels D–F evaluate motor equations directly in `figures.py`. |
| 1 | `speeds.csv` | Published `target` and `sem` from Sepulveda-Rodriguez et al. (2019, Fig. 5) and Sepulveda et al. (2024, Fig. 3). `prediction` stops at sampled arrival. `movie` uses the full movie. The 2019 endpoint is uncertain. `ref_sd` here is reconstructed from SEM and sample size. `latent_disabled` counts disabled tip steps as a fraction after leader priority. |
| 1 | `dispersion.csv` | Approximate 2024 cell measurements digitised from the graph supply `ref_mean` and `ref_sd`. At 3 mM the graph gives 1.098 across 24 points and the text gives 1.22 across 26 cells. The text supplied fitting targets. `model_sd` uses simulated three-tip samples. `w1` and `centered_w1` are Wasserstein distances in µm/min before and after centring. |
| 1–2 | `geometry.csv` | Source-centred soma and tip coordinates for preparation 245 at 60 µm and 10 mM, saved at 0, 10 and 25 min. Cell and tip indices start at zero. |
| 2 | `time_courses.csv` | Cells currently in contact every 5 s at 60 µm and 10 mM. Contact requires a tip within 2 µm of the source centre. |
| 1, 3–4 | `prepared.csv` | One row per motor, preparation, radius and dose. `path` and `inward` use responding tips sampled every 20 s until arrival or 30 min. `path10`, `all_advance` and `nearest_advance` use the first 10 min without responder selection. Advance is distance reduction in µm. `ratio` compares next-interval speed of the nearest tip with its five siblings. |
| 3 | `convergence.csv` | `simultaneous` flags any 5 s frame with all eight cells in contact. `reached` counts distinct cells ever contacting. `late_cells` averages occupancy over the final 120 frames. In `prepared.csv`, `first_min` gives minutes to first contact and `sim20` checks simultaneous contact at 20 s sampling. |
| 4 | `interval_cdf.csv` | At 40 µm, `fraction` is weighted mass at or below each speed threshold. Eligible cells receive equal weight, then responding tips within cells, then intervals within tips. In `prepared.csv`, suffixes 25, 50 and 100 denote thresholds of 0.25, 0.50 and 1.00 µm/min. `active` averages above threshold and `slow` includes ties. |
| 6, S10 | `priority60_*.csv` | Original one-hour trajectories, ablations and controls. |
| 7, S13, S14 | `refit_*.csv`, `dose_by_preparation.csv`, `priority60_preparations.csv` | Two-parameter fits and dose comparisons. |
| 8, S14 | `budget_*.csv` | Equal travel, release and noise controls. |
| S11 | `tracking_*.csv` | Hypothetical error added to the original positions. |
| S12 | `wall60_*.csv` | Length excess and sensitivity to exclusion. |
| S15, S16 | `review_*.csv` | See the additional analyses below. |
| S1 | `signal_traces.csv`, `signal_receptors.csv` | One fixed cell under 100 µM ATP and 5 µM ADP for 120 s followed by an illustrative 60 s washout. Forward bound-receptor desensitisation is 0.003 s⁻¹ times the indicated factor. Fast outputs are 5 s apart. BDF traces use adaptive times. Conductances are relative, calcium is in µM and `gate` is PIP₃/(PIP₃ + 0.1). Receptor errors use common 5 s outputs and matrix exponential references. |
| S2 | `grid_mae.csv` | Training preparations 241–244. Each row gives one setting and study, plotted parameter coordinates, three model speeds and mean absolute error against the published targets. `best` marks the within-family minimum for that study. |
| S3–S5 | `nearest.csv` | Minimum tip distance per cell every 5 s at 60 µm and 10 mM for uniform slowing, pausing and selective slowing, respectively. Columns `cell_1` through `cell_8` follow geometry indices 0–7. Cumulative counts retain each cell after first contact. |

## Tissue simulations

The ATP wall is at x = 0. Positive x displacement means retreat. Layouts 8 and 9 each contain 40 cells paired between intact and zero A₂A expression. `settle` is the pausing motor. S, R and A denote surveillant, reactive and amoeboid states.

| Figures | File | Contents |
|---|---|---|
| 5 | `wall.csv`, `wall_motion.csv` | Paired 3 h x displacements and 5 s mean trajectories by layout and pooled across layouts. `gain_um` is intact minus blocked displacement. `margin_um` is the smaller of intact and negated blocked displacement. Reversal requires both to exceed the cutoff. |
| 5 | `wall_cells.csv`, `wall_obstacles.csv`, `wall_tips.csv` | Pausing motor at 3 h. The cell table includes both layouts, paired positions and intact somatic concentrations. Geometry and obstacles show intact layout 8. External lengths exclude the 5 µm soma radius. |
| S6 | `tissue_paths.csv`, `tissue_obstacles.csv` | Pausing motor. Matched soma XY positions every 5 s and obstacle centres and radii for both layouts. |
| S6 | `tissue_motion.csv`, `tissue_states.csv` | Mean cumulative path length, amoeboid counts and paired Euclidean separation (`gap`). Near, middle and far bands start at x = 0, 100 and 250 µm. States are terminal. |

## External comparisons in Figure S7

The rising motor was reused without refitting on groups 233–240. Transfer tables average across available preparations. Columns ending in `_groups` count contributing preparations. Sustained exposure and a 30 min observation approximate experiments with different delivery and tracking protocols.

- `transfer_comparisons.csv` contains the reported rates and uncertainties from Pagani et al. (2015) and Davalos et al. (2005) alongside 40 µm simulation summaries. A blank mouse count indicates unavailable information.
- `transfer_pagani.csv` gives 3 mM path speeds at 10 s sampling. `v5`, `v10`, `v20` and `v30` bin steps by initial distance from the source in µm, with edges 5, 10, 20, 30 and 40.
- `transfer_davalos.csv` gives 10 mM inward, path and axial extension speeds. Observer suffixes 30 and 60 are sampling intervals in seconds. Duration is in minutes.
- `transfer_stress.csv` compares 10 and 100 mM. Gap summaries use cells starting at least 4 µm from the source by nearest-tip distance. `fraction_left` averages each cell’s 30 min distance divided by its initial distance. Terminal contact includes every cell.

## Parameter sensitivity and model selection

Figure S8 uses the four paired simulations per setting and dose in groups 241–244 at 40 µm. For each of two profiles there are eleven settings across three doses, giving 264 trajectories. See Appendix A7 for the parameter order, scales and equations.

- `local_effects.csv` gives the half-difference in each response between opposing single-parameter perturbations. The speed rows have units of µm/min before standardisation.
- `local_spectra.csv` gives the singular values and `local_weak.csv` lists the coordinates of the least constrained direction, together with the actual parameter values used for the two joint moves.
- `local_mixed.csv` summarises changes for these joint moves and `local_pairs.csv` preserves each preparation’s baseline and perturbed value. Positive and negative refer to directions in parameter space. They impose no sign on the response.

Figure S9 distinguishes selection among simulated settings from variability across new simulated preparations. No new experimental samples enter these tests.

- `robust_selection.csv` includes all ten study and family combinations. Entries give selection frequencies for 256 ordered resamples of four preparations with replacement, with ties split.
- `robust_omitted.csv` gives 12 omitted-dose predictions for joint or separate selection on two doses. Concentrations are in mM. Signed errors equal prediction minus target, in µm/min.
- `robust_targets.csv` gives paired errors against text and graph means for four fixed 2024 settings.
- `robust_paired.csv` gives nine differences from the pausing model and percentile limits across 4,000 paired resamples of the eight new preparations. Low-motion changes are fractions, multiplied by 100 for the plot. Other differences use µm/min.

## One-hour comparisons and numerical checks

Files beginning with priority60_ come from the one-hour simulator and its scoring scripts. Dose is source ATP in µM, radius is starting soma distance in µm and group is the paired preparation. Each group contributes eight cells. Groups 245–252 recur at all five distances. See parameters/priority60.csv for arm definitions.

- preparations.csv contains 2,112 condition and preparation combinations. Each hit column counts cells ever within 2 µm. A joint indicator requires simultaneous contact and late is the 120-frame mean number present. Times are in minutes. rmst is average first-contact time truncated at the stated horizon, with censored cells included. lost counts cells with any subsequent absence, lost_after30 counts any such absence after 30 min, and new_losses counts transitions out of contact after 30 min.
- cells.csv preserves all 16,896 cell records, their first-hit times truncated at 60 min, event status, any departure, initial and final nearest distances. Times are in minutes and distances in µm.
- summary.csv averages preparation rows, except that reached, joint, loss and end counts are totals. Use preparations.csv for individual minima, maxima and censoring. course.csv samples the cumulative and current mean numbers per preparation every 30 s for 60 µm and 10 mM. Figure 6 multiplies the cumulative mean by eight.
- speed.csv scores the three article means with the original study windows. valid_preps counts eligible preparation–dose records out of 24. Use 2019 for the rising series and 2024 for the falling series. Values are µm/min.
- contrasts.csv gives changes from priority on within each preparation, summarised over eight pairs. paired.csv subtracts the second motor from the first. early is mean 10 min path speed in µm/min using 20 s sampling for all tips. advance is the change in the nearest gap in µm, positive for approach. The bars in S10 span the eight differences.
- solver.csv compares the stiff and accelerated solvers at 10 mM and 60 µm. Gaps are between corresponding tips in µm, gate errors use six-tip cell means and signed changes are stiff minus accelerated. calcium_balance.csv is a separate uniform-exposure check of the reference equations.

The tracking_ tables report noisy rereadings of the original 40 µm histories with eligibility and stopping recomputed. The wall60_ tables cover the archived 3 h mobile assay only.

The audit_ files preserve checks on 2024 article and supplement markers (figure3), initial probabilities, transition matrices and conductance integration (receptor), alternate contact distances (contact_summary) and sampling variation (observer_dispersion). At 10 mM, increasing the sample from three to five responding tips decreased modelled SD from 0.399 to 0.194 µm/min for pausing, 0.387 to 0.180 for selective slowing and 0.198 to 0.109 for uniform slowing. The plotted cell means had SD 0.338 µm/min.

## Refitting and equal-travel comparisons

The units are µM for source ATP in dose, µm for radius, min for restricted times and µm/min for speed. The same eight preparations recur across conditions. For group summaries, hit counts cells out of 64, joint counts preparations out of eight, and rmst60 is the mean individual first arrival capped at 60 min. A nonarrival contributes the full hour. Cell and trajectory observations are nested in preparations.

### Figure 7 and Appendix section A11

- refit_training and refit_screen contain the 1,980 training rows and 165 tested parameter pairs by family and priority state. The p and k columns are baseline activity and maximum fractional suppression. Stage identifies grid and local refinement points. The original_27 comparison checks the overlapping portion of the earlier search. The model with selective shortening and priority disabled is the same as the one with uniform shortening and priority disabled.
- refit_speed gives observer predictions at 1, 3 and 10 mM at the two radii with all three doses. The signed table gives prediction minus the 2024 target. Movie columns use 30 min of observation. The remaining predictions stop at arrival or the end. The three experimental targets are reused across starts as sensitivity comparisons.
- refit_preparations, refit_cells and refit_summary describe the 360 one-hour test records and first contacts. The comparisons table reports off minus on, with the 40 µm difference in mean absolute speed error assessed at full precision. Only pausing and uniform shortening meet the descriptive 0.020 µm/min tolerance. The selective result is shown separately.
- refit_alternatives and refit_fresh provide summaries and corresponding preparation rows. The former reuses the five winners and adds three settings. The latter uses eight extra seeds for each winner. See refit_ranges and refit_fresh_paired for the corresponding contrasts. These are exploratory checks.

### Figure 8, Table 2 and Appendix section A12

- budget_cells, budget_preparations and budget_summary report 480 one-hour trajectories. The four assignments share one native path per cell at each step within a motor and preparation. The nearest and random labels remain fixed. Native speeds use 5 s increments. Early speed uses 20 s increments. The native path need not be the same between motors. Percent retained is the final common path divided by the proposed path, expressed as a percentage. The denominator uses proposals during these coupled runs. The paired table gives comparator minus signal.
- budget_sensitivity_original compares the two measurement windows at 10 mM. It also reports how often an arm supplied the smallest proposed movement, with ties split and time partitioned by first arrival in any arm. The before and after fields count matched cell-steps. Fractions in these tables run from zero to one.
- budget_sensitivity, budget_sensitivity_preparations and budget_sensitivity_cells report the 144 additional paired runs with equal noise scaling and release after first arrival. Time differences are comparator minus signal. Efficiency is inward gap closure divided by total path through release or censoring. The subsequent movements are unconstrained by the other arm.

### Supplement and numerical checks

- Figure S13 uses dose_by_preparation for the nine-minute comparisons and priority60_preparations for the two selective profiles at 10 mM. Dose_contrasts and endpoints give paired changes and cell versus joint times. The 9 min measurements are exploratory rescoring of the original 60 min trajectories.
- Figure S14 uses refit_speed, refit_summary, refit_fresh and budget_sensitivity. Probability_check contains the independent 56-case forward and backward calculations for section A8. Lowercase filenames apply throughout. Use the model archive for regeneration with the original SciPy environment.

### Additional analyses of the stored trajectories

These checks use the same fits and the same model trajectories. No additional experimental observations or dynamic simulations enter these analyses. The [reproduction guide](REPRODUCE.md) specifies the commands. The two extraction scripts read archived coordinates, the original summaries or both. The figure scripts require the CSVs only.

| Files under source_data/ | Unit and interpretation |
|---|---|
| review_observers.csv | Figure S15. Each of 120 simulated preparation records contributes one row per error level. Arrival and movie speeds are in µm/min. MCSE describes repeated readings conditional on simulated motion. Nearest and sibling speeds and their ratio use error-free tracks. |
| review_dose_pairs.csv, review_threshold.csv | Figure S16A–F. At 60 µm, off minus on restricted arrival times in minutes by preparation, dose and contact radius. Threshold changes rescore stored paths. No physical barrier is inserted. Joint counts require a shared frame. |
| review_random_by_rank.csv, review_random_cells.csv | Figure S16G–I. The one-based rank is by initial tip distance. Counts are of whole cells reaching the target by 60 min. The protected tip may differ from the first to arrive. The column protected_first includes ties. The same assignments recur under three motors. |
| review_matched.csv | Figure 8 and Table 2. Four-way equal-travel runs from 60 µm. Speed is measured at 20 s intervals over ten minutes. Advance is in µm. First contact is blank if all observations are censored. |
| review_geometry.csv | Table A11. Counts, lengths and nearest distances at frame zero. A single cell at a 25 µm start was already in contact. |
| review_leave_one_preparation_out.csv, review_paired_refits.csv | Mean absolute errors after omission of a whole original preparation across the three doses at 40 µm. Paired delays and early advance are for 10 mM at 60 µm. Separate original and additional groups. |
| review_marker_targets.csv, review_marker_scenario.csv | Figure 1I. Published marker coordinates yield summaries of visible points. Two additional equal values are an arithmetic scenario only. They are excluded from all fits. |
| review_observer_check.csv, review_training_rerank.csv | Comparisons of the locked fits and retrospective ranking of stored training scores. All 33 candidates per fit are used for the marker sensitivity. The common 25-setting grid is used for the alternative whole-movie criterion. Additional local candidates had been chosen using arrival-stopped tracking. |

All doses in the trajectory tables are µM unless labelled mM. Pausing and shortening without priority use different fits. The two shortening comparisons share the same off fit. Distances, cells and frame samples reuse preparation groups.
