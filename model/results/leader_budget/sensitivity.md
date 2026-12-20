# Sensitivity to the path constraint and leader noise

This diagnostic was added after examining the [four-arm runs](README.md). It combines three changes. At 60 µm and 10 mM, pair the signal assignment separately with each comparator. Use a noise multiplier of 1 for every tip, including the leader. Match six-tip path before and after clearance at each 5 s step only until either corresponding cell first contacts the target. Include the contact-producing step. From the next step, each member of that pair follows its own motor with ordinary clearance and no path matching for the remainder of the hour. A cell that loses contact does not re-enter the constraint. If neither member arrives, their path remains matched for the full hour.

There are 144 one-hour histories from three fixed motors, three pairs of assignments, two arms and the same eight simulated preparations. The signal arm differs between comparisons because its available path depends on the opponent. The design avoids direct matching to an already arrived counterpart but interactions among the eight cells can still affect motion. The changes were applied together and their effects cannot be separated.

## Pairwise results

Restricted first contact is the mean over cells with nonarrivals assigned 60 min. Signal wins count cell pairs where signal arrived strictly earlier. Ties require both cells to arrive in the same 5 s frame. Efficiency is the decrease in nearest-tip distance between time zero and the first arrival in the pair or the 60 min limit, divided by the total path of the six tips over that shared interval. The means have eight equally weighted preparations of eight cell pairs each.

| Motor | Comparator | Time, signal / comparator (min) | First, signal / comparator | Tied / neither | Efficiency, signal / comparator |
|---|---|---:|---:|---:|---:|
| Pausing | Off | 37.30 / 58.88 | 60 / 0 | 0 / 4 | .252 / .136 |
| Selective | Off | 34.22 / 58.92 | 62 / 0 | 0 / 2 | .267 / .135 |
| Uniform | Off | 39.03 / 53.50 | 60 / 0 | 0 / 4 | .190 / .134 |
| Pausing | Random | 27.63 / 46.26 | 55 / 8 | 1 / 0 | .284 / .165 |
| Selective | Random | 26.05 / 45.59 | 56 / 8 | 0 / 0 | .286 / .168 |
| Uniform | Random | 36.38 / 50.93 | 52 / 7 | 1 / 4 | .192 / .140 |
| Pausing | Initial nearest | 22.49 / 22.42 | 2 / 5 | 57 / 0 | .290 / .291 |
| Selective | Initial nearest | 21.66 / 21.66 | 0 / 0 | 64 / 0 | .298 / .298 |
| Uniform | Initial nearest | 32.27 / 32.10 | 3 / 12 | 48 / 1 | .196 / .196 |

In every motor and preparation, signal protection shortened mean arrival and increased precontact efficiency compared with no privilege or random assignment. Relative to initial nearest assignment, the signal rule had identical or longer mean arrival times in all preparations. It yielded no consistent added benefit in the radial field. Contact times after the first event are observed under released budgets. The first-arrival comparison and precontact efficiency use matched paths throughout. The largest discrepancy in matched per-step travel was below 1.43 × 10⁻¹³ µm and in the total matched interval below 1.06 × 10⁻¹² µm. All caps and independent geometry checks passed.

## Original four-way diagnostics

In the [diagnostic table](sensitivity_original.csv), “before” intervals start before any of the four matched cells first arrives. “After” begins on the next step. The binding fraction counts which assignment provided the minimum proposed path before clearance, with equal weights for ties within 10⁻¹⁰ µm. The binding_arrived field credits only assignments that have already contacted the target. Sum that field across arms for the share of minima from prior arrivals. The cutter fraction concerns only intervals in which clearance reduced the common target by more than 10⁻¹⁰ µm. It allocates credit among the new minima in those intervals. Retained is the pooled final path divided by pooled proposed path across all matched cell-intervals in the stated window. The main table instead takes the mean of preparation percentages.

At 60 µm, off contributed 62.9%, 77.5% and 38.6% of initial minima before any arrival for pausing, selective and uniform slowing. After the first arrival, prior arrivals accounted for 24.1%, 24.7% and 41.0% of binding weights, respectively. This motivates the release check. The 2024 speed observer at 40 µm gave 0.502, 0.551 and 0.693 µm/min with signal assignment and stopping at arrival. All three values fall below the 0.97 µm/min target. These are diagnostic interventions, unsuitable as fitted speed curves. The table reports observer results at 40 and 60 µm for all four arms, including movie-end scoring. Valid counts are preparations, eligible counts are cells.

## Files and commands

[Summary](sensitivity.csv), [preparations](sensitivity_preparations.csv) and [cells](sensitivity_cells.csv) preserve both members in each row. Time differences are comparator minus signal. Efficiency differences are signal minus comparator. Positive differences favor signal in both cases. The nine local NPZ files contain both members, with signal first. The paired boolean array is true for updates with path matching. Its axes are preparation, interval and cell.

Run from model/ after the four-arm simulation.

~~~text
python -B tools/leader_budget_sensitivity.py --workers 2
python -B tools/leader_budget_sensitivity_score.py
~~~
