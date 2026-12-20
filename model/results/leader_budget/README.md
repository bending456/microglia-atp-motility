# Does it help to protect the best placed process at equal path?

The [protocol](protocol.md) specifies all arms, pairing, movement constraints and endpoints. Each simulated cell receives the same total path as its three counterparts at each 5 s update. The ligand field and receptor state still evolve for a full hour. Groups 245–252 are the same eight stochastic preparations used in the earlier evaluation. This is a follow-up simulation under changed movement rules, with no new biological observations.

## What changed at 60 µm

The intervention compared four assignments of all privileges together. Within each motor, holding the summed six-tip path equal, protecting the signal winner or the initially nearest tip gave earlier contact than random assignment or no privilege. The two directed assignments were similar. They agreed at time zero in every one of the 64 cells. The random label was initially nearest in 12 of 64. Between time zero and first contact or censoring, the signal winner changed in one cell under pausing, zero under selective slowing and four under uniform slowing in the signal arm.

| Motor | Leader choice | Individual arrivals /64 | Joint contact /8 | Restricted cell time (min) | Restricted joint time (min) |
|---|---|---:|---:|---:|---:|
| Pausing | Signal | 60 | 4 | 35.82 | 52.64 |
| Pausing | Initial nearest | 61 | 5 | 35.53 | 50.47 |
| Pausing | Random | 24 | 0 | 52.21 | 60.00 |
| Pausing | None | 0 | 0 | 60.00 | 60.00 |
| Selective | Signal | 62 | 6 | 29.96 | 43.39 |
| Selective | Initial nearest | 62 | 6 | 29.96 | 43.39 |
| Selective | Random | 27 | 0 | 49.23 | 60.00 |
| Selective | None | 2 | 0 | 59.94 | 60.00 |
| Uniform | Signal | 61 | 5 | 38.62 | 50.88 |
| Uniform | Initial nearest | 61 | 5 | 38.76 | 51.21 |
| Uniform | Random | 28 | 0 | 52.90 | 60.00 |
| Uniform | None | 15 | 0 | 58.11 | 60.00 |

In each motor all eight preparations at this distance had shorter restricted mean cell times under signal priority than under random or no priority. The paired random minus signal differences ranged from 9.05–25.66 min under pausing, 12.24–28.48 under selective slowing and 8.26–22.33 under uniform slowing. At the other four starts, the random comparison had one exception, under uniform slowing at 25 µm. The largest absolute mean difference between fixed-nearest and signal assignments over the 15 motor and distance combinations was 0.332 min. Eight shared preparations cannot establish equivalence.

The [follow-up diagnostic](sensitivity.md) releases the path constraint when either cell first arrives and equalizes noise multipliers. It also evaluates the original four-arm observer speeds and limiting assignments.

## Interpretation and numerical checks

- Each arm participates in determining the budget for all four, introducing coupling. This design tests whether the spatial distribution of movement matters when total 5 s path is fixed across arms. Its absolute times depend on the four arms included. The common path was zero in 11.42%, 0.67% and 0.67% of matched 60 µm cell intervals for pausing, selective and uniform slowing. Moving at equal native path can yield different 20 s chord sums. No equality of energy cost or observation noise is implied.
- The signal and nearest arms both privilege a well-positioned process in a radial field. Preferential permission, the noise change and other privileges remain bundled. The small differences give little evidence of a separate advantage from updating leader identity. With a random assignment, protection of an unfavorable process may consume available path, so its disadvantage should be interpreted under the specified coupled comparison.
- All 12 uncontracted [verification replays](replay.json) exactly reproduced the archived tip positions of the original signal and off variants. The full sweep had 480 preparation histories and 691,200 matched cell-intervals. Across the four arms the largest difference in summed six-tip path was under 1.59 × 10⁻¹³ µm in any update, and under 1.48 × 10⁻¹² µm per cell over 60 min. All independent swept audits passed. The highest measured speed was 6.551 µm/min rounded to three decimals. Every precontact sample at the nearest tip contained positive ADP.

## Data files

- [summary.csv](summary.csv) has 60 rows, one per motor, arm and distance. [preparations.csv](preparations.csv) retains the eight paired groups per row. [paired.csv](paired.csv) gives **comparator minus signal** differences, sample SD and range, and preparation counts above or below ±10⁻⁸. A positive comparator minus signal time indicates earlier contact with signal priority.
- In those tables, hit counts are numbers of cells ever reaching the 2 µm target by the stated minute. Joint counts require all eight cells in contact in the same 5 s frame at least once. The fields rmst30, rmst60 and jrmst60 are restricted times in minutes, with nonarrivals assigned the horizon. The late measures average current occupancy over the final 120 frames of the indicated window. First is the earliest observed cell arrival, lost counts cells leaving after contact. Active10 is the fraction of tips enabled by the switch or privilege before movement matching.
- Native10 and native60 measure mean tip path rate over ten and sixty minutes at the 5 s interval. Early gives the ten-minute mean tip path rate at a 20 s interval. All are µm/min. Advance is the ten-minute reduction in nearest distance, in µm. The 60 µm comparison has no contact through ten minutes. Other starts can include earlier contact. Requested60 summarizes the path rate before the two contractions on the evolving matched trajectories. Percent_retained is the mean of per-preparation percentages of requested 5 s travel retained. Zero10 and zero60 refer to matched cell-intervals of zero total budget.
- Signal_near0 and label_near0 are counts matching the geometric nearest tip initially for the scalar signal winner and the actual assigned label. Pre_steps counts cell intervals until first contact or the horizon. Pre_signal_fixed counts signal matches to the initial nearest tip, pre_signal_near matches to the current nearest tip, pre_signal_changed counts cells whose signal winner differs from its initial value at least once. Signal_fixed_fraction and signal_nearest_fraction divide the corresponding count by all precontact cell-intervals. The no-privilege arm has no assigned label, but the scalar signal winner is still recorded.
- [cells.csv](cells.csv) has one row per cell in each run. Cell numbers start at one. Tip indices start at zero, with −1 for no assignment. The label field records the applied label at the initial step. Event distinguishes actual arrivals from censoring at 60 min. Path_um is the sum over all six tips and all 720 intervals.
- Three local NPZ files store the arrays by arm, preparation–radius pair, frame, cell, then tip and coordinate where applicable. Preparation is the outer index within pairs. Tips are relative to the ATP source. Ranks are assigned indices, local holds the signal winner, enabled is the permission mask. Proposed and cleared store six-tip path sums before the first contraction and before the second. Common is the post-clearance common target and has no arm axis. Vmax holds the time-constant tip limits shared by the four arms. Verification stores the independent collision audits. The runner reconstructs all three NPZ files.

## Reproduce

Use the same compiler, numeric packages and environment as priority60. From the model directory first generate the one-hour fields and the original main on/off trajectories. Then run the following commands.

~~~text
python -B tools/leader_budget.py --verify
python -B tools/leader_budget.py --run --workers 2
python -B tools/leader_budget_score.py
~~~

Keep assertions enabled. The first command checks unrestricted replay at 25 and 60 µm for preparation 245. The second and third regenerate raw and scored data. The scoring script uses NumPy and pandas without importing the simulator.
