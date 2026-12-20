## Supplementary figures

### S1. Receptor dynamics during stimulation and washout

![Receptor opening, cytosolic calcium, intracellular signalling, extension and probability drift in two numerical solvers.](figures/figure_S1.png)

**Figure S1. Numerical checks on a single cell with fixed processes.** All seven compartments received 100 µM ATP and 5 µM ADP for 120 s, followed by 60 s without either ligand. Adenosine was absent. The cell started at rest with six 25 µm processes and unit relative receptor expression. Lines and symbols in A–F compare a stiff backward differentiation formula (BDF) solver with the fast solver. A and B, relative P2X4 and P2X7 conductance at the baseline desensitisation rate. The inset resolves the first 200 ms. C–F, cytosolic calcium, active P2Y12, Gi and PIP3 at baseline and with tenfold faster RA to RAd transition. G, extension gate at pulse end for four rate multipliers. H, difference in percentage points. I, largest absolute error in the probability sum over the four tests at 5 s intervals. P2Y denotes the Gq-coupled receptor.

The extension gate fell from about 0.71 to 0.54 as the desensitisation rate increased tenfold. The probability sum deviated from one by less than 1.3 × 10⁻¹⁰. This numerical check leaves the source of energy for the receptor cycle unresolved (Appendix A1).

---

### S2. Model selection across the full parameter grid

![Nine grids of training errors for the candidate motor models, sensing controls and constant controls.](figures/figure_S2.png)

**Figure S2. Different parameter combinations give similar mean speeds.** Each entry is the mean absolute error (MAE, µm/min) across the three source concentrations for four paired training preparations at 40 µm. A–C, models for the rising 2019 series. D–H, competing explanations of the falling 2024 series. I, the same constant controls evaluated against both series. The grids together cover 75 distinct settings. Darker blue indicates smaller error on a common logarithmic scale. Outlines mark the smallest errors within the comparisons. The exact settings and dose means are supplied in the parameter and figure data tables.

Uniform slowing gave the lowest error on the four training preparations for the falling series. The ordering changed on eight further preparations (Table 1). These new preparations test variation in simulated initial conditions and random motion. All comparisons use the same experimental means.

---

### S3. Individual contact histories under uniform slowing

![Time by cell maps for eight preparations under uniform slowing. Dark blue marks contact.](figures/figure_S3.png)

**Figure S3. Uniform slowing limits simultaneous recruitment at 60 µm.** A–H, distance from each cell’s nearest tip to the centre of a 10 mM ATP source at 5 s intervals. Each panel shows one preparation. The rows identify its eight cells. Dark blue marks contact within 2 µm. The orange scale saturates at 50 µm. Cell indices and starting arrangements match Figures S4 and S5 within each preparation. I, number of cells that had reached the source at least once by each time. Grey lines denote individual preparations and the coloured line gives their mean.

By 30 min, 39 of 64 cells had reached the source. No preparation had all eight cells in contact at once. The cumulative count in I retains cells after withdrawal, whereas Figure 2G reports only current contacts.

---

### S4. Individual contact histories under stochastic pausing

![Pausing gives more extensive contact periods in eight matched preparations at 60 micrometres.](figures/figure_S4.png)

**Figure S4. Pausing allows many cells to reach the source together.** A–H, nearest-tip distance for each of eight cells in each paired preparation at 10 mM ATP and 60 µm. The activity target decreases with somatic ATP. A process with the strongest signal above the soma can move even when its latent switch is off. Dark blue marks contact within 2 µm at 5 s resolution. The orange scale saturates at 50 µm. I, cumulative count of distinct cells reaching the source by each time in individual preparations (grey) and their mean (blue).

By 30 min, 60 of 64 cells had reached the source at least once. All eight were present simultaneously in four of eight preparations. The remaining preparations illustrate how the timing of individual contacts affects the joint event.

---

### S5. Individual contact histories under selective slowing

![Selective slowing produces joint contact in five of the eight matched preparations.](figures/figure_S5.png)

**Figure S5. Selective slowing produces a similar cumulative count to pausing.** A–H, nearest-tip distance at 5 s intervals for eight preparations at 10 mM ATP and 60 µm. The step multiplier spares the current leader while shortening other steps. Dark blue indicates contact within 2 µm. The orange scale saturates at 50 µm. Each row can be compared directly with the corresponding cell in Figures S3 and S4. I, cumulative number of distinct cells reaching the source by each time in individual preparations (grey) and their mean (coloured).

By 30 min, 60 of 64 cells had reached the source, the same total as under pausing. Five of eight preparations attained simultaneous contact. This one-preparation difference provides limited evidence for distinguishing the two mechanisms.

---

### S6. Paired trajectories of preactivated somata

![Tissue trajectories with intact or zero A2A expression, paired separation by starting distance and terminal phenotypic states.](figures/figure_S6.png)

**Figure S6. Tissue trajectories separate even when final cell states agree.** A, B, D and E, soma paths from initial (open) to final (filled) positions under pausing in two layouts of 40 cells. Lines darken at 30 min intervals. Grey circles are obstacles. Blue and orange denote intact and zero A2A expression, respectively. The 30 µM ATP wall lies at the left edge. C and F, mean unsigned distance between matched somata grouped by starting distance from the wall. G, mean cumulative two-dimensional path length. H, total amoeboid cells across both layouts. I, paired final states. Columns give states with intact A2A and rows give states after removal. S, R and A are surveillant, reactive and amoeboid.

The 72 pairs on the diagonal ended in the same state. Separation in C and F can increase when two cells move in different directions or at different rates. Figure 5 uses signed displacement perpendicular to the wall to identify individual reversals.

---

### S7. Transfer to other assays and the high-dose challenge

![The rising motor depends on distance and scoring rules and fails to reproduce incomplete approach at 100 millimolar ATP.](figures/figure_S7.png)

**Figure S7. Changing the tracking rule shifts the apparent performance of a fixed motor.** Each point summarises eight simulations of the rising model. A, path speed at 3 mM sampled every 10 s. B, inward speed at 10 mM sampled every 30 s. Both compare arrival and full 30 min tracking. In A the arrival rule selects inward responders and the full movie includes every moving tip. Dotted lines mark published means from Pagani et al. (2015) and Davalos et al. (2005), respectively. C, inward speed to arrival with two sampling intervals. D, 3 mM step speeds grouped by tip distance at the beginning of each interval (µm). E, path speed, inward speed and change in process length per minute to arrival at 10 mM. F–I, nearest-tip advance in the first minute, distance to the centre at 20 and 30 min and percentage of the initial distance remaining at 30 min. The 10 and 100 mM conditions use the same starting cells with initial gaps of at least 4 µm.

The model continued to approach the source at 100 mM. It missed the observed high-dose arrest. Submicrometre distances describe simulated geometry and should not be interpreted as optical measurements.

---

### S8. What can three mean speeds identify?

![Paired changes in speed, variability and low motion following single and joint parameter changes.](figures/figure_S8.png)

**Figure S8. Interval speeds distinguish settings that give similar mean speeds.** A and B, mean path speed at a parameter multiplier of 1.10 minus the value at 1/1.10, divided by two (µm/min). Blue indicates an increase and orange a decrease. Rows follow the parameter order in Table A7. C, smallest of four singular values as low-motion fractions and then interval-speed coefficients of variation (CV) are added to three speed means. D and E, coefficients of the least constrained direction with three or nine summaries. F–I, paired changes from the centre along the two directions in Table A7, with the largest factor 1.20 or its reciprocal. Points and bars give means ± paired simulation SE over the same four training preparations at 40 µm.

The pausing model compensated for a lower axial rate by increasing activity. Across both directions, speed changed by at most 0.024 µm/min but the low-motion fraction shifted by 3.0–4.2 percentage points. At 10 mM the rising model slowed in both directions. A small local slope can conceal curvature.

---

### S9. Stability of selection and prediction

![Selection frequencies, predictions for omitted concentrations, alternative targets and paired differences from pausing.](figures/figure_S9.png)

**Figure S9. Tracking and target choice affect model rankings.** A–C, frequencies over all 256 ordered resamples of four training preparations. Criteria were mean absolute error (MAE) to arrival, full-movie MAE and maximum absolute arrival residual divided by the corresponding reported SEM. Only families selected at least once are shown. Both denotes drive plus activation, Drive denotes drive alone and Sensing denotes impaired directional sensing. D and E, predictions for each omitted dose after selection on the other two, separately by study or jointly. F, error of fixed 2024 settings against text or digitised graph means. The asterisk marks the discrepancy between the 24 recovered markers at 3 mM and the 26 cells in the text. G–I, differences from pausing in MAE and in the 10 minus 1 mM changes in active speed and low-motion fraction (pp, percentage points). Whiskers span the central 95% of 4,000 paired resamples of eight simulated preparations with fixed settings and targets.

For the falling series, uniform slowing won 221 of 256 resamples with tracking to arrival. Reduced sensing won 242 with full-movie tracking. All six published means informed earlier development, so omission tests assess sensitivity to the fitting procedure.

---

### S10. Distance, hydrolysis and numerical sensitivity

![Differences in restricted time, errors by starting radius and bath scaling, and matched control comparisons.](figures/figure_S10.png)

**Figure S10. The effect of priority varies with dose and distance.** A–C, mean delay in first contact over 60 min after removing priority, counting censored times as 60 min. D and E, arrival-based MAE over three doses at each start in the original study windows. Solid lines show priority on, dashed lines off. E uses the colours in F, plus purple for reduced sensing. F, 2024 MAE at 40 µm under three hydrolysis multipliers. G and H, differences between fitted selective and uniform slowing at 60 µm and 10 mM during the first 10 min. Points show paired means and lines span eight differences. I, first-contact times restricted to 60 min, using the colours in F. NB removes the switch exemption. Further controls increase reach to 75 µm, use bath rates or ten times bath rates, fix the extension gate at 0.60 or integrate signalling with a backward differentiation formula (BDF). All comparators use fixed parameter settings.

Switching off priority increased the restricted mean at 60 µm and 10 mM in every preparation. Paired increases ranged from 20.66 to 25.28 min under uniform slowing, 34.11 to 41.92 under pausing and 34.06 to 41.67 under selective slowing. At 40 µm the constant motor controls gave arrival MAEs of 1.650 and 0.197 µm/min in the 2019 and 2024 comparisons.

---

### S11. Sensitivity to tracking precision

![Effect of simulated localisation error on measured speed, eligibility, arrival and active interval statistics.](figures/figure_S11.png)

**Figure S11. Localisation error changes the apparent mechanism.** A, predicted 2019 speed at 10 mM for the rising profile and the article mean. B and C, 2024 MAE across doses with arrival stopping and full movies. D–F, 2024 arrival analysis at 10 mM. D and E count tips per 48 with altered inclusion or first-contact record relative to noiseless observations. F shows the weighted fraction of intervals at or below 0.5 µm/min. G and H, changes from 1 to 10 mM in active speed and low motion (pp, percentage points) with arrival stopping. I, pausing minus selective slowing for the active-speed change under both rules. Each nonzero per-axis standard deviation uses 256 paired rereadings of eight 40 µm preparations. All settings remain fixed.

At 0.10 µm per axis the predicted low-motion fraction at 10 mM fell from 59.09% to 30.37% under pausing and from 46.60% to 25.53% under selective slowing. At 0.20 µm per axis their difference in the change across doses fell to 0.13 percentage points. Drift, registration errors shared by tips, missed frames and projection were outside this observation model.

---

### S12. Tissue length limits and individual reversal

![Timing of process length excess, matched layout means and individual displacement margins.](figures/figure_S12.png)

**Figure S12. Length limits and starting distance affect the interpretation of tissue reversal.** A–C, maximum length excess across 80 cells with zero A2A at each 5 s step of the 3 h assay. Purple shows the total budget and dashed green the single-process limit. No excess occurred in the first hour or with intact A2A. D–F, mean displacement away from the wall for zero A2A, using all pairs and after omitting both members of affected pairs. The latter analysis retained 38 of 40 in layout 8 and 35 of 40 in layout 9. G–I, paired reversal margin, the lesser of intact displacement and the negative of zero-A2A displacement, by initial distance. Coloured points satisfy both sign criteria. Rings mark affected pairs. Counts split at 250 µm. The same two layouts recur across profiles.

Eight episodes in seven cells per profile began with tighter limits after one S to R and seven R to A changes. Peak total excess was 58.81, 60.14 and 59.16 µm for uniform slowing, pausing and selective slowing. Their longest episodes lasted 1,105, 655 and 455 s. One cell still exceeded a limit by less than 0.04 µm at 3 h in each of the latter two profiles. All affected cells began within 188 µm. Of the 47 starting at least 250 µm away, only four reversed in each model.

---

### S13. Speed and contact within a motor rule

![Changes in all-tip speed and leader share across doses and arrival times after selective slowing.](figures/figure_S13.png)

**Figure S13. Slowing other processes changes mean speed more than first arrival.** Lines join paired simulated preparations starting at 60 µm. Squares show averages. A–C, mean speed of all 48 tips per preparation at 20 s sampling for the first nine minutes, before any contact. D–F, percentage of total path travelled by the current leader at 5 s sampling over that interval. G–I, two selective profiles at 10 mM differing only in maximum shortening of nonleaders. G, all-tip speed in the first ten minutes. H, mean individual first-contact time over the hour. I, first simultaneous contact of all eight cells. The different vertical scales in G–I reflect different measurements.

The stronger shortening reduced speed in every preparation. Mean individual arrival shifted later in five and earlier in three. The time to first joint contact increased in four and decreased in four. Both profiles achieved joint contact in all eight preparations by 60 min. This exploratory contrast tests sensitivity to a parameter choice. It does not establish equivalence of the arrival times.

---

### S14. Distance, preparation seeds and release of the common path constraint

![Signed speed errors by dose, independent preparation seeds and pairwise equal travel until first contact.](figures/figure_S14.png)

**Figure S14. Three sensitivity checks on the leader comparison.** A–C, simulated speed minus the reported 2024 mean after refitting. Solid and dotted lines show 40 and 60 µm starts. D–F, mean individual arrival time restricted to one hour at 10 mM and 60 µm in the original and additional sets of paired seeds. Blue indicates priority on and orange indicates off. G–I, a separate diagnostic using the original parameters at 10 mM and 60 µm. Each bar gives the comparator’s restricted mean time minus that of signal priority in its own two-arm experiment. Positive values favour the signal rule. Initial denotes the fixed nearest tip. The distance legend applies to A–C.

In G–I the two members of each cell pair had equal path only through first arrival by either member. The remaining time followed ordinary motion with the leader noise advantage disabled. Before release, the signal rule closed 0.252, 0.267 and 0.190 µm of nearest-tip gap per µm of six-tip travel under pausing, selective and uniform slowing. The corresponding off values were 0.135, 0.135 and 0.134. Of 64 matched cells, the signal arm arrived first in 60, 62 and 60 cases and the off arm in none. Neither member arrived in the remaining four, two and four pairs.

---

### S15. Localisation error and distance rank after refitting

![Speed errors under two tracking rules and the relative speed of the closest tip across ATP doses.](figures/figure_S15.png)

**Figure S15. Localisation error changes which fit best matches mean speed.** We rescored the five fits at 40 µm without changing their parameters. A–C, mean absolute error against the three 2024 means when tracking stopped at arrival. D–F, the same comparison over the full movie. Each nonzero error level used 256 paired readings per preparation and dose (section A10). Vertical lines mark the per-axis error SD of 0.10 µm. G–I, with error-free positions, mean speed of the nearest tip divided by that of its five siblings. We reassigned rank every 20 s for ten minutes and included motion after contact. Lines show means of eight preparation ratios, shading spans their range and the horizontal line marks equal speed. Both shortening models share one off fit.

At 0.10 µm error per axis, removing priority reduced arrival-based MAE by 0.019, 0.009 and 0.018 µm/min for pausing, selective slowing and uniform slowing, respectively. Over the full movie, the corresponding changes were +0.036, +0.003 and −0.005 µm/min. We calculated differences before rounding. The 0.020 µm/min reference is descriptive and does not establish equivalence. The added error changed only the observations. The main arrival times use the original 5 s positions.

From 1 to 10 mM the speed ratio rose from 1.84 to 3.64 under pausing, 1.85 to 3.60 under selective slowing and 1.79 to 2.08 under uniform slowing. Without priority the corresponding changes were 1.31 to 1.33 for pausing and 1.31 to 1.36 for shortening.

---

### S16. Dose, contact radius and initial tip position

![Paired arrival delays across doses and contact radii, with cell arrivals by the initial rank of a randomly protected tip.](figures/figure_S16.png)

**Figure S16. The arrival advantage grows with ATP and persists across contact thresholds.** All somata started 60 µm from the source. A–F, mean individual first-contact time restricted to one hour without priority minus the corresponding time with priority after refitting. Grey lines show eight paired preparations and coloured lines show their mean. A–C use a contact radius of 2 µm. D–F rescore the same 10 mM trajectories at four radii. G–I, a separate analysis of the four-way equal-travel experiment at 10 mM. We ranked the randomly favoured tip by its starting distance, with rank 1 nearest. Labels give cells reaching the source with any tip within one hour over all cells at that rank. The same 64 cells and random assignments recur across motors.

Changing the scoring threshold from 1 to 5 µm left every paired delay positive. We held the field, geometry and dynamics fixed. The mean increase in delay from 1 to 10 mM at the original 2 µm threshold was 14.54, 14.76 and 6.00 min for pausing, selective and uniform slowing. At each dose the models with and without priority retain their separately fitted parameters.

When random priority fell on one of the two nearest tips, 23, 24 and 24 of 25 cells arrived. At ranks four through six, zero, zero and two of 30 arrived. These groups differ in geometry. Under uniform slowing, random and absent priority gave 28 and 15 arrivals in the quartet but 30 and 36 when separately paired with signal priority. The latter pairs used different path constraints.
