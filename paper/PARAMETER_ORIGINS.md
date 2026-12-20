# Origins of the receptor, calcium and sensing parameters

The motion fits in Appendix A11 varied baseline activity and inhibition strength. They held the receptor, calcium and sensing parameters fixed. Those parameters combine earlier model choices, transferred measurements and fits to assumed response features. Agreement with the speed curves cannot establish their molecular values.

## Files used in the simulations

Paths beginning with `model/` refer to the simulation folder. The `paper` folder supplies [parameter values and units](parameters/signaling.csv) and [receptor generators](parameters/receptor_generators.csv). The latter specify the transition matrices' underlying rate laws.

The function `load_default` in `model/migration/migration_model.py` reads `vendor/fitted_params.json` and `vendor/ca_params.json` relative to that file. These files match the copies in `model/p2x_markov/` byte for byte. The channel records contain parameters, target features and achieved features. The calcium file has the same three fields. The loader ignores the historical `ca_params_v0.2.json`. The archived fitted values define the model for reproduction. Numerical optimisation from a different starting point can give other fits.

## Channel models and current scales

The state graphs are specific to this model. In `model/p2x_markov/p2x_markov.py`, P2X4 has four closed, two open and four desensitised states. Its open-state dissociation rate, one reverse desensitisation rate and the reverse recovery rate follow from cycle balance. P2X7 has four closed and two open states in each of two tiers. Binding and gating equilibria set the ratios of transitions between tiers. The distinction between naive and sensitised states and the threefold conductance ratio follow [Yan et al. (2010), Fig. 7 and Table 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC2980950/). The present 12-state graph differs from their eight-state model.

The script `model/p2x_markov/calibrate.py` used regularised least squares on log parameters at −60 mV. Ten P2X4 parameters and seven P2X7 parameters were adjusted separately against five features each. The scales in the script weight residuals and have no interpretation as experimental standard errors. The remaining freedom makes the fitted values sensitive to the starting values and penalty.

| Channel | Tuning targets | Basis |
|---|---|---|
| P2X4 | Peak magnitude ratio at 10 and 100 µM ATP, 0.33 | [Chun et al. (2019), p. 803](https://www.pkhlab.sites.luc.edu/papers/chun2019.pdf#page=5) described a **predicted** 125 pA at 10 µM and an approximately 375 pA recorded peak at 100 µM. The ratio therefore includes a prior model prediction. This qualifies the abbreviated source comment in the calibration script. |
| P2X4 | At 100 µM, 10–90% rise in 0.05 s, current fractions of 0.43 and 0.10 at 3 and 30 s, and a second-to-first peak ratio of 0.40 after a 60 s wash | Assumed timing, decay and recovery targets. |
| P2X7 | Current ratio of 0.45 at 0.5 versus 5 mM after 2 s. At 1 mM, a 30-to-2 s ratio of 2.0, second-to-first response ratio of 1.6 and deactivation half-times of 0.35 and 2.0 s after short and long pulses | Assumed numerical targets. Facilitation and slower deactivation draw on the qualitative observations of [Yan et al. (2010)](https://doi.org/10.1523/JNEUROSCI.2390-10.2010). |

After tuning, the script scaled the P2X4 peak at 100 µM to −375 pA and the P2X7 current at 1 mM and 2 s to an assumed −100 pA. The fractional calcium currents of 0.110 and 0.046, respectively, transfer measurements on recombinant rat channels from [Egan and Khakh (2004)](https://doi.org/10.1523/JNEUROSCI.5429-03.2004) to the current model.

## Calcium handling

The IP₃ receptor gate in `ca_cascade.py` uses the [Li and Rinzel (1994) reduction](https://doi.org/10.1006/jtbi.1994.1041). The four fixed affinity constants of 0.13, 1.049, 0.9434 and 0.08234 µM, volume ratio of 0.185, leak rate of 0.11 s⁻¹ and SERCA half-saturation of 0.1 µM match a [published Li–Rinzel parameter set, Table 5](https://doi.org/10.1371/journal.pcbi.1000088.t005). These are transferred model constants. The assumed resting cytosolic concentration of 0.08 µM determines the compensating membrane leak.

With both channels fixed, `model/p2x_markov/calibrate_ca.py` varied ten positive parameters with a log-scale penalty and a minimum PMCA capacity of 1 µM/s. **All nine targets were assumptions.** They specified peak cytosolic calcium at 1 and 100 µM ATP, time to peak at 100 µM, the peak-rise ratio with and without external calcium, two late-pulse levels at 100 µM and 1 mM, the level at 600 s under 1 mM, and two penalties for oscillations. The late-pulse levels were sampled 29.5 s after onset. The script defines the calcium-free ratio as the rise without external calcium divided by the control rise. Appendix A8 explains why the fitted flux coefficients cannot identify absolute buffer fractions.

## Sensing and motor assumptions

The weighting of Gi input in Eq. A5 uses `model/migration/sensing_fit.json`. An earlier screen selected the occupancy exponent 1.7 and scale 0.01 using arrival constraints, the exogenous ATP response of mouse processes in [Eyo et al. (2015), Fig. 1G](https://doi.org/10.1523/JNEUROSCI.3279-14.2015) and approximate readings of directional efficiency in human cells under an ADP gradient in [Granzotto et al. (2024), Fig. 1](https://doi.org/10.1016/j.ceca.2024.102923). The expression exponent of 2 was selected to retain retreat in an earlier preactivated wall simulation. These development criteria limit the independence of subsequent direction checks. The archive supplies the selected parameters. Repeating that earlier search requires the development project.

The effective ligand weighting and patch measurements in Appendix A3 are model assumptions. The 2 µM scale is the ratio of the adapted dissociation and association rates in `model/tools/turnover_rates.py` and `model/migration/migration_model.py`. The 2,048 trials represent effective sampling over 5 s. The 30 s filter was selected after comparing 10 and 30 s integration times in earlier simulations. See `model/group_migration/receptor_field.py` and `time_average.py`.

For small spatial differences, replacing the sampled fractions by their means and omitting temporal filtering gives an approximate gain of K / [K + 0.01(K + L)] on the ligand gradient, with K = 2 µM. Thus Eq. A13 only partly compensates for saturation. Four fully occupied patches give no fresh direction. At maximal attenuation, `model/tools/mech_signal.py` replaces the multiplier K + L by K. The leader still depends on smoothed central concentrations. Altering receptor desensitisation can change Gi and PIP3 signalling while leaving this directional measurement rule intact. The direct somatic ATP term in the motor supplies a further independent route for dose dependence.
