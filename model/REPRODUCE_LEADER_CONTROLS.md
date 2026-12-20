# Running the leader-priority controls

Extract the entire archive under a new empty parent directory and open PowerShell
in its model directory. Use a short local path and allow several GB for generated
trajectories, builds and temporary files. Keep Python assertions enabled and stop
if any command returns a nonzero exit code. Use a fresh extraction after changing
any code or inputs. Compiled libraries, Python packages and full output arrays
are generated locally.

## 1. Reproduce the original one-hour comparison

Follow [the original Windows setup and run instructions](REPRODUCE_PRIORITY60.md).
Use 64-bit CPython 3.11, the pinned dependencies and the C99 build described there.
The original check command now verifies **all** files in this extended release.
Run in this extracted folder, away from any editable paper or earlier simulation
tree. One of the historical scripts can update a sibling paper directory if it exists.
After compiling hierarchy.dll, the following optional check exercises a short
subset of the protocol at 10 mM, with preparation 245 starting 60 µm away.

~~~powershell
& $py -B tools/leader_smoke.py
~~~

It builds the one-hour field if absent, replays the original 30 min prefix, tests
one locked off setting and runs four equal-path conditions for the full hour.
The check saves no new trajectories. It is a regression test for the reference
numerical environment. On another platform, investigate divergences in the
underlying coordinates and event thresholds before interpreting the comparison.

Complete the original simulation and scoring commands. The full historical
run creates 2,112 preparation trajectories. The original main, control and
other trajectories are needed for the dose and endpoint summaries. The
slower stiff-solver replays are part of that complete archive comparison.

## 2. Separate speed and first arrival

~~~powershell
& $py -B tools/leader_dose.py
& $py -B tools/leader_endpoints.py
& $py -B tools/leader_probability.py
~~~

These write dose_by_preparation.csv, dose_contrasts.csv, endpoints.csv and
probability_check.csv under results/leader_review. The first reads the original
on/off tracks, using a common exploratory 9 min window at 1 and 10 mM. The
second reads the one-hour preparations.csv, comparing separate first arrivals
and first simultaneous contact at 10 mM and 60 µm. The third checks the
generator and ligand tables in inputs/ directly and needs no trajectories.

## 3. Fit with and without priority

~~~powershell
& $py -B tools/leader_refit.py --workers 2
& $py -B tools/leader_refit_check.py --prior
& $py -B tools/leader_refit_range.py --workers 2
~~~

See [selection protocol](results/leader_refit/protocol.md),
[additional settings and seeds](results/leader_refit/sensitivity_protocol.md)
and [files and definitions](results/leader_refit/README.md). The refit runs
1,980 training preparations, then 360 locked one-hour tests and 64 additional
one-hour sensitivity tests. Training uses three published speed means at
40 µm. The 27-setting comparison reads the bundled historical screen.csv.
This file is used only for verification. The script regenerates locked.json
from the archived design and simulation, before any test scoring.

## 4. Equalise movement across leader rules

~~~powershell
& $py -B tools/leader_budget.py --verify
& $py -B tools/leader_budget.py --run --workers 2
& $py -B tools/leader_budget_score.py
& $py -B tools/leader_budget_sensitivity.py --workers 2
& $py -B tools/leader_budget_sensitivity_score.py
~~~

See [assignment protocol](results/leader_budget/protocol.md),
[paired sensitivity analysis](results/leader_budget/sensitivity.md) and
[output definitions](results/leader_budget/README.md). Verification compares
12 unrestricted replays to the original main tracks. The four-arm test
generates 480 one-hour trajectories. Each corresponding cell has the same
total six-tip path at 5 s resolution within a motor. The paired sensitivity
adds 144 trajectories, removes the jitter advantage and stops matching each
pair after its first contact. The signal assignment can recur under different
constraints, so these runs are paired interventions on the same simulated
preparations. They do not supply additional experimental replicates.

## Scope and integrity

The [historical guide](REPRODUCE_PRIORITY60.md) describes the original subset.
This extension preserves all 291 original payloads byte for byte. It adds the
control code and protocols, frozen screen used in the cross-check, receptor
tables, follow-up analysis and verification scripts. The older package builder
only rebuilds the original subset. To rebuild this extended release in a
fresh extraction, run the following from model/ after checking the inputs.

~~~powershell
& $py -B tools/priority60_package.py --check
& $py -B tools/package_controls_model.py --out ../repacked_controls.zip
& $py -B tools/package_controls_model.py --check --out ../repacked_controls.zip
~~~

SHA256SUMS.txt lists the source and input hashes for every file except itself.
The repacker reads only that list, so post-extraction numerical results,
compiled binaries, caches and virtual environments stay outside the ZIP.
The separate manuscript archive contains plot-ready tables, figure code,
equation source and typesetting. The earlier full 75-setting search, original
tissue runs, 100 mM challenge, earlier local sensitivity campaign and raw
experimental movies are outside this reproduction workflow. The archived
30 min inputs cover trajectory checks and observer sensitivity only.
