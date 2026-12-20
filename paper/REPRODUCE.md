# Comparing the model runs with the manuscript

The archive contains two folders. The `paper` folder contains the manuscript, equations, parameters, plotting code and the tables used in the paper. The `model` folder contains the simulator, inputs and commands for the one-hour experiment, independent refits and equal-travel controls. The steps below connect a fresh model run to the corresponding reference tables without overwriting them.

## 1. Keep the two Python environments separate

Use an empty working directory on a local drive. Extract `Microglia_code_and_data.zip` here. Keep the `model` and `paper` folders side by side. Confirm that `model/REPRODUCE_LEADER_CONTROLS.md` and `paper/compare_outputs.py` exist. Use this layout because a historical comparison script can write into a neighbouring `manuscript/bioRxiv_60min` directory if one exists.

- For the simulations and trajectory analyses use the CPython 3.11 environment specified in the model folder. Follow `model/REPRODUCE_LEADER_CONTROLS.md`, sections 1–4, including the Windows setup in `model/REPRODUCE_PRIORITY60.md`. Start with a fresh extraction and leave assertions enabled. The smoke test covers only a subset. The complete comparison needs every run, including the stiff-solver reference, both seed sets and pairwise release.
- For typesetting, figures, and checks of the supplied tables, use a separate Python 3.12 environment with the versions in `paper/requirements.txt`. The [figure instructions](README.md) give the plotting sequence and font requirements. The command `python verify.py --complete` checks internal consistency of the supplied data. It does not regenerate the simulation results.

## 2. Compare the 39 shared tables

After the model runs, open PowerShell in the parent directory that contains `model` and `paper`. These commands assume the model environment was created as `model/.venv` as in the original guide.

```powershell
$py = (Resolve-Path .\model\.venv\Scripts\python.exe).Path
& $py -B .\paper\compare_outputs.py --model .\model
if ($LASTEXITCODE -ne 0) { throw 'Check differences before continuing' }
```

The comparison script uses the Python standard library. The prefixes below map each generated file to its reference under `paper/source_data/`. For example, `model/results/leader_refit/speed.csv` corresponds to `paper/source_data/refit_speed.csv`.

| Directory under model/results | Prefix in paper/source_data | Tables | Coverage |
|---|---|---:|---|
| `priority60/` | `priority60_` | 9 | One-hour trajectories, contrasts, solver and calcium balance |
| `priority60/tracking/` | `tracking_` | 3 | Original tracking and localisation sensitivity |
| `leader_refit/` | `refit_` | 15 | Training, selection, test, alternative settings and additional seeds |
| `leader_budget/` | `budget_` | 8 | Four assignments and pairwise release |
| `leader_review/` | No prefix | 4 | Nine-minute paths, dose contrasts, contact endpoints and receptor checks |

The file list is fixed in `compare_outputs.py`. Intermediate model outputs such as `leader_refit/grid.csv` have no reference table in this comparison. The four files under `leader_review` are `dose_by_preparation.csv`, `dose_contrasts.csv`, `endpoints.csv` and `probability_check.csv`. If these four scores were written separately, supply their directory with `--review-dir PATH`.

## 3. Recompute the additional analyses from the saved trajectories

Stay in the same PowerShell session and keep the model environment active. The scripts read the completed run. Use a new directory for the results. The second comparison checks both the 39 original outputs and all `review_*.csv` files in the figure archive.

```powershell
New-Item -ItemType Directory -Path .\rescored -ErrorAction Stop | Out-Null
& $py -B .\paper\extract_review_checks.py --model .\model --output-dir .\rescored
if ($LASTEXITCODE -ne 0) { throw 'Check the trajectory analyses' }
& $py -B .\paper\extract_review_observers.py --model .\model --output .\rescored\review_observers.csv
if ($LASTEXITCODE -ne 0) { throw 'Check the observer analysis' }
& $py -B .\paper\compare_outputs.py --model .\model --extra-dir .\rescored
if ($LASTEXITCODE -ne 0) { throw 'Review differences in the generated tables' }
```

## 4. Interpret the comparison

By default a successful comparison requires identical bytes for every table. When the file `paper/SHA256SUMS.txt` is present, the script also verifies each reference CSV against that manifest. A missing file, comparison of a file with itself, altered reference, or mismatched value causes a nonzero exit status. The script reports the first differing value per table or a change in file formatting.

For diagnosis, repeat the comparison with `--atol 0` to accept identical numeric values with different formatting, quoting or line endings. A positive `--atol` permits an absolute difference up to that value for each finite number. This applies to all numeric fields, including identifiers and small probability residuals. Use this option only to investigate discrepancies and report the value used. It supplies no scientific acceptance threshold. Text, empty fields and nonfinite entries must match exactly, and header and row order must agree. Inspect event indicators, counts and calibration choices if a numerical difference affects a threshold.

These checks cover numerical reproduction of the included protocols. The original 75-setting search, earlier tissue and transfer campaigns, local sensitivity runs and original experimental movies are outside the supplied simulation workflow. The paper folder includes the reported tables for the earlier modelling results. Agreement on regenerated outputs does not establish validity against independent biological measurements.
