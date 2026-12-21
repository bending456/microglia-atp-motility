# Supporting data and code

**P2Y12 recycling and coordinated process retraction in a model of ATP-guided microglial motility**

Start with [the revision guide](SUPPLEMENT.md) for the recycling experiments, independent measurements, movie analyses and Figures 7–9. The commands below cover the earlier model stages and contact analyses.

This archive contains simulations, numerical controls, software and the tables used for the figures. It contains no microscopy movies, animal-level tracks or new experimental measurements. The modeled contact patch and its effects are assumptions. The results cannot establish a molecular adhesion pathway.

## Quick checks and figures

Extract the ZIP into a short, writable local path. Run the commands from its root. The first command uses only Python 3.11 and verifies the SHA-256 manifest, embedded source, counts from the cell-level minima and mean first-contact times. The remaining commands use NumPy, SciPy and Matplotlib. The study’s local environment used Python 3.11.4, NumPy 1.25.2, SciPy 1.15.3 and Matplotlib 3.9.4.

```sh
python -B verify.py
python -B verify.py --rescore rescored
python -B manuscript/contact_feedback/analysis/progression.py --output rescored --figures manuscript/contact_feedback/figures
python -B manuscript/contact_feedback/analysis/density.py
python -B manuscript/contact_feedback/analysis/branch_figure.py
python -B manuscript/contact_feedback/plot_paper.py
```

The second command recomputes the stage comparison, threshold, factorial, family, radius and uniform-inhibition analyses in a **new** directory, checks receptor and branch tables and checks the recorded Colab outputs. The four plotting commands render six figures in PDF and PNG under `manuscript/contact_feedback/figures/`. The branching and release figure uses `ramification.csv`, `autocrine/contributions.csv`, `autocrine/memory.csv` and `vesicle/distribution.csv`. These checks and figures need no C compiler and no simulator run. Use a fresh output directory each time. Do not pass Python's optimizer flag, which would disable numerical assertions.

## How to find the manuscript tables

Table 1 uses the equal-speed membrane follow-up in `model/results/emergence/replication/` and `reset/`. Table 2 uses the receptor-quantile-matched first cohort in `competition/` and `transport/`. Table 3 combines the ordinary 60 µm results in `contact/` with the separate matched controls in `manuscript/contact_feedback/analysis/uniform_cells.csv`. For those controls, first arrival by minute 30 is equivalent to a capped time of 30 minutes or less.

Table 4 compares primary arm identity within each cell in the ordinary priority and contact models. The first command above recomputes all three rows from the minimum growth and margin in `analysis/minima.csv`, checks the shared arm labels and separately checks the matched 30-minute arrival counts in Table 3. Counts in separate windows reuse the same 192 paired starts.

## Earlier stages and receptor density

`historical_tables.csv` inventories the earlier comparison tables with row and column counts. Their original folder names and CSV headers are preserved under `model/results/`. These are archived results. The full rerun command below is scoped to the contact experiments. It does not regenerate every earlier campaign. Cohorts, observation windows, exposure regimes and model components vary between stages. Repeated controls across tables must not be pooled as independent data. Read each table with its own identifiers and denominators. Blank fields, NA and nan can denote quantities unavailable for a particular variant.

| Folder | Archived comparison |
| --- | --- |
| `membrane/` and `membrane/geometry/` | Receptor supply, signal challenges, surface density under alternative geometric assumptions and sources of distal receptor pools |
| `emergence/` | Emergent leaders under focal, uniform and other controls, with separate replication and reset folders |
| `membrane_compare/` | Movement of receptors, retention, exchange and membrane dilution versus priority controls |
| `p2feedback/` | Local receptor feedback, growth permission, first contact and leader identity |
| `p2feedback/density/` | Moving versus fixed receptor density controls |
| `p2feedback/illustration/density/` | Surface density in soma and ten segments per primary process, example segments, time courses and focal versus zero-source contrasts |
| `ramified/` | Dynamic secondary branching and retraction |
| `autocrine/` | Exposure from self-released ATP and its conversion to ADP |
| `armca/` | Calcium-dependent secretion by individual arms |
| `vesicle/` | Activity-dependent ATP vesicle recruitment and depletion |
| `competition/` | Competition for actin, motor proteins and membrane |
| `transport/` | Activity-dependent motor transport and preferential membrane delivery |
| `stability/` | Local stabilization and inhibition among arms, the immediate comparison for the contact mechanism |

In the receptor-density time courses, `near` identifies a tip by its initial proximity to the source. This label differs from the sustained growth criterion used for leadership. Relative density is distinct from receptor amount and from activated fraction. The archived density comparisons describe an earlier model stage.

The paper-specific tables in `manuscript/contact_feedback/analysis/` connect those stages.

- `progression_cells.csv` supplies all 14 variants on the same 64 starting cells, preparations 245–252. `progression.csv` contains the resulting leadership and arrival measures. The source column names historical trajectory files for traceability. Rebuilding the graph needs only the supplied compact CSV. The optional `--archives` mode requires the separate historical development files. ATP release at soma, tips, or both represents parallel alternatives.
- `density.csv` and `density_profiles.csv` report per-preparation means of P2Y12 and P2X4 density relative to each cell's own baseline in the earlier unbranched feedback model. They distinguish the soma, initially nearest tip and other tips, and sample ten membrane segments from base to tip. `near_tip_amount` and `near_tip_area` are relative amounts and areas.
- `ramification.csv` reports the mean total tip count and the count including only daughters at least 2 µm long. Both include six primary tips. `ramification.py` reads the two compact files in `model/results/ramified/runs/`. These contain only the unmodified daughter length arrays, in µm, retained from the historical trajectories.

## Contact data guide

In `model/results/contact/` the rows identify a case and, where applicable, the simulation cohort, nominal ATP dose in µM, starting radius in µm, preparation (`group`), cell (1–8) and primary arm (1–6). Each preparation contains eight interacting cells. The same starting preparations run under several mechanisms and sampling methods. They are repeated measures. Treating these repeats as new independent observations would inflate the sample size.

| File | Observations and units |
| --- | --- |
| `summary.csv`, `preparations.csv` | Main 29 combinations and eight-cell preparation summaries. Cell counts use the full denominator. `joint60` counts preparations. Births and losses of branches count events. |
| `leaders.csv`, `paired.csv` | Matched cell outcomes and preparation-level bootstrap comparisons. Cell-count differences are fractions, time differences are minutes and speed differences are µm/min. Blank entries denote inapplicable or absent observations. |
| `ablation.csv`, `ablation_differences.csv` | Four matched mechanisms in the two cohorts, including two follow-up runs of local anchoring and outgoing inhibition alone on 128 cells. |
| `time.csv` | Curves at five-second intervals. `held_from_8` requires continuity. `current_leader` covers the previous two minutes. |
| `breaks.csv`, `dwell.csv`, `dwell_comparisons.csv` | First leadership interruptions among early leaders, contact histories for all 576 cell-model records and paired dwell contrasts. Dwell integrates the left endpoints of five-second intervals. |
| `aligned.csv`, `aligned_time.csv` | Follow-up relative to first contact, restricted to a common early leader held through arrival with complete follow-up under all three models. Each window has its own eligibility set. |
| `motion.csv` | The other five primary tips for 15 minutes after arrival in 187 matched cells per model. Path and growth use µm. The direction of growth is radial from the soma. |
| `audit.csv`, `tests.log`, `verification.log` | Numerical diagnostics for 19 new contact runs, test results and verification of all 31 core archives, including the ten comparators and two follow-up conditions. |
| `colab_check.csv`, `colab.log` | Comparisons of 119 reported quantities across seven Colab and local batches. |

The historical case label `both` means the no-priority **baseline** with pre-existing local stabilization and cross-arm inhibition. The added contact responses are `anchor` for local withdrawal resistance, `broadcast` for stronger outgoing inhibition and `contact` for both. Only `original_on` assigns priority. The supplied `model/tools/contact.py` lists the sensitivities and settings. `primary` and `replication` use the standard receptor sampler. `paired` and `freshpairs` reuse matched receptor quantiles. Preparations 245–252 and 601–616 contribute 64 and 128 cells, respectively. The four additional matched 40 µm comparisons in `analysis/radius_*.csv` differ from the standard-sampler `speed` series.

A leader gains at least 5 µm from baseline and exceeds the next largest gain by at least 2 µm at every five-second sample from minute 8 through minute 10 (`leaders` or `held10`), 30 (`held30`) or 60 (`held60`). Contact requires a primary or live daughter tip within 2 µm of the source. `hit30` and `hit60` count first arrivals by those times. `at60` counts cells still in contact at the final frame. `lost` counts cells with an interruption of contact. `rmst60` is mean first-contact time in minutes with nonarrivals contributing 60. Time origins are stimulation unless a column or analysis specifies first contact.

The `manuscript/contact_feedback/analysis/` folder supplies compact inputs and analysis scripts.

- `example.csv` contains every frame of preparation 245, cell 4, under two models. The axes rotate the source to the right of the soma. Coordinates and gains are in µm and time is in seconds. This example illustrates a difference between runs.
- `minima.csv` and `family_minima.csv` retain the smallest gain and smallest margin of the candidate at minute 8 through each endpoint. The latter adds each live daughter to its primary shaft. `robustness.py` and `family.py` use these values to regenerate `threshold_sensitivity.csv`, `factorial.csv` and `family.csv`. Columns ending in `_pp` use percentage points.
- `radius_cells.csv` supplies the four matched 40 µm conditions, 64 cells each. `radius_summary.csv` and `radius_effects.csv` give their outcomes and paired comparisons. `multi` denotes simultaneous contact by more than one family at least once. `daughter` denotes at least one contact by a daughter.
- `uniform_cells.csv` compares the full contact response (`selective`) with a common scaling of all primary growth requests (`uniform`). The scaling preserves the sum of positive proposed primary growth at each current state, before resource and geometry constraints. Later states and actual extensions can differ. Local anchoring remains active. `uniform_summary.csv` and `uniform_effects.csv` report the two radii separately. `uniform_audit.csv` records numerical errors and summed growth in µm for each of the three control batches.
- Uncertainty estimates resample intact paired preparations. The eight-preparation analyses use exact multinomial weights. The 16- and 24-preparation analyses use 20,000 draws with seed 20261221. These exploratory intervals exclude uncertainty about model structure or parameter values.

## Simulator and independent reruns

For cloud replication, open `model/results/contact/contact_colab.ipynb` in Google Colab and run all cells on a CPU runtime. The notebook embeds 90 model and input files, compiles C99 kernels, computes the field and runs seven batches at 10 mM and 60 µm. The accompanying executed notebook preserves cell sources and outputs with account and session metadata removed. Both notebooks generate new results in the runtime without mounting Drive. Differences between environments occur in some late trajectories. The contact model yielded 105 continuous one-hour leaders locally and 103 in Colab, each out of 192, versus 50 in both baseline runs. The study's figures use local trajectories.

For a complete local rerun, use a C99 compiler supporting shared libraries, such as GCC on Linux or Zig on Windows. The executable must be on PATH or specified by the `CC` environment variable. Use a local filesystem supporting hard links for compiled kernel caches. Set aside space for all regenerated traces. Full per-frame archives are regenerated by these commands and omitted from the ZIP to keep it compact.

```sh
python -B reproduce.py --smoke --output smoke
python -B reproduce.py --density --output density_rerun
python -B reproduce.py --all --output rerun
```

The smoke test solves two fields and runs six one-hour variants on preparation 245. The separate density run regenerates the earlier unbranched model's focal and zero-source time courses, spatial profiles and figure from preparations 245–252 in `density_rerun/manuscript/contact_feedback/`.

The full contact command recomputes the ATP/ADP fields and all 31 core conditions, reruns the four matched 40 µm conditions and three uniform-inhibition controls, and generates the analysis tables. The runner builds new baseline files from the supplied source and parameters. It never substitutes the archived outcome tables for freshly simulated trajectories. Recomputed data go to `rerun/model/results/` and `rerun/manuscript/contact_feedback/analysis/`. To compare a rerun graphically, use `python -B rerun/manuscript/contact_feedback/plot_paper.py`. The example cell and selected subsets can differ between platforms. Use the top-level commands in this README as the entry points. Older imported modules also contain historical utilities for other studies whose archives are outside this package.

## Attribution

The earlier model is archived as [Chun, version 1.0.0](https://doi.org/10.5281/zenodo.25440755). That identifier refers to the earlier work. This supplement adds the process-level baseline, contact response, simulations and analyses for the present study. The earlier release's notice, original software licence and CC BY text are preserved unmodified in `prior_release/`. File references in its notice refer to that earlier archive. `overlap.csv` identifies source and parameter files present at the same relative paths in both archives. Published measurements in the previous work are attributed in its notice and original article. Their respective terms and those of third-party libraries continue to apply. No new licence is granted here.
