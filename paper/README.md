# Microglial process speed and directional convergence

**Byeong Jae Chun, PhD**

This directory accompanies *Dissociation of microglial process speed and directional convergence in a model of ATP-guided motility*. The manuscript contains eight main figures, sixteen supplementary figures and Appendix A. The figure package contains source text, plotting code, data tables and separate PDF and 450 dpi PNG files for all 24 figures.

## Guide to the revised tests

Figures 6 and 7 answer different questions. Figure 6 holds parameters fixed and removes privileges. Figure 7 compares independently selected fits. Figure 8 instead imposes equal travel across four leadership rules under the original settings. Figures S13–S14 show precontact speeds, seed sensitivity and the paired release check. Tables 2 and A10 give outcomes and selected parameters. Equations A48–A52 describe the fits and path constraints. Equation A53 gives the local gain of the directional readout. Appendix A11 and A12 define the interventions.

Use the 98 tables in source_data/ to redraw the figures. The 11 tables in parameters/ document the original model. The new fit parameters and stage labels are also in source_data/refit_screen.csv. The observation windows are part of the analysis. The 2024 methods specify stopping at arrival. The original movies were unavailable to verify implementation.

The post hoc analyses in Figures S15 and S16 use stored trajectories. Figure S15 compares measurement error and tip rank in the five refits. Figure S16 checks dose, contact radius and the initial position of the randomly protected tip. Appendix A13 and Table A11 address parameter origins, the sensing gain and starting geometry. See [parameter origins](PARAMETER_ORIGINS.md) for the basis of each tuning target and [reproduction instructions](REPRODUCE.md) to compare generated outputs with the supplied tables.

## Reading the figures

Figures 1–4, 6–8, S10, S13–S16 use an ATP source with extracellular conversion to ADP. The map in Figure 1 is a ten-minute focal simulation. Figures 5, S6 and S12 show the separate three-hour tissue simulations with 30 µM ATP at the wall. TNF and ATP relay are off. The illustrative five-hour TNF model is excluded. The original experimental articles supply group summaries and graph measurements. The cell maps, paths and model comparisons are simulations. Equation and parameter values can be inspected in Appendix A and the CSVs. Simulation variability cannot replace information about animals missing from the published summaries.

- `paper.md`, `appendix.md` and `supplement.md` are the common editable sources. The 53 numbered displays use Matplotlib mathtext in the appendix. The Word file embeds equation images with the formula source in their alternative text. The separate PDF uses vector equations.
- `SOURCE_DATA.md` links each figure to the corresponding input tables. The 98 source tables include the published values used in the comparisons and the simulation summaries.
- `parameters/` contains the eleven parameter tables described below. Units and sources are recorded in the files where applicable.
- `Figure_legends.txt` in the ZIP collects all captions. `SHA256SUMS.txt` identifies the exported files byte for byte. Graphics can be regenerated without access to the trajectory archive.

## Reproduction

Use Python 3.12. In a suitable environment, install the versions in `requirements.txt`, then run the following commands from this directory. Regeneration writes to the current copy. The PDF typesetter reads Times New Roman from the Windows Fonts folder. Set the environment variable `FONT_DIR` to a directory with `times.ttf`, `timesbd.ttf`, `timesi.ttf` and `timesbi.ttf` on other systems.

```text
python -m pip install -r requirements.txt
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
python equations.py
python verify.py --complete
python build_pdf.py
python build_docx.py
```

The page breaks in the PDF and Word builders are set for this manuscript revision. Review pagination after edits. The verification script checks the tabulated rate matrices, receptor probability sums, cell contact histories, tissue reversals, local perturbations and selected summary statistics against the reported results. This is an internal consistency test.

## Parameter files

| File | Meaning |
|---|---|
| receptor_generators.csv | Rows and columns of Q for each receptor and desensitisation variant. Add Q0 to Q1 times ligand concentration, using the matching molar or micromolar slope. The diagonal is included. |
| initial_states.csv | Compartment, initial state, relative activity and calcium weights. Very small negative probability values in floating point output are numerical residuals. |
| signaling.csv | Signalling constants, units, scope and source. |
| morphology.csv | Focal, intact tissue and zero A2A settings by phenotype. Use flags distinguish active values from dormant settings. |
| protocol.csv | Exposure, integration, sensing, geometry and random number settings. |
| candidates.csv | All 75 candidate motors. The selection fields distinguish the different comparisons. |
| candidate_fields.csv | Definitions and units of candidate columns. |
| expression_draws.csv | Relative expression of each focal cell by preparation. |
| tip_capacities.csv | Six capacities per cell, indexed by assay, preparation, candidate and motion seed. |
| priority60.csv | One-hour controls, observation windows, error levels and length tolerance. |
| wall_seeds.csv | Layout identifiers and seeds for the two tissue simulations. |

The archive supports figure and manuscript reproduction from tabulated inputs. The adjacent `model` folder contains the one-hour model, two-state refitting, equal-travel comparisons, sensitivity runs, build instructions and frozen inputs. Reproducing the earlier model selection and three-hour tissue simulations from scratch still requires the parent project. The original extraction scripts are retained in the project directory. Some constants were transcribed from solver code. Checks against stored configuration settings do not establish biological validity.


The optional probability_check.py uses NumPy, pandas and SciPy. The model folder includes the matching Python 3.11 environment instructions. Running the verification in this folder reads the supplied probability table without requiring SciPy.
