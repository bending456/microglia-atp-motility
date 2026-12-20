# Microglia simulation code and source data

**Dissociation of microglial process speed and directional convergence in a model of ATP-guided motility**

Byeong Jae Chun

## Release 1.0.0

This project tests whether similar mean tip speeds can conceal differences in the time microglial processes take to reach a target. The one-hour simulations separate the effects of motion, tracking and priority for a leading process.

[Source repository](https://github.com/bending456/microglia-atp-motility) · [How to cite](CITATION.cff) · [Licences and attribution](NOTICE.md)

Archive for this version · [doi:10.5281/zenodo.25440755](https://doi.org/10.5281/zenodo.25440755)

The [MIT licence](LICENSE) covers original software. [CC BY 4.0](LICENSES/CC-BY-4.0.txt) covers original writing, figures and simulation data. The [source notice](NOTICE.md) identifies published inputs that retain their original terms.

## Start here

Clone this repository or extract the complete ZIP into a new directory with a short path. Keep the `model` and `paper` folders side by side. See [the reproduction guide](paper/REPRODUCE.md) for the sequence of checks, from loading the supplied tables to comparing fresh model runs.

- To inspect or rebuild the manuscript, use [the paper guide](paper/README.md). The editable text is in `paper/paper.md`, `paper/appendix.md` and `paper/supplement.md`. All 24 figures and 53 numbered equations are supplied as PDF and PNG files.
- For the 98 source tables, see [the table dictionary](paper/SOURCE_DATA.md). See [parameter origins](paper/PARAMETER_ORIGINS.md) for data sources, tuning assumptions and the 11 parameter tables.
- To reproduce the one-hour simulations, start with [the model instructions](model/REPRODUCE_LEADER_CONTROLS.md). The model uses CPython 3.11 with a C build. The separate paper environment uses Python 3.12. The guides specify the dependency versions and font requirements.
- To compare regenerated results with the reference tables, follow [the comparison instructions](paper/REPRODUCE.md). The comparison includes 39 simulation output tables and 13 additional analyses of stored trajectories.
- To check the two reported numerical corrections, run `python verify.py --complete` from the paper directory using the paper environment. Figure S14 rounds the pausing efficiency without priority from the unrounded value. Figure S15 reports differences calculated from unrounded errors in the five refitted models.

## Coverage and integrity

The earlier full parameter search and tissue simulations require the development project to rerun. Their summary data are included. The original experimental movies and individual animal tracks were unavailable. Full simulated histories are regenerated locally by the documented commands.

Each folder contains a SHA-256 manifest. The model manifest covers 313 files and the paper manifest covers 296. The top-level manifest covers all release files except the top-level manifest itself. The archive contains no compiled libraries. A clean build and a one-preparation regression test were used to check this release. These tests do not establish independent experimental validation.
