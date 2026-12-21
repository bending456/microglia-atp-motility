# Licences and sources

Copyright © 2026 Byeong Jae Chun, for original material to the extent copyright applies.

| Material | Terms |
| --- | --- |
| Original Python and C software in `model/` and `paper/`, including build, simulation, analysis, plotting and verification scripts | [MIT](LICENSE) |
| Original text, documentation, figures, parameter compilations and simulation outputs, including original contributions in mixed tables | [Creative Commons Attribution 4.0 International](LICENSES/CC-BY-4.0.txt) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Third-party material, published measurements and external dependencies | Their respective terms apply. No additional rights in that material are granted here. |

## Published measurements

The package uses published summaries and numerical values read from published figures. It contains no original experimental movies or individual animal tracks. The following references identify the experimental inputs and comparisons.

- `paper/source_data/speeds.csv` includes published targets and standard errors from [Sepulveda-Rodriguez et al. (2019), Figure 5](https://doi.org/10.1523/ENEURO.0056-19.2019) and [Sepulveda et al. (2024), Figure 3](https://doi.org/10.1186/s13024-024-00714-y).
- The `audit_figure3_*` and `review_marker*` tables use values digitised or derived from the latter study and its supplement. The underlying published measurements and our model predictions are distinguished in the [table dictionary](paper/SOURCE_DATA.md).
- `paper/source_data/transfer_comparisons.csv` includes comparisons with [Pagani et al. (2015)](https://doi.org/10.3389/fncel.2015.00111) and [Davalos et al. (2005)](https://doi.org/10.1038/nn1472).

See [parameter origins](paper/PARAMETER_ORIGINS.md) and the [manuscript references](paper/paper.md#references) for the provenance of other model inputs. Preserve relevant source citations when reusing the tables. This notice makes no claim of ownership over facts or mathematical methods. External software, libraries and system fonts retain their own terms.

## Attribution

Please cite the software version using [CITATION.cff](CITATION.cff) and credit the original studies for their measurements. Indicate changes when adapting CC BY material. The accompanying paper describes how the author used and reviewed AI-assisted work.
