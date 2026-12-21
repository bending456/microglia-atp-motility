# Independent observations of P2Y12 labelling and process contact

These two publications are absent from the revised manuscript’s 52-entry reference list. The calculations below use the authors’ source workbooks and no simulation output. Both comparisons concern related endpoints. Neither measures receptor return, surface molecules per area during focal ATP stimulation, or the shortening of competing processes in one cell.

## P2Y12 signal and cluster density

[Brás et al., Nature Communications, 2026](https://doi.org/10.1038/s41467-026-77787-4) compared microglial processes contacting vessels in male mice after saline or systemic lipopolysaccharide (LPS). The authors outlined Iba1-positive processes on confocal images and measured antibody-labelled P2Y12R by stimulated emission depletion microscopy (STED) in single image planes. See the [source workbook](https://pmc-oa-opendata.s3.amazonaws.com/PMC13680361.1/41467_2026_77787_MOESM7_ESM.xlsx) and [supplementary information, Table 1 and Fig. S2d](https://pmc-oa-opendata.s3.amazonaws.com/PMC13680361.1/41467_2026_77787_MOESM1_ESM.pdf).

| Measurement | Saline mean | LPS mean | Source and observations |
|---|---:|---:|---|
| Integrated P2Y12R signal in arbitrary units | 14.484 | 4.991 | Fig. 2i, 10 and 12 fields |
| P2Y12R clusters per µm² of image region | 6.936 | 7.076 | Fig. S2d, 10 and 12 fields |
| Cluster area in µm² | 0.01027 | 0.00582 | Fig. 2j, 137 entries per group |
| Signal within a cluster in arbitrary units | 23.79 | 11.22 | Fig. 2k, 137 entries per group |

Mean process signal was 65.5% lower with LPS. The authors reported no significant difference in cluster density (Fig. S2d, p = 0.7223). This illustrates why a fluorescence signal, the number of clusters per image area and molecular density on a 3D membrane need separate interpretation. The LPS comparison cannot establish a fall in surface density during ATP-guided extension.

Only two mice per group contributed to this microscopy experiment. The extracted means weight each field or cluster equally. No mouse identifiers accompany the extracted values, so the analysis cannot correct for nesting or estimate animal-level uncertainty.

## Contact and wrapping after axonal injury

[Wu et al., Nature Communications, 2024](https://doi.org/10.1038/s41467-024-53218-0) imaged GFP-labelled microglia and YFP-labelled axons in mouse spinal cord. They used the overlap of microglial and nodal fluorescence to detect contact and required the signal to surround the node of Ranvier completely for wrapping. The [source workbook](https://pmc-oa-opendata.s3.amazonaws.com/PMC11471772.1/41467_2024_53218_MOESM10_ESM.xlsx) records outcomes by node.

| Figure 4c group | Nodes with wrapping within one hour | Mice |
|---|---:|---:|
| Control | 20/21 (95.2%) | Unclear for this subset |
| P2Y12 antagonist PSB0739 | 2/21 (9.5%) | 11 in Fig. 4a |
| NPPB, a separate pharmacological intervention | 1/9 (11.1%) | 4 in Fig. 4f |

As a check, each node in sheets 4a and 4f was scored across twelve frames from minute 5 through minute 60. A score of 1 denotes contact and 2 denotes wrapping. Each node counted once for any contact (score ≥ 1 at least once) or any wrapping (score 2 at least once). Both wrapping totals match the published 4c comparison. Under PSB0739, 13/21 nodes had some contact, 2/21 were ever wrapped, and 0/21 were wrapped at minute 60. The sheet 2b series, 25/26 nodes wrapped among 11 mice, uses a different control denominator. It is reported separately because overlap with the 21 controls in 4c is unclear. The counts from different panels must not be pooled.

These data support a role for P2Y12 signalling in injury-induced wrapping. Receptor antagonism affects multiple stages of signalling. The experiment does not isolate recycling, and a node may receive contacts from several processes or cells. Wrapping cannot establish continuous leadership of an individual process. The analysis uses descriptive proportions because nodes share animals and the workbook lacks the grouping information needed for an animal-level comparison.

## Reproduction

Run `python extract_workbooks.py` with Python 3.9 or later and `openpyxl` (tested with 3.1.5). The script checks the source files against SHA-256 hashes before reading them and writes [workbook_summary.csv](workbook_summary.csv). It uses a temporary cache outside the project and accepts `--cache DIR` for previously downloaded workbooks. The `mice` column comes from the published methods and figure captions. All continuous data are reported as observational means and medians. Event counts and percentages use unique nodes as the denominator. Empty entries indicate unknown or inapplicable quantities.
