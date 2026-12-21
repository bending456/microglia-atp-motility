# External measurements and movie reanalysis

The bibliography and evidence guide are in the adjacent revision directory. The external_revision directory contains Figure 9 and its reproduction script. Public source files are linked below.

## What counts as independent here

The simulation benchmarks come from the computational analysis for *P2Y12 recycling and coordinated process retraction in a model of ATP-guided microglial motility*. No parameters were adjusted and no experimental output was used to choose a winning variant. We checked the 52-entry bibliography and text records in the model, data catalogue and manuscript directories for prior use of candidate datasets. The comparisons in the briefing concern separate experiments with no documented use for fitting the model. Some investigators overlap with prior references. Absence from the records cannot establish complete blinding. The selection of published fields, image masks and sensitivity checks was retrospective.

The [2019](https://doi.org/10.1523/ENEURO.0056-19.2019) and [2024](https://doi.org/10.1186/s13024-024-00714-y) hippocampal speed comparisons informed earlier work. [Rebeck 2026](https://doi.org/10.1002/glia.70193) discusses overlapping imaging. The project had also considered [Stoessel](https://doi.org/10.1016/j.bbi.2025.03.036), [Jairaman](https://doi.org/10.7554/eLife.73021), [Whitelaw](https://doi.org/10.1523/ENEURO.0311-20.2020) and [Avignone](https://doi.org/10.1186/s12974-015-0421-6). No fresh replication is claimed for those sources.

The search covered PubMed, PubMed Central, Europe PMC, journal supplements, repository records, the Society for Neuroscience abstract book and a targeted secondary literature search. Search topics included receptor internalisation, recycling, resensitisation, repeated nucleotide responses, tip labelling, focal injury, process polarity, simultaneous extension and retraction, and downloadable time series. This was a targeted search. Published examples can overrepresent visible responses.

## Interpreting the results

1. **Receptor amount and density.** [Cserép, Fig. 3G and Table S3](https://pmc-oa-opendata.s3.amazonaws.com/PMC9513806.1/mmc1.pdf#page=7) reports the distribution of STORM label in four equal bands from the neuronal interface to the opposite side of the same process. [cserep_table_s3.csv](cserep_table_s3.csv) gives the medians and quartiles by age. The 35 processes from five mice refer to all age groups. Separate medians need not sum to 100%. These fixed contacts differ from growing tips. [Brás](workbook_notes.md) measured STED signal and cluster density under systemic inflammation. Neither source determines how surface molecules per unit membrane change as a tip expands. An [imaging preprint](https://doi.org/10.1101/2025.04.01.646501) describes labelling P2RY12 in living cells, a potential way to obtain closer evidence.
2. **Recycling and recovery.** [Morales Rios and Scaffidi, poster LBP005.02/C52, pp. 190–191](https://www.sfn.org/-/media/SfN/Documents/NEW-SfN/Meetings/Neuroscience-2026/Abstracts-and-Sessions/Abstract-PDFs/SFN26_Abstracts-PDF-LB_final.pdf#page=190) report a range across TLR4, P2Y12 and LRP1 in RUBCN-deficient BV2 cells. There is no separate numerical surface-return trajectory for P2Y12. The reported change in total P2Y12 in brain homogenates came from a different assay. Dividing the two numbers would not estimate a recycled fraction. The archived conference PDF had SHA-256 472275c4eeab5c80f78f65671d13f630d11adfc07247184e3c3a551c12147926. [Zhao](zhao_notes.md) tracks return in engineered cells after washout. [Wu](workbook_notes.md) supports a role in axonal wrapping. These endpoints cannot distinguish the model’s returning receptor states. [Elmadany](https://doi.org/10.1016/j.nbd.2020.105030) and the related [Logiacco study](https://doi.org/10.1186/s40478-023-01525-w) provide context on downstream signalling and cytoskeletal alternatives in an Nf1 model. They are included as background only.
3. **Directional changes.** [paired_sectors.csv](paired_sectors.csv) gives changes in mean displayed signal by soma and placement method. [paired_counts.csv](paired_counts.csv) summarises each field separately. [same_locations.csv](same_locations.csv) intersects the identities that pass both methods. The stricter column additionally requires the proportional loss at the rear to exceed the lateral loss under both methods. The test is exploratory. A ratio based on dim initial signal is unstable. No biological p value, pooled incidence or correspondence between image pixels and micrometres of shortening is inferred.

### Movie analysis

The front and rear sectors each span 90 degrees about the axis through the soma and injury. The remainder of the annulus is the lateral control. An increase at the front and a decrease at the rear counts as a paired change. Fixed and updated centres distinguish changes in one image region from changes relative to the estimated soma. The centre update can itself be biased by extending processes. A projected sector may contain multiple cells. These measurements do not assign branches to individual somata, resolve movement in depth, time the first contact or identify resource transfer. Selected movies have different baselines, sample preparation, display transforms and temporal sampling.

| Study | Observation and time window | Interpretation |
|---|---|---|
| [Pietramale et al., Movie 5](https://doi.org/10.1038/s41467-025-66708-6) | First field. Three somata. Mean red/blue display channels for cytoplasm, 10–24 µm from soma. Display minutes 25–29 and 46–50, corresponding to the last usable five baseline samples and 16–20 min after injury. | In two locations the rear signal dropped below all 25 overlapping five-sample baseline averages, while the front exceeded its entire baseline range. All three lateral signals also declined. The upper-right rear changed by +1.7% or −1.8% depending on centring. The same paper's Fig. 9d workbook has 7 lesion-centred cytoplasmic traces from 6 mice. It measures recruitment, with no rear sectors. |
| [Sun et al., Video 2](https://doi.org/10.3389/fnins.2019.00421) | Four bright soma candidates with full annuli. The closest bright object to the centre marks the lesion. Mean grayscale display value in a 15–32 pixel annulus. Compare frames 0–2 to 59–61 at 20 s per frame. The first frames already show the injury. | All four front signals rose. The joint pattern changed from 3/4 to 1/4 when recentered. Using pixel occupancy above a threshold of 60 gives the same counts. The western rear was very dim initially. The compressed movie does not establish a µm conversion for this crop. |
| [Wagner et al., Video S2](https://doi.org/10.1002/glia.70207) | Left overview. Eight bright peaks identified from the initial frame, 65–140 pixels from the lesion. Compare displayed minute 0 with minute 20 using 10–24 µm sectors. | All eight recentered lateral and rear signals decreased. Four front signals increased. Apparent peak displacements reached 13.3 µm during the sequence. Tissue shift and general signal loss are plausible confounds. The hours-long migration observations are separate. |

Sensitivity options for Pietramale include two baselines, five geometries and six intensity or threshold measures per placement. Sun uses three annuli, two widths and four intensity or occupancy measures. Wagner includes five geometries, alternate times and threshold metrics. These are remeasurements of the same fields. They are not additional replicates. The source studies did not report the new directional counts.

### Frozen simulations

The three source tables are unchanged copies of the model’s primary_lengths.csv and joint_summary.csv in experimental_comparison, and recycling_summary.csv in revision. Their cell identifiers denote simulations. [Kozai Fig. 8d](https://doi.org/10.1088/1741-2560/9/6/066001) provided a shape statistic. For each simulated cell the analysis computes 2 × longest rear primary / (longest rear primary + longest front primary) at baseline and 20 min. Membership is defined by initial orientation, and daughters are excluded. The paper measures a 6 h endpoint after device implantation. The shape comparison is qualitative. A small index can arise from front growth alone. No ranks or model weights were fitted to this external study.

## Reproduction

Use Python 3.11 with numpy, pandas, scipy, requests, openpyxl, PyMuPDF, opencv-python-headless, imageio-ffmpeg. The scripts obtain public source material and verify the version by SHA-256. Use a clean working copy for reruns. The two scripts with a --folder option save movies and the Pietramale workbook alongside their outputs. Large originals are excluded from the distribution. The movie files can also be supplied in advance at the paths in the scripts. 

```text
python extract_workbooks.py
python extract_zhao.py
python spatial_labels.py
python sun_movie.py
python sector_pilot.py --folder .
python wagner_pilot.py --folder .
python compare.py
python paired_sectors.py
```

Run the root verify.py before regenerating tables. The archived scripts retrieve checked versions of the source movies and workbooks. Decoding can vary slightly by codec. The published measurements use original assay units. All model lengths are simulations.
