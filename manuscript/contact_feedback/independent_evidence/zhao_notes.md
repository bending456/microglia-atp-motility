# Direct measurement of P2Y12 recycling after ADP removal

[Zhao et al., Blood Advances, 2021](https://doi.org/10.1182/bloodadvances.2020003182) measured the return of prelabelled P2Y12 receptors by flow cytometry in transfected HEK293 cells. See [Fig. 4E, printed page 1892](https://research-information.bris.ac.uk/ws/files/272491734/advancesadv2020003182.pdf#page=10) and its legend continuing on page 1893. The paper also examines platelets. The bars analysed here come from the cell line.

The authors used 20 µM ADP for 60 minutes and then removed agonist and residual surface antibody. They monitored the reappearance of the internalised labelled receptor after washout. The two measurements per construct correspond to times after removal of ADP.

| Construct accompanying tagged P2Y12 | Colour | 5 min | 30 min | 30 min divided by 5 min |
|---|---|---:|---:|---:|
| GFP control | Blue | 0.315 | 0.620 | 1.97 |
| BST2-GFP | Red | 0.326 | 0.581 | 1.78 |

These are approximate bar heights in the original axis units. The axis and caption refer to “% recycled” while the tick values range from 0.0 to 0.8. We preserve those numeric values and use ratios that are invariant to a common scale factor. The main figure does not resolve whether to multiply by 100. The authors did not attribute a change in recycling to BST2. We draw no inference about differences between constructs or statistical significance across times from these four bars.

The study supports return of a previously internalised receptor to the surface after agonist removal. It does not test sustained focal ATP exposure, receptor responsiveness on reinsertion, the 600 s exchange time assumed in the simulation, or microglial process arrival. This is a distinct publication from the studies in the revised bibliography, with investigators in common with earlier platelet research. The data are relevant to biochemical plausibility only.

## Reproduction

Run `python extract_zhao.py` with Python 3, PyMuPDF and requests. The script reads the Bristol PDF in memory and writes [zhao_fig4e.csv](zhao_fig4e.csv). To use an existing copy, pass its file path as the first argument. The script checks the PDF SHA-256 digest `c581d4299f1219ed03d56b70828e34b8104a328da404e98c377c3f19214b4de3`. The tested versions were PyMuPDF 1.28.2 and requests 2.31.0.

Each row represents one published bar. The code matches fill colours to the legend, reads the vector coordinates in PDF points and calculates 0.8 × (zero tick − bar top) / (zero tick − upper tick). We visually checked the legend, times, units and bar order against the rendered panel. Additional decimal places in the CSV allow checking the extraction. The values contain no replicate data or individual uncertainties.
