# P2Y12 comparison viewer

[Open the interactive replay](https://bending456.github.io/Portfolio/microglia/demos/P2Y12_demo.html) or [browse the two studies](https://bending456.github.io/Portfolio/microglia/).

This directory adds the viewer source to the archived supplement. The checksum list in the repository root covers the supplement. The viewer does not change any file in that list.

## Rebuild the replay

Use a writable checkout and the simulation dependencies and compiler described in [the study supplement](../SUPPLEMENT.md). Run these commands from the repository root using Python 3.11.

~~~sh
python -B verify.py
python -B viewer/record.py . replay-data
python -B viewer/embed.py . replay-data P2Y12_demo.html
~~~

Open P2Y12_demo.html in a browser. The file contains the data and can run offline.

The recorder inserts read-only observations into the recycling model at 30-second intervals. It checks full trajectory hashes and cell-level results for each of 16 conditions. The embedded sample shows the first eight cells (preparation 245) for each condition. The chart and table use all 64 matched cells in preparations 245–252. The paper also reports an expanded 192-cell comparison. Compiler and numerical-library changes across environments may affect exact trajectory hashes.

The views are schematic projections of simulated cells. The simulation compares possible receptor states upon return to the membrane. The experiments have yet to establish which state applies to these extensions during sustained stimulation.
