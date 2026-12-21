"""Read Zhao et al. (2021) Fig. 4E vector bars. No PDF or image is saved.

Run with Python 3, requests and PyMuPDF. Optional first argument is a local
copy of the Bristol PDF with its cover page. The CSV retains the axis units.
"""
import csv
import hashlib
from pathlib import Path
import sys

import pymupdf
import requests


DOI = "10.1182/bloodadvances.2020003182"
URL = "https://research-information.bris.ac.uk/ws/files/272491734/advancesadv2020003182.pdf"
SHA256 = "c581d4299f1219ed03d56b70828e34b8104a328da404e98c377c3f19214b4de3"
OUTPUT = Path(__file__).with_name("zhao_fig4e.csv")


def source():
    if len(sys.argv) == 2:
        return Path(sys.argv[1]).read_bytes()
    if len(sys.argv) != 1:
        raise SystemExit("Usage: python extract_zhao.py [bristol.pdf]")
    response = requests.get(URL, timeout=60)
    response.raise_for_status()
    return response.content


def rows(pdf):
    if hashlib.sha256(pdf).hexdigest() != SHA256:
        raise ValueError("Different PDF version. Check the figure and coordinates manually.")
    with pymupdf.open(stream=pdf, filetype="pdf") as doc:
        page = doc[9]  # printed p. 1892, Bristol PDF p. 10 including cover
        labels = page.get_text(clip=pymupdf.Rect(410, 338, 540, 492)).splitlines()
        if not {"% recycled", "0.0", "0.8", "5", "30", "Time (min)"}.issubset(labels):
            raise ValueError("Unexpected labels in panel E")
        paths = page.get_drawings()
    ticks = sorted((p["rect"].y0 for p in paths
                    if 438 < p["rect"].x0 < 439 and 441 < p["rect"].x1 < 442
                    and 390 < p["rect"].y0 < 469), reverse=True)
    if len(ticks) != 5 or any(abs(a-b-19.163) > 0.01 for a,b in zip(ticks, ticks[1:])):
        raise ValueError("Unexpected y-axis ticks")
    # Match the vector fill of each bar to its labelled legend swatch.
    key = {p["fill"]: labels[-2 if p["rect"].y0 < 370 else -1] for p in paths
           if 427 < p["rect"].x0 < 429 and 360 < p["rect"].y0 < 375 and p["fill"]}
    bars = sorted((p for p in paths if p["fill"] in key and 445 < p["rect"].x0 < 500
                   and abs(p["rect"].y1 - ticks[0]) < 0.01), key=lambda p: p["rect"].x0)
    if len(bars) != 4 or len(key) != 2:
        raise ValueError("Unexpected number of bars or legend entries")
    first = {}
    for p in bars:
        name = key[p["fill"]]
        color = "red" if p["fill"][0] > p["fill"][2] else "blue"
        if (color == "red") != ("BST2" in name):
            raise ValueError("Legend assignment changed")
        minutes = 5 if p["rect"].x0 < 480 else 30
        top = p["rect"].y0
        value = 0.8 * (ticks[0] - top) / (ticks[0] - ticks[-1])
        if minutes == 5:
            first[name] = value
        yield (DOI, "4E", "HEK293", name, color, minutes, f"{value:.6f}",
               f"{value / first[name]:.4f}", f"{top:.5f}", f"{ticks[0]:.5f}",
               f"{ticks[-1]:.5f}")


if __name__ == "__main__":
    data = list(rows(source()))
    with OUTPUT.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["doi", "figure", "system", "construct", "color",
                         "min_after_ADP_removal", "plotted_axis_value", "ratio_to_5min",
                         "bar_top_pt", "zero_tick_pt", "tick_0.8_pt"])
        writer.writerows(data)
    print(f"Wrote {len(data)} digitized bars to {OUTPUT}")
