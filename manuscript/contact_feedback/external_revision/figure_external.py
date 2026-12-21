"""Draw Figure 9 from the archived per-location measurements in two CSVs.

Run python figure_external.py from any directory. Optional --input and --output
set the folder containing paired_sectors.csv and same_locations.csv and the
destination folder. Requires Python 3.9+ and matplotlib.
"""
import argparse
import csv
from math import isfinite
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

HERE = Path(__file__).resolve().parent
FIELDS = (
    ('Pietramale 2025', [('left', 'Left'), ('upper_right', 'Upper right'),
                         ('lower_right', 'Lower right')]),
    ('Sun 2019', [(s, s) for s in ('North', 'East', 'South', 'West')]),
    ('Wagner 2026', [(str(i), str(i)) for i in range(1, 9)]),
)
MODES = ('fixed', 'recentered')


def read(folder):
    def rows(filename):
        with (folder / filename).open(encoding='utf-8-sig', newline='') as f:
            return list(csv.DictReader(f))

    raw = rows('paired_sectors.csv')
    sectors = {(r['field'], r['soma'], r['mode']): r for r in raw}
    target = {(field, name, mode) for field, locs in FIELDS
              for name, _ in locs for mode in MODES}
    assert len(raw) == len(sectors) and set(sectors) == target
    ref = rows('same_locations.csv')
    checks = {r['field']: r for r in ref}
    assert len(ref) == len(FIELDS) and set(checks) == {f for f, _ in FIELDS}
    points, groups = [], []
    for field, locations in FIELDS:
        start = len(points)
        matched, stricter = 0, 0
        for code, display in locations:
            both, specific = True, True
            shifts = []
            for mode in MODES:
                row = sectors[field, code, mode]
                toward, away, lateral = (float(row[x]) for x in ('toward', 'away', 'lateral'))
                assert all(isfinite(v) and -75 < v < 180 for v in (toward, away))
                paired = toward > 0 and away < 0
                assert paired == bool(int(row['paired']))
                both &= paired
                specific &= paired and away < lateral
                shifts.append((toward, away))
            points.append((display, shifts, both))
            matched += both
            stricter += specific
        n = len(locations)
        assert (n, matched, stricter) == tuple(int(checks[field][k]) for k in
                ('locations', 'both_centres', 'both_centres_exceed_lateral'))
        groups.append((field, start, n, matched))
    return points, groups


def draw(folder, output):
    data, groups = read(folder)
    ink, grey, rule = '#172E44', '#476176', '#D4DFE4'
    teal, rust, highlight = '#00765F', '#B14A19', '#E4F3EE'
    mpl.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42,
                         'font.size': 8.2, 'text.color': ink, 'xtick.color': grey,
                         'axes.labelcolor': ink, 'xtick.major.size': 2.6,
                         'xtick.major.width': .6, 'axes.linewidth': .6,
                         'axes.edgecolor': grey, 'savefig.facecolor': 'white'})
    # Round upward to prevent one-pixel truncation at 400 dpi.
    fig = plt.figure(figsize=(6.5, 4.1000000000000005), facecolor='white')
    w, h = fig.get_size_inches() * 72

    def text(x, y, s, size=8.2, color=ink, bold=False, anchor='left'):
        fig.text(x/w, 1-y/h, s, va='center', ha=anchor, fontsize=size, color=color,
                 fontweight='bold' if bold else 'normal')

    def rect(x0, y0, x1, y1, color):
        fig.add_artist(Rectangle((x0/w, 1-y1/h), (x1-x0)/w, (y1-y0)/h,
                                 transform=fig.transFigure, facecolor=color,
                                 linewidth=0, zorder=-4))

    top, bottom = 41, 257
    step = (bottom-top)/len(data)
    handles = [
        Line2D([], [], marker='o', ms=5.2, color=teal, ls='none', label='Toward injury'),
        Line2D([], [], marker='s', ms=4.7, color=rust, ls='none', label='Away from injury'),
        Patch(fc=highlight, ec='#7AAB9C', lw=.55, label='Front gain and rear loss in both panels'),
    ]
    fig.legend(handles=handles, loc='center', bbox_to_anchor=(.5, 1-10/h), ncol=3,
               frameon=False, handlelength=1.25, handletextpad=.4,
               columnspacing=1.65, fontsize=8.3)
    text(5, 29, 'Study', 8.6, grey, True)
    text(105, 29, 'Location', 8.6, grey, True, 'right')
    for i, (label, _, both) in enumerate(data):
        if both:
            rect(57, top+i*step, 465, top+(i+1)*step, highlight)
        text(105, top+(i+.5)*step, label, 8.1, ink, False, 'right')
    for field, index, n, positive in groups:
        name, year = field.split()
        y = top+index*step
        rect(3, y-.38, 465, y+.38, '#9BB0BD')
        centre = y+n*step/2
        text(5, centre-10.5, name, 8.1, ink, True)
        text(5, centre, year, 8.1, grey)
        text(5, centre+11, f'{positive}/{n}', 8.5, teal, True)
    rect(3, bottom-.33, 465, bottom+.33, '#9BB0BD')

    for j, (x, title) in enumerate([(115, 'A   Fixed centres'), (296, 'B   Updated centres')]):
        text(x, 29, title, 9.3, ink, True)
        ax = fig.add_axes([x/w, 1-bottom/h, 166/w, (bottom-top)/h], facecolor='none')
        ticks = (-50, 0, 50, 100, 150)
        ax.set(xlim=(-75, 180), ylim=(len(data)-.5, -.5), xticks=ticks, yticks=[])
        for side in ax.spines:
            ax.spines[side].set_visible(False)
        for tick in ticks:
            ax.axvline(tick, color=('#688293' if tick == 0 else rule),
                       linewidth=(.85 if tick == 0 else .47), zorder=0)
        for i, (_, shifts, _) in enumerate(data):
            toward, away = shifts[j]
            # Keep both symbols visible if their centres are less than 5 pt apart.
            offset = .16 if abs(toward-away)*166/255 < 5 else 0
            ax.plot([toward, away], [i-offset, i+offset], color='#8399A8', lw=1.0,
                    solid_capstyle='round', zorder=1)
            ax.plot(toward, i-offset, marker='o', ms=5.3, mec='white', mew=.45,
                    mfc=teal, ls='none', zorder=2)
            ax.plot(away, i+offset, marker='s', ms=4.9, mec='white', mew=.45,
                    mfc=rust, ls='none', zorder=2)
            if abs(away) < 3:
                # Label changes whose sign is hard to see within one symbol of zero.
                sign = 1 if away > toward else -1
                ax.annotate(f'{away:+.1f}'.replace('-', '−'), xy=(away, i),
                            xytext=(sign*5.5, 0), textcoords='offset points',
                            ha='left' if sign > 0 else 'right', va='center',
                            fontsize=8, color=rust)
        ax.tick_params(axis='x', labelsize=8.1, pad=2)
    text(288.5, 284, 'Change in mean displayed intensity near 20 min (%)', 8.6, ink, False, 'center')
    output.mkdir(parents=True, exist_ok=True)
    for fmt in ('pdf','png'):
        fig.savefig(output/f'Figure_external.{fmt}', dpi=400,
                    metadata={'CreationDate': None} if fmt == 'pdf' else {})
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=HERE.parent/'independent_evidence')
    parser.add_argument('--output', type=Path, default=HERE)
    opts = parser.parse_args()
    draw(opts.input, opts.output)
