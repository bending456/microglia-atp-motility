"""Build a self-contained P2Y12 replay from record.py output and the supplement.

python embed.py extracted_supplement demo_data P2Y12_demo.html
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
import re

TEMPLATE = Path(__file__).with_name('p2y12.template.html')
GROUPS = range(245, 253)
MODES = ('rest', 'half', 'local', 'off')
CONDITIONS = {(10, 60): 'first', (3, 40): 'short', (10, 40): 'cross40', (3, 60): 'cross60'}


def require(test, reason):
    if not test:
        raise ValueError(reason)


def read_results(root):
    cohorts, audits = defaultdict(dict), {}
    for folder in ('runs', 'crossed'):
        path = root / 'manuscript/contact_feedback/revision' / folder
        for name in ('recycling_cells.csv', 'recycling_audit.csv'):
            with (path / name).open(encoding='utf-8-sig', newline='') as stream:
                for row in csv.DictReader(stream):
                    dose, radius = int(row['dose_um']) // 1000, int(row['radius_um'])
                    slug = f"{dose}-{radius}-{row['mode']}"
                    if name == 'recycling_audit.csv':
                        if row['cohort'] == CONDITIONS[(dose, radius)]:
                            require(slug not in audits, f'Duplicate audit for {slug}')
                            audits[slug] = row
                    elif int(row['group']) < 253:
                        key = int(row['group']), int(row['cell'])
                        require(key not in cohorts[slug], f'Duplicate row for {slug} {key}')
                        cohorts[slug][key] = row
    expected = {f'{d}-{r}-{m}' for d, r in CONDITIONS for m in MODES}
    require(set(cohorts) == set(audits) == expected, 'Incomplete conditions or trajectory audits')
    return cohorts, audits


def check_cell(cell, row, projection, bounds, context):
    frames = cell['frames']
    near = cell['near']
    require(len(frames) == 121 and 0 <= near < 6, f'{context} frame count or nearest arm')
    require(near + 1 == int(row['near']) and cell['hit'] == int(row['first_step']),
            f'{context} nearest arm or contact time differs from supplement')
    scale, x, y = projection
    a, b = cell['soma']
    radius = math.hypot(a, b)
    require(abs(radius - int(row['radius_um'])) < 0.001, f'{context} starting distance')
    for k, (arms, area, amount) in enumerate(frames):
        require(len(arms) == 6 and area > 0 and amount > 0, f'{context} invalid frame {k}')
        if k in (20, 120):
            for label, value in zip(('area', 'amount', 'density', 'responsive'),
                                    (area, amount, *arms[near][2:4])):
                saved = float(row[label + str(k // 2)])
                require(abs(value - saved) <= 0.000501, f'{context} {label} at step {k}')
        for v in arms:
            require(len(v) in (4, 6) and v[2] > 0 and 0 <= v[3] <= 1, f'{context} arm state')
            for j in range(0, len(v), 4):
                dx, dy = a - v[j], b - v[j + 1]
                px = x + scale * (dx * a + dy * b) / radius
                py = y + scale * (dx * b - dy * a) / radius
                require(10 <= px <= 450 and 10 <= py <= 268, f'{context} clipped tip at frame {k}')
                bounds[0] = min(bounds[0], px)
                bounds[1] = max(bounds[1], px)
                bounds[2] = min(bounds[2], py)
                bounds[3] = max(bounds[3], py)


def build(root, data, output):
    template = TEMPLATE.read_text(encoding='utf8')
    require(template.count('@@DATA@@') == 1, 'Expected one placeholder')
    projection = tuple(map(float, re.search(r'scale=([\d.]+),X=([\d.]+),Y=([\d.]+)', template).groups()))
    bounds = [460, 0, 278, 0]
    cohorts, audits = read_results(root)
    runs = {}
    for slug, rows in sorted(cohorts.items()):
        require(set(rows) == {(g, c) for g in GROUPS for c in range(1, 9)}, f'{slug} missing cells')
        doc = json.loads((data / f'{slug}.json').read_text(encoding='utf8'))
        require(doc['hash'] == audits[slug]['trajectory_sha256'], f'{slug} trajectory hash mismatch')
        require(len(doc['cells']) == 8, f'{slug} expected eight replays')
        steps = sorted(int(row['first_step']) for row in rows.values())
        require(0 <= steps[0] <= steps[-1] <= 721, f'{slug} invalid first contact')
        require(doc['hits'] == sum(t <= 720 for t in steps), f'{slug} contact count')
        require(doc['held'] == sum(int(row['held60']) for row in rows.values()), f'{slug} lead count')
        mean = sum(min(720, t) for t in steps) / (12 * 64)
        require(abs(doc['groupMean'] - mean) <= 0.00005001, f'{slug} capped mean')
        for i, cell in enumerate(doc['cells'], 1):
            check_cell(cell, rows[245, i], projection, bounds, f'{slug} cell {i}')
        doc['steps'] = steps
        runs[slug] = doc
    for d, r in CONDITIONS:
        prefix = f'{d}-{r}-'
        require(len({audits[prefix + m]['start_sha256'] for m in MODES}) == 1, f'{prefix} unmatched initial states')
    payload = json.dumps(runs, separators=(',', ':'), allow_nan=False).replace('<', r'\u003c')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(template.replace('@@DATA@@', payload), encoding='utf8', newline='\n')
    print(f'Checked {len(runs)} conditions, 64 records and 8 x 121 frames each.')
    print('Tip bounds in 460 x 278 viewBox (left, right, top, bottom):', [round(v, 2) for v in bounds])
    print(f'Wrote {output} ({output.stat().st_size:,} bytes)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('supplement', type=Path)
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    build(args.supplement, args.data, args.output)
