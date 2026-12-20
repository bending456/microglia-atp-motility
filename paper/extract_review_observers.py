"""Re-read the five selected test fits using the Figure S11 and Figure 4 observers.

From the manuscript folder run
    python -B extract_review_observers.py --model /path/to/model
after generating the 60 min refit tracks in the model release. Only NumPy and
the released tools/priority60_tracking.py are needed. No dynamics are run.
The default output is source_data/review_observers.csv. For each condition
and dose, average preparation speeds before evaluating mean absolute error
over the three doses. Average the eight error-free ratios within dose.
"""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE / 'source_data'


def ratio_metrics(xy):
    # Assign the nearest tip anew at the start of each 20 s interval.
    # All eight cells and 30 intervals enter. Tracking continues past contact.
    s = xy[:121:4]
    speed = np.linalg.norm(np.diff(s, axis=0), axis=-1) * 3.
    rank1 = np.linalg.norm(s[:-1], axis=-1).argmin(-1)
    nearest = np.take_along_axis(speed, rank1[..., None], axis=-1)[..., 0]
    others = (speed.sum(-1) - nearest) / 5.
    return dict(nearest_speed=nearest.mean(), other_speed=others.mean(),
                ratio=nearest.mean() / others.mean())


def scores(model, output):
    sys.path.insert(0, str(model / 'tools'))
    import priority60_tracking as tracking
    assert tracking.REPS == 256 and tracking.RULES == ('arrival', 'movie')
    assert tracking.SIGMAS == (0., .05, .10, .20) and tracking.SEED == 772561
    directory = model / 'results' / 'leader_refit' / 'tracks'
    report = {(r['key'], int(r['dose']), int(r['group'])): r
              for r in tracking.read(SOURCE / 'refit_preparations.csv')
              if int(r['radius']) == 40 and r['stage'] == 'test'}
    assert len(report) == 5 * 3 * 8
    rows = []
    for key in sorted({k for k, d, g in report}):
        for dose in tracking.DOSES:
            with np.load(directory / f'{key}_{dose}.npz', allow_pickle=False) as z:
                assert z['key'].item() == key and z['dose'].item() == dose
                assert tuple(z['groups']) == tracking.GROUPS
                radii = list(z['radii'])
                # The archive is ordered by group, then by radius.
                tracks = z['tips'][radii.index(40)::len(radii), :361]
                assert tracks.shape == (8, 361, 8, 6, 2)
            for group, xy in zip(tracking.GROUPS, tracks):
                original = report[key, dose, group]
                # An independent loop supplies the archived-format check fields
                # expected by S11. Also verify both speed observers against the
                # original test table, including the 10 min speed across all tips.
                direct = tracking.direct_check(xy[::4], 2024)
                ref = {tag + '_' + ('pred' if metric == 'path' else metric): direct[i, j]
                       for i, tag in enumerate(tracking.TAGS[2024])
                       for j, metric in enumerate(tracking.METRICS)}
                np.testing.assert_allclose(direct[:, 0],
                    [float(original['v2024_' + rule]) for rule in tracking.RULES],
                    atol=1e-10, rtol=0.)
                rank = ratio_metrics(xy)
                np.testing.assert_allclose((rank['nearest_speed'] + 5 * rank['other_speed']) / 6,
                                           float(original['early']), atol=1e-10, rtol=0.)
                reread = tracking.reobserve(2024, group, dose, xy, ref)
                for i, sigma in enumerate(tracking.SIGMAS):
                    row = dict(key=key, family=original['family'], mode=original['mode'],
                               group=group, dose=dose, radius=40, sigma_um=sigma)
                    for j, rule in enumerate(tracking.RULES):
                        speeds = reread[i, :, j, 0]
                        row[rule] = speeds.mean()
                        row[rule + '_mcse'] = (speeds.std(ddof=1) / np.sqrt(tracking.REPS)
                                               if sigma else 0.)
                    if not sigma:
                        row.update(rank)
                    rows.append(row)
        print(key, 'complete', flush=True)
    assert len(rows) == 480
    with output.open('w', encoding='utf8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print('Verified 120 preparations under both zero-error observers and the all-tip observer.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=HERE.parents[1] / 'model')
    parser.add_argument('--output', type=Path, default=SOURCE / 'review_observers.csv')
    args = parser.parse_args()
    scores(args.model.resolve(), args.output)
