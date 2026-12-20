"""Reproduce Figure S16 from the 60 µm test preparations and equal-travel controls."""
import numpy as np
from figures import read, nine, end, doses, doses_axis, x, title, colors, marks, ink
from plot_controls import style, cases, fam

MOTORS = ('uniform', 'pausing', 'selective')
CUTS = [1, 2, 3, 5]
GROUPS = list(range(245, 253))


def verify(delays, ranks):
    """Check paired contrasts and rank strata against the underlying records."""
    thresholds = read('review_threshold')
    assert len(thresholds) == 5 * 3 * 4 * 8
    for motor, family in zip(MOTORS, fam):
        a = delays[delays.motor == motor].set_index(['group', 'contact_radius']).sort_index()
        cmp = [cases(thresholds, family, mode).pivot(index=['group', 'cut'],
               columns='dose', values='rmst').sort_index() for mode in ('off', 'on')]
        assert cmp[0].index.equals(a.index) and cmp[1].index.equals(a.index)
        np.testing.assert_allclose(a[['delay_1', 'delay_3', 'delay_10']],
                                   (cmp[0] - cmp[1])[doses], rtol=0, atol=2e-8)
    cells = read('review_random_cells')
    assert len(cells) == 3 * 8 * 8 and cells.groupby(['group', 'cell'])['rank'].nunique().max() == 1
    check = cells.groupby(['motor', 'rank']).agg(cells=('cell', 'size'), arrived=('arrived', 'sum'))
    observed = ranks.set_index(['motor', 'rank']).sort_index()
    assert observed.index.equals(check.index)
    np.testing.assert_array_equal(observed[['cells', 'arrived']], check)


def paired(ax, xx, arr, j):
    assert arr.shape == (len(GROUPS), len(xx)) and np.all((arr > 0) & (arr < 35))
    style(ax)
    for row in arr:
        ax.plot(xx, row, color='#99AABB', lw=.72, marker='o', ms=2.3, alpha=.91)
    ax.plot(xx, arr.mean(axis=0), color=colors[j], lw=1.85, marker=marks[j],
            ms=5.1, mec='white', mew=.58)
    ax.set(ylim=(0, 35), yticks=[0, 10, 20, 30])
    if j == 0:
        ax.set_ylabel('Off − on (min)')


def draw():
    delays = read('review_dose_pairs')
    ranks = read('review_random_by_rank')
    verify(delays, ranks)
    fig, axes = nine(title + ['Contact threshold'] * 3 + ['Random priority'] * 3,
                     h=6.5, bottom=.085, ws=.43, hs=.71)
    for j, motor in enumerate(MOTORS):
        d = delays[delays.motor == motor]
        by_dose = d[d.contact_radius == 2].set_index('group').loc[GROUPS]
        ax = axes[j]
        paired(ax, x, by_dose[['delay_1', 'delay_3', 'delay_10']].to_numpy(), j)
        doses_axis(ax)
        ax = axes[j + 3]
        by_cut = d.pivot(index='group', columns='contact_radius', values='delay_10').loc[GROUPS, CUTS]
        paired(ax, CUTS, by_cut.to_numpy(), j)
        ax.set(xticks=CUTS, xlim=(.72, 5.28), xlabel='Contact radius (µm)')
        ax = axes[j + 6]
        style(ax)
        # Score the cell when any of its six tips arrives, including a sibling
        # of the tip that was randomly selected for protection at time zero.
        ranked = ranks[ranks.motor == motor].set_index('rank').loc[range(1, 7)]
        assert ranked.cells.sum() == 64
        height = ranked.arrived / ranked.cells * 100.
        ax.bar(ranked.index, height, width=.67, color=colors[j], alpha=.93)
        for rank, row in ranked.iterrows():
            ax.text(rank, height[rank] + 2.3, f'{row.arrived}/{row.cells}',
                    ha='center', va='bottom', color=ink, fontsize=6.35)
        ax.set(xticks=ranked.index, xlim=(.43, 6.57), xlabel='Initial rank of favoured tip',
               ylim=(0, 115), yticks=[0, 25, 50, 75, 100])
        if j == 0:
            ax.set_ylabel('Cells arriving (%)')
    end(fig, 'S16')


if __name__ == '__main__':
    draw()
