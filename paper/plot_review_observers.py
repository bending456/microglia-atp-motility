"""Reproduce Figure S15 from preparation-level rereadings of the five selected fits."""
import numpy as np
from figures import read, nine, end, doses, doses_axis, x, title, gray
from plot_controls import style, line, cases, pair, fam


def draw():
    observations = read('review_observers')
    baseline = read('refit_speed').query('radius == 40')
    assert len(observations) == 480 and (observations.radius == 40).all()
    sigmas = [0., .05, .10, .20]
    targets = np.array([1.54, 1.22, .97])
    fig, axes = nine(title + ['Full movie'] * 3 + ['Nearest vs siblings'] * 3,
                     h=6.65, bottom=.128, ws=.43, hs=.72)
    for j, motor in enumerate(fam):
        for row, observer in enumerate(('arrival', 'movie')):
            ax = axes[j + row * 3]
            ax.set(xticks=sigmas, xticklabels=['0', '0.05', '0.10', '0.20'],
                   xlim=(-.012, .212), xlabel='Error SD (µm)',
                   ylim=(0, .64), yticks=[0., .2, .4, .6])
            if j == 0:
                ax.set_ylabel(('Arrival' if row == 0 else 'Movie') + ' MAE (µm/min)')
            style(ax)
            ax.axvline(.10, color=gray, ls=':', lw=.7, zorder=1)
            ax.text(.055, .90, 'At 0.10 µm', transform=ax.transAxes,
                    fontsize=7.1, va='center', bbox=dict(facecolor='white', lw=0, pad=.4))
            for i, item in enumerate(pair):
                # Equally weight the eight preparations at each dose, then
                # compute the absolute error of each mean before averaging.
                data = cases(observations, motor, item[0])
                means = (data.pivot(index=['sigma_um', 'dose'], columns='group',
                                    values=observer).loc[:, list(range(245, 253))])
                assert means.shape == (12, 8) and means.notna().all().all()
                avg = means.mean(axis=1).unstack('dose').loc[sigmas, doses]
                mae = np.abs(avg.to_numpy() - targets).mean(axis=1)
                ref = cases(baseline, motor, item[0]).iloc[0]
                np.testing.assert_allclose(mae[0], ref['mae' if row == 0 else 'movie_mae'],
                                           rtol=0, atol=1e-10)
                line(ax, sigmas, mae, item, i)
                # Label the two estimates at the dotted vertical reference
                # because they are often less than a marker width apart.
                ax.text(.055, .79 - i * .11, f'{item[0].capitalize()}  {mae[2]:.3f}',
                        transform=ax.transAxes, color=item[1], fontsize=7.1,
                        ha='left', va='center', bbox=dict(facecolor='white', lw=0, pad=.4))
        ax = axes[j + 6]
        style(ax)
        doses_axis(ax)
        ax.set(yticks=[1, 2, 3, 4], ylim=(.78, 4.24))
        if j == 0:
            ax.set_ylabel('Speed ratio')
        ax.axhline(1, color=gray, lw=.7, ls=':')
        for i, item in enumerate(pair):
            data = cases(observations, motor, item[0])
            original = data[data.sigma_um == 0]
            np.testing.assert_allclose(original.ratio, original.nearest_speed / original.other_speed)
            ratios = original.pivot(index='dose', columns='group', values='ratio').loc[doses]
            assert ratios.shape == (3, 8) and ratios.notna().all().all()
            ax.fill_between(x, ratios.min(axis=1), ratios.max(axis=1),
                            color=item[1], alpha=.15, lw=0)
            line(ax, x, ratios.mean(axis=1), item, i)
    fig.legend(axes[0].lines[-2:], [item[-1] for item in pair], ncol=2,
               loc='lower center', bbox_to_anchor=(.53, .008), fontsize=8,
               handlelength=2.2, columnspacing=1.6)
    end(fig, 'S15')


if __name__ == '__main__':
    draw()
