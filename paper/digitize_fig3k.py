# Read the plotted mean curves of the NYC panel (Fig. 3k) back out of the paper's figure.
# Paper: Theophilou & Simsek, "Novel Exploration via Orthogonality", NeurIPS 2025.
#
# Fig. 3 is a raster image in the PDF, so we digitize it:
#   1. calibrate the axes from the gridlines (x ticks 0..120 step 15, y ticks 0..120 step 20);
#   2. mask each series by its colour (chart_utils.color_ls; panel k draws NEO, Q-learning-novelty, SP-novelty in that order);
#   3. find the polyline (one value per epoch on a 1-unit grid) that best explains each mask, by dynamic programming.
#      Pixels hidden by the legend, by legend text, or by a series drawn later count as unknown.
# Epochs whose fitted point lies under the legend or under a later series are flagged as occluded.
#
# python paper/digitize_fig3k.py --pdf ../NEO_paper.pdf     (needs pymupdf; writes analysis/nyc/paper_fig3k.csv + overlay png)
# python paper/digitize_fig3k.py --validate                 (draws our own curves in the paper's style, digitizes them, reports the error)
import os
import io
import csv
import argparse
import numpy as np
from PIL import Image

SERIES = [('neo', (118, 167, 125)), ('qlnov', (102, 120, 173)), ('sp', (198, 113, 113))]  # draw order in panel k
N_EPOCHS = 125                     # 250k steps / 2000
X_TICKS = np.arange(0, 121, 15)
Y_TICKS = np.arange(120, -1, -20)  # top to bottom
PANEL_K = (1200, 1360, 1720, 1880)  # crop box of panel k in the embedded Fig. 3 image (page 8), left, top, right, bottom
GRID_GREY, LEGEND_ALPHA = 176, 0.8  # matplotlib defaults: grid colour #b0b0b0, legend framealpha 0.8
COLOR_TOL, BLEND_TOL, HALF_LW = 45, 7, 1.0
VGRID = np.arange(-10, 121, 1.0)


def fig3_from_pdf(pdf, page=8):
    import pymupdf
    doc = pymupdf.open(pdf)
    xref = doc[page - 1].get_images(full=True)[0][0]
    return Image.open(io.BytesIO(doc.extract_image(xref)['image'])).convert('RGB')


def runs(mask1d, min_len):
    """Centres of runs of True of length >= 1 in a 1-D boolean array whose count passes min_len (already thresholded)."""
    idx = np.where(mask1d)[0]
    if idx.size == 0:
        return []
    groups = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
    return [g.mean() for g in groups if g.size >= min_len]


def calibrate(img, axes=None, legend=None):
    """Frame, axis mapping and legend box of one panel. img: float array HxWx3.
    axes: optional exact mapping (ax_, bx, ay, by) with x_px = ax_ + bx * epoch, y_px = ay + by * value
    (used for validation figures, where we know it); otherwise it is fitted to the gridlines.
    legend: optional exact legend box (left, top, right, bottom) in pixels; otherwise detected."""
    dark = img.sum(2) < 150
    H, W = dark.shape
    fx = np.where(dark.sum(0) > 0.6 * H)[0]
    fy = np.where(dark.sum(1) > 0.6 * W)[0]
    left, right, top, bottom = fx.min(), fx.max(), fy.min(), fy.max()
    if axes is None:
        inner = img[top + 2:bottom - 1, left + 2:right - 1]
        grey = (np.abs(inner - GRID_GREY) <= 6).all(2)
        gx = [c + left + 2 for c in runs(grey.sum(0) > 0.3 * inner.shape[0], 1)]
        gy = [r + top + 2 for r in runs(grey.sum(1) > 0.3 * inner.shape[1], 1)]
        assert len(gx) == len(X_TICKS), f'found {len(gx)} vertical gridlines: {gx}'
        assert len(gy) == len(Y_TICKS), f'found {len(gy)} horizontal gridlines: {gy}'
        bx, ax_ = np.polyfit(X_TICKS, gx, 1)
        by, ay = np.polyfit(Y_TICKS, gy, 1)
        res = max(np.abs(np.polyval([bx, ax_], X_TICKS) - gx).max(), np.abs(np.polyval([by, ay], Y_TICKS) - gy).max())
    else:
        ax_, bx, ay, by = axes
        gx, gy, res = list(ax_ + bx * X_TICKS), list(ay + by * Y_TICKS), float('nan')
    # The legend face is drawn at 80 % opacity on top of everything, so gridlines (176) turn into
    # 0.8 * 255 + 0.2 * 176 = 239 inside it. The extent of those "dimmed" gridline pixels gives the legend box.
    dim_grid = LEGEND_ALPHA * 255 + (1 - LEGEND_ALPHA) * GRID_GREY
    is_dim = (np.abs(img - dim_grid) <= 3).all(2)
    ly = [r for c in gx for r in np.where(is_dim[:, int(round(c))])[0] if top < r < bottom]
    lx = [c for r in gy for c in np.where(is_dim[int(round(r)), :])[0] if left < c < right]
    if legend is None:
        legend = (int(min(lx)) - 3, int(min(ly)) - 3, int(max(lx)) + 3, int(max(ly)) + 3) if lx and ly else None
    return dict(frame=(left, top, right, bottom), x=(ax_, bx), y=(ay, by), grid_residual_px=float(res), legend=legend)


def masks(img, cal):
    """Per-series observed mask and unknown mask."""
    H, W, _ = img.shape
    obs, out = {}, {}
    lg = cal['legend']
    in_legend = np.zeros((H, W), bool)
    if lg:
        in_legend[lg[1]:lg[3] + 1, lg[0]:lg[2] + 1] = True
    for name, c in SERIES:
        full = np.sqrt(((img - np.array(c)) ** 2).sum(2)) < COLOR_TOL
        blend = np.sqrt(((img - (1 - LEGEND_ALPHA) * np.array(c) - LEGEND_ALPHA * 255) ** 2).sum(2)) < BLEND_TOL
        obs[name] = np.where(in_legend, blend, full)
    unknown_legend = np.zeros((H, W), bool)
    if lg:
        # legend handles (full-colour sample lines) and legend text hide whatever is underneath
        handle = np.zeros((H, W), bool)
        handle[lg[1]:lg[3] + 1, lg[0]:lg[0] + int(0.22 * (lg[2] - lg[0]))] = True
        text = in_legend & (img.sum(2) < 600)
        unknown_legend = handle | text
        for name in obs:
            obs[name] &= ~unknown_legend
    frame = np.zeros((H, W), bool)
    l, t, r, b = cal['frame']
    frame[t + 2:b - 1, l + 2:r - 1] = True
    for i, (name, _) in enumerate(SERIES):
        later = np.zeros((H, W), bool)
        for later_name, _ in SERIES[i + 1:]:
            later |= obs[later_name]
        # dilate later series by 1 px: their antialiased edges also hide this series
        later = later | np.roll(later, 1, 0) | np.roll(later, -1, 0) | np.roll(later, 1, 1) | np.roll(later, -1, 1)
        out[name] = (later | unknown_legend | ~frame) & ~obs[name]
        obs[name] &= frame
    return obs, out


def fit_series(obs, unk, cal, n=N_EPOCHS, vgrid=VGRID):
    ax_, bx = cal['x']
    ay, by = cal['y']
    H, W = obs.shape
    hit_cs = np.vstack([np.zeros((1, W)), np.cumsum(obs, 0)])
    free_cs = np.vstack([np.zeros((1, W)), np.cumsum(~obs & ~unk, 0)])
    V = len(vgrid)
    va, vb = vgrid[:, None], vgrid[None, :]

    def col_cost(c, v0, v1):
        y0, y1 = ay + by * v0, ay + by * v1
        lo = np.clip(np.floor(np.minimum(y0, y1) - HALF_LW).astype(int), 0, H - 1)
        hi = np.clip(np.ceil(np.maximum(y0, y1) + HALF_LW).astype(int), 0, H - 1)
        return (free_cs[hi + 1, c] - free_cs[lo, c]) - (hit_cs[hi + 1, c] - hit_cs[lo, c])

    D = np.zeros(V)
    back = []
    for j in range(n - 1):
        xa, xb = ax_ + bx * j, ax_ + bx * (j + 1)
        C = np.zeros((V, V))
        for c in range(int(np.ceil(xa)), int(np.ceil(xb))):
            t0 = np.clip((c - 0.5 - xa) / (xb - xa), 0, 1)
            t1 = np.clip((c + 0.5 - xa) / (xb - xa), 0, 1)
            C += col_cost(c, va + (vb - va) * t0, va + (vb - va) * t1)
        tot = D[:, None] + C
        back.append(tot.argmin(0))
        D = tot.min(0)
    c_last = int(np.ceil(ax_ + bx * (n - 1)))
    D = D + col_cost(c_last, vgrid, vgrid)
    path = [int(D.argmin())]
    for bp in reversed(back):
        path.append(int(bp[path[-1]]))
    vals = vgrid[np.array(path[::-1])]
    # occluded: the fitted vertex pixel itself is unknown (legend, legend text, or a later series)
    occ = []
    for j, v in enumerate(vals):
        x, y = int(round(ax_ + bx * j)), int(round(ay + by * v))
        occ.append(bool(unk[max(y - 1, 0):y + 2, x].all()) and not obs[max(y - 1, 0):y + 2, x].any())
    return vals, np.array(occ)


def digitize(img, axes=None, legend=None):
    img = np.asarray(img, float)
    cal = calibrate(img, axes, legend)
    obs, unk = masks(img, cal)
    out = {}
    for name, _ in SERIES:
        out[name] = fit_series(obs[name], unk[name], cal)
    return cal, out


def overlay(img, cal, out, path):
    from matplotlib import pyplot as plt
    ax_, bx = cal['x']
    ay, by = cal['y']
    fig, ax = plt.subplots(figsize=(7, 7), dpi=130)
    ax.imshow(np.asarray(img).astype(np.uint8))
    e = np.arange(N_EPOCHS)
    for (name, c) in SERIES:
        v, occ = out[name]
        ax.plot(ax_ + bx * e, ay + by * v, color='k', lw=0.6)
        ax.scatter((ax_ + bx * e)[occ], (ay + by * v)[occ], s=6, color='magenta', zorder=5)
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def render_like_paper(curves, labels, path, band=None):
    """Draw curves (dict name -> [n_epochs]) with panel k's geometry: 6x6 in at 100 dpi, default margins, grid, legend lower left."""
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    matplotlib.rcParams['text.usetex'] = False  # chart_utils switches LaTeX on; the font size (14) is kept
    fig, ax = plt.subplots(figsize=(6, 6), dpi=100)
    x = np.arange(N_EPOCHS)
    for (name, c), m in zip(SERIES, ['o', 's', 'D']):
        col = np.array(c) / 255
        if band is not None:
            ax.fill_between(x, curves[name] - band[name], curves[name] + band[name], facecolor=col, edgecolor=col, alpha=0.15)
        ax.plot(x, curves[name], color=col, marker=m, markevery=8, label=labels[name])
    ax.set_xlim(-6.2, 130.2)
    ax.set_ylim(-16.5, 124.8)
    ax.set_xticks(X_TICKS)
    ax.set_yticks(Y_TICKS[::-1])
    ax.grid(True)
    leg = ax.legend(loc='lower left')
    fig.savefig(path, dpi=100)
    H = fig.canvas.get_width_height()[1]
    lb = leg.get_window_extent()
    legend = (int(lb.x0) - 1, int(H - lb.y1) - 1, int(lb.x1) + 1, int(H - lb.y0) + 1)
    (x0, y0), (x1, _), (_, y1) = ax.transData.transform([(0, 0), (120, 0), (0, 120)])
    plt.close(fig)
    # image rows run downwards; pixel centres sit at +0.5 in matplotlib display coordinates
    axes = (x0 - 0.5, (x1 - x0) / 120, H - y0 - 0.5, -(y1 - y0) / 120)
    return Image.open(path).convert('RGB'), axes, legend


def validate(results_dir, out_dir):
    """Digitize figures drawn from our own runs (known truth) in the paper's style; report the per-epoch error."""
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from analyze_nyc import load
    import chart_utils
    runs_ = load(results_dir, 'nyc')
    labels = {'neo': 'NEO', 'qlnov': 'Qlearning-novelty', 'sp': 'SP-novelty(most-novel)'}
    cases = {
        # (A) the real three methods, 10 seeds: flat baselines at 0 sit under the legend, like the paper's
        'A_ours_seeds0-9': {'neo': ('neo', range(10)), 'qlnov': ('qlnov', range(10)), 'sp': ('sp', range(10))},
        # (B) harder case: three moving curves that cross and overlap (NEO, NEO-1, NEO with other seeds), 20 seeds
        'B_crossing_curves': {'neo': ('neo', range(20)), 'qlnov': ('neo1', range(20)), 'sp': ('neo', range(10, 20))},
    }
    report = []
    for case, spec in cases.items():
        truth, band = {}, {}
        for name, (m, seeds) in spec.items():
            data = [list(runs_[m][s]['eval_returns']) for s in seeds]
            truth[name] = np.array(chart_utils.average_data([data])[0], float)
            band[name] = np.array(chart_utils.compute_conf_intervals([data])[0], float)
        img, axes, legend = render_like_paper(truth, labels, os.path.join(out_dir, f'validate_{case}.png'), band=band)
        cal, out = digitize(img, axes, legend)
        overlay(np.asarray(img, float), cal, out, os.path.join(out_dir, f'validate_{case}_overlay.png'))
        for name in truth:
            v, occ = out[name]
            err = np.abs(v - truth[name])
            vis = ~occ
            report.append((case, name, int(vis.sum()), float((err[vis] <= 1).mean()), float(err[vis].max()) if vis.any() else np.nan,
                           int(occ.sum()), float(err[occ].max()) if occ.any() else np.nan))
    print('case | series | visible epochs | share within 1 unit | max error (visible) | occluded epochs | max error (occluded)')
    for r in report:
        print(' | '.join(str(round(x, 3)) if isinstance(x, float) else str(x) for x in r))
    return report


def band_check(img, cal):
    """Measure the shaded band in two places where the per-run data are simple, and compare with candidate band rules.

    chart_utils.compute_conf_intervals computes the band at epoch j from each run's running mean of the eval return
    up to j (not from the per-epoch return), and the half-width is 1.96 * std / sqrt(n) unless TWO_SIGMA is set
    (then 2 * std). Where a curve sits at 10 because one run out of n solves at every epoch, the running means
    are about [100, 0, ..., 0], so std is about 30 whatever n is."""
    ax_, bx = cal['x']
    ay, by = cal['y']
    H = img.shape[0]
    val = lambda y: (y - ay) / by
    tinted = lambda p: not (p >= 252).all() and not (np.abs(p - GRID_GREY) <= 6).all()

    def edge(epoch, from_value, step):
        x = int(round(ax_ + bx * epoch))
        y = int(round(ay + by * from_value))
        while 0 < y < H - 1 and (tinted(img[y + step, x]) or (np.abs(img[y + step, x] - GRID_GREY) <= 6).all()):
            y += step
        return val(y)

    top = np.median([edge(e, 20, -1) for e in range(3, 21)])        # all three curves at ~10, above the legend
    bottom = np.median([edge(e, 0, +1) for e in range(80, 121)])    # SP-novelty at 10, right of the legend
    sd = 30.0
    print('\nBand check (half-width around a curve at 10):')
    print(f'  measured: epochs 3-20 top edge at {top:.1f} -> half-width {top - 10:.1f};  '
          f'SP epochs 80-120 bottom edge at {bottom:.1f} -> half-width {10 - bottom:.1f}')
    for rule, hw in [('2 sigma (paper text)', 2 * sd), ('1.96 SE, n = 20', 1.96 * sd / np.sqrt(20)),
                     ('1.96 SE, n = 10 (chart_utils default)', 1.96 * sd / np.sqrt(10))]:
        print(f'  predicted half-width, {rule}: {hw:.1f}')
    return top - 10, 10 - bottom


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--pdf')
    p.add_argument('--validate', action='store_true')
    p.add_argument('--results', default=os.path.join('results', 'nyc'))
    p.add_argument('--out', default=os.path.join('analysis', 'nyc'))
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.validate:
        validate(a.results, a.out)
    if a.pdf:
        L, T, R, B = PANEL_K
        img = np.asarray(fig3_from_pdf(a.pdf), float)[T:B, L:R]
        cal, out = digitize(img)
        print('calibration:', {k: v for k, v in cal.items()})
        hw_early, hw_sp = band_check(img, cal)
        ax_, bx = cal['x']
        meta = dict(source=os.path.basename(a.pdf) + ', page 8, Fig. 3 panel k', crop_box=PANEL_K,
                    x_px_per_epoch=bx, y_px_per_unit=-cal['y'][1], gridline_fit_residual_px=cal['grid_residual_px'],
                    legend_box_px=cal['legend'],
                    legend_epochs=[max(0, (cal['legend'][0] - ax_) / bx), (cal['legend'][2] - ax_) / bx],
                    legend_top_value=(cal['legend'][1] - cal['y'][0]) / cal['y'][1],
                    band_half_width_measured=dict(all_three_epochs_3_20=hw_early, sp_epochs_80_120=hw_sp))
        import json
        with open(os.path.join(a.out, 'paper_fig3k_meta.json'), 'w') as f:
            json.dump(meta, f, indent=1, default=float)
        overlay(img, cal, out, os.path.join(a.out, 'paper_fig3k_digitized_overlay.png'))
        with open(os.path.join(a.out, 'paper_fig3k.csv'), 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['epoch'] + [x for n, _ in SERIES for x in (n, n + '_occluded')])
            for j in range(N_EPOCHS):
                w.writerow([j] + [x for n, _ in SERIES for x in (f'{out[n][0][j]:.0f}', int(out[n][1][j]))])
        for n, _ in SERIES:
            v, occ = out[n]
            print(n, 'occluded epochs:', int(occ.sum()), ' values:', ' '.join(f'{x:.0f}' + ('*' if o else '') for x, o in zip(v, occ)))
