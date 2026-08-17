"""
ea01 offline — error budget computed from the cached v12 inspection pack.

The Kaggle ea01 notebook was never executed past its setup cells, and the
competition data is not present locally, so this recovers the Stage-1 / Stage-2
numbers from `v12_model_inspecttion/modified/viz_pack_v12h.npz`, which already
contains truth, mask, final prediction, both gates and both amount heads.

Scope caveat: this is v12 (mixture), NOT the A->B cascade, and 2618 tiles rather
than the full fold-0 val set of 9904. It answers "where does the squared error
live" and "gate vs expert on true-heavy pixels". It cannot answer the cascade
oracle 2x2 (needs v18 + v15a preds on a shared split).

Run:  python error_analysis/ea01_offline_from_pack.py
"""
import os
import numpy as np

PACK = os.path.join(os.path.dirname(__file__), '..',
                    'v12_model_inspecttion', 'modified', 'viz_pack_v12h.npz')

BINS = [0.0, 0.1, 1.0, 2.5, 5.0, 10.0, 20.0, 50.0, np.inf]
LABELS = ['dry <0.1', '0.1-1', '1-2.5', '2.5-5', '5-10', '10-20', '20-50', '50+']
WET, HEAVY = 0.1, 5.0


def load():
    z = np.load(PACK, allow_pickle=True)
    d = {k: z[k].astype(np.float32) for k in ('y', 'rain', 'p1', 'p2', 'm1', 'm2')}
    d['m'] = z['m'].astype(bool)
    return d


def hdr(t):
    print('\n' + '=' * 78)
    print(t)
    print('=' * 78)


def budget(y, p, valid):
    """Stage 1a: per-truth-bin share of total squared error."""
    hdr('1a. INTENSITY-CONDITIONAL ERROR BUDGET  (share of total squared error)')
    se = (p - y) ** 2
    tot_se = se[valid].sum()
    tot_n = valid.sum()
    print('valid pixels: %s   overall RMSE: %.4f   mean truth: %.4f'
          % (f'{tot_n:,}', np.sqrt(se[valid].mean()), y[valid].mean()))
    print('\n%-10s %10s %8s %12s %8s %10s %10s'
          % ('truth bin', 'pixels', '% pix', 'SE share %', 'RMSE', 'mean pred', 'bias'))
    print('-' * 78)
    rows = []
    for i in range(len(BINS) - 1):
        sel = valid & (y >= BINS[i]) & (y < BINS[i + 1])
        n = int(sel.sum())
        if n == 0:
            continue
        s = float(se[sel].sum())
        rows.append((LABELS[i], n, 100 * n / tot_n, 100 * s / tot_se,
                     float(np.sqrt(se[sel].mean())), float(p[sel].mean()),
                     float((p[sel] - y[sel]).mean())))
        print('%-10s %10s %8.3f %12.2f %8.3f %10.3f %+10.3f' % rows[-1])
    print('-' * 78)
    wet_share = sum(r[3] for r in rows[1:])
    heavy_share = sum(r[3] for r in rows if r[0] in ('5-10', '10-20', '20-50', '50+'))
    print('SE share: dry %.2f%% | all wet %.2f%% | heavy(>=5) %.2f%%'
          % (rows[0][3], wet_share, heavy_share))
    return rows


def buckets(y, p, valid):
    """Stage 1b: which confusion bucket owns the loss."""
    hdr('1b. CONFUSION BUCKETS AT THE WET THRESHOLD (share of total squared error)')
    se = (p - y) ** 2
    tot = se[valid].sum()
    tw, pw = y >= WET, p >= WET
    defs = [('miss        (truth wet, pred dry)', valid & tw & ~pw),
            ('false alarm (truth dry, pred wet)', valid & ~tw & pw),
            ('hit-under   (both wet, pred<truth)', valid & tw & pw & (p < y)),
            ('hit-over    (both wet, pred>truth)', valid & tw & pw & (p >= y)),
            ('correct dry (both dry)', valid & ~tw & ~pw)]
    print('%-36s %10s %10s %10s' % ('bucket', 'pixels', 'SE share %', 'RMSE'))
    print('-' * 78)
    for name, sel in defs:
        n = int(sel.sum())
        if n == 0:
            print('%-36s %10d %10s %10s' % (name, 0, '-', '-'))
            continue
        print('%-36s %10s %10.2f %10.3f'
              % (name, f'{n:,}', 100 * float(se[sel].sum()) / tot,
                 float(np.sqrt(se[sel].mean()))))

    hdr('1b-heavy. SAME, RESTRICTED TO TRUE-HEAVY PIXELS (truth >= 5 mm/hr)')
    th = valid & (y >= HEAVY)
    tot_h = se[th].sum()
    print('true-heavy pixels: %s   they own %.2f%% of ALL squared error'
          % (f'{int(th.sum()):,}', 100 * float(tot_h) / float(tot)))
    for lo, hi, nm in [(0, WET, 'pred dry      (<0.1)'),
                       (WET, HEAVY, 'pred light    (0.1-5)'),
                       (HEAVY, np.inf, 'pred heavy    (>=5)')]:
        sel = th & (p >= lo) & (p < hi)
        n = int(sel.sum())
        if n == 0:
            continue
        print('  %-22s %8s pix  %6.2f%% of heavy SE  RMSE %7.3f  mean pred %6.3f'
              % (nm, f'{n:,}', 100 * float(se[sel].sum()) / float(tot_h),
                 float(np.sqrt(se[sel].mean())), float(p[sel].mean())))


def tolerance(y, p, valid, r=1):
    """Diagnostic B: magnitude error or placement error?

    For each pixel, allow the prediction to be taken from the best-matching
    location within +/- r pixels. If tolerant error collapses, the values were
    right but misplaced (placement-limited). If it barely moves, the values
    themselves were wrong (magnitude-limited).
    """
    hdr('1c. DISPLACEMENT TEST  (exact vs +/-%d-pixel tolerant squared error)' % r)
    n_t, H, W = y.shape
    best = np.full_like(y, np.inf)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            shifted = np.roll(np.roll(p, dy, axis=1), dx, axis=2)
            if dy > 0:
                shifted[:, :dy, :] = np.nan
            elif dy < 0:
                shifted[:, dy:, :] = np.nan
            if dx > 0:
                shifted[:, :, :dx] = np.nan
            elif dx < 0:
                shifted[:, :, dx:] = np.nan
            with np.errstate(invalid='ignore'):
                cand = (shifted - y) ** 2
            np.minimum(best, np.nan_to_num(cand, nan=np.inf), out=best)
    se = (p - y) ** 2
    for nm, sel in [('all valid', valid),
                    ('truth wet  (>=0.1)', valid & (y >= WET)),
                    ('truth heavy(>=5)', valid & (y >= HEAVY)),
                    ('truth >=20', valid & (y >= 20.0))]:
        if sel.sum() == 0:
            continue
        e0 = float(np.sqrt(se[sel].mean()))
        e1 = float(np.sqrt(best[sel].mean()))
        print('%-20s  exact RMSE %8.4f   tolerant RMSE %8.4f   explained by '
              'displacement: %5.1f%%' % (nm, e0, e1, 100 * (1 - (e1 ** 2) / (e0 ** 2))))
    print('\nreading: high %% = errors are misplacement (sharpening/resolution helps).')
    print('         low  %% = errors are magnitude   (amount head / loss is the target).')


def gate_vs_expert(d, valid):
    """Stage 2.3: on true-heavy pixels, does anyone point, and does the expert commit?"""
    hdr('2.3. GATE vs EXPERT ON TRUE-HEAVY PIXELS  (decides which mechanism applies)')
    y, p1, p2, m1, m2 = d['y'], d['p1'], d['p2'], d['m1'], d['m2']
    print('%-16s %9s %8s %8s %8s %8s %9s'
          % ('truth bin', 'pixels', 'p1', 'p2', 'p1*p2', 'm1', 'm2'))
    print('-' * 78)
    for i in range(len(BINS) - 1):
        sel = valid & (y >= BINS[i]) & (y < BINS[i + 1])
        n = int(sel.sum())
        if n == 0:
            continue
        print('%-16s %9s %8.3f %8.3f %8.3f %8.3f %9.3f'
              % (LABELS[i], f'{n:,}', float(p1[sel].mean()), float(p2[sel].mean()),
                 float((p1[sel] * p2[sel]).mean()), float(m1[sel].mean()),
                 float(m2[sel].mean())))
    print('-' * 78)
    print('low p1*p2 + high m2 on heavy rows -> ROUTING/PLACEMENT problem')
    print('high p1*p2 + low  m2 on heavy rows -> EXPERT HEDGING (amount) problem')


def calibration(y, p, valid):
    """Stage 2.4: conditional-mean curve — hedging shows as a flattening curve."""
    hdr('2.4. AMPLITUDE CALIBRATION  (mean prediction per truth bin)')
    print('%-12s %10s %12s %12s %10s' % ('truth bin', 'pixels', 'mean truth',
                                         'mean pred', 'ratio'))
    print('-' * 78)
    for i in range(len(BINS) - 1):
        sel = valid & (y >= BINS[i]) & (y < BINS[i + 1])
        n = int(sel.sum())
        if n == 0:
            continue
        mt, mp = float(y[sel].mean()), float(p[sel].mean())
        print('%-12s %10s %12.3f %12.3f %10.3f'
              % (LABELS[i], f'{n:,}', mt, mp, mp / mt if mt > 0 else np.nan))
    print('-' * 78)
    wet = valid & (y >= WET)
    print('pooled wet: mean truth %.4f  mean pred %.4f  -> global amplitude ratio %.3f'
          % (float(y[wet].mean()), float(p[wet].mean()),
             float(p[wet].mean() / y[wet].mean())))
    qs = [50, 75, 90, 95, 99, 99.9]
    print('\nquantiles over wet pixels (compression is the gap below the diagonal):')
    print('%-10s %12s %12s %8s' % ('q', 'truth', 'pred', 'ratio'))
    for q in qs:
        tq, pq = float(np.percentile(y[wet], q)), float(np.percentile(p[wet], q))
        print('%-10s %12.3f %12.3f %8.3f' % ('p%s' % q, tq, pq,
                                             pq / tq if tq > 0 else np.nan))


def main():
    d = load()
    y, p, valid = d['y'], d['rain'], d['m']
    print('pack: %s' % os.path.normpath(PACK))
    print('tiles: %d   grid: %dx%d   model: v12 mixture (as submitted)'
          % y.shape)
    budget(y, p, valid)
    buckets(y, p, valid)
    tolerance(y, p, valid, r=1)
    gate_vs_expert(d, valid)
    calibration(y, p, valid)


if __name__ == '__main__':
    main()
