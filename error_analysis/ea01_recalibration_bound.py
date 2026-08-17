"""
ea01 follow-up — is the amplitude compression a BUG or CORRECT HEDGING?

Conditioning on truth (E[pred | truth]) always looks compressed, even for a
perfect MSE predictor: the MSE-optimal output IS the conditional mean, and a
conditional mean is flatter than the truth by construction. So a flat
mean-pred-per-truth-bin curve does NOT by itself prove a bug.

The decisive test conditions the other way: E[truth | pred]. If the model says
3 and truth averages 3, it is calibrated and the "compression" is irreducible
uncertainty being handled correctly. If it says 3 and truth averages 8, it is
under-calibrated and a monotone post-hoc map recovers RMSE for free.

Also fits an isotonic (monotone) recalibration with a clean train/test split to
bound what the free fix is actually worth on the leaderboard metric.

Run:  python error_analysis/ea01_recalibration_bound.py
"""
import os
import numpy as np

PACK = os.path.join(os.path.dirname(__file__), '..',
                    'v12_model_inspecttion', 'modified', 'viz_pack_v12h.npz')


def hdr(t):
    print('\n' + '=' * 78)
    print(t)
    print('=' * 78)


def main():
    z = np.load(PACK, allow_pickle=True)
    y = z['y'].astype(np.float32)
    p = z['rain'].astype(np.float32)
    m = z['m'].astype(bool)

    yv, pv = y[m], p[m]
    print('valid pixels: %s   baseline RMSE: %.4f' % (f'{yv.size:,}',
                                                      float(np.sqrt(((pv - yv) ** 2).mean()))))

    # ---- reliability: condition on the PREDICTION -------------------------
    hdr('RELIABILITY CURVE  E[truth | pred]   (the decisive calibration test)')
    edges = [0, 0.1, 0.25, 0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, np.inf]
    print('%-14s %12s %12s %12s %10s' % ('pred bin', 'pixels', 'mean pred',
                                         'mean truth', 'truth/pred'))
    print('-' * 78)
    for i in range(len(edges) - 1):
        sel = (pv >= edges[i]) & (pv < edges[i + 1])
        n = int(sel.sum())
        if n < 50:
            continue
        mp, mt = float(pv[sel].mean()), float(yv[sel].mean())
        print('%-14s %12s %12.3f %12.3f %10.3f'
              % ('%.2f-%.2f' % (edges[i], min(edges[i + 1], 99)), f'{n:,}',
                 mp, mt, mt / mp if mp > 0 else np.nan))
    print('-' * 78)
    print('ratio ~1.0 everywhere  -> calibrated; compression is irreducible, LEAVE IT')
    print('ratio >>1 in high bins -> under-calibrated; monotone rescale is free RMSE')

    # ---- isotonic recalibration bound, split-half (honest) ----------------
    hdr('ISOTONIC RECALIBRATION BOUND  (fit on half, evaluate on the other half)')
    rng = np.random.default_rng(0)
    idx = rng.permutation(yv.size)
    a, b = idx[:yv.size // 2], idx[yv.size // 2:]
    try:
        from sklearn.isotonic import IsotonicRegression
        iso = IsotonicRegression(out_of_bounds='clip', increasing=True)
        iso.fit(pv[a], yv[a])
        pb = iso.predict(pv[b])
        base = float(np.sqrt(((pv[b] - yv[b]) ** 2).mean()))
        newr = float(np.sqrt(((pb - yv[b]) ** 2).mean()))
        print('held-out half:  baseline RMSE %.4f  ->  isotonic RMSE %.4f  (%+.2f%%)'
              % (base, newr, 100 * (newr - base) / base))
        print('\nwhat the fitted map does (pred -> recalibrated):')
        for q in [0.5, 1, 2, 3, 5, 8, 12]:
            print('   %6.2f  ->  %7.3f' % (q, float(iso.predict([q])[0])))
    except ImportError:
        print('sklearn unavailable; using binned-mean map as a proxy')
        qs = np.unique(np.quantile(pv[a], np.linspace(0, 1, 200)))
        lut = np.array([yv[a][(pv[a] >= lo) & (pv[a] < hi)].mean() if
                        ((pv[a] >= lo) & (pv[a] < hi)).sum() > 20 else np.nan
                        for lo, hi in zip(qs[:-1], qs[1:])])
        good = ~np.isnan(lut)
        mapped = np.interp(pv[b], qs[:-1][good], lut[good])
        base = float(np.sqrt(((pv[b] - yv[b]) ** 2).mean()))
        newr = float(np.sqrt(((mapped - yv[b]) ** 2).mean()))
        print('held-out half:  baseline RMSE %.4f  ->  binned-mean RMSE %.4f  (%+.2f%%)'
              % (base, newr, 100 * (newr - base) / base))

    # ---- global scalar rescale, for comparison ---------------------------
    hdr('GLOBAL SCALAR RESCALE  (the crudest possible fix)')
    best_s, best_r = 1.0, float(np.sqrt(((pv - yv) ** 2).mean()))
    for s in np.arange(1.0, 3.01, 0.05):
        r = float(np.sqrt(((s * pv - yv) ** 2).mean()))
        if r < best_r:
            best_s, best_r = s, r
    print('optimal global multiplier: %.2f   RMSE %.4f -> %.4f  (%+.2f%%)'
          % (best_s, float(np.sqrt(((pv - yv) ** 2).mean())), best_r,
             100 * (best_r - float(np.sqrt(((pv - yv) ** 2).mean())))
             / float(np.sqrt(((pv - yv) ** 2).mean()))))
    print('\nif the optimal multiplier is ~1.0, the model is already emitting the')
    print('conditional mean and the compression is NOT recoverable by rescaling.')


if __name__ == '__main__':
    main()
