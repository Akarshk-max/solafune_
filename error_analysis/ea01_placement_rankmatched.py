"""
Un-confounded placement test: does the model RANK the right pixels highest?

The +/-1px tolerance test is confounded by amplitude compression -- if the model
never emits a heavy value anywhere in the tile, no neighbour can match, and the
test reports "not displacement" even when placement is also wrong.

Rank-matching removes the confound entirely. For each tile with k true-heavy
pixels, take the model's OWN top-k pixels by predicted value. Absolute values
never enter. This asks only: are the model's most-confident pixels the ones that
are actually heavy?

  hit rate 1.0  -> placement is perfect; the ONLY problem is the number written
                   in the cell -> amplitude/expert work, downsampling irrelevant
  hit rate low  -> the model does not know which cell is heavy -> resolution and
                   placement work (no-downsampling) is justified

Run:  python error_analysis/ea01_placement_rankmatched.py
"""
import os
import numpy as np

PACK = os.path.join(os.path.dirname(__file__), '..',
                    'v12_model_inspecttion', 'modified', 'viz_pack_v12h.npz')
HEAVY = 5.0


def hdr(t):
    print('\n' + '=' * 78)
    print(t)
    print('=' * 78)


def nearest_dist(true_mask, pred_mask):
    """Mean distance (grid cells) from each true pixel to the nearest pred pixel."""
    ty, tx = np.nonzero(true_mask)
    py, px = np.nonzero(pred_mask)
    if len(ty) == 0 or len(py) == 0:
        return np.nan
    d = np.sqrt((ty[:, None] - py[None, :]) ** 2 + (tx[:, None] - px[None, :]) ** 2)
    return float(d.min(axis=1).mean())


def main():
    z = np.load(PACK, allow_pickle=True)
    y = z['y'].astype(np.float32)
    p = z['rain'].astype(np.float32)
    m = z['m'].astype(bool)
    n_t = y.shape[0]

    for thr in (2.5, 5.0, 10.0):
        hits = tot = 0
        dists, rand_dists = [], []
        n_tiles = 0
        no_det = 0
        for i in range(n_t):
            valid = m[i]
            th = valid & (y[i] >= thr)
            k = int(th.sum())
            if k == 0:
                continue
            n_tiles += 1
            pv = np.where(valid, p[i], -np.inf)
            # model's own top-k pixels -- absolute magnitude never used
            flat = pv.ravel()
            topk = np.argpartition(flat, -k)[-k:]
            pm = np.zeros_like(valid)
            pm.ravel()[topk] = True
            hits += int((th & pm).sum())
            tot += k
            dists.append(nearest_dist(th, pm))
            if not (valid & (p[i] >= thr)).any():
                no_det += 1
            # random baseline: k random valid pixels
            vidx = np.flatnonzero(valid.ravel())
            if len(vidx) >= k:
                rm = np.zeros_like(valid)
                rm.ravel()[np.random.default_rng(i).choice(vidx, k, replace=False)] = True
                rand_dists.append(nearest_dist(th, rm))

        hdr('RANK-MATCHED PLACEMENT @ truth >= %.1f mm/hr' % thr)
        print('tiles with such truth      : %d' % n_tiles)
        print('true pixels                : %s' % f'{tot:,}')
        print('top-k HIT RATE             : %.3f   (1.0 = perfect ranking)' % (hits / tot))
        print('random-guess hit rate      : %.5f  (= k / valid pixels, approx)'
              % (tot / (n_tiles * 41 * 41)))
        print('mean dist true->nearest topk: %.2f grid cells' % np.nanmean(dists))
        print('   same, random pixels      : %.2f grid cells' % np.nanmean(rand_dists))
        print('tiles where model emitted NO pixel >= %.1f (amplitude failure): %d / %d = %.1f%%'
              % (thr, no_det, n_tiles, 100 * no_det / n_tiles))

    hdr('INTERPRETATION')
    print('If hit rate is high and distances ~<1 cell, the model already knows WHICH')
    print('cell is heavy and only writes the wrong number -> the binding constraint is')
    print('the amount expert, and removing downsampling buys little.')
    print('If hit rate is near random, placement is genuinely broken -> resolution work')
    print('is justified.')


if __name__ == '__main__':
    main()
