# =============================================================================
# recover_baseline_diag.py  --  score a saved focal-OFF v4 checkpoint on its
# held-out fold and print the rung-1/rung-3 diagnostic ladder. NO RETRAINING.
#
# Leak-free: the checkpoint trained on folds 1-4 and was validated on fold 0;
# the split is deterministic (seed/n_folds/assign_folds unchanged), and the
# BAND_STATS_V4.json normalizer was built from folds 1-4 only. It reads fold-0's
# validation images from the untouched train_dir.
#
# KAGGLE USAGE:
#   1) attach the competition data (so train_dir auto-resolves, as in the notebook)
#   2) attach the folder with v4_f0_best.pth + BAND_STATS_V4.json (the V4_OUTPUTS)
#   3) set V4_OUT below if auto-find misses it, and NORM to how v4 was trained
#   4) run:  python recover_baseline_diag.py    (or paste into one Kaggle cell)
# =============================================================================

# ---- recovery knobs (edit these) -------------------------------------------
BASE_FOLD  = 0                      # the fold the checkpoint was validated on
CKPT_NAME  = "v4_f0_best.pth"
STATS_NAME = "BAND_STATS_V4.json"
V4_OUT     = None                   # e.g. "/kaggle/input/v4-outputs"; None = auto via _find_file
NORM       = "rankgauss"            # MUST match how v4 was trained (default rankgauss)
# ----------------------------------------------------------------------------
import os, ast, glob, json, math, random, zipfile, warnings, hashlib
import numpy as np, pandas as pd, rasterio
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from scipy.special import ndtri
from tqdm.auto import tqdm
warnings.filterwarnings("ignore")

KAGGLE    = os.path.exists("/kaggle/input")
LOCAL_DIR = r"D:\flash_floods"

def _find_data_dirs():
    """Find dirs containing a 'himawari' subfolder at ANY depth.
    Prunes the huge image folders so the walk stays fast."""
    roots = sorted(glob.glob("/kaggle/input/*")) if KAGGLE else [LOCAL_DIR]
    SKIP = {"himawari", "goes", "meteosat", "gpm_imerg"}
    cands = []
    for root in roots:
        for dirpath, dirnames, _ in os.walk(root):
            if "himawari" in dirnames:
                cands.append(dirpath)
                dirnames[:] = []          # found it -- stop descending here
            else:
                dirnames[:] = [d for d in dirnames if d not in SKIP]
    train = next((d for d in cands
                  if os.path.isdir(os.path.join(d, "gpm_imerg"))), None)
    evald = next((d for d in cands
                  if d != train
                  and not (train and d.startswith(train + os.sep))), None)
    return train, evald

def _find_file(name):
    pats = (["/kaggle/input/*/" + name,
             "/kaggle/input/*/*/" + name,
             "/kaggle/input/*/*/*/" + name]
            if KAGGLE else [os.path.join(LOCAL_DIR, name), name])
    for p in pats:
        hits = sorted(glob.glob(p))
        if hits:
            return hits[0]
    return None

_train_dir, _eval_dir = _find_data_dirs()

class CFG:
    # --- paths: auto-resolved, override here if the prints below look wrong ---
    train_dir = _train_dir
    eval_dir  = _eval_dir
    train_csv = _find_file("train_dataset.csv")
    eval_csv  = _find_file("evaluation_target.csv")
    # --- cross-validation ---
    n_folds     = 5
    train_folds = [0, 1, 2, 3, 4]   # run a subset while experimenting, e.g. [0]
    # --- data / normalization ---
    img_size  = 96      # internal grid (divisible by 8)
    tgt_size  = 41      # target grid (fixed by the competition)
    in_ch     = 19      # 6 channels x 3 frames + 1 temporal diff
    norm         = "rankgauss"   # "rankgauss" | "robust" (v3 baseline) | "robust_soft"
    stats_stride = 23   # pixel subsampling for the per-fold stats pass
    # --- model ---
    base_ch = 32
    dropout = 0.1
    use_attention = True   # global self-attention on the 12x12 bottleneck
    attn_depth    = 2
    attn_heads    = 4
    # --- loss ---
    w_bce   = 0.3      # weight of the wet/dry mask term
    drizzle = 0.05     # mm/hr; re-fit on pooled OOF predictions in section 9
    # --- training ---
    batch_size    = 50
    epochs        = 50
    warmup_epochs = 10
    lr            = 1e-3
    min_lr        = 1e-6
    weight_decay  = 1e-4
    grad_clip     = 1.0
    patience      = 7
    min_delta     = 1e-4
    seed          = 42
    num_workers   = 2 if KAGGLE else 0
    use_amp       = True
    # --- switches ---
    run_sanity = True
    run_eval   = True   # ensemble inference on the eval files + submission.zip

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CFG.use_amp = CFG.use_amp and DEVICE.type == "cuda"

def set_seed(s):
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)

set_seed(CFG.seed)
print("device   :", DEVICE, "| KAGGLE:", KAGGLE, "| amp:", CFG.use_amp)
print("train_dir:", CFG.train_dir)
print("eval_dir :", CFG.eval_dir)
print("train_csv:", CFG.train_csv)
print("eval_csv :", CFG.eval_csv)
print("norm     :", CFG.norm, "| folds:", CFG.train_folds)
assert CFG.train_dir and CFG.train_csv, \
    "could not resolve data paths -- set them manually in CFG above"

SAT2IDX = {"himawari": 0, "goes": 1, "meteosat": 2}

# 0-indexed positions of each wavelength in the tif stack:
#              [window10.5, split12.3, wv7.3, midIR3.9, ir8.5]
RAW_BANDS = {
    "himawari": [12, 14, 9, 6, 10],
    "goes":     [12, 14, 9, 6, 10],
    "meteosat": [13, 14, 10, 8, 11],   # different! this is the bug fix
}
CH_NAMES = ["window", "split", "wv73", "midir39", "sw_ratio", "ir85_diff"]
STAT_NAMES = CH_NAMES + ["tdiff"]

def engineered(raw):
    """raw: (5, H, W) float32 at native resolution -> (6, H, W) channels."""
    window, split, wv, midir, ir85 = raw
    sw_ratio  = split / (window + 1.0)
    ir85_diff = ir85 - window
    return np.stack([window, split, wv, midir, sw_ratio, ir85_diff], 0)

def read_raw_bands(path, sat):
    """Read the 5 wavelength-mapped bands. Returns (5,H,W) or None if unusable."""
    try:
        with rasterio.open(path) as src:
            idxs = RAW_BANDS[sat]
            if src.count < max(idxs) + 1:
                return None
            arr = src.read([i + 1 for i in idxs]).astype(np.float32)
    except Exception:
        return None
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if arr.std() < 1e-6:      # corrupt all-constant frame -> treat as missing
        return None
    return arr

df = pd.read_csv(CFG.train_csv)

def n_frames(s):
    try:
        return len(ast.literal_eval(s))
    except Exception:
        return 0

before = len(df)
df = df[df.last_30_minutes_observation_filename.map(n_frames) > 0]
df = df.reset_index(drop=True)
print(f"dropped {before - len(df)} zero-frame rows -> {len(df)} rows")

def assign_folds(df, k, seed):
    """Greedy satellite-balanced grouping: whole locations per fold, each fold
    gets a roughly equal share of every satellite's rows."""
    locs = (df.groupby("name_location")
              .agg(sat=("satellite_target", "first"),
                   n=("name_location", "size"))
              .reset_index()
              .sample(frac=1, random_state=seed)                # shuffle ties
              .sort_values("n", ascending=False, kind="stable"))
    sat_rows = {(f, s): 0 for f in range(k) for s in SAT2IDX}
    tot_rows = [0] * k
    fold_of = {}
    for r in locs.itertuples():
        f = min(range(k), key=lambda f: (sat_rows[(f, r.sat)], tot_rows[f]))
        fold_of[r.name_location] = f
        sat_rows[(f, r.sat)] += r.n
        tot_rows[f] += r.n
    return fold_of

df["fold"] = df.name_location.map(assign_folds(df, CFG.n_folds, CFG.seed))

comp = df.pivot_table(index="fold", columns="satellite_target",
                      values="name_location", aggfunc="size", fill_value=0)
comp["rows"] = comp.sum(1)
comp["locations"] = df.groupby("fold").name_location.nunique()
print(comp)
assert (df.pivot_table(index="fold", columns="satellite_target",
                       aggfunc="size", fill_value=0) > 0).all().all(), \
    "a fold has zero rows for some satellite -- check the location/satellite map"

# (lo, hi, nbins) per channel; raw channels are integer uint8 counts, so
# integer-centered bins make the histogram quantiles exact
HIST_SPECS = [(-0.5, 255.5, 256)] * 4 + [
    (0.0, 5.0, 5000),        # sw_ratio ~ split/(window+1), bulk near 1.0
    (-255.5, 255.5, 511),    # ir85_diff
    (-255.5, 255.5, 511),    # tdiff
]
EDGES = [np.linspace(lo, hi, nb + 1) for lo, hi, nb in HIST_SPECS]
MIDS  = [(e[:-1] + e[1:]) / 2.0 for e in EDGES]

def hist_median_iqr(counts, edges):
    c = np.cumsum(counts)
    total = c[-1]
    assert total > 0, "empty histogram"
    mids = (edges[:-1] + edges[1:]) / 2.0
    q25, q50, q75 = (float(mids[min(np.searchsorted(c, q * total), len(mids) - 1)])
                     for q in (0.25, 0.50, 0.75))
    return q50, max(q75 - q25, 1e-3), int(total)

def validate_stats(stats):
    """Refuse stats that look like failed reads (the v2 degenerate mode)."""
    for sat, d in stats.items():
        med, iqr = d["med"], d["iqr"]
        for j in range(4):                       # window, split, wv73, midir39
            assert 20.0 < med[j] < 250.0, (
                f"{sat}/{STAT_NAMES[j]}: median {med[j]:.2f} outside uint8 bulk range")
            assert iqr[j] > 1.0, (
                f"{sat}/{STAT_NAMES[j]}: IQR {iqr[j]:.4f} at/near floor -> reads failed?")
        assert 0.3 < med[4] < 2.0,    f"{sat}/sw_ratio: median {med[4]:.3f} implausible"
        assert -40.0 < med[5] < 40.0, f"{sat}/ir85_diff: median {med[5]:.2f} implausible"
        assert -40.0 < med[6] < 40.0, f"{sat}/tdiff: median {med[6]:.2f} implausible"
        for j in range(7):
            assert d["hists"][j].sum() > 0, f"{sat}/{STAT_NAMES[j]}: empty histogram"
    print("stats validation passed:",
          {s: [round(float(m), 2) for m in d["med"][:4]] for s, d in stats.items()})

def stats_tag(trn_df):
    """Cache key = hash of the train-location set (+ stride). A different
    split can never silently load another fold's stats."""
    key = ",".join(sorted(trn_df.name_location.unique()))
    key += f"|stride={CFG.stats_stride}"
    return hashlib.md5(key.encode()).hexdigest()[:10]

def compute_stats(trn_df, train_dir):
    tag = stats_tag(trn_df)
    fname = f"band_stats_v4_{tag}.json"
    cached = _find_file(fname) or (fname if os.path.exists(fname) else None)
    if cached:
        with open(cached) as f:
            raw = json.load(f)
        stats = {k: {"med":   np.array(v["med"], np.float32),
                     "iqr":   np.array(v["iqr"], np.float32),
                     "hists": [np.array(h, np.int64) for h in v["hists"]]}
                 for k, v in raw.items()}
        validate_stats(stats)                    # cached files get no free pass
        print(f"stats loaded from cache: {cached}")
        return stats

    stats = {}
    for sat in RAW_BANDS:
        rows = trn_df[trn_df.satellite_target == sat]
        hists = [np.zeros(nb, np.int64) for _, _, nb in HIST_SPECS]
        n_ok = n_fail = 0
        for s in tqdm(rows.last_30_minutes_observation_filename,
                      desc=f"stats[{tag}] {sat}"):
            try:
                fns = ast.literal_eval(s)
            except Exception:
                continue
            frames = []
            for fn in fns[:3]:
                r = read_raw_bands(os.path.join(train_dir, sat, fn), sat)
                if r is None:
                    n_fail += 1
                    continue
                n_ok += 1
                frames.append(r)
                ch6 = engineered(r)
                for j in range(6):
                    h, _ = np.histogram(ch6[j].ravel()[::CFG.stats_stride],
                                        bins=EDGES[j])
                    hists[j] += h
            if len(frames) > 1:
                td = (frames[-1][0] - frames[0][0]).ravel()[::CFG.stats_stride]
                h, _ = np.histogram(td, bins=EDGES[6])
                hists[6] += h
        assert n_ok > 0, f"{sat}: zero readable files -- wrong train_dir?"
        assert n_fail / (n_ok + n_fail) < 0.10, (
            f"{sat}: {n_fail} of {n_ok + n_fail} reads failed -- data incomplete?")
        med, iqr = [], []
        for j in range(7):
            m, q, n = hist_median_iqr(hists[j], EDGES[j])
            med.append(m); iqr.append(q)
            print(f"  {sat}/{STAT_NAMES[j]:9s}: n={n:>11,} med={m:8.3f} iqr={q:8.3f}")
        stats[sat] = {"med": np.array(med, np.float32),
                      "iqr": np.array(iqr, np.float32), "hists": hists}

    validate_stats(stats)
    with open(fname, "w") as f:
        json.dump({k: {"med": v["med"].tolist(), "iqr": v["iqr"].tolist(),
                       "hists": [h.tolist() for h in v["hists"]]}
                   for k, v in stats.items()}, f)
    print(f"stats written to {fname} -- add it to your Kaggle assets dataset")
    return stats

CDF_EPS = 1e-4   # bounds rankgauss output to ~+-3.72, smoothly

class Normalizer:
    """One code path for the three schemes; see the markdown above."""
    def __init__(self, stats, scheme):
        assert scheme in ("robust", "robust_soft", "rankgauss"), scheme
        self.scheme = scheme
        self.stats = stats
        if scheme == "rankgauss":
            self.luts = {}
            for sat, d in stats.items():
                luts = []
                for j in range(7):
                    c = np.cumsum(d["hists"][j]).astype(np.float64)
                    cdf = np.clip(c / max(c[-1], 1.0), CDF_EPS, 1 - CDF_EPS)
                    luts.append(ndtri(cdf).astype(np.float32))
                self.luts[sat] = luts

    def bound(self):
        return {"robust": 5.0, "robust_soft": 8.0,
                "rankgauss": float(ndtri(1 - CDF_EPS))}[self.scheme]

    def apply(self, sat, arr, j):
        """arr: numpy array of channel-j values -> normalized float32."""
        if self.scheme == "rankgauss":
            return np.interp(arr, MIDS[j], self.luts[sat][j]).astype(np.float32)
        d = self.stats[sat]
        z = (arr - d["med"][j]) / d["iqr"][j]
        if self.scheme == "robust_soft":
            return (8.0 * np.tanh(z / 8.0)).astype(np.float32)
        return np.clip(z, -5, 5).astype(np.float32)

    def apply6(self, sat, ch6):
        return np.stack([self.apply(sat, ch6[j], j) for j in range(6)], 0)

def resize(a, size):
    """(C,H,W) numpy -> (C,size,size) torch, bilinear, full frame (never crop)."""
    t = torch.from_numpy(np.ascontiguousarray(a))
    t = F.interpolate(t.unsqueeze(0), size=(size, size),
                      mode="bilinear", align_corners=False)
    return t.squeeze(0)

class RainDataset(Dataset):
    def __init__(self, df, base_dir, normalizer, train=False, has_target=True):
        self.df = df.reset_index(drop=True)
        self.base = base_dir
        self.norm = normalizer
        self.train = train
        self.has_target = has_target

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        sat = row.satellite_target

        try:
            fns = ast.literal_eval(row.last_30_minutes_observation_filename)
        except Exception:
            fns = []
        frames = []
        for fn in fns[:3]:
            r = read_raw_bands(os.path.join(self.base, sat, fn), sat)
            if r is not None:
                frames.append(r)

        if not frames:                       # eval has a few input-less rows
            x = torch.zeros(CFG.in_ch, CFG.img_size, CFG.img_size)
        else:
            while len(frames) < 3:           # pad by repeating the last frame
                frames.append(frames[-1].copy())
            chans = []
            for raw in frames:
                ch6 = self.norm.apply6(sat, engineered(raw))
                chans.append(resize(ch6, CFG.img_size))
            tdiff = self.norm.apply(sat, frames[-1][0] - frames[0][0], 6)
            chans.append(resize(tdiff[None], CFG.img_size))
            # run-2 extension point: cloud-drift (optical flow between frame 0
            # and frame 2) channels get appended here; bump CFG.in_ch to match.
            x = torch.cat(chans, 0)          # (19, 96, 96)

        if self.has_target:
            with rasterio.open(os.path.join(self.base, "gpm_imerg",
                                            row.gpm_imerg_filename)) as src:
                y = src.read(1).astype(np.float32)
            mask = (np.isfinite(y) & (np.nan_to_num(y) >= 0)).astype(np.float32)
            y = np.clip(np.nan_to_num(y), 0.0, None)
            y = torch.from_numpy(y).unsqueeze(0)
            mask = torch.from_numpy(mask).unsqueeze(0)
        else:
            y = torch.zeros(1, CFG.tgt_size, CFG.tgt_size)
            mask = torch.ones_like(y)

        if self.train:                       # flips/rotations, applied together
            if random.random() < 0.5:
                x = torch.flip(x, [2]); y = torch.flip(y, [2]); mask = torch.flip(mask, [2])
            if random.random() < 0.5:
                x = torch.flip(x, [1]); y = torch.flip(y, [1]); mask = torch.flip(mask, [1])
            k = random.randint(0, 3)
            if k:
                x = torch.rot90(x, k, [1, 2]); y = torch.rot90(y, k, [1, 2])
                mask = torch.rot90(mask, k, [1, 2])

        return (x.contiguous(), y.contiguous(), mask.contiguous(),
                torch.tensor(SAT2IDX[sat]), row.gpm_imerg_filename)

class ConvBlock(nn.Module):
    def __init__(self, cin, cout, p=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout),
            nn.GELU(), nn.Dropout2d(p),
            nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout),
            nn.GELU())
    def forward(self, x):
        return self.net(x)

class AttnBlock(nn.Module):
    """Pre-norm transformer block over a token sequence (B, N, D)."""
    def __init__(self, dim, heads, p=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn  = nn.MultiheadAttention(dim, heads, dropout=p, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp   = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(),
                                   nn.Dropout(p), nn.Linear(dim * 2, dim))
    def forward(self, x):
        h = self.norm1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        return x + self.mlp(self.norm2(x))

class BottleneckAttention(nn.Module):
    """Global self-attention over the bottleneck grid. Learned positional
    embeddings restore spatial order (attention is permutation-invariant)."""
    def __init__(self, dim, n_tokens, depth, heads, p=0.1):
        super().__init__()
        self.pos = nn.Parameter(torch.zeros(1, n_tokens, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.blocks = nn.Sequential(*[AttnBlock(dim, heads, p) for _ in range(depth)])
    def forward(self, x):
        B, C, H, W = x.shape
        t = x.flatten(2).transpose(1, 2) + self.pos    # (B, H*W, C)
        t = self.blocks(t)
        return t.transpose(1, 2).reshape(B, C, H, W)

class UNetV4(nn.Module):
    def __init__(self, c=None):
        super().__init__()
        c = c or CFG.base_ch
        p = CFG.dropout
        self.pool = nn.MaxPool2d(2)
        self.enc1 = ConvBlock(CFG.in_ch, c, p)        # 96
        self.enc2 = ConvBlock(c, c * 2, p)            # 48
        self.enc3 = ConvBlock(c * 2, c * 4, p)        # 24
        self.bott = ConvBlock(c * 4, c * 8, p)        # 12
        self.sat_emb  = nn.Embedding(3, 16)
        self.sat_proj = nn.Linear(16, c * 8)
        if CFG.use_attention:
            self.battn = BottleneckAttention(c * 8, (CFG.img_size // 8) ** 2,
                                             CFG.attn_depth, CFG.attn_heads, p)
        else:
            self.battn = nn.Identity()
        self.up3 = nn.ConvTranspose2d(c * 8, c * 4, 2, 2)
        self.dec3 = ConvBlock(c * 8, c * 4, p)
        self.up2 = nn.ConvTranspose2d(c * 4, c * 2, 2, 2)
        self.dec2 = ConvBlock(c * 4, c * 2, p)
        self.up1 = nn.ConvTranspose2d(c * 2, c, 2, 2)
        self.dec1 = ConvBlock(c * 2, c, p)
        self.prob_head = nn.Sequential(nn.Conv2d(c, 16, 3, padding=1), nn.GELU(),
                                       nn.Conv2d(16, 1, 1))
        self.int_head  = nn.Sequential(nn.Conv2d(c, 16, 3, padding=1), nn.GELU(),
                                       nn.Conv2d(16, 1, 1))

    def forward(self, x, sat_id):
        s1 = self.enc1(x)
        s2 = self.enc2(self.pool(s1))
        s3 = self.enc3(self.pool(s2))
        b  = self.bott(self.pool(s3))
        b  = b + self.sat_proj(self.sat_emb(sat_id))[:, :, None, None]
        b  = self.battn(b)
        d = self.dec3(torch.cat([self.up3(b), s3], 1))
        d = self.dec2(torch.cat([self.up2(d), s2], 1))
        d = self.dec1(torch.cat([self.up1(d), s1], 1))
        logits = self.prob_head(d)                       # (B,1,96,96)
        intens = F.softplus(self.int_head(d))            # >= 0, log1p space
        pred_log = torch.sigmoid(logits) * intens        # combined, log1p space
        pred_log = F.adaptive_avg_pool2d(pred_log, (CFG.tgt_size, CFG.tgt_size))
        logits41 = F.adaptive_avg_pool2d(logits,  (CFG.tgt_size, CFG.tgt_size))
        return pred_log, logits41

# ============================ recovery main ==================================
CFG.norm = NORM                     # normalize exactly as the checkpoint was trained

def _resolve(name):
    p = _find_file(name)
    if p:
        return p
    if V4_OUT and os.path.exists(os.path.join(V4_OUT, name)):
        return os.path.join(V4_OUT, name)
    raise FileNotFoundError(name + " -- attach it or set V4_OUT to its folder")

CKPT, STATS_JS = _resolve(CKPT_NAME), _resolve(STATS_NAME)
assert CFG.in_ch == 19, "checkpoint is a 19-channel v4 model; CFG.in_ch must be 19"
print("device   :", DEVICE)
print("train_dir:", CFG.train_dir)
print("ckpt     :", CKPT)
print("stats    :", STATS_JS, "| norm:", CFG.norm)

# fold-0 stats -> normalizer (leak-free: these are the folds 1-4 train stats)
_raw = json.load(open(STATS_JS))
base_stats = {k: {"med":   np.array(v["med"], np.float32),
                  "iqr":   np.array(v["iqr"], np.float32),
                  "hists": [np.array(h, np.int64) for h in v["hists"]]}
              for k, v in _raw.items()}
base_norm = Normalizer(base_stats, CFG.norm)

val_df = df[df.fold == BASE_FOLD]
print(f"fold {BASE_FOLD} val: {len(val_df)} rows ({val_df.name_location.nunique()} locations)")
val_dl = DataLoader(RainDataset(val_df, CFG.train_dir, base_norm, train=False),
                    batch_size=CFG.batch_size, shuffle=False,
                    num_workers=CFG.num_workers, pin_memory=True)

model = UNetV4().to(DEVICE)
model.load_state_dict(torch.load(CKPT, map_location=DEVICE))
model.eval()

# un-thresholded OOF preds on the held-out fold
preds, ys, masks, sids = [], [], [], []
with torch.no_grad():
    for x, y, mask, sid, _ in tqdm(val_dl, desc="baseline OOF"):
        with torch.autocast("cuda", enabled=CFG.use_amp):
            pl, _ = model(x.to(DEVICE), sid.to(DEVICE))
        preds.append(torch.expm1(pl.float()).clamp_min(0.0).cpu())
        ys.append(y); masks.append(mask); sids.append(sid)
b_pred, b_y, b_mask, b_sid = map(torch.cat, (preds, ys, masks, sids))


def diagnose(pred_raw, y, mask, sid, thr):
    """Rung-1 gate confusion + rung-3 error split at operating threshold `thr`."""
    pred  = torch.where(pred_raw < thr, torch.zeros_like(pred_raw), pred_raw)
    valid = mask > 0
    gt_wet  = (y > 0.1) & valid; gt_dry = (y <= 0.1) & valid; gt_tail = (y > 5.0) & valid
    pr_wet  = (pred > 0) & valid
    err2 = ((pred - y) ** 2) * mask
    se = err2.sum().item(); eps = 1e-9
    tp = (gt_wet & pr_wet).sum().item();  fn = (gt_wet & ~pr_wet).sum().item()
    fp = (gt_dry & pr_wet).sum().item()
    tail_tp = (gt_tail & pr_wet).sum().item(); tail_n = max(gt_tail.sum().item(), 1.0)
    dry_se  = (err2 * gt_dry).sum().item(); wet_se = (err2 * gt_wet).sum().item()
    miss_se = (err2 * (gt_wet & ~pr_wet)).sum().item()
    dry_n   = max(gt_dry.sum().item(), 1.0)
    rec = tp/(tp+fn+eps); prec = tp/(tp+fp+eps)
    per_tile = torch.sqrt(err2.flatten(1).sum(1) / mask.flatten(1).sum(1).clamp_min(1.0))
    # amount vs placement: per tile, mean(e)^2 = wrong TOTAL; rest = wrong PIXELS
    msum_t = mask.flatten(1).sum(1).clamp_min(1.0)
    me_t   = ((pred - y) * mask).flatten(1).sum(1) / msum_t
    mse_t  = err2.flatten(1).sum(1) / msum_t
    amount_frac = float((me_t ** 2).sum() / mse_t.sum().clamp_min(1e-9))
    return {"recall":rec, "precision":prec, "f1":2*rec*prec/(rec+prec+eps),
            "bias":(tp+fp)/(tp+fn+eps), "tail_recall":tail_tp/tail_n,
            "amount_frac":amount_frac, "struct_frac":1.0-amount_frac,
            "dry_se_frac":dry_se/(se+eps), "wet_se_frac":wet_se/(se+eps),
            "miss_se_frac":miss_se/(se+eps), "falsealarm_rmse":math.sqrt(dry_se/dry_n),
            "tile_rmse":per_tile.mean().item()}

def print_ladder(tag, d):
    print(f"=== {tag} ===")
    print(f"  RUNG 1  gate : recall {d['recall']:.3f} | precision {d['precision']:.3f} "
          f"| F1 {d['f1']:.3f} | bias {d['bias']:.2f} | tail-recall {d['tail_recall']:.3f}")
    print(f"  RUNG 2b amount vs placement: amount {d['amount_frac']:.1%} | "
          f"placement {d['struct_frac']:.1%} of squared error")
    print(f"  RUNG 3  error: false-alarm(dry) {d['dry_se_frac']:.1%} | missed-rain "
          f"{d['miss_se_frac']:.1%} | wet {d['wet_se_frac']:.1%} | FA-rmse {d['falsealarm_rmse']:.3f}")
    print(f"  RUNG 4  tile RMSE {d['tile_rmse']:.4f}")

# fit the baseline's own drizzle on fold-0 OOF (same 1-scalar fit as notebook sec 10)
wetv  = b_y[(b_y > 0) & (b_mask > 0)].numpy()
cands = np.unique(np.round(np.r_[0.0, np.percentile(wetv, [1,2,5,10,15,20,25,30,40,50])], 3))
def _tile_rmse_at(thr):
    pr = torch.where(b_pred < thr, torch.zeros_like(b_pred), b_pred)
    e2 = ((pr - b_y) ** 2) * b_mask
    return torch.sqrt(e2.flatten(1).sum(1) / b_mask.flatten(1).sum(1).clamp_min(1.0)).mean().item()
b_drizzle = float(min(cands, key=_tile_rmse_at))
print(f"tuned drizzle (fold {BASE_FOLD}) = {b_drizzle:.3f}")

d = diagnose(b_pred, b_y, b_mask, b_sid, b_drizzle)
print_ladder(f"BASELINE (focal OFF) fold {BASE_FOLD} @ drizzle={b_drizzle:.3f}", d)
for sat, k in SAT2IDX.items():
    sel = (b_sid == k)
    if sel.any():
        dk = diagnose(b_pred[sel], b_y[sel], b_mask[sel], b_sid[sel], b_drizzle)
        print(f"    {sat:9s}: recall {dk['recall']:.3f} | FA {dk['dry_se_frac']:.1%} "
              f"| miss {dk['miss_se_frac']:.1%} | tile {dk['tile_rmse']:.4f}")

print("\n--> compare these numbers against the focal arm's section-10b printout,")
print("    fold 0 vs fold 0 (same held-out tiles): recall up + miss down = focal working.")
