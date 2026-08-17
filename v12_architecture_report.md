# v12_mixture — Complete Model Architecture Report

Source: `v12_mixture.ipynb` (model = `UNetV4`, cell 12). This report traces **every tensor
shape and every arithmetic operation** from raw satellite bands to the final 41×41 rain
field, then the loss. Section 9 is the bottleneck deep-dive you asked for.

Notation: `σ` = sigmoid, `Φ⁻¹` = inverse standard-normal CDF (`scipy.special.ndtri`),
`⊙` = elementwise multiply, `[·‖·]` = channel concatenation, `B` = batch.

---

## 1. Configuration constants (`CFG`, cell 2)

| Symbol | Value | Meaning |
|---|---|---|
| `img_size` | 96 | internal grid (divisible by 8) |
| `tgt_size` | 41 | competition output grid |
| `in_ch` | 31 | 10 channels × 3 frames + 1 temporal-diff |
| `base_ch` (c) | 32 | encoder width unit |
| `dropout` (p) | 0.1 | |
| `use_attention` | True | global attention on 12×12 bottleneck |
| `attn_depth` | 2 | transformer layers |
| `attn_heads` | 4 | attention heads |
| `heavy_thr` | 5.0 | rung-2 threshold (mm/hr) |
| `w_bce` | 0.3 | rung-1 gate loss weight |
| `w_bce2` | 0.3 | rung-2 gate loss weight |
| `w_band` | 0.2 | band-conditional intensity loss weight |
| `mse_beta` | 0.0 | tail weighting exponent (0 ⇒ unweighted) |
| `mse_wcap` | 40.0 | rain cap (mm/hr) before weighting |
| `drizzle` | 0.05 | mm/hr floor at inference |

---

## 2. Input construction — raw bands → 31 channels

### 2.1 Band read (`read_raw_bands`, cell 4)
Per satellite, 7 bands are pulled **by wavelength** (indices differ per sensor; Meteosat/FCI
packs solar bands first so its IR sits at shifted indices):

```
RAW_BANDS = { himawari:[12,14,9,6,10,7,15], goes:[12,14,9,6,10,7,15],
              meteosat:[13,14,10,8,11,9,15] }
```
Order after read: `raw = (window10.4, split12.3, wv7.3, midir3.9, ir8.5, wv6.2, co2_13.3)`,
shape `(7, H, W)`. NaN/±inf → 0. If `std < 1e-6` the frame is dropped as corrupt.

### 2.2 Feature engineering (`engineered`, cell 4): 7 → 10 channels

Let the raw bands be `window, split, wv, midir, ir85, wv62, co2`. Four derived channels:

```
sw_ratio  = split / (window + 1.0)     # split-window ratio (+1 avoids /0)
ir85_diff = ir85  − window             # 8.5µm − 10.4µm
updraft   = midir − window             # 3.9µm − 10.4µm  (small-ice / fresh updraft)
height    = window − co2               # 10.4µm − 13.3µm (tower thickness)
```

Output stack (10 channels, `CH_NAMES`):
```
[ window, split, wv73, midir39, sw_ratio, ir85_diff, wv62, co2, updraft, height ]
```

### 2.3 Normalization — rankgauss (`Normalizer`, cell 8)

Per (satellite, channel j) a histogram is accumulated over the fold's training pixels. Then:

```
c   = cumsum(hist_j)                          # cumulative counts
cdf = clip(c / c[-1], CDF_EPS, 1 − CDF_EPS)   # empirical CDF in (ε, 1−ε)
lut_j = Φ⁻¹(cdf)                              # ndtri  →  Gaussian quantiles
```
Applying to a value array: `apply(sat, arr, j) = interp(arr, MIDS[j], lut_j)`.
Each raw value is mapped to the **standard-normal quantile of its empirical rank** ⇒
per-channel marginal ≈ N(0,1). Saturation bound `= Φ⁻¹(1 − CDF_EPS)`.

(Alternative schemes exist but are unused here: `robust` → `clip((x−med)/iqr, −5, 5)`;
`robust_soft` → `8·tanh(z/8)`.)

### 2.4 Assembling the 31-channel tensor (`RainDataset.__getitem__`, cell 10)

- Take up to 3 frames (`last_30_minutes_observation`). If fewer, pad by repeating the last.
- For each frame: `engineered` → 10 channels → rankgauss → **bilinear resize to 96×96**.
- Temporal diff channel: `tdiff = frame[-1].window − frame[0].window`, normalized with the
  channel-10 (`tdiff`) LUT, resized to 96×96.
- Concatenate: `x = [f0(10) ‖ f1(10) ‖ f2(10) ‖ tdiff(1)]` → **`x ∈ ℝ^(31×96×96)`**.

### 2.5 Target and mask
```
y    = GPM-IMERG rain, read at 41×41, NaN→0, clip(y, 0, ∞)      # mm/hr
mask = 1[ finite(y) AND y ≥ 0 ]                                  # (1,41,41)
```

### 2.6 Train-time augmentation (applied jointly to x, y, mask)
- horizontal flip w.p. 0.5, vertical flip w.p. 0.5,
- `rot90` by `k ∈ {0,1,2,3}` (uniform).

### 2.7 Satellite id
`sat_id = SAT2IDX[sat]`, where `{himawari:0, goes:1, meteosat:2}` — an integer per tile.

---

## 3. UNetV4 — building blocks

### 3.1 `ConvBlock(cin, cout, p)`
```
x → Conv2d(cin,  cout, k=3, pad=1) → BatchNorm2d(cout) → GELU → Dropout2d(p)
  → Conv2d(cout, cout, k=3, pad=1) → BatchNorm2d(cout) → GELU
```
Spatial size preserved; channels cin→cout.

### 3.2 `AttnBlock(dim, heads, p)` — pre-norm transformer over tokens `(B, N, D)`
```
h = LayerNorm₁(x)
x = x + MultiheadAttention(h, h, h)          # self-attention, residual
x = x + MLP( LayerNorm₂(x) )                 # residual
MLP: Linear(D → 2D) → GELU → Dropout(p) → Linear(2D → D)
```
Multi-head attention math (standard, `heads=4`, `D=256` ⇒ head_dim `d_k=64`):
```
Q = xW_Q,  K = xW_K,  V = xW_V
Attention(Q,K,V) = softmax( Q Kᵀ / √d_k ) V     # per head, then heads concatenated → W_O
```

### 3.3 `BottleneckAttention(dim, n_tokens, depth, heads, p)`
```
pos ∈ ℝ^(1, n_tokens, dim)                   # learned, trunc_normal(std=0.02)
forward(x):  x is (B, C, H, W)
  t = flatten(H,W).transpose → (B, H·W, C)    # tokens
  t = t + pos                                  # inject absolute position
  t = AttnBlock ∘ … ∘ AttnBlock (depth times)  (t)
  return t.transpose.reshape → (B, C, H, W)
```
Here `dim = c·8 = 256`, `n_tokens = (96//8)² = 12² = 144`, `depth = 2`, `heads = 4`.
Attention is permutation-invariant, so `pos` is what restores spatial order.

---

## 4. UNetV4 — forward pass, shape by shape

Input: `x = (B,31,96,96)`, `sat_id = (B,)`. `c=32`, pool = `MaxPool2d(2)`.

### 4.1 Encoder (contracting path)
```
s1 = enc1(x)            ConvBlock(31→32)      → (B, 32, 96, 96)
s2 = enc2(pool(s1))     ConvBlock(32→64)      → (B, 64, 48, 48)
s3 = enc3(pool(s2))     ConvBlock(64→128)     → (B,128, 24, 24)
b  = bott(pool(s3))     ConvBlock(128→256)    → (B,256, 12, 12)
```

### 4.2 Satellite conditioning (additive bias into the bottleneck)
```
e   = sat_emb(sat_id)          Embedding(3→16)  → (B, 16)
v   = sat_proj(e)              Linear(16→256)   → (B, 256)
b   = b + v[:, :, None, None]                    # broadcast add to all 12×12 cells
```
Each satellite adds a **constant 256-vector to every spatial location** of the bottleneck.

### 4.3 Bottleneck attention
```
b = battn(b)           BottleneckAttention(256, 144, depth=2, heads=4)  → (B,256,12,12)
```
(If `use_attention=False`, `battn = Identity`.)

### 4.4 Decoder (expanding path, with skip concatenations)
```
u3 = up3(b)      ConvTranspose2d(256→128, k=2, s=2)  → (B,128, 24, 24)
d  = dec3([u3 ‖ s3])   ConvBlock(256→128)            → (B,128, 24, 24)   # 128+128=256 in

u2 = up2(d)      ConvTranspose2d(128→64, k=2, s=2)   → (B, 64, 48, 48)
d  = dec2([u2 ‖ s2])   ConvBlock(128→64)             → (B, 64, 48, 48)   # 64+64=128 in

u1 = up1(d)      ConvTranspose2d(64→32, k=2, s=2)    → (B, 32, 96, 96)
d  = dec1([u1 ‖ s1])   ConvBlock(64→32)              → (B, 32, 96, 96)   # 32+32=64 in
```
Final decoder feature: `d = (B, 32, 96, 96)`.

### 4.5 Four output heads (identical structure, separate weights)
```
head(z):  Conv2d(32→16, k=3, pad=1) → GELU → Conv2d(16→1, k=1)   → (B,1,96,96)
```
```
logits   = prob_head(d)     # rung-1 gate: logit of P(y > 0.1)
logits5  = prob5_head(d)    # rung-2 gate: logit of P(y > 5.0);  final bias init = −4.0
int1     = int1_head(d)     # pre-activation of light-band mean
int2     = int2_head(d)     # pre-activation of heavy-band mean
```
The `−4.0` bias init makes `σ(−4) ≈ 0.018 ≈` the >5 mm base rate, so the mixture does not
start dumping heavy-band water everywhere.

### 4.6 Two-component mixture (the core equations)
```
p1 = σ(logits)                                  # P(y > 0.1)
p2 = min( σ(logits5), p1 )                       # P(y > 5), nested so p2 ≤ p1
m1 = softplus(int1)   = ln(1 + e^{int1})  ≥ 0    # light-band mean, log1p space
m2 = softplus(int2)   = ln(1 + e^{int2})  ≥ 0    # heavy-band mean, log1p space

pred_log = (p1 − p2)·m1  +  p2·m2                 # expected log1p(rain)
```
Interpretation — three exclusive probability bands per pixel:
- dry `1 − p1` contributes 0,
- light `p1 − p2` contributes mean `m1`,
- heavy `p2` contributes mean `m2`.

So `pred_log ≈ E[ log1p(y) ]` and is guaranteed `≥ 0` (all terms non-negative).

### 4.7 Downsample to target grid
```
pool41(z) = adaptive_avg_pool2d(z, (41, 41))
return  pool41(pred_log),  pool41(logits),  ( pool41(logits5), pool41(m1), pool41(m2) )
```
Everything the model returns is at **41×41** (the average-pool from 96→41 is the only
resampling on the output side; there is no learned upsampling to 41).

### 4.8 Inference postprocess (`postprocess`, cell 14)
```
rain = expm1(pred_log).clamp_min(0)              # invert log1p → mm/hr
rain = where(rain < drizzle, 0, rain)            # drizzle = 0.05 mm/hr floor
```

### 4.9 Parameter budget
Asserted `1.5M < params < 6M` (cell 16). Attention on.

---

## 5. Loss function (`loss_fn`, cell 14)

Inputs: `pred_log, logits (=logits41), aux=(logits5,m1,m2), y, mask`, all at 41×41.

### 5.1 Targets
```
t     = log1p(y)                                 # regression target, log space
wet   = 1[ y > 0.1 ]
heavy = 1[ y > 5.0 ]
```

### 5.2 Mixture regression term (tail-weighted log-MSE)
```
ω    = (1 + clamp(y, max=40))^β        with β = mse_beta = 0  ⇒  ω ≡ 1
Wsum = Σ (ω ⊙ mask)
l_mse = Σ ( (pred_log − t)² ⊙ ω ⊙ mask ) / Wsum
```
With β=0 this is a plain masked mean-squared-error on `log1p`.

### 5.3 Rung-1 gate (wet/dry BCE)
`CFG.focal=False` here, so:
```
bce   = BCEWithLogits(logits, wet)               # elementwise
l_bce = Σ(bce ⊙ mask) / Σ mask
```
(Focal variant, unused: `l = α_t·(1−p_t)^γ·bce` with `p_t = p·wet+(1−p)·(1−wet)`,
`α_t = α·wet+(1−α)·(1−wet)`; `α=0.75, γ=2` reduce to plain BCE at `α=0.5,γ=0`.)

### 5.4 Rung-2 gate (heavy BCE, deliberately unweighted)
```
bce5   = BCEWithLogits(logits5, heavy)
l_bce5 = Σ(bce5 ⊙ mask) / Σ mask
```
Not class-reweighted on purpose: the mixture needs **calibrated** P(y>5), not boosted recall.

### 5.5 Band-conditional intensity term
Each intensity head is graded **only inside its own band**:
```
b1 = mask ⊙ wet ⊙ (1 − heavy)       # light band: 0.1 < y ≤ 5
b2 = mask ⊙ heavy                    # heavy band: y > 5

l_band = Σ((m1 − t)² ⊙ b1)/Σb1  +  Σ((m2 − t)² ⊙ b2)/Σb2
```
So `m2` learns "given heavy, how heavy" rather than "how heavy if at all."

### 5.6 Total anchor loss
```
loss = l_mse + 0.3·l_bce + 0.3·l_bce5 + 0.2·l_band
```

### 5.7 Optional neighborhood side-payments (λ=0 by default; auto-set at epoch 1)
Scales `n ∈ {3, 7}`. `_smooth(x,n) = avg_pool2d(x, n, stride=1, pad=n//2)`.

- **FSS (gate, shrink the halo):**
```
p̂ = _smooth(prob⊙mask, n),  p̄ = _smooth(wet⊙mask, n)
fss = Σ(p̂ − p̄)² / ( Σ(p̂² + p̄²) + 1e-6 )
```
- **Neighborhood mean-MSE (right total water):**
```
pm=_smooth(pred_log⊙mask,n); tm=_smooth(t⊙mask,n); w=1[_smooth(mask,n)>0]
nbh_mse = Σ((pm−tm)²⊙w)/Σw
```
- **Neighborhood max-MSE (right peak):**
```
pm=max_pool2d(pred_log⊙mask,n); tm=max_pool2d(t⊙mask,n)
max_mse = mean((pm−tm)²)
```
Added as `loss += fss_lambda·Σ_n fss + nbh_lambda·Σ_n (nbh_mse + max_mse)`.
Optional Fourier arm (off): `fal = mean((|rfft2(pred_log⊙mask)| − |rfft2(t⊙mask)|)²)`.

### 5.8 Gradient-norm λ calibration (`calibrate_lambdas`, cell 18)
Run once at end of epoch 1, fp32, no AMP. For 3 batches, measure the full-parameter
gradient L2 norm of the anchor `|g_anchor|`, of `l_fss` `|g_fss|`, of `l_nbh` `|g_nbh|`:
```
fss_lambda = calib_frac · |g_anchor| / |g_fss|      (calib_frac = 0.15)
nbh_lambda = calib_frac · |g_anchor| / |g_nbh|
```
so each side-term contributes ~15% of the anchor's gradient pull.

---

## 6. End-to-end tensor-shape ledger

```
x            (B, 31, 96, 96)   sat_id (B,)
 └ enc1  →   s1 (B, 32, 96, 96)
   pool  →      (B, 32, 48, 48)
 └ enc2  →   s2 (B, 64, 48, 48)
   pool  →      (B, 64, 24, 24)
 └ enc3  →   s3 (B,128, 24, 24)
   pool  →      (B,128, 12, 12)
 └ bott  →   b  (B,256, 12, 12)
 + sat bias   b  (B,256, 12, 12)      ← Embedding(3,16)→Linear(16,256), broadcast
 └ battn  →  b  (B,256, 12, 12)      ← 144 tokens, dim 256, 2 layers, 4 heads
 └ up3+s3 → d  (B,128, 24, 24)
 └ up2+s2 → d  (B, 64, 48, 48)
 └ up1+s1 → d  (B, 32, 96, 96)
 heads   →   logits, logits5, int1, int2  each (B,1,96,96)
 mixture →   pred_log (B,1,96,96)
 pool41  →   all outputs (B,1,41,41)
```

---

## 7. Optimizer / schedule (cell 2)
- AdamW, `lr=1e-3`, `weight_decay=1e-4`, `min_lr=1e-6`.
- `epochs=50`, `warmup_epochs=10`, `grad_clip=1.0`, `batch_size=50`.
- Early stopping `patience=7`, `min_delta=1e-4`. AMP on (CUDA). Seed 42.
- 5-fold CV, folds grouped by `name_location` and balanced per satellite.

---

## 8. Validation metrics (`validate`, cell 14) — what "good" is measured as
Primary: `tile_rmse` (per-tile masked RMSE, averaged) and `pixel_rmse`. Plus a full
diagnostic split: `wet_rmse`, `tail_rmse` (y>5), `wet_bias`/`tail_bias` (signed),
`amount_frac` vs `struct_frac` (wrong-total vs wrong-placement decomposition of MSE),
`peak_ratio` (pred_max/true_max; <1 ⇒ flattened cores), `recall`/`precision`/`f1`/`bias`
at the drizzle op-point, `tail_recall`, `dry_se_frac`/`miss_se_frac`, per-satellite RMSE.

---

## 9. Bottleneck deep-dive (the part you want to improve)

The "bottleneck" = everything operating at the 12×12 grid: `bott` conv, satellite bias,
and `BottleneckAttention`. Exact composition and its arithmetic:

**9.1 Spatial/width facts**
- Grid: 12×12 = **144 tokens**, channel width **256**.
- Receptive field: attention is **global** already (every token attends to all 144), so
  spatial context is not the limitation — capacity and conditioning are.

**9.2 Transformer capacity is deliberately small**
- `depth = 2` layers, `heads = 4` (head_dim 64).
- MLP expansion is **2×** (`Linear(256→512→256)`), not the usual 4×.
- Attention dropout and MLP dropout both `p = 0.1`.
- Per layer, params ≈ `4·256² (QKVO) + 2·256·512 (MLP) ≈ 262k + 262k ≈ 0.52M`;
  two layers ≈ **1.05M**, plus `pos` = 144·256 = 37k. This is a large share of the ~2–3M budget.

**9.3 Satellite conditioning is weak (single additive bias)**
```
b ← b + Linear(Embedding(sat_id))                # same 256-vector added to all 144 cells
```
It is a **global additive shift only** — no per-channel scale, no spatial modulation. It
cannot change *how* features interact per satellite (a FiLM `γ⊙b + β` or cross-attention
conditioning would).

**9.4 Positional encoding**
- Learned **absolute** `pos` (1,144,256), `trunc_normal(std=0.02)`, added once before layer 1.
- No 2D structure and no relative/rotary encoding; the model must learn all geometry from
  144 free 256-vectors.

**9.5 Order of operations at the bottleneck**
```
conv(128→256)  →  + sat_bias  →  [LN→MHA→res→LN→MLP→res] ×2  →  decoder
```
Note the sat bias is injected **before** attention, so attention can spread it — but since
it is spatially uniform it only shifts the token distribution globally.

**9.6 Candidate levers (for the next iteration — not yet applied)**
- Increase `attn_depth` (2→4) and/or MLP ratio (2×→4×); cheapest capacity at 144 tokens.
- Replace additive sat-bias with **FiLM** (`γ, β` from the embedding) or prepend a satellite
  **[CLS]/conditioning token** the grid can attend to.
- Add 2D/relative positional encoding instead of a single learned absolute table.
- Consider attention at 24×24 too (or a small U-shaped attention), since the flattened-peak
  problem (`peak_ratio < 1`) is partly a decoder-resolution issue, not just bottleneck depth.
- The `min(σ(logits5), p1)` nesting and softplus means are fine; the mixture math is not the
  bottleneck — representational capacity and conditioning at 12×12 are.

Verify any change against transfer risk (CV↔LB gap), not CV alone.
