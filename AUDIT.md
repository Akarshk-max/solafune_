# Forensic Experimental Audit — `flashfloods`

**Scope:** everything in `C:\Users\Amogh Shukla\Downloads\flashfloods` (33 notebooks, 6 design
reports, 2 LaTeX literature surveys, `RUNS.md`, cached prediction packs, training histories).
**Not a git repository** — chronology is reconstructed from file mtimes, `RUNS.md` dates, and the
explicit "changes vs vN" changelog that opens almost every notebook.

**Evidence discipline used throughout.** Every number is tagged:
- **[F]** found in a file (training history, notebook output, report table)
- **[M]** measured by me during this audit (I re-ran the three `error_analysis/*.py` probes against
  the local `viz_pack_v12h.npz` — these are fresh computations, reproducible)
- **[P]** supplied by you in the prompt
- **[I]** my interpretation, clearly marked

---

# 1. Executive Summary

**The competition.** A Kaggle-hosted precipitation-nowcasting task (all paths resolve to
`/kaggle/input/datasets/akarshkumarshukla/…`). Given the last 30 minutes of geostationary
satellite imagery — 3 frames × 16 spectral bands, from **Himawari-8/9 (AHI)**, **GOES-16/17/18/19
(ABI)** and **Meteosat MTG-I (FCI)** — predict the **next-30-minute rain map on a fixed 41×41 grid
in mm/hr**, validated against **GPM-IMERG**. Roughly a 430 km tile per sample. Metric is
**per-tile RMSE in linear mm/hr, averaged over tiles**. [F: `test1.ipynb` cell 0, `v25_proposal.md`
§1, `v9_proposal.tex` §1]

**Scale.** 40,451 training tiles across **20 locations**; 29,090 evaluation tiles across **18
locations**, with **zero location overlap**. [F: `v20_channels.ipynb` cell 7 output,
`v25_proposal.md` §1, memory `cv-lb-gap-transfer-binding`]

**The core statistical fact that shaped the entire project.** The target is brutally long-tailed:
**89.9% of pixels are exactly dry, and `y > 5 mm/hr` is 0.43% of pixels — but those 0.43% own
~74% of all squared error.** [F: `v25_proposal.md` §1, §2a] [M: independently confirmed at 73.71%
on the v12 prediction pack]

**The project's actual arc** — and this is the part worth remembering — is not "I tried architectures
until one worked." It is a **four-phase diagnostic campaign**, where each phase built a measurement
that killed the previous phase's hypothesis:

| Phase | Runs | Hypothesis under test | Verdict |
|---|---|---|---|
| **I. Fix the pipeline** | v2→v4 | Is the input representation even valid? | Found a normalization bug that had the model learning climatology; fixed it; built leak-free location-grouped 5-fold CV |
| **II. Squeeze the loss** | v7, v8, v11 | Is the objective mis-shaped? | **All three failed or were neutral.** An oracle study showed a flat-painted perfect-tile-mean predictor already scores 0.677 vs our 0.679 — the wall is *placement*, not magnitude |
| **III. Restructure the head** | v9a→v18 | Can placement/intensity be decomposed and solved separately? | Channels helped (+0.013 LB); the mixture head helped; the **explicit two-stage cascade lost** (0.2965 vs 0.2948) and a WHERE-only model tied the baseline it was built to beat |
| **IV. Build a heavy-rain specialist** | v20→v29 | Is the tail recoverable by a dedicated expert? | The corrector **degenerated into a scalar multiplier** and cost +0.0217; the diagnosis of *why* is the single strongest technical artifact in the repo |

**Best verified result in the repository: leaderboard RMSE 0.6737**, from `ea01-blend` — a
zero-training 50/50 blend of the v12 mixture model and the A→B cascade with a `p1 < 0.2` gate cut.
[F: `RUNS.md` row 2026-07-18]. Your stated **0.6733 / rank 36** [P] is not recorded anywhere in the
repo; see §16 and §20.

**The strongest technical achievement is not the model.** It is the **falsification infrastructure**:
an oracle-ladder study, a reliability-curve protocol that proved a "fix" was un-fixable *before*
spending GPU on it, an exact-counterfactual pathway attribution that isolated which of two
multiplicative paths caused a regression, and a rank-matched placement probe that removed an
amplitude confound from a placement measurement. Several of these killed your own proposals.

---

# 2. Competition & Problem Formulation

Reconstructed entirely from code — nothing here is assumed from the prompt.

| Item | Value | Evidence |
|---|---|---|
| Input | 3 frames at t−30/−20/−10 min, 16 bands, uint8 scaled counts (0–255, **not Kelvin**) | `test1.ipynb` MD[2]; `read_raw_bands` |
| Satellites | himawari / goes / meteosat, `SAT2IDX = {himawari:0, goes:1, meteosat:2}` | `test1.ipynb` cell 4 |
| Native tile sizes | himawari **81²**, goes **141²**, meteosat **144²** | `RUNS.md` v23 row ("res audit"), memory `advection-motion-negligible` |
| Internal grid | 96×96 (v3–v20), 144×144 (v10, v23–v26), 164×164 (v29) | per-notebook `CFG.img_size` |
| Target | GPM-IMERG rain rate, **41×41 float32**, mm/hr + validity mask | `RainDataset.__getitem__` |
| Target window | 30-min GPM window t→t+30; **mid-window is +25 min after the last input frame** | memory `advection-motion-negligible` |
| Metric | mean over tiles of masked per-tile RMSE, **linear mm/hr** | `validate()` in every notebook |
| Split | `GroupKFold`-style over `name_location`, satellite-balanced greedy assignment | `v4_cv.ipynb` MD[5] |
| Eval | 29,090 unlabeled tiles, **disjoint locations** | `v25_proposal.md` §1 |
| Submission | one 41×41 float32 GeoTIFF per row + `evaluation_target.csv`, zipped | `test1.ipynb` cell 24 |

**Fold-0 composition** (this is the split almost every reported number uses):
9,904 val rows over **only 3 locations** — *bihar, france, florida*. Satellite breakdown:
meteosat 6,976 / himawari 1,488 / goes 1,440. [F: `v20_channels.ipynb` cell 7]

**This 3-location fold is a recurring hazard.** Per-location base RMSE spans **0.0141 (bihar) to
0.8411 (florida) — a 60× range** [F: `v25_proposal.md` §3]. A "CV win" can be one location's noise,
and you documented at least two cases where it was.

### Target distribution — fold-0 validation, 16,648,624 valid pixels [F: `v25_proposal.md` §1]

| bin (mm/hr) | pixels | share |
|---|---|---|
| dry (= 0) | 14,968,523 | **89.91%** |
| 0–0.1 | 369,995 | 2.22% |
| 0.1–0.2 | 206,986 | 1.24% |
| 0.2–5 | 1,031,148 | 6.19% |
| 5–10 | 57,324 | 0.344% |
| 10–15 | 9,140 | 0.055% |
| 15–25 | 4,114 | 0.025% |
| 25–40 | 1,118 | 0.0067% |
| 40+ | 276 | 0.0017% |

Wet-pixel p99.9 ≈ 33 mm/hr [F: memory `derive-hyperparams-from-data`], which is where the
`mse_wcap = 40.0` clamp came from — chosen from the measured distribution, not guessed.

### Evaluation vs. validation: the defining constraint

Three measurements, made 2026-07-12, established that **local CV cannot rank architectures for this
competition** [F: memory `cv-lb-gap-transfer-binding`]:

1. Fold-0 CV ≈ 0.295 vs LB ≈ 0.679 — a **2.3× gap**.
2. Eval **input** radiance marginals match train (cold-fraction 0.16 vs 0.16 per satellite). So the
   gap is **label-distribution shift**, not input shift — the eval set is flash-flood-heavy events.
3. **v10 beat v9a on CV fold 0 (0.2942 vs 0.2955) and lost on the leaderboard.** This single result
   became the project's governing rule: *CV wins are necessary but never sufficient.*

---

# 3. Dataset & Input Representation

### Band selection by wavelength, not index

The most consequential early engineering decision. FCI (Meteosat) packs 8 solar bands first, so its
IR channels sit at shifted indices; grabbing by fixed index feeds Meteosat the wrong wavelengths.

```
RAW_BANDS = { himawari: [12,14,9,6,10,7,15],
              goes:     [12,14,9,6,10,7,15],
              meteosat: [13,14,10,8,11,9,15] }   # different — this is the bug fix
```
[F: `v12_architecture_report.md` §2.1; the comment `# different! this is the bug fix` is in
`test1.ipynb` cell 4]

Seven raw bands, all **always-available IR common to all three imagers**: 10.4 window, 12.3 split,
7.3 wv, 3.9 midIR, 8.5 phase, 6.2 wv, 13.3 CO₂. [F: `channel_audit_report.md` §1a]

### Engineered channel evolution

| Version | Channels/frame | `in_ch` | What was added | Physics rationale |
|---|---|---|---|---|
| v3 | 6 | 19 | `sw_ratio = split/(window+1)`, `ir85_diff = ir85−window` | split-window optical depth; cloud phase |
| v5/v6 | +3 | 22 | Farneback `(u,v)` + `divergence` | advection; growth/decay |
| v9a | 10 | **31** | `wv62`, `co2`, `updraft = midir39−window`, `height = window−co2` | storm environment; cloud-top height; small-ice fresh-updraft signature; tower thickness |
| v14 | 12 | **37** | `vis` (0.64 µm) + per-frame `is_day` flag | convective texture; day-only gating |
| v20-optical | +2 | 37 | `sw_diff = window−split`, `wv_dry = wv73−wv62` | optical depth; WV layering |
| v20-updraft | +3 | — | `ot_wv = wv62−window`, `cool_rate`, `cool_accel` | overshooting-top BTD; cloud-top cooling rate |
| v20-texture | +3 | — | `txt_std`, `txt_grad` (Sobel), `core_prox` | PERSIANN-CCS patch features; Adler–Negri convective/stratiform |

Plus `tdiff` = `frame[-1].window − frame[0].window`, one channel, always present.

**A subtle and genuinely good observation** in `v20_channels.ipynb` MD[0]: because per-channel
rankgauss is a **nonlinear** transform, cross-channel brightness-temperature *differences* are
**mathematically unrecoverable** from the normalized inputs. So BTDs must be computed on raw counts
*first*, then normalized as their own channels. This is why v20 exists at all. [F]

### Normalization — three schemes, A/B-tested

| Scheme | Formula | Property |
|---|---|---|
| `robust` | `clip((x−med)/IQR, −5, 5)` | v3 baseline; **hard clip flattens exactly the extreme IR values that indicate deep convection** |
| `robust_soft` | `8·tanh(z/8)` | monotone, no dead zone |
| **`rankgauss`** | `x → empirical CDF → Φ⁻¹` | no clip; per-(sat, channel) CDF matching **harmonizes sensor calibrations** — "80th-percentile coldness" lands on the same z on GOES and Himawari |

[F: `v4_cv.ipynb` MD[7]] Rankgauss was adopted from v4 onward. **v23 deliberately reverted to
`robust`**, with an explicit argument: rank-warping destroys the linear cross-channel relations the
engineered differences encode, and BatchNorm being affine cannot undo it. [F: `v23_two_tower.ipynb`
MD[0]]

### A hypothesis that was killed before it cost a GPU-hour

`ea01_decomposition.ipynb` cell 35 measures whether heavy-rain pixels' *inputs* actually fall inside
the rankgauss `CDF_EPS = 1e-4` clip zone — with an explicit pre-registered decision rule
("`>5–10%` = exposure proven → the `1e-4 → 1e-6` run is justified; `~baseline` = hypothesis dead,
no GPU spent"). [F] This is exactly the right instinct and it appears nowhere in most competition
code.

### Two data-hygiene decisions

- 235 rows with zero readable frames dropped (targets without inputs = label noise). [F]
- Frames with `std < 1e-6` treated as corrupt/missing; missing frames padded by repeating the last.

---

# 4. Baseline

There are two "baselines" and it matters which one you cite.

### 4a. The broken one (v2, not in this repo — reconstructed from v3's changelog)

`band_stats_v2.json` was **degenerate**: all medians 0, all IQRs at the 1e-3 floor, because the stats
pass ran while the training zip was still extracting and every read failed silently. `(x−0)/0.001`
followed by `clip(±5)` saturated every absolute channel at a constant +5. **The model learned
climatology — tile RMSE flat at ~0.53 from epoch 1.** [F: `test1.ipynb` MD[0]]

The fix is more interesting than the bug: v3 added `validate_stats()`, which asserts medians lie
inside the uint8 bulk range and IQRs are off the floor — **and applies those assertions to cached
files too**, "which is exactly how v2 went wrong." Plus a clip-saturation sanity check (`< 1%` of
pixels at the bound). v4 then sharpened it further: measure saturation **on wet pixels only**,
because "a 0.3% global clip rate can be 30% of the pixels that actually rain." [F]

### 4b. The honest first baseline (v4, `v4_cv.ipynb` / `V4_OUTPUTS/`)

| Component | Value |
|---|---|
| Input | 19 ch = 6 engineered × 3 frames + tdiff, bilinear-resized to 96×96 |
| Normalization | rankgauss, per-fold, leak-free (cache keyed by hash of the train-location set) |
| Model | `UNetV3` — 3-level U-Net (96→48→24→12), base_ch 32, GELU, BatchNorm, Dropout2d 0.1 |
| Conditioning | `Embedding(3,16) → Linear(16,256)`, added as a **spatially uniform bias** to the 12×12 bottleneck |
| Bottleneck | 2 pre-norm transformer blocks over **144 tokens**, dim 256, 4 heads, MLP ratio **2×** |
| Head | dual: `pred_log = σ(logits) · softplus(int)` in log1p space |
| Output | `adaptive_avg_pool2d(·, 41)` |
| Loss | `log-MSE(pred_log, log1p(y)) + 0.3·BCE(logits, y>0.1)`, both validity-masked |
| Optimizer | AdamW, lr 1e-3, wd 1e-4, 10-epoch linear warmup → cosine to 1e-6, grad-clip 1.0, AMP |
| Selection | early stop on **tile RMSE**, patience 7 |
| Post-proc | drizzle floor fitted on **pooled out-of-fold** predictions |
| Params | asserted 1.5M–6M (≈3.05M for UNetV4) |

**Result: fold-0 best tile RMSE 0.2973 @ epoch 15** [F: `V4_OUTPUTS/v4_history.csv`].
**Leaderboard 0.6918** [F: `v9_proposal.tex` Table 1].

The v4 diagnostic ladder already told the whole story: gate recall 0.768, **precision 0.476, bias
1.61** — the model paints wet over 1.6× too much area. Per-satellite tile RMSE: himawari 0.0106,
goes 0.8060, meteosat 0.2531. [F: `V4_OUTPUTS/stats.txt`] **The fold-0 error is almost entirely
GOES**, which recurs in every later run and is a standing confound.

---

# 5. Experiment Timeline

Ordered by version. `CV` = fold-0 val tile RMSE unless noted. `—` = not recorded anywhere.

| Exp | Date | Hypothesis | Key change | Arch | Loss | CV | LB | Outcome |
|---|---|---|---|---|---|---|---|---|
| v2 | — | (implicit) | — | UNet | log-MSE+BCE | ~0.53 | — | **Broken** (degenerate stats → climatology) |
| v3 `test1` | — | Fixed norm + global bottleneck attention | validated stats; optional 144-token attn | UNetV3 | log-MSE+0.3·BCE | — | — | Re-baselined; attention A/B not recorded |
| **v4** `v4_cv` | — | Location-grouped CV + rankgauss beat clip | 5-fold, leak-free stats, rankgauss | UNetV3 | same | **0.2973** | **0.6918** | **Baseline** |
| v5 `v5_flow` | — | Explicit advection helps | Farneback (u,v)+div, 19→22 ch, flow-aware aug | same | same | — | — | Rejected (see §12.1) |
| v6 `v6_flow_stats` | — | v5 failed on flow *scaling* | per-fold/per-sat isotropic flow scale | same | same | — | — | Rejected |
| v7 `v7_loss` | — | Detection is the bottleneck | focal BCE (α .75, γ 2) + `(1+y)^β` | same | +focal | **0.2972** | **0.6899** | **Neutral** — recall already 0.77, tail-recall 0.97 |
| v8 `v8_beta_sched` | — | Tail weighting needs a curriculum | β ramp 0→2 over warmup | same | tail-weighted | **0.31→0.61** | — | **Blew up** — FA share 3.5%→55%, gnorm 2.5→12→NaN |
| — `v9_proposal` | — | *(oracle study, no training)* | — | — | — | — | — | **The wall: flat-painted oracle tile-mean = 0.677** |
| v9a `v9a_channels` | — | The "where" signal is in the inputs | +wv62, co2, updraft, height → 31 ch | UNetV4 | frozen at v4 | **0.2955** | **~0.679** | **Win**, +0.013 LB |
| v10 `v10_siamese` | — | The model can't *process* the where-signal | siamese per-frame encoder, multi-scale compare blocks, img 96→144 | UNetV4+siamese | frozen at v4 | **0.2942** | **lost** | **CV win, LB loss — the transfer lesson** |
| v11 `v11_nbhloss` | — | Pixel loss double-punishes near-miss | FSS(3,7) on gate + mean/max-pool MSE, grad-norm λ calibration | v9a trunk | +neighborhood | ~0.2948 | **0.6787** | **Null** — peak_ratio 0.24→0.23, bias 1.8 unchanged |
| **v12** `v12_mixture` | — | Intensity *expression* is the defect | two-rung exceedance mixture `(p1−p2)m1 + p2m2` | UNetV4 + 4 heads | +BCE₂ +band-MSE | **0.2946** | **0.6787 → 0.6744** | **Win** — became the workhorse |
| v13 `v13_cascade` | — | log-MSE is a bad teacher; remove it | cascade bins in **linear** space, 5 truth-masked teachers, no log-MSE | UNetV4 | 5 teachers, grad-balanced | — | — | **No result recorded** |
| v14 `v14_visible` | — | Visible carries info IR can't derive | +vis 0.64 µm + `is_day`, 31→37 ch | v12 | v12 | — | — | Fed v15a/v18; no isolated result |
| v15a `v15a_whereA` | — | Amount losses pollute placement | WHERE-only model, private necks, EMA, vis-dropout | UNetV4→WhereNet | BCE + FSS only | miss **8.6–9.5 px** | — | **Stage gate FAILED** — tied v12's 9.0 px |
| v16 `v16_facl_swin` | — | FACL and/or Swin bottleneck | two independent switches vs v12 0.2948 | +Swin | FACL | — | — | **No result recorded** |
| v17 `v17_modelB` | — | Intensity stage: Swin+FACL+resampling | sigmoid-bounded heads, heavy-tile resampling | Swin | FACL | — | — | **No result recorded** |
| v18 `v18_modelB_cascade` | — | The real two-stage cascade | frozen v15a A + B conditioned on `p1`, `p1·p2c` | Swin | FACL only | **0.2965** | — | **Worse** than v12's 0.2948 |
| **ea01-blend** | 07-18 | Two models' errors partly cancel | `0.5·v12 + 0.5·cascade`, gate cut `p1<0.2`, **no training** | — | — | **0.2915** | **0.6737** | **Best LB in repo** |
| v12 5-fold | 07-19 | — | 5-fold log-space ensemble resubmit | v12 | v12 | — | **0.6744** | Improves on 0.6787 |
| v20-optical | 07-19 | BTDs unrecoverable post-rankgauss | `sw_diff`, `wv_dry` on raw counts | v12 | v12 | **0.2924** | — | Best CV; no LB win recorded |
| v20-texture | 07-19 | Patch texture separates conv/strat | `txt_std`, `txt_grad`, `core_prox` | v12 | v12 | — | **0.6772** | **Worse by 0.0028 — did not transfer** |
| v21 `v21_linear_readout` | — | Two Jensen haircuts + aliasing | linear composition, linear pooling, soft nesting, ordered `m2=m1+softplus`, **MaxBlurPool** | v12 | v12 (log at comparison) | — | — | **No fresh result** (outputs are stale) |
| v22 `v22_oya_dps` | 07-20 | Oya split × DPSformer heavy branch | detection×intensity, wet-only + LDS `1/ρ̂(y)`, full-res heavy branch, bin-restricted Dice, seam blend | v21 | multi | — | — | **Built, never run** |
| v23 `v23_two_tower` | 07-20 | Two questions → two networks | fully independent placement + intensity U-Nets, 144→72→36, `robust` norm | 10.2M, two-tower | log-MSE + ω·sorted-tail MSE | **0.3049** | — | Run 1 **crashed** ep8; run 2 patched |
| v24 `v24_corrector` | 07-21 | Frozen base + heavy corrector | dilated no-pool corrector, threshold router, log-space residual | +2.06M | anchor + heavy-band + L2(res) | **0.3266** | — | **+0.0217 WORSE** — see §12.5 |
| v24_diagnosis | 07-22 | *(read-only forensics)* | 12-section pre-registered diagnosis | — | — | — | — | **The best artifact in the repo** |
| v25 `v25_dpsformer` | 07-24 | Distributional head beats scalar | DPSformer intensity tower, 5 wet-conditional bins + expectation, CRPS | 17.6M | wBCE + CRPS/FSS/Huber | **diverged** | — | Run 1 failed (broken gate, not arch); fix not run |
| v26 ×3 | 07-24 | No-downsample token corrector | frozen base + token transformer + hard/soft category gate; rebased onto v23, v12, v20 | +1.96M | log-RMSE / linear+FACL | — | — | **Built + smoke-tested, never run** |
| v20+v12 ens | 07-24 | Cousin variance reduction | log-space blend of two 37/31-ch models | — | — | — | — | **Built, never run** |
| v27 `v27_heavy_router` | 07-24 | A dedicated heavy detector | UNetV4 trunk + route head + location head | 3.05M | BCE + wBCE + FSS | — | — | Built; superseded by v28 |
| **v28** `v28_heavy_router_tf` | 07-26 | Transformer heavy detector | 37ch@144 → patch-embed 72 → 4 DPSformer blocks + UNet side-path | 1.35M | wBCE+Tversky / wBCE | **CSI 0.150 @k=1** | — | **Run** — see §13 |
| **v29** `v29_unet_transformer` | 07-27 | Exact reduction + label curriculum | 164→82→**41 by exact learned stride-2 conv**; curriculum y>0.1→y>2→y>5 | UNet+8 TF blocks | (1−a)·wBCE + a·FSS(3) | **CSI 0.1764** | — | **Run — +0.014 CSI over v28** |

---

# 6. Architecture Evolution

### 6.1 `UNetV3` / `UNetV4` — the trunk that survived everything

Three encoder levels (96→48→24→12), base width 32, bottleneck 256ch @ 12×12. **Global self-attention
over 144 tokens** at the bottleneck, depth 2, heads 4, MLP ratio 2×. Satellite identity injected as
a single 256-vector added uniformly to all 144 cells. ~3.05M params. [F:
`v12_architecture_report.md`]

**Why this survived.** Section 9 of your own architecture report contains the honest critique:
"attention is **global already** (every token attends to all 144), so spatial context is not the
limitation — capacity and conditioning are." It also flags the satellite conditioning as **weak**:
"a global additive shift only — no per-channel scale, no spatial modulation. It cannot change *how*
features interact per satellite (a FiLM `γ⊙b + β` or cross-attention would)." [F] **FiLM
conditioning was identified as a lever and never implemented.** [I: this is a real, cheap, untested
idea you should mention in an interview.]

### 6.2 Head evolution — where the real design work happened

**v4 dual head.** `pred_log = σ(logits) · softplus(int)` — one gate × one amount, log1p space.

**v12 two-rung exceedance mixture** (the most successful architectural change):
```
p1 = σ(logits)                     # P(y > 0.1)
p2 = min(σ(logits5), p1)            # P(y > 5), nested
m1 = softplus(int1)                 # E[log-rain | 0.1 < y ≤ 5]
m2 = softplus(int2)                 # E[log-rain | y > 5]
pred_log = (p1 − p2)·m1 + p2·m2     # three exclusive probability bands
```
**Motivation.** One head regressing log-rain under log-MSE sits below the linear conditional mean
(Jensen), and `y ≥ 5` pixels carry ~82% of squared error. v8 attacked this with tail-weighted MSE
and exploded (unbounded gradients). v12 attacks the *same bias* through a **bounded** path: two
plain BCEs give bounded gradients, and each intensity head is graded **only inside its own band** —
"given it's heavy, how heavy" is an easier regression than "how heavy, including maybe zero." [F:
`v12_mixture.ipynb` MD[0]]

**Two details that show engineering maturity.** (a) The `logits5` head's final bias is initialised to
**−4.0**, because `σ(−4) ≈ 0.018 ≈` the measured `y>5` base rate — so the mixture does not start
dumping heavy-band water everywhere. (b) All four heads share **one decoder**: "a private decoder for
the 1.6%-positive heavy rung is the v10 mistake." [F]

**v21 read-out fixes** (built, unrun): compose the mixture and pool in **linear mm/hr** rather than
log — removing *two* Jensen haircuts, one at composition and one at every peak during 96→41 pooling.
Plus soft nesting `p2 = p1·σ(logits5)` (both gates get gradient everywhere; `logits5` becomes a clean
`P(heavy|wet)`), and **ordered intensities** `m2 = m1 + softplus(·)` so the heavy expert cannot
free-wheel on the 98% of pixels its band loss never sees — explicitly framed as an
*unsupervised-extrapolation transfer risk*. [F: `v21_linear_readout.ipynb` MD[0]] [I: this is a
first-rate piece of reasoning; the composition bug it identifies is quantified elsewhere as
structurally capping v12/v20 output near ~3.7 mm/hr — see §12.4.]

### 6.3 Bottleneck experiments

| Variant | What | Result |
|---|---|---|
| Global attention (144 tokens) | v3 baseline, 2 pre-norm blocks | Kept throughout; **A/B vs `use_attention=False` never recorded** |
| **Swin** (v16/v17/v18) | W-MSA/SW-MSA pair, window 4, shift 2, relative-position bias, absolute pos dropped | Fully specified (`v16_swin_bottleneck.tex`, 12.8 KB, derived from scratch), implemented, **no isolated result recorded** |
| MaxBlurPool (v21) | Zhang 2019 anti-aliasing: dense-max → fixed [1,2,1] binomial blur → stride-2 | **Zero learned parameters, therefore zero transfer risk** — the explicit selection criterion |

[I] The Swin substitution is well-motivated on paper but the repo cannot support a claim that it was
evaluated. Do **not** put "tested a Swin bottleneck" on a résumé without finding the run log.

### 6.4 The two-tower rebuild (v23)

Two **completely independent** U-Nets sharing only the normalized input: a placement tower (weighted
BCE → `p1`) and an intensity tower (trained on **wet pixels only** → `m`, `M = expm1(m)`). Final
prediction `pool₄₁(p1 · M)`. ~10.2M params. 144→72→36 with bottleneck attention at 36×36. [F]

**Rationale (Oya):** "Two questions with different error structures and different optimization
landscapes get two networks, not two heads on a shared trunk." [F: `v23_two_tower.ipynb` MD[0]]

**Result: fold-0 tile RMSE 0.3049, pooled pixel RMSE 0.6706** [F: `v25_proposal.md` §2] — i.e.
**worse than v12's 0.2946**. This is important and easy to misremember: the sophisticated two-tower
rebuild scored *below* the simpler shared-trunk mixture head on CV.

### 6.5 Detector-only architectures (v27→v29)

The last phase abandons regression entirely and builds a **standalone heavy-rain detector** scored by
**CSI**, on the theory that a high-precision gate is the missing component every corrector needed.

**v29 geometry is the sharpest architectural idea in the repo.** Input 164 → patch-embed 82 → final
`conv3×3 stride 2 → 41`. The justification: **41 is prime, so 82/164/328 are the only grids that
reach it by integer stride — 128/256 cannot.** Each output cell sees exactly one 2×2 block, learned
rather than averaged. Eight transformer blocks (EffAttn sr=8 + Mix-FFN) at 64×82×82, interleaved
with a full symmetric U-Net whose every stage output is projected to 64ch, resized to 82², and
**added** into the token stream. [F: `v29_unet_transformer.ipynb` MD[0], memory
`v29-pooling-fix-flattens-k-curve`]

---

# 7. Loss Function Evolution

This is the richest thread in the project. Ten distinct objectives, most with an explicit
neutral-setting gate so the previous version is exactly reproducible.

### 7.1 Log-space MSE + BCE (v3/v4) — the anchor

`l_mse + 0.3·l_bce`, both validity-masked. Log1p compresses the tail; BCE teaches the wet/dry gate.

### 7.2 Focal BCE (v7) — **neutral**

`α_t·(1−p_t)^γ·BCE`, α=0.75 upweights the scarce wet class, γ=2 down-weights easy pixels. Reduces
exactly to plain BCE at α=0.5, γ=0.

**Result: fold-0 0.2972 vs baseline 0.2973; LB 0.6899 vs 0.6918 (~0.002, within noise).** [F]
**Why it was neutral, from the ladder:** baseline recall was already 0.77 and heavy-pixel recall
0.97. **Detection was never the bottleneck.** [F: `v9_proposal.tex` §3]

### 7.3 Tail-weighted log-MSE (v7 arm / v8) — **failed instructively**

`ω = (1 + clamp(y, max=40))^β`. The reasoning is genuinely elegant: `(1+y)` is *exactly* log1p's
local stretch factor (`dy/dt = 1+y`), so **β=2 recovers the linear metric, β=0 recovers v4, β=1 is
the middle ground.** [F: `v7_loss.ipynb` MD[0]]

v8 then **scheduled** β from 0→2, on the argument that at β=2 a heavy pixel carries up to ~1681×
weight and hitting a cold model with that from step 0 lets a handful of possibly-unlearnable tail
pixels dominate before the model learns the bulk.

**Result: catastrophic.** Tail bias moved from −7.4 toward 0 and tail-RMSE fell 8.9→5.7 — *the
direction worked* — but **tile RMSE went 0.31 → 0.61**, because the **false-alarm share of error
exploded from 3.5% to 55%** and gradients destabilised (`‖g‖max: 2.5 → 12 → non-finite`).
[F: `v9_proposal.tex` §3]

**The lesson, stated in your own words:** "The model put more rain, in the *wrong pixels*." A loss
that rewards magnitude without supplying placement information will find magnitude — anywhere.

### 7.4 Neighborhood / spatially-enhanced losses (v11) — **null result**

Three terms at scales n ∈ {3, 7}:
- **FSS on the gate:** `Σ(p̂−p̄)² / (Σ(p̂²+p̄²)+ε)` where `p̂ = avg_pool(prob·mask, n)` — match the
  *wet-area fraction* over patches, tolerant to sub-n/2 shifts. Targets the 1.8× halo.
- **Neighborhood mean-pool MSE:** right *total* water per patch. "Gradient at a misplaced core says
  'move mass here', not 'delete it'."
- **Neighborhood max-pool MSE:** right *peak* per patch, aimed at the 0.24 peak-ratio.

**Papers cited in the notebook header:** Lagerquist & Ebert-Uphoff 2022 (spatially enhanced loss
functions / SELF); Roberts & Lean 2008 (FSS). [F: `v11_nbhloss.ipynb` MD[0]]

**The calibration mechanism is the interesting part.** Epoch 1 trains on the *pure anchor*; then a
one-shot **gradient-norm calibration** measures `‖g_anchor‖`, `‖g_fss‖`, `‖g_nbh‖` on the live model
in fp32 (no AMP — "gradient norms must be measured unscaled") and sets
`λ = 0.15·‖g_anchor‖/‖g_term‖`, so each side-payment contributes ~15% of the anchor's *pull on the
weights* — matching gradients, not raw loss values. [F: `calibrate_lambdas`, cell 18]

**Result: null.** LB 0.6787 ≈ tie. peak_ratio stuck at 0.23–0.24, area bias stuck at 1.81, 5–20 mm
band bias unchanged. [F: `modelv11_bestlb.ipynb` cell 24 ladder]

### 7.5 Band-conditional (truth-masked) intensity losses (v12) — **the win**

```
b1 = mask·wet·(1−heavy)    # 0.1 < y ≤ 5
b2 = mask·heavy            # y > 5
l_band = Σ((m1−t)²·b1)/Σb1 + Σ((m2−t)²·b2)/Σb2
loss = l_mse + 0.3·l_bce + 0.3·l_bce5 + 0.2·l_band
```
`l_bce5` is deliberately **not** class-reweighted: "the mixture needs **calibrated** P(y>5), not
boosted recall." [F: `v12_architecture_report.md` §5.4] [I: correct, and a distinction most people
get wrong.]

### 7.6 The v13 five-teacher cascade — one head per teacher, masks from truth

| teacher | head | supervised where |
|---|---|---|
| BCE on pooled p1 | p1 | all valid px |
| FSS(3,7) on p1 | p1 | all valid px |
| BCE on pooled p2 | p2 | **wet px only** (conditional question) |
| Huber(β=1) | m1 | true 0.1–5 px |
| Huber(β=5) | m2 | true >5 px — "bounded pull per px = v8-proofing" |

Two rules stated explicitly: **masks come from truth, never from the prediction**, and reconstruction
`rain = p1·((1−p2)·m1 + p2·m2)` happens in **linear** space so nesting is automatic (a product, no
`min()`, no dead gradient zone). Grounding cited: "95% of a heavy pixel's 3×3 ring is wet; isolated
heavy px = 0.02%." **log-MSE removed entirely.** [F: `v13_cascade.ipynb` MD[0]] **No result
recorded.**

### 7.7 FACL — Fourier Amplitude and Correlation Loss (v16/v17/v18)

Replaces the log-MSE + band-MSE amount anchor with FACL (FAL/FCL, `P(t)` cosine schedule 1→0),
scheduled "exactly as Yan et al. 2024", applied in **linear** rain space with gates detached so it
trains only `m1, m2`. Intensity heads become **sigmoid-bounded** under FACL, citing Yan et al.'s
finding that this prevents FCL's early scale-drift. A **Fourier-amplitude arm** (`fal_loss`) also
exists in the v11/v12 codebase, gated off by default — rationale: "the amplitude is exactly
translation-invariant → zero position penalty." [F]

**Your own honest expectation, written before the run:** "per the corpus, FACL trades pixel-RMSE for
sharpness; the guardrails keep the best-RMSE checkpoint regardless." [F: `v17_modelB.ipynb` MD[0]]
**No isolated FACL result is recorded.**

### 7.8 LDS — Label Distribution Smoothing (v22)

`w = 1/ρ̂(y)`, a smoothed density of the GPM labels, applied to the wet-only intensity L2. Sourced
from Oya via the booklet, which ranks it "the single best effort-to-payoff ratio available to us
(+0.057 CSI at extremes, free, no cost elsewhere)". Flagged as "a loss-only change carrying
essentially no transfer risk." **Built into v22 with an ablation flag `use_lds`; v22 was never run.**
[F]

### 7.9 The sorted-tail MSE (v23) — and the crash it caused

`L_int = log-MSE(main) + ω·tail-MSE(sorted)`. The tail term sorts each tile's wet pixels by amount —
**prediction and truth sorted independently** — and applies plain linear MSE to the top `tail_q`
fraction: a **placement-agnostic match of the heavy-rain spectrum**, aligned with the linear metric.
ω ramps 0.5→5. [F]

**Run 1 died at epoch 8 with non-finite loss.** The post-mortem is unusually precise: `M =
expm1(softplus(m))` is unbounded, and with a plain linear MSE tail the gradient scales as `e^m` —
**267× the main term at M=20, 9000× at M=148** — while `expm1` overflows fp16 at `m > 11.09`.
Observed grad-norm **710 vs v20's 5.1**. Also, `bce_wpos = 2.0` caused placement over-forecast
(precision 0.21, bias 4.57). **Patch:** soft cap `m ← CAP·tanh(m/CAP)` (M ≤ 80), Huber tail computed
in fp32, ω 0.05→0.5, `bce_wpos → 1.0`. [F: `RUNS.md` 2026-07-20]

### 7.10 CRPS over ordered bins (v25) — designed, never run

`CRPS = Σₖ wₖ·(CDF_pred(k) − 1{y ≤ edgeₖ})²` over 5 **wet-conditional** bins with `vₖ = E[y|bin k]`
measured from training data, output `M = Σₖ Pₖ·vₖ`.

**The argument for it is the best loss reasoning in the repo:** CE treats classes as unordered, so
"predicting 0.2–5 when truth is >25 costs the same as predicting 10–25"; CRPS is distance-aware and
is a **proper scoring rule**, so its minimiser is a calibrated distribution whose **mean is the
conditional mean** — which is exactly what squared error wants. And a distributional head "gives the
tail its own logit, so high values are reached **through probability mass rather than through a large
multiplier**", which structurally rules out v24's degenerate solution. [F: `v25_proposal.md` §5.2,
D2]

You also identified its ceiling yourself: with `v₄ = 34.44`, `M` can never exceed 34.44 even at
`P(bin 4) = 1`, while true `E[y | y>40] = 49.46`. Listed as **unresolved**. [F: O2]

### 7.11 Linear vs log — the resolved fight

Recorded as a standing decision [F: memory `linear-not-log-metric-aligned`], with one theoretical and
one measured argument:

1. For right-skewed data the minimiser of squared error in log space sits near the **geometric
   mean**, which is below the arithmetic mean. A log-RMSE-optimal predictor **structurally
   under-predicts the tail** — so using log to fix tail under-prediction is self-defeating.
2. **Measured:** in v24 run 4, the log-space anchor improved every epoch (0.1611 → 0.1554) while the
   linear tile RMSE it was supposed to track got **worse** (0.3266 → 0.3319). They pull in opposite
   directions.

Huber was also rejected as the anchor: falsification test T2 showed it converges to the **median**,
which for skewed data is again below the mean.

---

# 8. Spatial Modeling Experiments

Framed as **Problem → Hypothesis → Intervention → Result → Conclusion**.

### 8.1 The oracle wall — the study that reframed the whole problem

**Problem.** Stuck at ~0.69 with no idea whether the ceiling was tuning or information.
**Intervention.** Score "cheating" predictors built from the ground truth itself. [F:
`v9_proposal.tex` Table 1]

| Predictor | Tile RMSE |
|---|---|
| predict zero everywhere | 0.746 |
| per-location climatology (in-sample) | 0.798 |
| oracle tile **median**, painted flat | 0.718 |
| **oracle tile *mean*, painted flat — THE WALL** | **0.677** |
| oracle mean + **perfect wet/dry mask** | **0.594** |
| our v4 submission (LB) | 0.6918 |
| our v7 submission (LB) | 0.6899 |

**Result.** A predictor that knows each tile's exact mean rainfall but has *no idea where it sits
inside the tile* already scores 0.677 — and the entire competitive pack sat at or just above that.
**Perfect "how much" was already achieved; the score was decided by "where."** The 0.677→0.594 jump
is pure localisation, worth ~2.5× the entire top-to-pack gap.

**Supporting decomposition.** Per-tile squared error factors exactly:
`MSE = ē² (amount) + Var_p(e_p) (placement)`. On fold-0, **~94% is the placement term**. [F]

**Conclusion.** "The lever is placement, and placement is an information + architecture problem, not
a loss problem." This is the thesis statement of v9a through v18.

### 8.2 Feed the where-signal (v9a) — **worked**

Four channels chosen for localisation, all night-safe and present on all three sensors: `wv62`
(storm environment: fed or dying), `co2` (cloud-top height: rain-making core vs flat anvil),
`updraft = 3.9−window` (small-ice signature of fresh violent updrafts), `height = window−13.3`
(tower thickness). **Loss deliberately frozen at v4** to isolate the channel change.
**CV 0.2955, LB ~0.679, +0.013 LB.** [F]

### 8.3 Process the where-signal (v10) — **CV win, LB loss**

Siamese weight-shared per-frame encoder (batch-fold `B,T,C,H,W → B·T,C,H,W`), **compare blocks at
every scale** fusing `[F_C, F_C−F_B, F_B−F_A]` via 1×1 conv — "the learned, all-band, multi-scale
generalisation of tdiff" — plus internal resolution **96→144** (native for goes/meteosat, so the
placement signal survives the front door), bottleneck 12²→18², heads 4→8.

**CV 0.2942 (best at the time). LB: lost.** [F: memory] **This is the single most important negative
result in the project** and it set the evaluation policy for everything after.

### 8.4 Grade patches, not pixels (v11) — **null**, see §7.4

### 8.5 Separate the questions entirely (v15a) — **the stage gate that said stop**

**Hypothesis:** placement is bad *because* the amount losses pollute the shared trunk. Build a
WHERE-only model (v14 trunk + vis, BCE + FSS only, private necks, EMA 0.999, vis-channel dropout
0.15 so the model must survive without daylight) and check whether its localisation beats v12's.

**A pre-registered decision rule was written before the run:** "≤7 px or ≥30%-within-3 → build Model
B. ~9 px tie → info ceiling; stop." [F: `where_modela1.ipynb` cell 21]

**Result [F, verbatim from the notebook output]:**

| field | median miss | ≤3px | ≤8px | corr(heavy) |
|---|---|---|---|---|
| v12 reference (all) | 9.0 px | 21% | 47% | 0.18 |
| p1 (wet) | 8.6 px | 19% | 47% | 0.16 |
| p2 (heavy\|wet) | 9.5 px | 20% | 44% | 0.17 |
| joint p1·p2 | 9.0 px | 20% | 46% | 0.18 |

**A dead tie.** By your own rule this meant *information ceiling — stop*.
[I] **Model B (v17/v18) was built anyway, and lost** (0.2965 vs 0.2948). This is the clearest
instance in the repo of a correct pre-registered gate being overridden, and it is worth owning in an
interview: the discipline was there, the follow-through wasn't.

**The v15 dashboard diagnosis is also damning and valuable** [F: memory `v15-inspection-dashboard`]:
val Himawari `p1max` median **0.023** vs eval **0.761** — the model fires hard on eval where it is
silent on val. And `p2@heavy = 0.061` vs `p2@lightwet = 0.035`: the heavy head learned a **base
rate**, not *where-heavy*.

### 8.6 Two-stage cascade (v18) — **worse, plus a result that reframes "sharpness"**

Frozen Model A supplies `p1` and `p1·p2c` as **conditioning channels**; Model B outputs only `m1,
m2`; reconstruction uses A's gates as constants so gradient reaches only the amounts.

**Result: val tile-RMSE 0.2965 vs v12's 0.2948 — worse.** [F: `modelb_pmloss.ipynb` cell 23]

**Two diagnostics from that same cell are more valuable than the score:**

1. **Gate ceiling.** On truth > 20 mm/hr pixels (n=2645), `P_heavy` quantiles p10/p50/p90 =
   0.051/0.394/0.837, and **30.5% of those pixels have a frozen-gate ceiling below the truth** — the
   cascade's bottleneck was Model A's gates, not Model B's loss.
2. **The blur test.** Gaussian-blurring the prediction *improves* the metric:

| σ | tile RMSE |
|---|---|
| 0.0 | 0.2965 (baseline) |
| 0.5 | 0.2958 |
| **1.0** | **0.2953** |
| 1.5 | 0.2955 |
| 2.0 | 0.2962 |

**The model was sharper than the metric rewards.** [I] This is a genuinely counter-intuitive finding
and it quietly undermines the whole "sharpen the cores" research direction that v11 through v25
pursued: under mean-of-tile linear RMSE with imperfect placement, hedging is *rational*. You
articulate the mechanism yourself in `v25_proposal.md` O1: for a 50 mm/hr storm misplaced by 2 px,
committing costs 50²+50² = 5000, predicting nothing costs 2500, **hedging 25 across both costs
1250.**

### 8.7 Anti-aliased pooling (v21) — right idea, zero-risk framing

Naive `MaxPool2d(2)` violates Nyquist and folds fine-scale content into corrupted coarse patterns.
MaxBlurPool (Zhang 2019) replaces each encoder pool with dense-max → fixed [1,2,1] binomial blur →
stride-2 subsample. **Selected specifically because it has zero learned parameters and therefore zero
transfer risk.** [F]

### 8.8 Exact integer-stride reduction (v29) — **the measured spatial win**

**Problem.** `adaptive_avg_pool(72→41)` dilutes each hot cell with ~3 cold neighbours, pushing true
heavy cores **down the ranking**.
**Intervention.** 164 → 82 → `conv3×3 stride 2` → 41, exact (`floor((82+2−3)/2)+1 = 41`), each output
cell seeing exactly one 2×2 block, **learned not averaged**. Justified by 41 being prime.
**Result [F: memory `v29-pooling-fix-flattens-k-curve`], same fold-0 val set, prevalence 0.43%:**

| k (freq-bias) | v28 CSI | v29 CSI |
|---|---|---|
| 1.0 | 0.150 | **0.169–0.171** |
| 1.8 | ~0.162 | **0.1764** |

**And the deeper result: the k-curve spread collapsed from 0.012 to ~0.002**, and optimal k moved
from ~1.8 down to ~1.2–1.5. **Interpretation (yours, and I agree):** the k=1.8 over-forecasting was
*compensating for a corrupted ranking*. With exact reduction the cores keep their rank, so little
over-forecast is needed — **and a flat k-curve is better for transfer, because the k choice stops
being load-bearing under climate shift.**

---

# 9. Two-Stage / Problem-Decomposition Experiments

Verified thresholds, read from code: **`wet_thr = 0.1 mm/hr`**, **`heavy_thr = 5.0 mm/hr`**
(`CFG.heavy_thr = 5.0`, `wet = (y > 0.1)`, `heavy = (y > CFG.heavy_thr)`). The `0.2 mm/hr` in your
prompt appears only as a **bin edge** in the v25 distributional design and as the v24 corrector's
`cat_thr`-adjacent `p1 < 0.2` gate cut — **not** as a training threshold. [F]

Five distinct decompositions were attempted:

| # | Decomposition | Form | Status | Result |
|---|---|---|---|---|
| 1 | **Wet/dry × amount** (v3–v11) | `σ(logits)·softplus(int)` | Implemented + evaluated | The workhorse |
| 2 | **Two-rung exceedance mixture** (v12) | `(p1−p2)m1 + p2m2`, nested `p2 ≤ p1` | Implemented + evaluated | **Best CV/LB of the shared-trunk family** |
| 3 | **Cascade with read-only conditioning** (v13) | bin 2 sees `detach(p1)`, `detach(log1p(m1))` — reads bin 1, cannot push on it | Implemented, **not evaluated** | — |
| 4 | **Explicit two-model cascade** (v15a → v17/v18) | frozen WHERE model A → amount model B | Implemented + evaluated | **Worse** (0.2965 vs 0.2948) |
| 5 | **Oya two-tower** (v22/v23) | fully independent networks, `pred = pool(p1·M)`, intensity trained wet-only | Implemented + evaluated | **Worse** (0.3049) |
| 6 | **Frozen base + heavy corrector** (v24, v26×3) | residual expert + router | v24 evaluated; v26 built only | **+0.0217 worse** |
| 7 | **Standalone heavy detector** (v27/v28/v29) | route head + location head, CSI-scored | v28/v29 evaluated | v29 best, CSI 0.1764 |

**The motivating principle is stated explicitly in your own text** — this is not my interpretation:
"Two questions with different error structures and different optimization landscapes get two
networks, not two heads on a shared trunk" [F: v23]; and "the intensity head is graded on **wet
pixels only** — it never spends capacity learning to output zero" [F: v22].

**The blunt summary:** *every* explicit decomposition scored worse on CV than the implicit one (v12's
shared trunk with a mixture head). [I] The most plausible reading, supported by the v18 gate-ceiling
number, is that hard-splitting converts a soft, jointly-optimised trade-off into a **hard information
bottleneck at the interface** — Model B cannot recover what Model A's gate ceiling threw away.

---

# 10. Literature-Inspired Experiments

The repo contains **two full LaTeX literature surveys you wrote**: `report/` (11 chapters,
"Divide-and-Conquer Architectures for Rainfall Prediction") and `booklet/` (17 chapters, "Ten Ways
to Split a Rainfall Problem", including from-scratch primers on NNs, architectures, training, and
metrics), plus `rainfall-booklet.tex` at 185 KB. This is a substantial, real piece of work.

| Paper / idea | Core idea | How adapted here | Where | Status |
|---|---|---|---|---|
| **Oya** (2-stage detection+regression from geostationary IR) | `rain = P(wet) × E[intensity\|wet]`; wet-only intensity supervision; LDS `1/ρ̂(y)` | Two-tower v23; detection×intensity v22; LDS built with ablation flag | v22, v23 | **Implemented; v23 evaluated (0.3049), LDS never run** |
| **DPSformer** (arXiv:2509.25208) | Long-tail as *representation deficiency*; SegFormer backbone + parallel full-res spatial branch + channel-attn/similarity-resample fusion; Dice on heavy classes only; BLV; LA | Full intensity-tower redesign; heavy branch in v22; transformer blocks in v28/v29 | v22, v25, v28, v29 | **v25 run 1 diverged; v28/v29 blocks evaluated** |
| **RectiCast** | Corrector trained on the backbone's *actual* output; residual targets; router from **predicted, never true** values | v24 router: "never from `y` — that is RectiCast's trap, *the single most likely way our design fails silently*" | v24 | **Implemented + evaluated — failed** |
| **Lagerquist & Ebert-Uphoff 2022 (SELF)** + **Roberts & Lean 2008 (FSS)** | Spatially-enhanced losses; fractions skill score | FSS(3,7) on the gate, differentiable, as a ~15% side-payment | v11, v13, v15a, v27, v29 | **Implemented + evaluated — null in v11, retained as a detector loss** |
| **FACL — Yan et al. 2024** | Fourier amplitude + correlation loss; scheduled `P(t)`; sigmoid-bounded outputs to prevent scale drift | Replaces the amount anchor in linear space, gates detached | v16, v17, v18, v26 | **Implemented, no isolated result** |
| **Zhang 2019 (anti-aliased CNNs)** | MaxBlurPool | Every encoder pool | v21 | **Implemented, not separately evaluated** |
| **PA-Net** | Intensity-routed MoE with a **hard CDF-derived budget**; only expert *identity* learned | Booklet's recommendation: "take the CDF-derived hard budget, leave the attention engineering" | design docs | **Considered; informed v24's threshold router** |
| **ReFine** | Cheapest expert = fine-tune a frozen copy; **exclusive tail training is worse than mixed** | Drove v22's "overlapping window" rule (`heavy_branch_thr < heavy_thr`) | v22 | **Design-only** |
| **Leadsee-Precip** | Information-balance weighting `W ∝ [−log P(y)]^τ` | Named as the loss-only control any architecture must beat | booklet | **Considered only** |
| **PointRend, ClassSR, HRNet, BiFPN, Cascade R-CNN, UCTNet** | Compute-where-it's-hard; difficulty routing; maintain-don't-recover resolution; learned multi-input fusion; distribution matching; uncertainty gating | Synthesised into 3 candidate architectures in `heavy_rain_specialist_design.md` | design doc | **Considered; principles P1–P4 extracted** |
| **Vicente 1998 (Auto-Estimator), PERSIANN-CCS, Adler–Negri, Rosenfeld** | Growth correction; patch texture features; convective/stratiform separation; small-ice updraft proxy | v20 feature groups; `channel_audit_report.md` recommendations | v20 | **`texture` evaluated — LB 0.6772, worse** |

**Two things worth calling out about how you used the literature.**

First, the booklet's synthesis chapter ends with a **transfer-risk override** that is unusual and
correct: *"Every architecture in this booklet was validated on data drawn from the same climate as
its training set. None of them tested the thing that binds us. Judge every candidate by how much
learned, climate-specific machinery it adds."* [F]

Second, `heavy_rain_specialist_design.md` has an explicit **"§6.1 The assumption that undermines all
three candidates"** section, where you note that a large share of the heavy-rain deficit the whole
document is designed around was traced to a **composition bug**, and that *"the true residual
heavy-rain deficit has not yet been re-measured on a correct-composition model."* [F] Writing that
paragraph, at the top of your own 32 KB design doc, is the single clearest evidence of research
honesty in the repo.

---

# 11. Training / Optimization Experiments

**Methodologically meaningful:**

| Item | Detail | Evidence |
|---|---|---|
| **Location-grouped 5-fold CV, satellite-balanced** | Plain `GroupKFold` can starve a fold of one satellite's rows, starving its embedding; instead, locations sorted by size are greedily dropped into the fold with the fewest rows *for that satellite* | `v4_cv.ipynb` MD[5] |
| **Leak-free per-fold normalization stats** | Stats from that fold's train locations only; **cache filename embeds a hash of the sorted train-location list**, so a changed split cannot silently load stale stats | `v4_cv.ipynb` MD[7] |
| **Gradient-norm loss balancing** | One-shot, on the live model, fp32/no-AMP, 3 batches; λ set so each auxiliary term's *weight-gradient* pull is 15% of the anchor's | `calibrate_lambdas` |
| **OOF-fitted drizzle threshold** | Candidate thresholds from wet-pixel percentiles, scored on **pooled OOF** covering every location once — replacing v3's tune-and-report-on-the-same-holdout | v4 §10 |
| **Sanity-check suite before every long run** | shape/finiteness → **wet-pixel** clip saturation → parameter budget assertion → 300-step 4-tile overfit test ("loss did not collapse → gradient problem") | every notebook §8 |
| **Non-finite loss tripwire** | Raises immediately with the mse/bce split printed, rather than training through NaNs | v3+ |
| **EMA (0.999) + input-channel dropout** | v15a: vis-channel dropout 0.15 so the model must survive without daylight | v15a |
| **Heavy-tile resampling** | Tiles with ≥5% of pixels >5 mm/hr oversampled ×1.5 (2,718 of 30,547) — chosen as FACL-safe (pure unweighted tiles into the FFT) | v17/v18 |
| **Warm restart** | v28: LR warmup+cosine with 1 warm restart to escape a basin after early stop → **+0.002 CSI (0.148→0.150), "keep, don't tune"** | memory |
| **Curriculum with per-stage LR restart** | v29: y>0.1 → y>2 → y>5 | v29 |
| **Ensembling** | 5-fold `pred_log` average, each fold paired with **its own normalizer** ("the stats are part of the model"); K passes over eval, "slower than one, but the pairing is what keeps the ensemble correct" | v4 §12 |

**Trivial / not worth a résumé line:** lr 1e-3 → cosine, batch 50 → 16 (forced by the 144 grid),
AMP on/off, seed 42, patience 7.

**One training bug worth remembering** [F: memory `denser-proxy-label-beats-target`]: v29 originally
**gated checkpoint saving on the final curriculum stage** — and the best model was in stage 2, so it
was being discarded. The recorded fix: "always allow checkpointing from ANY curriculum stage."

---

# 12. Failed Experiments & What They Taught

Presented as **Hypothesis → Experiment → Result → Interpretation → Lesson**. This section is the
substance of the project.

### 12.1 Optical flow / advection (v5, v6) — falsified by measurement, not by a bad score

**Hypothesis.** The U-Net has to infer advection from stacked frames; make it explicit with dense
Farneback `(u,v)` on the window-IR channel, plus `divergence = ∂u/∂x + ∂v/∂y` to surface the
growth/decay component flow *cannot* separate from motion. v6 followed up on the theory that v5 had
merely mis-*scaled* the flow, replacing the fixed scale with a leak-free per-fold, per-satellite
isotropic scale (which also absorbs each satellite's different native resolution).

**Result.** No CV/LB rows recorded for either. But a **400-sample measurement study** settled it
definitively [F: memory `advection-motion-negligible`]:
- Mid-window cloud displacement: **median 0.89 GPM pixels**; only 23% of tiles exceed 2 px.
- **Advection test:** `corr(cold IR field, log-rain)` = **0.355 plain vs 0.303 shifted** along
  measured motion — and that 0.303 is a *best-of-both-signs upper bound*. Shifting helps in only 13%
  of tiles, and **fast tiles (≥2 px) are hurt more** (0.308 → 0.225).
- Pointwise cold→wet AUC: 0.78 (latest frame) vs 0.76 (oldest) — **recency is nearly irrelevant**.

**Interpretation.** Cloud-top motion is **anvil outflow, not rain-core propagation** — the measured
signal is wrong-signed for the task. And at 0.89 px the effect is sub-pixel on the 41 grid, already
inside the tolerance of v11's 3×3 neighborhood loss.

**Lesson.** *Measure the physical premise before building the architecture.* A whole family of
proposals (flow channels, siamese temporal fusion, any trajectory/advection head) was retired by one
400-sample study — and this later let you reject "cloud movement" channels in
`channel_audit_report.md` §4C with a citation to your own measurement.

### 12.2 Focal loss (v7) — neutral, and the ladder said why in advance

**Hypothesis.** The model calls wet pixels dry; upweight the scarce wet class.
**Result.** 0.2972 vs 0.2973 CV; LB 0.6899 vs 0.6918 (~0.002, within noise).
**Interpretation.** Baseline gate recall was **0.768** and **heavy-pixel recall 0.966** [F:
`V4_OUTPUTS/stats.txt`]. There was nothing to recall. The actual defect was the opposite:
**precision 0.476, bias 1.61** — the gate paints *too much*, not too little.
**Lesson.** *Diagnose which side of the confusion matrix is broken before choosing a loss.* Focal
loss fixes recall; recall was already 0.97 where it mattered.

### 12.3 Tail-weighted MSE (v8) — the most instructive failure

**Result.** Tail bias −7.4 → ~0, tail RMSE 8.9 → 5.7 (**the intended effect happened**), but tile
RMSE **0.31 → 0.61**, false-alarm error share **3.5% → 55%**, gradients 2.5 → 12 → non-finite.
**Interpretation.** Magnitude weighting attacks the `ē²` (amount) term of the exact decomposition
`MSE = ē² + Var_p(e_p)`, but ~94% of the error is the placement variance term — and the oracle wall
says even driving `ē²` to zero cannot pass 0.677. The model obediently produced more rain and had no
information about where to put it.
**Lesson.** *A loss can only reallocate error along the axis the model has information about.* This
single result justified the entire v9a→v18 placement programme, and it is why v12 later attacked the
same bias through a **bounded** probabilistic path instead of a weight.

### 12.4 Neighborhood losses (v11) — a well-executed null

**Hypothesis.** Pixelwise BCE double-punishes near-miss placement, so the gate draws a safe halo
(bias 1.8) and the intensity head hedges (peak_ratio 0.24, 20–40 mm band bias −23). Grade over 3×3
and 7×7 patches instead.
**Result.** LB 0.6787 ≈ tie. **peak_ratio 0.24 → 0.23. area bias 1.81. band biases unchanged.**
Nothing moved. [F]
**Interpretation.** [I] Two readings the repo supports. (a) The 15% gradient-share calibration made
the side-payments too weak to change the optimum. (b) More likely, given the v18 blur test: the halo
and the flattened peaks are **not artifacts of the loss — they are RMSE-optimal hedging under real
placement uncertainty**, so a loss that merely forgives near-misses cannot buy what the metric will
not pay for.
**Lesson.** *Before shaping a loss to remove a "pathology", check whether the pathology is the
metric's optimum.* The blur test (§8.6) is the check, and it arrived seven versions too late.

### 12.5 The heavy-rain corrector (v24) — the deepest diagnosis in the repo

**Hypothesis.** 0.43% of pixels own 74% of the error, and v23 cannot emit heavy values at all (**zero
predictions above 10 mm/hr** across 16.6M pixels; output compressed into ~[0, 6.5]) [F:
`v25_proposal.md` §2b]. Freeze the base and add a dedicated heavy-rain corrector.

**Design.** 2.06M-param 6-block dilated conv stack at full resolution that **never pools** (heavy
cores are 1–3 px on the 41 grid), reading the raw normalized input plus the base's `m0`/`p1` as
context — *deliberately not* the intensity tower's features, "because those were shaped by a
drizzle-dominated objective, which is the representation deficiency we are trying to fix." Emits a
**zero-initialised log-space residual** so the composite starts identical to the base. Router is a
**percentile rule on the base's own predictions** (never on `y`), "so it is invariant to the base's
global under-prediction bias: a fixed mm/hr threshold would route nothing if the base under-calls
everything." [F: `v24_corrector.ipynb` MD[0]]

**Result: 0.3049 → 0.3266 (+0.0217). Worse in every single epoch.** And — critically — **the
per-band table looked better**, with every heavy-band conditional mean rising. That contradiction is
what made it worth diagnosing rather than discarding.

**The diagnosis** [F: `v25_proposal.md` §3, `RUNS.md` 2026-07-21]:

1. **Δm collapsed to a near-constant multiplier.** Corrected÷base mean per heavy bin: 2.29 / 2.39 /
   2.35 / 2.30 / 2.29. **Spatial std ÷ mean = 0.06.** Probing the saved weights on random input gives
   `Δm > 0` on *every pixel of every probe*. **A 2-million-parameter conv stack learned a scalar.**
2. **Damage decomposition.** Heavy bins: **−1,407,996 SSE (−25.3%)**. Light/dry bins: **+2,756,717
   SSE (+143%)**. Net +1,348,721. **28.9% of all added rain landed on truly dry or sub-0.1 pixels**,
   where `y = 0` so error scales as the multiplier *squared* — a 2.3× gain costs 5.3× the error.
3. **Pathway attribution by exact counterfactual.** Placement change only: **+0.0000**. Intensity
   change only: **+0.0199**. Both: +0.0217. **Δm owns 92% of the damage.**
4. **Ablations on the frozen checkpoint.** Best global scaling (α=0.3): 0.3026 (−0.0023).
   **Oracle gate (Δm applied only where `y>5`): 0.2862 (−0.0187).** As shipped: 0.3266.
   → **Aiming the correction is worth 8× more than scaling it.**
5. **The router was broken.** Precision **0.466**, recall **0.189**; τ calibrated to route 25% of
   training tiles routed only **9.8%** of validation tiles. Root cause: it scores tiles by
   `expm1(m0)` **with the placement probability stripped off** — i.e. *"how hard would it rain if it
   rained"* — which in a dry monsoon climate with cold cloud tops fires constantly.
6. **A control that failed honestly.** Isotonic recalibration of v23 (0 parameters, monotone, fit
   OOF) gave **−0.00275 in-sample but +0.00024 leave-one-location-out.** The apparent gain was one
   location's signal. Your note: *"We report this to show the transfer risk is real and measured, not
   hypothetical."*

**Six conclusions you drew** [F, verbatim]: the heavy-specialist premise is correct; **placement is
not the bottleneck, intensity is**; a residual/additive form invites the constant-multiplier
degenerate solution; a loss supervising only heavy pixels while the output applies everywhere **will**
leak; log-space objectives are anti-correlated with the metric here; **tile-level routing is the
wrong granularity for a per-pixel correction.**

**Lesson.** *An unconstrained residual under a sparse loss will find the cheapest degenerate
solution available — here, a global gain.* And: *the presence of a real, large error bucket does not
imply a corrector can reach it.*

### 12.6 The v23 crash — a numerical failure with a full post-mortem

Non-finite loss at epoch 8. `M = expm1(softplus(m))` unbounded + plain linear MSE on the tail ⇒
gradient ∝ `e^m`: **267× the main term at M=20, 9000× at M=148**; `expm1` overflows fp16 at
`m > 11.09`. Grad-norm **710 vs v20's 5.1**. Patched with a soft cap `m ← CAP·tanh(m/CAP)`, Huber
tail in fp32, ω 0.05→0.5. [F]
**Lesson.** *Metric-aligned (linear) losses on an exponentiated head need an explicit output bound
and fp32 — the alignment is right, the parameterisation was wrong.* Note this is the exact tension
resolved later: v25's `M = softplus(conv)` **removes `expm1` entirely**, making linear MSE stable.

### 12.7 v25 run 1 — diverged, and correctly attributed

All losses rose epochs 1→6 except the spatial auxiliary; the placement tower, **trained from
scratch, never gated**, so `M` flooded and predictions sat at ~2–4 everywhere; tile RMSE 0.94 → 1.57.
**Root cause identified as a broken gate, not the architecture.** Fix specified (warm-start placement
from v23 — *verified to load byte-exact, 210 tensors, 0 mismatch* — plus freeze and LR warmup) and
**never run**. [F: `RUNS.md`]

### 12.8 v20 texture channels — a CV-neutral change that lost on the leaderboard

`txt_std`, `txt_grad` (Sobel), `core_prox`. **LB 0.6772 vs the 5-fold v12's 0.6744 — worse by
0.0028. Not promoted.** [F] Meanwhile v20-**optical** gave the best CV of the project (**OOF
0.2924**) with **no LB win recorded**.
**Lesson.** *Hand-crafted texture statistics are climate-specific in a way physical BTDs are not.*
This directly shaped `channel_audit_report.md`'s final recommendation: add only **9.6 µm ozone**
(the one always-available, zero-redundancy band left on the table), gate SWIR behind `is_day`, and
**"judge every addition by transfer, not CV."**

### 12.9 Router gating (v28) — a clean kill

Multiplying the location map by the tile/route probability, then frequency-matching, gave a
**negative delta in 18 of 19 epochs (−0.004 to −0.027)**. [F: memory `router-gating-fails-tunedk-wins`]
**Interpretation (yours).** The jointly-trained location head on a shared trunk **already encodes the
tile signal**; the router's coarse per-tile scalar is redundant, and with route precision ~0.6 it
wastes budget on wrong tiles.
**Lesson, stated as a rule:** *"Reject any design that feeds a scalar router confidence into a
corrector/gate — that exact signal fails. If building a corrector, feed it the dense 41×41
probability map, not a scalar."*

### 12.10 The curriculum's final stage (v29) — a genuinely surprising result

The curriculum ran y>0.1 → y>2 → **y>5** (the actual target). **It peaked at stage 2 (y>2) with CSI
0.1764, and every epoch of stage 3 scored below it** (best 0.1716, ending 0.159–0.165). [F: memory
`denser-proxy-label-beats-target`]
**Interpretation.** The metric thresholds at a **rate** (top k × prevalence), so absolute calibration
is irrelevant — **only the pixel ranking is scored**. A `y>2` label has ~3% positives vs 0.43%, i.e.
**~7× more gradient signal per batch**, and the ordering it learns transfers directly to y>5.
**Honest caveat you recorded yourself:** three causes are still confounded — (a) sparse target =
weaker signal, (b) the FSS `a` ramp started exactly at the stage-3 boundary, (c) stage 3 restarted at
**full lr=1e-3** (drop to 0.156, partial recovery, then decline = LR-shock signature). Also, stage 2
was **still improving monotonically** when its fixed 4-epoch budget cut it off.
**Lesson.** *Under a rank-based metric, train on the densest label that preserves the ordering, not
on the evaluation threshold.*

---

# 13. What Actually Improved Performance

### Verified leaderboard progression [F, all from `RUNS.md` + `v9_proposal.tex`]

| Submission | LB RMSE | Δ |
|---|---|---|
| v4 (5-fold baseline) | 0.6918 | — |
| v7 (focal gate) | 0.6899 | −0.0019 (noise) |
| v9a (4 aiming channels) | ~0.679 | **−0.013** |
| v11 / v12 5-fold (first) | 0.6787 | −0.000 (tie with v9a) |
| v12 5-fold (resubmit) | 0.6744 | **−0.0043** |
| **ea01-blend** | **0.6737** | **−0.0007** |
| v20-texture | 0.6772 | **+0.0028 (worse)** |

### By category

**Input representation — the largest single win.**
`+wv62, co2, updraft, height` (v9a): **+0.013 LB**, with the loss frozen to isolate the change.
[I] This is consistent with the oracle-wall diagnosis: the bottleneck was information about *where*,
and cloud-top height + updraft signature is exactly that information.

**Architecture / head — the second win.**
The v12 two-rung mixture head reached the best single-model CV of the shared-trunk family (**OOF
0.2946**) and the best single-model LB (**0.6744** as a 5-fold ensemble). Notably, **every larger or
more decomposed architecture that followed scored worse on CV**: v18 cascade 0.2965, v23 two-tower
0.3049, v24 corrector 0.3266.

**Loss — no verified LB win.** Focal neutral, tail-weighting catastrophic, neighborhood terms null,
FACL/LDS/CRPS never isolated. [I] The honest summary: **the loss-shaping programme produced excellent
diagnoses and zero leaderboard points.**

**Ensembling / post-processing — small but real, and the only "free" win.**
- 5-fold log-space ensemble with per-fold normalizers: 0.6787 → 0.6744.
- **ea01-blend, `0.5·v12 + 0.5·cascade` with a `p1 < 0.2` gate cut, no training at all: LB 0.6737,
  CV 0.2915.** Your recorded mechanism: **pixel-noise cancellation.** And your note: *"First CV win
  that transferred."*
- **OOF-fitted drizzle threshold**, 0.090 mm/hr, worth ~0.001 OOF tile RMSE (0.2957 at 0 → 0.2946)
  [F: `modelv11_bestlb.ipynb` cell 22].

**Detector-only track (CSI, not RMSE):** the v29 exact-reduction fix is the largest measured
improvement in that track, **+0.014–0.021 CSI over v28**, plus tuned-k at ~1.8 worth **+0.013 CSI**
over frequency-matching. [F: memory] **Never converted into an RMSE submission.**

---

# 14. Validation vs Leaderboard

**The single most important methodological fact about this project.**

| Signal | Value |
|---|---|
| Fold-0 CV tile RMSE | ~0.295 |
| Leaderboard RMSE | ~0.679 |
| Ratio | **2.3×** |

**Diagnosed cause [F]:** train 20 locations, eval 18, **zero overlap**; eval **input** marginals match
train (cold-fraction 0.16 vs 0.16 per satellite); therefore the gap is **label-distribution shift** —
the eval set is flash-flood-heavy events, not a different sensor regime.

**Structural weaknesses of the local validation, all of which you identified:**

1. **Fold 0 has only 3 locations**, with base RMSE spanning 0.0141 (bihar) to 0.8411 (florida) — a
   **60× range**. Almost every headline number in this repo is a 3-location average dominated by
   one location.
2. **The fold-0 error is GOES-dominated** — per-satellite tile RMSE himawari 0.0097 / goes 0.8024 /
   meteosat 0.2505 [F], while himawari recall is **0.003** (that satellite's tiles are essentially
   all dry in this fold). Any pooled fold-0 improvement is, mechanically, a GOES improvement.
3. **You never confirmed the leaderboard's exact metric** — mean-of-per-tile RMSE vs pooled RMSE vs
   any transform is listed as open risk **R5** in `v25_proposal.md`. [I] Given §17.7 below, this is
   not a pedantic point.
4. Leakage itself was handled well: per-fold stats with hash-keyed caches, location-grouped splits,
   OOF-only threshold fitting.

**Which interventions did what:**

| Intervention | CV | LB | Verdict |
|---|---|---|---|
| v9a channels | ↑ | ↑ | **Both** |
| v12 mixture head | ↑ | ↑ | **Both** |
| ea01-blend | ↑ | ↑ | **Both** ("first CV win that transferred") |
| **v10 siamese + 144 grid** | **↑ (best at the time)** | **↓** | **CV win, LB loss** |
| v20-optical | **↑ (best of project, 0.2924)** | not recorded | **Unknown** |
| **v20-texture** | ~neutral | **↓ (0.6772)** | **LB loss** |
| **v24 corrector** | **↓ (+0.0217)** | not submitted | **Both bad** |
| isotonic recalibration | in-sample ↑ | **LOO-location ↓** | **Single-location artifact** |

**The rule that came out of this**, recorded and thereafter enforced: *judge proposals by transfer
risk first; prefer small, invariance-adding changes (e.g. MaxBlurPool's zero learned parameters, a
rate rule re-derived per domain) and loss-level fixes; treat CV wins as necessary but never
sufficient.*

---

# 15. Final Solution

**Best-scoring submission of record — `ea01-blend`** [F: `RUNS.md` 2026-07-18, LB 0.6737]:

```
pred = 0.5 · pred_v12_f0  +  0.5 · pred_cascade_f0(gate cut: zero where p1 < 0.2)
```
No training. Two frozen fold-0 checkpoints, one linear blend, one gate cut. CV 0.2915 → LB 0.6737,
beating the then-best 5-fold v12 at 0.6787.

**Best single-model pipeline — v12, 5-fold ensemble** [F: LB 0.6744]:

1. **Read** 7 IR bands **by wavelength** per satellite (FCI index shift handled), 3 frames.
2. **Engineer** 10 channels: `window, split, wv73, midir39, sw_ratio, ir85_diff, wv62, co2, updraft,
   height`; plus `tdiff` = window(frame₂) − window(frame₀). → **31 channels**.
3. **Normalize** rankgauss per (satellite, channel), from **that fold's training locations only**.
4. **Resize** bilinear to 96×96 (full frame, never cropped).
5. **Augment** (train only): h-flip 0.5, v-flip 0.5, rot90 k∈{0..3}, applied jointly to x/y/mask.
6. **`UNetV4`**: 96→48→24→12 encoder (base 32, GELU/BN/Dropout2d 0.1) → satellite embedding added as
   a uniform bias to the 256-ch, 12×12 bottleneck → **2 global-attention blocks over 144 tokens** →
   decoder with skips → 4 heads @ 96×96. ~3.05M params.
7. **Mixture:** `p1 = σ(logits)`, `p2 = min(σ(logits5), p1)`, `m1 = softplus(int1)`,
   `m2 = softplus(int2)`, `pred_log = (p1−p2)·m1 + p2·m2` (log1p space).
8. **Pool** `adaptive_avg_pool2d(·, 41)`.
9. **Loss:** `l_mse + 0.3·l_bce + 0.3·l_bce5 + 0.2·l_band`, all validity-masked; `logits5` bias
   init −4.0.
10. **Train:** AdamW 1e-3, wd 1e-4, 10-ep warmup → cosine to 1e-6, grad-clip 1.0, AMP, batch 50,
    early stop on tile RMSE (patience 7), seed 42.
11. **Inference:** 5 fold models, each with **its own fold's normalizer**, average `pred_log`, then
    `expm1`, then apply the **OOF-fitted drizzle floor (0.090 mm/hr)**.
12. **Submit:** one 41×41 float32 GeoTIFF per eval row + `evaluation_target.csv`, zipped.

**Everything after v18 is research that did not reach a submission.** v20 texture was submitted and
lost; v20-optical, v21–v29 have no LB rows.

---

# 16. Final Performance

### Verified (in-repo)

| Quantity | Value | Evidence |
|---|---|---|
| **Best LB RMSE recorded** | **0.6737** (ea01-blend) | `RUNS.md` |
| Second-best LB | 0.6744 (v12 5-fold resubmit) | `RUNS.md` |
| Best CV OOF tile RMSE | **0.2924** (v20-optical) | `RUNS.md` |
| Best CV of a *submitted* model | 0.2946 (v12 fold-0 OOF @ drizzle 0.090) | `modelv11_bestlb.ipynb` cell 22 |
| Best CV blend | 0.2915 (ea01-blend) | `RUNS.md` |
| Oracle wall (flat-painted perfect tile mean) | 0.677 | `v9_proposal.tex` |
| Oracle mean + perfect wet/dry mask | 0.594 | `v9_proposal.tex` |

### Against your stated numbers [P]

- **RMSE 0.6733:** the closest recorded value is **0.6737**. A 0.0004 difference is plausible as a
  later submission (a 5-fold version of the blend, or a re-tuned drizzle) that was never logged —
  `RUNS.md` has empty CV/LB cells for v13–v18 and for everything from v21 on. **Not verifiable
  here.**
- **Global rank 36:** **no rank appears anywhere in the repository.** Not in `RUNS.md`, any notebook
  output, or any report.
- **No public/private leaderboard split is recorded anywhere.**

[I] Both prompt figures are consistent with the repo's trajectory and neither contradicts it. But
they are unverified, and in an interview you should either recover the screenshot or state them as
recollection.

---

# 17. Key Technical Insights

Each tied to a specific experiment.

**1. The metric's ceiling was information, not optimization — and an oracle study proved it before
any modeling.** A flat-painted perfect-tile-mean predictor scores 0.677; the pack sat at ~0.69;
adding a perfect wet/dry mask reaches 0.594. So the entire remaining prize was **within-tile
placement**, worth ~2.5× the whole top-to-pack gap. *(§8.1)*

**2. Under a linear per-tile RMSE with imperfect placement, hedging is rational — so "the model
under-predicts the tail" is not automatically a bug.** The v18 blur test showed Gaussian-blurring the
output *improves* the metric (0.2965 → 0.2953 at σ=1.0). The arithmetic: a 50 mm/hr storm misplaced
by 2 px costs 5000 if you commit, 2500 if you predict nothing, **1250 if you hedge 25 across both**.
Several versions of "sharpen the cores" were fighting the metric's own optimum. *(§8.6)*

**3. A band table conditioned on truth cannot establish fixable bias; only conditioning on the
prediction can.** A perfectly RMSE-optimal predictor *always* shows `pred < truth` in high-truth
bands — that is regression to the mean. v23 scored 0.41 vs 0.41 in the drizzle band (dead calibrated)
while showing 1.29 vs 7.79 in 5–20; the corrector built to close that gap improved every heavy band's
conditional mean and **lost 0.0217 RMSE.** The actionable diagnostic is `E[y | pred]`. *(§12.5)*

**4. An unconstrained residual expert under a sparse loss finds the cheapest degenerate solution.**
v24's 2.06M-parameter dilated stack learned **a global ×2.3 gain** — spatial std/mean 0.06, `Δm > 0`
on every pixel of every probe. And the counterfactual ablations showed **aiming the correction is
worth 8× more than scaling it** (oracle gate −0.0187 vs best global scaling −0.0023). *(§12.5)*

**5. Explicit problem decomposition consistently underperformed implicit decomposition here.** Every
hard split scored worse than v12's shared trunk with a mixture head: cascade 0.2965, two-tower
0.3049, corrector 0.3266. The v18 gate-ceiling measurement gives the mechanism — **30.5% of >20 mm
pixels had a frozen-gate ceiling below the truth**, so the interface itself became the information
bottleneck. *(§9)*

**6. Log-space objectives are anti-correlated with a linear metric on skewed data — measured, not
just argued.** The minimiser of squared error in log space sits near the geometric mean, below the
arithmetic mean. Observed directly: v24's log anchor improved every epoch (0.1611 → 0.1554) while
linear tile RMSE degraded (0.3266 → 0.3319). Huber was rejected for the same reason (converges to the
median). *(§7.11)*

**7. Local CV cannot rank architectures under climate shift; capacity is the least transferable
thing you can add.** v10 (siamese + 144 grid) won CV and lost LB. v20-texture was CV-neutral and lost
LB by 0.0028. Isotonic recalibration gave −0.00275 in-sample and **+0.00024 leave-one-location-out**.
The surviving levers were **information** (v9a channels, +0.013 LB), **bounded reparameterisation**
(v12 mixture), and **zero-parameter changes** (MaxBlurPool, blending, rate rules). *(§14)*

**8. Verify the physical premise of an architecture before building it.** A 400-sample study showed
mid-window cloud displacement is **median 0.89 px** on the 41 grid and that advecting the IR field
along measured motion *reduces* correlation with rain (0.355 → 0.303), because cloud-top motion is
anvil outflow rather than rain-core propagation. That retired flow channels, siamese temporal fusion,
and every trajectory head in one measurement. *(§12.1)*

**9. Non-linear per-channel normalization destroys cross-channel differences — compute BTDs on raw
counts first.** Because rankgauss is a rank warp, `wv62 − window` is mathematically unrecoverable
from normalized inputs. This is the entire reason v20 exists, and it also motivated v23's revert to
affine `robust` normalization (BatchNorm, being affine, cannot undo a rank warp). *(§3)*

**10. Under a rate-thresholded metric, train on the densest label that preserves the ranking.** v29's
curriculum peaked at the **y>2** proxy stage (CSI 0.1764) and every epoch of the y>5 target stage
scored below it — the y>2 label carries ~7× more positive gradient signal and the ordering transfers.
*(§12.10)*

**11. Get the downsampling operator exactly right before tuning around it.** Replacing
`adaptive_avg_pool(→41)` with an exact learned stride-2 conv (164→82→41, exploiting that 41 is prime)
lifted CSI by +0.014–0.021 **and collapsed the tuned-k curve spread from 0.012 to 0.002** — revealing
that the previous over-forecasting was compensating for a ranking corrupted by pooling dilution.
*(§8.8)*

---

# 18. Resume-Worthy Contributions

### Tier A — definitely résumé-worthy (strong contribution + measurable result)

**A1. Oracle-ladder error-budget study that redirected the modeling programme.**
- *Problem:* stuck at ~0.69 with no way to tell tuning ceiling from information ceiling.
- *Method:* scored a ladder of ground-truth-derived "cheating" predictors (zero / climatology /
  flat tile-median / flat tile-mean / mean + perfect mask), plus the exact
  `MSE = ē² + Var_p(e_p)` decomposition.
- *Impact:* proved a flat-painted perfect-tile-mean scores **0.677** while our model scored 0.679,
  and that **~94% of error is the placement variance term** — redirecting six subsequent versions
  from magnitude work to placement work.

**A2. Physics-motivated channel engineering, isolated by freezing the loss (+0.013 LB).**
- *Method:* added `wv62`, `co2`, `updraft = 3.9−10.4 µm`, `height = 10.4−13.3 µm`, all night-safe and
  common to AHI/ABI/FCI, with **per-satellite band indices verified by wavelength** (FCI packs 8
  solar bands first, so fixed-index reads feed Meteosat the wrong wavelengths). Loss held fixed at
  the previous version's to make the comparison attributable.
- *Impact:* **LB 0.6899 → ~0.679, the largest single improvement of the project.**

**A3. Two-rung exceedance mixture head (best single model; LB 0.6787 → 0.6744).**
- *Problem:* one head regressing log-rain under log-MSE sits below the linear conditional mean
  (Jensen), and `y≥5` pixels carry ~82% of squared error; the prior tail-weighting attempt exploded
  (false-alarm error share 3.5% → 55%, non-finite gradients).
- *Method:* `pred = (p1−p2)·m1 + p2·m2` with nested gates `P(y>0.1)`, `P(y>5)` trained by **plain
  BCE (bounded gradients)** and each intensity head supervised **only inside its own band**;
  heavy-gate bias initialised to `σ(−4) ≈` the measured 1.8% base rate; **all heads share one
  decoder**.
- *Impact:* best single-model CV OOF **0.2946** and best single-model LB **0.6744**.

**A4. Forensic diagnosis of a failed 2M-parameter heavy-rain corrector.**
- *Method:* exact-counterfactual pathway attribution (placement-only vs intensity-only vs both),
  frozen-checkpoint α-sweep, oracle-gate ablation, router precision/recall audit, and a
  reliability curve conditioned on the prediction.
- *Findings:* Δm collapsed to a **near-constant ×2.3 multiplier** (spatial std/mean 0.06); **28.9% of
  added rain landed on dry pixels**; **Δm owned 92% of the +0.0217 damage**; **an oracle gate was
  worth −0.0187 vs −0.0023 for the best global scaling — aiming beats scaling 8:1**; the router
  scored tiles by "how hard would it rain *if* it rained" (precision 0.466, recall 0.189).

**A5. Transfer-risk-driven evaluation policy, derived from a documented CV/LB inversion.**
- *Evidence:* a higher-capacity siamese variant won CV (0.2942 vs 0.2955) and lost LB; texture
  channels were CV-neutral and lost 0.0028 LB; isotonic recalibration gave −0.00275 in-sample and
  **+0.00024 leave-one-location-out**.
- *Impact:* every subsequent proposal was ranked by transfer risk first, favouring zero-parameter and
  loss-level changes; documented as a run-log discipline (`RUNS.md`) with a mandatory
  "did it transfer?" column.

**A6. Exact integer-stride output reduction (+0.014–0.021 CSI, flatter operating curve).**
- *Method:* replaced `adaptive_avg_pool(→41)` with 164 → 82 → learned `conv3×3 stride 2` → 41
  (exploiting that **41 is prime**, so 82/164/328 are the only integer-stride grids that reach it).
- *Impact:* heavy-pixel-detection CSI 0.150 → 0.169 at k=1.0 and 0.162 → 0.176 at k=1.8, **and the
  tuned-k curve spread collapsed from 0.012 to 0.002**, making the operating point robust to climate
  shift.

### Tier B — potentially résumé-worthy (good methodology, weaker or partial quantitative evidence)

**B1. Falsification of advection/optical-flow modeling by direct measurement** — 400-sample study;
median displacement 0.89 px; advection *reduces* IR–rain correlation 0.355 → 0.303. Retired an entire
architecture family. *(Strong evidence; the "saved compute" impact is qualitative.)*

**B2. Spatially-enhanced losses with gradient-norm auto-balancing** — differentiable FSS(3,7) plus
mean/max-pool neighborhood MSE, with λ set on the live model so each side-term's *weight-gradient*
pull is 15% of the anchor's. *(Well-engineered; result was null.)*

**B3. Leak-free location-grouped CV with hash-keyed per-fold statistics** — satellite-balanced greedy
fold assignment; cache filenames embed a hash of the sorted train-location set so a changed split
cannot silently load stale stats; thresholds fitted only on pooled OOF. *(Excellent practice; not a
result.)*

**B4. Two literature surveys (11 + 17 chapters) converted into a ranked, transfer-filtered
experiment plan** — Oya, DPSformer, RectiCast, ReFine, PA-Net, Leadsee, WADEPre, KG-AMoE, MP-MoE,
Spatial MoE — with a synthesis that explicitly discounts every paper for having been validated
in-climate. *(Real intellectual work; most of the derived experiments were never run.)*

**B5. Distributional (binned + expectation) intensity head with a CRPS objective** — 5 wet-conditional
bins with `vₖ = E[y|bin k]` measured from data; CRPS chosen over CE because it is distance-aware and
a proper scoring rule whose minimiser's **mean is the conditional mean**. *(Design is excellent and
fully specified with an ablation plan; run 1 diverged on an unrelated gate bug and the fix was never
run.)*

### Tier C — useful background, not a bullet
Rankgauss normalization and the sensor-CDF-matching argument; the v2 stats bug and the validation
guards it produced; the drizzle-threshold OOF fit; the 5-fold ensembling with per-fold normalizers;
the `v12_architecture_report.md` shape-by-shape trace; the interactive inspection dashboards.

### Tier D — omit
Learning-rate and batch-size changes; AMP toggling; seeds; the Kaggle path auto-resolution helpers;
notebook-to-notebook boilerplate copying.

---

# 19. Candidate Resume Claims

Raw factual claims, each traceable. Verify the two marked ⚠ before use.

1. Built an end-to-end satellite precipitation-nowcasting pipeline predicting 41×41 mm/hr rain fields
   from 3-frame, 16-band geostationary imagery across **three sensors (Himawari/AHI, GOES/ABI,
   Meteosat/FCI)**, mapping bands **by wavelength** to correct for per-sensor index ordering.
2. ⚠ Achieved **leaderboard RMSE 0.6733, global rank 36** *(prompt-supplied; best value recorded in
   the repo is **0.6737**, and no rank appears anywhere — confirm before using).*
3. Improved leaderboard RMSE from **0.6918 to 0.6737** across a documented sequence of 25+ controlled
   experiments logged with CV, LB, and a transfer verdict per run.
4. Added four physically-motivated IR channels (upper-tropospheric water vapour, CO₂ cloud-top
   height, 3.9−10.4 µm updraft signature, 10.4−13.3 µm tower thickness) with the loss held fixed to
   isolate the change: **leaderboard RMSE 0.6899 → ~0.679**.
5. Designed a **two-rung exceedance mixture output head** — nested `P(y>0.1)`/`P(y>5)` gates with
   band-conditionally supervised intensity experts — to correct a Jensen-inequality bias in log-space
   regression; best single-model CV **0.2946** and leaderboard **0.6744**.
6. Ran an **oracle error-budget study** proving a flat-painted perfect-tile-mean predictor scores
   **0.677** vs our 0.679, and that **~94% of squared error is within-tile placement variance**,
   redirecting the modeling programme from magnitude to localization.
7. Diagnosed a failed 2M-parameter heavy-rain corrector (+0.0217 RMSE) via **exact-counterfactual
   pathway attribution**, showing the residual head collapsed to a **near-constant ×2.3 multiplier**
   (spatial std/mean 0.06), that **28.9% of added rain landed on dry pixels**, and that an
   **oracle gate was worth 8× more than optimal global scaling** (−0.0187 vs −0.0023).
8. Established that a **truth-conditioned band table cannot demonstrate fixable under-prediction** and
   replaced it with a prediction-conditioned reliability curve (`E[y|pred]`) as the pre-condition for
   any corrector — after measuring that a monotone isotonic recalibration gave **−0.00275 in-sample
   but +0.00024 leave-one-location-out**.
9. Documented and acted on a **CV/leaderboard inversion** — a higher-capacity siamese/multi-scale
   variant won cross-validation (0.2942 vs 0.2955) and lost on the leaderboard — and adopted
   transfer risk as the primary experiment-selection criterion.
10. Falsified advection-based modeling for this task with a **400-sample measurement study**: median
    mid-window cloud displacement **0.89 grid cells**, and advecting the IR field along measured
    motion **reduced** IR–rain correlation from **0.355 to 0.303**.
11. Implemented **spatially-enhanced losses** (differentiable Fractions Skill Score at 3×3/7×7, plus
    mean- and max-pooled neighborhood MSE) with a one-shot **gradient-norm calibration** setting each
    auxiliary term's weight-gradient contribution to 15% of the anchor's.
12. Replaced adaptive average pooling with an **exact learned stride-2 reduction** (164→82→41,
    exploiting that 41 is prime), raising heavy-pixel detection CSI from **0.150 to 0.169** at
    frequency-match and **flattening the operating-point curve from 0.012 to 0.002 spread**.
13. Showed that under a rate-thresholded detection metric, training on a **denser proxy label
    (`y>2`)** produced a better `y>5` detector than training on the target threshold itself
    (CSI **0.1764 vs 0.1716**), because only pixel ranking is scored and the denser label carries ~7×
    more gradient signal.
14. Measured that **router-gating a dense probability map by a scalar tile confidence hurt CSI in 18
    of 19 epochs** (−0.004 to −0.027), while a tuned frequency-bias operating point (k≈1.8) gave a
    free **+0.013 CSI**.
15. Diagnosed and fixed a numerical divergence in a linear-space tail loss where gradients scaled as
    `e^m` (**267× the main term at 20 mm/hr, 9000× at 148**) and `expm1` overflowed fp16 above
    `m = 11.09`, via a `tanh` soft cap, fp32 loss computation, and a reduced ramp.
16. Authored two internal literature surveys (11 and 17 chapters) on divide-and-conquer rainfall
    architectures, converted into a ranked experiment plan filtered by transfer risk.

---

# 20. Evidence & Uncertainty

### Claims with weak or no evidence — do not assert these

| Claim | Status |
|---|---|
| **Rank 36** | **No rank recorded anywhere in the repository.** |
| **RMSE 0.6733** | Best recorded is **0.6737**. Difference plausible but unverified. |
| Public vs private leaderboard split | **Never mentioned anywhere.** |
| "Tested a Swin bottleneck" | Fully implemented and documented (`v16_swin_bottleneck.tex`), **no result recorded.** |
| "FACL improved / hurt performance" | Implemented in v16/v17/v18/v26, **no isolated result recorded.** |
| "LDS helped" | Built with an ablation flag in v22; **v22 was never run.** |
| "CRPS distributional head worked" | v25 run 1 diverged on a gate bug; **the fix was never run.** |
| "v13 linear cascade" | Fully implemented with five teachers; **no result recorded.** |
| v20-optical leaderboard effect | Best CV of the project (0.2924); **no LB row.** |

### Contradictions I found — you should resolve these

**1. Isotonic recalibration: helps on pooled pixel RMSE, hurts on the actual metric.**
- [M] `ea01_recalibration_bound.py`, held-out half, **pooled pixel** RMSE: 1.2252 → **1.2051
  (−1.64%)**; best global multiplier 1.30 → −1.34%.
- [F] `v12_calibration_test.ipynb` §8/§9, same model family, **per-tile** RMSE: `c* = 1.226` gives
  0.2948 → **0.2971 (+0.0022, worse)**; the isotonic curve gives **0.3021 (much worse)**.

[I] These are not inconsistent — they are different metrics. **Mean-of-per-tile RMSE and pooled-pixel
RMSE reward different things**: pooled RMSE is dominated by the few extreme tiles where boosting
helps, while mean-of-tile weights every tile equally, so boosting damages the many near-dry tiles.
This is a real and non-obvious finding, and it interacts directly with open risk **R5** ("we never
confirmed which one the leaderboard uses"). **Worth resolving — it could change which experiments
were actually good.**

**2. Stale copied outputs in v20/v21/v22/v23.**
Four notebooks display an identical drizzle sweep ending "OOF tile RMSE = 0.2946" with identical
per-satellite lines. `RUNS.md` independently records v22 as "not yet run" and v23 as CV 0.3049.
**Conclusion: those cells carry copied outputs from the v11/v12 lineage, not fresh runs.** Treat any
number in v21/v22/v23 outputs as belonging to v12 unless re-verified.

**3. Notebook naming is misleading in `error_analysis/`.**
`modelv11_bestlb.ipynb` prints "=== v11 OOF ladder ===" but its `calibrate_lambdas` cell contains the
**full v12 anchor** (`l_bce5`, `l_band`, `m1`/`m2`). The print string is stale; the model is v12. I
verified this directly. **So the OOF 0.2946 is correctly attributed to v12 in `RUNS.md`.**

**4. `RUNS.md` attributes fold-0 v12 as 0.2946 and v12 baseline as 0.2948 in different places.**
0.2946 is the OOF number at the fitted drizzle 0.090; 0.2948 is the raw fold-0 val figure used as the
v16/v18 reference. Consistent, but easy to trip over.

### Things only you can confirm

1. **The competition's exact name and host page**, and the final rank/score screenshot.
2. **Whether v13, v16, v17, v21, and the v20-optical LB submission ever ran** — `RUNS.md` rows are
   empty and the outputs were stripped. If they did, those results are the biggest missing piece of
   this audit.
3. **Whether `ea01-blend` at 0.6737 was your final submission**, or whether a later blend/5-fold
   variant produced 0.6733.
4. **Whether the leaderboard metric is mean-of-tile or pooled RMSE** (open risk R5). See
   contradiction 1.
5. Whether the `use_attention` on/off A/B from v3/v4 was ever run — the bottleneck attention is in
   every model and **its contribution is unmeasured.**

### Files that deserve a second look

| File | Why |
|---|---|
| `v24_diagnosis.ipynb` | 12 pre-registered diagnostic sections with a "fill this in from the numbers" verdict table — **the verdict table is blank.** Running it would close the project's largest open question. |
| `error_analysis/ea01_decomposition.ipynb` | Full Stage 0–3 harness, never executed past setup; Stage 3's hypothesis ledger is empty. |
| `v20_channels.ipynb`, `v21_linear_readout.ipynb` | 630 KB each; contain the physics-channel and linear-readout implementations with a documented `feat_groups = []` parity config. |
| `heavy_rain_specialist_design.md` | 32 KB; three fully-specified candidate architectures (A/B/C) and a §6.2 evidence-vs-hypothesis itemisation. |
| `v29_history.csv` | **Empty (2 bytes)** — the v29 results survive only in memory notes. |
| `model_output_inspector/`, `v15_where_model_inspection/dashboard_v15_hover.html` | Self-contained interactive prediction inspectors, including a 9 MB standalone Plotly page (base64-packed arrays — a JSON version was 49 MB and hung the renderer). |

### What I measured myself during this audit

I re-ran the three offline probes in `error_analysis/` against the local `viz_pack_v12h.npz`
(2,618 tiles, 4.4M valid pixels, v12 as submitted). These are fresh, reproducible computations:

- **Error budget:** overall pixel RMSE 1.2326; SE share dry 4.31% / all-wet 95.69% / **heavy(≥5)
  73.71%**; the **hit-under bucket alone owns 87.51%** of squared error; of heavy-pixel error,
  **88.37% comes from pixels predicted as merely light (0.1–5 mm/hr)**.
- **Displacement (±1 px tolerance):** explains only **13.4%** of all error, **8.1%** at `y≥5`, and
  **4.4%** at `y≥20` — i.e. at ±1 px the errors are magnitude, not misplacement.
- **Rank-matched placement (removes the amplitude confound):** top-k hit rate **0.487** at
  `y≥2.5`, **0.366** at `y≥5`, **0.241** at `y≥10`, versus random 0.052 / 0.018 / 0.007 — so ranking
  is **20× better than chance but far from correct**. And **92.7% of tiles containing heavy rain got
  no predicted pixel ≥5 mm/hr at all.**
- **Gate vs expert on true-heavy pixels:** `p1·p2` rises monotonically 0.003 → 0.371 across truth
  bins while `m2` stays nearly flat at 7.35 → 9.37. **The heavy expert already knows how much; the
  gate never commits.**
- **Reliability, conditioned on prediction:** `E[y|pred]/pred` runs **1.84 at the bottom bin → 0.98
  at the top** — a monotone curve, not a constant offset. Isotonic on a held-out half:
  **−1.64% pooled pixel RMSE** (but see contradiction 1).

[I] Taken together, these four probes point the same way and slightly *refine* the project's own
conclusion: the model's heavy-pixel **ranking** carries real information (20× chance), its heavy
**expert** already outputs sensible magnitudes (m2 ≈ 7–9), and what fails is the **gate's willingness
to commit** — 92.7% of heavy-containing tiles never emit a single heavy pixel. That is neither a pure
placement problem nor a pure amount problem: it is a **decision-threshold** problem, which is exactly
what the v27–v29 detector track (CSI, tuned-k, frequency bias) was converging on when the project
stopped.
