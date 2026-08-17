# v25 Proposal — DPSformer-based intensity tower for satellite rainfall nowcasting

**Status:** design proposal, not yet implemented. Seeking adversarial review.
**Date:** 2026-07-23

---

## 0. What we want from reviewers

We have a diagnosed failure (v24) and a proposed replacement (v25). We want the proposal
attacked. Specifically:

1. Is the core premise sound, or are we chasing headroom that the metric cannot pay for?
2. Are the departures from the source paper justified, or are we breaking what made it work?
3. What have we not measured that we should measure before spending a training run?

Sections 6 and 7 list the objections we already anticipate. **We are more interested in the
ones we have not thought of.** Please do not restate our own caveats back to us as findings.

---

## 1. The problem

Predict rainfall from geostationary satellite imagery.

| item | value |
|---|---|
| **Input** | 3 time frames (t−30, t−20, t−10 min) of multi-band IR/visible imagery |
| | 3 satellites: Himawari, GOES, Meteosat — different band orderings, mapped by wavelength |
| | native tile sizes differ: GOES 141², Himawari 81², Meteosat 144² |
| | resized to **144×144**, 31 engineered channels → tensor `(B, 31, 144, 144)` |
| **Target** | GPM IMERG rain rate, **41×41 grid**, mm/hr, plus a validity mask |
| **Metric** | per-tile RMSE in **linear mm/hr**, averaged over tiles |
| **Train** | ~40k tiles, 5-fold split **grouped by location** (eval is unseen locations) |
| **Eval** | 29,090 unlabeled tiles, disjoint locations from train |

Note the **resolution mismatch**: models operate at 144×144 but labels exist only at 41×41.
All supervision happens after an `adaptive_avg_pool` to 41. The 144 grid is internal.

### Target distribution (fold-0 validation, 16,648,624 valid pixels)

| bin (mm/hr) | pixels | share |
|---|---|---|
| dry (= 0) | 14,968,523 | 89.91% |
| 0–0.1 | 369,995 | 2.22% |
| 0.1–0.2 | 206,986 | 1.24% |
| 0.2–5 | 1,031,148 | 6.19% |
| 5–10 | 57,324 | 0.344% |
| 10–15 | 9,140 | 0.055% |
| 15–25 | 4,114 | 0.025% |
| 25–40 | 1,118 | 0.0067% |
| 40+ | 276 | 0.0017% |

**`y > 5` is 0.432% of pixels.**

---

## 2. Current baseline: v23

Two-tower "Oya split", ~10.2M params:

```
x → placement tower (UNet + bottleneck attention) → p1 = P(wet)      @144
x → intensity tower (same arch)                   → m, M = expm1(m)  @144
pred = adaptive_avg_pool( p1 × M , 41)
```

The intensity tower is trained **wet-only** (conditional intensity), so the product is the
expected rain. `M` is soft-capped: `m ← cap·tanh(m/cap)`, cap = log1p(80).

**Performance (fold 0):** tile RMSE **0.3049**, pooled pixel RMSE **0.6706**.

### v23's measured pathologies

**(a) The error is almost entirely in the tail.**

| | pixels | share of px | SSE | share of SSE |
|---|---|---|---|---|
| `y > 5` | 71,972 | **0.43%** | 5,557,945 | **74.2%** |
| `y ≤ 5` | 16,576,652 | 99.57% | 1,929,458 | 25.8% |

**(b) v23 cannot emit heavy values at all.** Predicted-bin counts across all 16.6M pixels:

| true bin | n_true | **n_pred by v23** |
|---|---|---|
| 5–10 | 57,324 | **349** |
| 10–15 | 9,140 | **0** |
| 15–25 | 4,114 | **0** |
| 25–40 | 1,118 | **0** |
| 40+ | 276 | **0** |

Zero predictions above 10 mm/hr. Its output distribution is compressed into ~[0, 6.5].

**(c) It collapses all heavy rain into one predicted bin.** `P(pred ∈ 0.2–5 | true bin)`:
0.96 / 0.96 / 0.96 / 0.95 / 0.95 for the five heavy bins. A 50 mm/hr pixel and a 1 mm/hr
pixel get the same answer 95% of the time.

**(d) It hedges with a drizzle halo.** Frequency bias 3.43 in `0–0.1` (FAR 0.959) and 5.26
in `0.1–0.2` (FAR 0.964). Total predicted mass is **0.72×** truth.

**(e) But it is roughly calibrated conditioned on its own output.** `E[y | pred]` ÷ `pred`
runs 0.54 at the bottom prediction-quantile to 1.79 at the top, crossing 1.0 near the
middle. So the exploitable bias is a **monotone curve**, not a constant offset.

---

## 3. What we tried and why it failed: v24

**Design:** freeze v23. Add a heavy-rain corrector — a 6-block dilated conv stack at full
resolution (never pools), 2.06M params — emitting a log-space residual `Δm`, plus a
logit-space placement residual `Δlogit`. A threshold router selects ~10% of tiles by the
base's own predicted intensity; residuals apply only to routed tiles.

```
m     = m0 + route · Δm
p_eff = σ( logit(p1) + route · Δlogit )
pred  = pool( p_eff × expm1(m), 41 )
```

**Result: tile RMSE 0.3049 → 0.3266 (+0.0217, worse). Worse in every epoch.**

The per-band table looked *better* (heavy-band conditional means all rose), which is what
made this worth diagnosing rather than discarding.

### Diagnosis (all numbers from a frozen-checkpoint analysis pass)

**Δm collapsed to a near-constant multiplier.** Corrected ÷ base mean, per heavy bin:
2.29 / 2.39 / 2.35 / 2.30 / 2.29. Spatial std ÷ mean = **0.06**. Probing the saved weights
on random input gives Δm > 0 on **every pixel of every probe**. A 2M-parameter conv stack
learned a scalar.

**The damage decomposition:**

| | Δ SSE |
|---|---|
| heavy bins (`y>5`) | **−1,407,996** (−25.3%) |
| light/dry bins | **+2,756,717** (+143%) |
| net | +1,348,721 |

28.9% of all added rain landed on truly dry or sub-0.1 pixels. On dry ground `y = 0`, so
squared error scales as the multiplier squared — a 2.3× gain costs 5.3× the error.

**Pathway attribution** (exact counterfactuals):

| variant | Δ tile RMSE |
|---|---|
| placement change only | **+0.0000** |
| intensity change only | **+0.0199** |
| both | +0.0217 |

The placement residual was neutral-to-slightly-positive. **Δm owns 92% of the damage.**

**Ablations on the frozen checkpoint:**

| variant | tile RMSE | Δ |
|---|---|---|
| base | 0.3049 | — |
| best global scaling (α = 0.3) | 0.3026 | −0.0023 |
| **oracle gate** (Δm only where `y>5`) | **0.2862** | **−0.0187** |
| as shipped (α = 1) | 0.3266 | +0.0217 |

**Aiming the correction is worth 8× more than scaling it.**

**The router was broken.** Precision 0.466, recall 0.189. Root cause: it scores tiles by
`expm1(m0)` with the placement probability stripped off — i.e. "how hard would it rain *if*
it rained". In a dry monsoon climate with cold cloud tops, that fires constantly.

**Per-location breakdown** (fold-0 val has only 3 locations):

| location | heavy tiles | base RMSE | oracle-gate Δ |
|---|---|---|---|
| bihar | 0.0% | 0.0141 | −0.00002 |
| france | 19.7% | 0.2562 | −0.00749 |
| florida | 70.6% | 0.8411 | −0.09218 |

The gain tracks heavy-rain content and is **negative in all three** — bihar has literally
zero heavy tiles, so "does nothing there" is correct behaviour, not failure.

**A control that failed:** isotonic recalibration of v23 (a 0-parameter monotone map fit on
out-of-fold predictions) gave −0.00275 in-sample but **+0.00024 leave-one-location-out**.
The apparent gain was one location's signal. We report this to show the transfer risk is
real and measured, not hypothetical.

### Conclusions carried forward

1. The heavy-specialist premise is **correct** — 0.43% of pixels own 74% of the error.
2. Placement is **not** the bottleneck. Intensity is.
3. A residual/additive form invites the constant-multiplier degenerate solution.
4. A loss that supervises only heavy pixels while the output is applied everywhere **will**
   leak. (v24's heavy loss saw only `y>5`; Δm applied to all pixels.)
5. Log-space objectives are anti-correlated with the metric here: v24's log anchor improved
   monotonically (0.1611 → 0.1554) while linear tile RMSE degraded (0.3266 → 0.3319).
6. Tile-level routing is the wrong granularity for a per-pixel correction.

---

## 4. Source paper

**DPSformer: A long-tail-aware model for improving heavy rainfall prediction.**
Huang, Shu, Wang, Lu, Yan, Zhong, Wang. arXiv:2509.25208v1.

Post-processes NWP (TIGGE) forecasts against TRMM observations on a 64×64 grid, 6-hour
accumulations. Frames rainfall as a **long-tailed learning** problem and argues the
bottleneck is *representation deficiency* for rare classes, not decision-boundary placement.

**Architecture:** SegFormer-b0 backbone (multi-scale, downsampling) **+** a parallel
high-resolution spatial branch that never downsamples **+** adaptive feature fusion
(channel attention → conv → "similarity resample": cosine similarity to 8 neighbours →
predicted offset direction `D` and magnitude `A` → `O = D·A` → `grid_sample`). 16.93M params.

**Losses.** Classes from thresholds 0.1/3/10/20/50 mm/6h.

```
L_overall = (1−α)·L_main + α·L_spatial
L_spatial = γ·Dice + (1−γ)·WCE(BLV-perturbed logits),   γ > 0.5
L_main    = (1−γ)·CE(LA-adjusted logits) + γ·Dice
```

- **Dice is computed only on heavy classes** (first four classes merged into background).
- **BLV**: adds Gaussian noise to logits scaled by class rarity.
- **LA**: logit adjustment `z + τ·log π`.
- The spatial branch has its **own seg head** used only for the auxiliary loss (deep
  supervision), discarded at inference.

**Reported ablation (≥50 mm/6h):**

| HRF | dual path | dual loss | CSI | POD | Bias |
|---|---|---|---|---|---|
| ✗ | ✗ | ✗ | 0.050 | 0.126 | 1.617 |
| ✓ | ✗ | ✗ | 0.055 | 0.127 | 1.452 |
| ✓ | ✓ | ✗ | 0.060 | 0.170 | 1.993 |
| ✓ | ✓ | ✓ | **0.067** | **0.220** | 2.483 |

**Why we think it transfers:** their head:tail imbalance is 84.21% : 0.14% (≈600:1). Ours,
within wet pixels, is 78.7% : 0.106% (≈743:1). Same regime.

**Known mismatch:** their task is **segmentation**, scored by CSI/FSS. Ours is **regression**,
scored by RMSE. The paper contains no regression loss.

---

## 5. The proposal (v25)

Keep v23's two-tower multiplicative form. Replace **only the intensity tower** with
DPSformer. Placement stays a UNet because the diagnosis showed it is not the problem.

### 5.1 Forward pass

```
x (B,31,144,144)
 │
 ├─→ MODULE 1: placement UNet ─────────────→ p1 (B,1,144,144) = P(wet)
 │
 └─→ MODULE 2: intensity DPSformer
       ├─ backbone (downsampling) ─────────→ F_b (B,128,72,72)
       ├─ spatial branch (no downsampling) → F_s (B,128,72,72)
       │     └─→ aux head → z_s (B,5,72,72)      [training only]
       └─ fusion(F_b,F_s) → Z' → main head → z_m (B,5,72,72)
                                              → interpolate(size=(144,144))
                                              → softmax → P (B,5,144,144)
                                              → M = Σ Pₖ·vₖ  (B,1,144,144)

FINAL: pred = adaptive_avg_pool( p1 × M , 41 )   (B,1,41,41)
```

| stage | out shape |
|---|---|
| backbone patch embed (s4) → stages | `(B,32,36,36)`, `(B,64,18,18)`, `(B,160,9,9)`, `(B,256,5,5)` |
| decode + upsample to 72 | `F_b (B,128,72,72)` |
| spatial branch (s2 embed 144→72, then N blocks at 72) | `F_s (B,128,72,72)` |
| fusion: concat → channel attn → conv | `Z (B,128,72,72)` |
| similarity resample (cos-sim 8-neighbour → offsets → grid_sample) | `Z' (B,128,72,72)` |
| main head conv1×1 | `z_m (B,5,72,72)` |

### 5.2 The output representation — the central design decision

The intensity module outputs a **distribution over 5 wet-conditional bins**, converted to a
scalar by expectation:

```
M = Σₖ P(bin k) · vₖ        vₖ = E[y | bin k], measured from training data
```

**Bins are conditional on wet — there is no dry class**, because `p1` already owns dryness.
Including one would double-count the dry discount.

| k | bin (mm/hr) | pixels | prior (within wet) | `vₖ` |
|---|---|---|---|---|
| 0 | 0.1–0.2 | 206,986 | 15.80% | 0.152 |
| 1 | 0.2–5 | 1,031,148 | 78.71% | 1.241 |
| 2 | 5–10 | 57,324 | 4.38% | 6.658 |
| 3 | 10–25 | 13,254 | 1.01% | 14.03 |
| 4 | > 25 | 1,394 | 0.106% | 34.44 |

*(fold-0 val figures for illustration; to be recomputed on train folds only)*

**Rationale.** Under squared-error loss the optimal prediction is `E[y|x]`. A calibrated
distribution's mean *is* that quantity, so binning + expectation is not a workaround — it is
a standard construction (C51, quantile networks, mixture density networks). Critically, a
scalar regression head under 743:1 imbalance regresses to the mean and collapses, which is
exactly what we measured in v23 (zero predictions > 10 mm/hr). A distributional head gives
the tail its own logit, so high values are reached **through probability mass rather than
through a large multiplier** — which also removes v24's hard clamp problem.

### 5.3 Losses — all computed at 41×41 after pooling

| # | loss | inputs (at 41) | pixels | purpose |
|---|---|---|---|---|
| L1 | weighted BCE | `pool(p1)` vs `y > 0.1` | all valid | wet/dry placement |
| L2 | **CRPS** | `pool(P)` vs `y` | **wet only** | intensity given wet |
| L3a | **FSS** (n=3) | `pool(P_s heavy)` vs `y > 5` | wet only | spatial branch: *where* |
| L3b | **CRPS** on BLV logits | `pool(softmax(z_s+noise))` vs `y` | wet, heavy-weighted | spatial branch: *how much* |
| L4 | **FSS** (n=1,3,5) | `pool(p1)·pool(P heavy)` vs `y > 5` | all valid | final heavy geometry |
| L5 | **Huber, linear** | `pred` vs `y` | **all valid** | metric alignment |

```
L_int   = (1−α)·L2 + α·(γ·L3a + (1−γ)·L3b)          α≈0.4, γ≈0.6
L_total = w_place·L1 + w_int·L_int + w_fss·L4 + w_anchor·L5
```

Discrete CRPS over ordered bins:

```
CRPS = Σₖ wₖ · ( CDF_pred(k) − 1{y ≤ edgeₖ} )²
```

### 5.4 Deliberate departures from the paper

| # | change | reason |
|---|---|---|
| D1 | expectation layer → scalar output | our metric is RMSE, not CSI |
| D2 | **CE → CRPS** | CE treats classes as unordered; predicting `0.2–5` when truth is `>25` costs the same as predicting `10–25`. CRPS is distance-aware and is a proper scoring rule, so its minimiser is a calibrated distribution whose mean is the conditional mean. |
| D3 | **Dice → FSS** | Dice is permutation-invariant — it counts overlap, not location. FSS pools over n×n neighbourhoods so a one-pixel displacement is partly forgiven. |
| D4 | **added L5** (linear Huber anchor) | the paper has no regression term; without this nothing ties the model to the metric. Huber not MSE because plain linear MSE caused non-finite loss in an earlier run. |
| D5 | placement split into a separate UNet | measured: v23's placement is good, its intensity is not. Replace only what is broken. |
| D6 | spatial branch at 72, not 144 | compute — see §7 |
| D7 | supervision at 41, model at 144 | forced by the data |

**Retained from the paper:** dual-branch architecture, channel attention, similarity
resample, BLV, LA, the `(1−α)/α` main-vs-auxiliary split, Dice/FSS restricted to heavy.

### 5.5 Why this addresses each diagnosed failure

| v24 failure | v25 mechanism |
|---|---|
| Δm was a constant multiplier | bins are absolute levels; "add 2mm everywhere" is inexpressible |
| additive residual invites degenerate solution | predicts values directly, no residual to flatten |
| hard clamp `max_dm=2.0` unreachable tail | tail reached via probability mass |
| heavy-only loss + everywhere-applied output | L5 covers all pixels; L2/L3 cover all wet pixels |
| tile router precision 0.47 / recall 0.19 | **no router** — per-pixel distribution replaces it |
| log-space objective fought the metric | L5 is linear |
| no spatial geometry in any loss | L3a and L4 are neighbourhood-based |

---

## 6. Strongest objections we anticipate

We list these so reviewers can skip them and find better ones.

**O1 — "RMSE rewards hedging, so there may be no headroom."** Under location uncertainty,
spreading beats committing: for a 50 mm/hr storm misplaced by 2 px, committing costs
50²+50² = 5000, predicting nothing costs 2500, hedging 25 across both costs 1250. v23's
drizzle halo may be near-optimal given its uncertainty. **Our counter:** the oracle gate is
negative in all three locations (−0.00002 / −0.00749 / −0.09218), so correctly-placed
sharpening does pay. But −0.0187 is the ceiling of that experiment.

**O2 — "The expectation layer has its own ceiling."** With `v₄ = 34.44`, `M` can never
exceed 34.44 even at `P(bin 4) = 1`. True `E[y | y>40]` is 49.46. Better than v23's ~6.5
ceiling, but still a ceiling. Mitigations considered: a 6th bin, learnable `vₖ`, or a
within-bin residual head. **Unresolved — we would like an opinion.**

**O3 — "Labels at 41 make the 144 grid pointless."** A 41-cell aggregates ~12 pixels of the
144 grid, so sub-cell structure is never directly supervised. Our position is that the high
resolution buys *feature quality and receptive-field geometry*, not output detail — but this
is an assumption, not a measurement. A 41-native variant is a legitimate alternative and we
have not tested it.

**O4 — "Pooled distributions are over-dispersed."** A 41-cell's truth is the mean of ~12
subpixels, and a mean has less spread than a single draw. So `pool(P)` is wider than the
target's true distribution, making CRPS mildly optimistic. The *expectation* is unaffected
(`pool(Σ Pₖvₖ) = Σ pool(Pₖ)·vₖ` — pooling and expectation commute exactly), so L5 stays
correct.

**O5 — "Why keep the multiplicative two-tower form?"** DPSformer natively models the full
distribution including dry. Splitting introduces a multiplicative coupling `p1 × M` where
gradients to each tower are scaled by the other, which can stall. **Counter:** the Oya split
is what makes the intensity head's wet-conditional supervision meaningful, and v23's
placement tower is measurably good. But we concede this is inherited, not re-derived.

---

## 7. Open questions and known risks

**R1 — Compute.** The spatial branch never downsamples. At 144 it processes 20,736 tokens
vs the paper's 4,096 — 5× more, on attention. Proposal is to run it at 72 (5,184 tokens),
where a heavy core spans ~2–5 px and is still resolved. **Untested assumption.**

**R2 — CRPS bin weighting.** True CRPS integrates over `dt`, so wide bins dominate. Our top
bin is unbounded. Do we width-weight (correct but top-heavy) or not (equal-weight ordinal
loss)? We lean toward width-weighting with the top bin capped, but have not tested.

**R3 — Loss weight balance.** Six terms. We have no principled way to set
`w_place / w_int / w_fss / w_anchor / α / γ` other than search, which is expensive.

**R4 — Transfer.** fold-0 val has **3 locations** with base RMSE spanning 0.0141 to 0.8411
(60×). Two prior "wins" in this project were single-location artifacts. Any pooled CV number
must be reported per-location.

**R5 — Metric confirmation.** We have not confirmed whether the leaderboard uses mean-of-
per-tile RMSE or pooled RMSE, or any transform. Our CV uses linear per-tile RMSE.

**R6 — Freeze or train fresh?** Should the placement UNet be initialised from v23 and
frozen, initialised and fine-tuned, or trained from scratch? Freezing makes the comparison
clean and saves compute; training jointly may let placement adapt to the new intensity head.

**R7 — Historical transfer gap.** This project has a documented CV/LB gap (an earlier
variant won CV and lost LB). Eval locations are disjoint climates. Given that a *perfect*
gate is worth only −0.0187 on CV, a realistic learned gain may sit inside the noise band
that has previously failed to transfer.

---

## 8. Proposed validation plan

1. **Ablation arms**, one change at a time:
   - A: v23 placement + v23 intensity (control)
   - B: v23 placement + DPSformer intensity, paper losses (CE + Dice)
   - C: B + our losses (CRPS + FSS + Huber anchor)
   - D: C without the spatial branch (isolates the dual-path contribution)
2. Every result reported **per location**, not pooled.
3. Report predicted-bin counts (does it emit >10 mm/hr at all?) alongside RMSE.
4. Compare against the **oracle-gate ceiling (−0.0187)** to know what fraction was captured.
5. Keep the paper's exact recipe reachable via config (`w_crps=0, w_ce=1, w_fss=0,
   w_dice=1`) so a failure is attributable to architecture vs. loss design.

---

## 9. Specific questions for reviewers

1. Is the binned-distribution + expectation construction the right answer for a linear-RMSE
   metric under 743:1 imbalance, or is there a better-established approach we're missing?
2. Is replacing CE with CRPS safe given BLV and LA were designed and tuned for CE?
3. How should we handle the open-ended top bin (**O2**)?
4. Is the multiplicative two-tower form (**O5**) worth keeping, or should DPSformer model
   the full distribution including dry in one head?
5. Given **O3**, should we test a 41-native model before investing in the 144 pipeline?
6. What is the cheapest experiment that would **falsify** this proposal before we spend a
   full training run on it?
