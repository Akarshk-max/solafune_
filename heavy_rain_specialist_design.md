# Designing a Heavy-Rainfall Specialist Module

**A research design document for satellite precipitation estimation under RMSE**

Project: flashfloods · Current baseline: v23 two-tower (Oya-derived)
Scope: extract reusable architectural principles from the literature, then synthesise a
heavy-rain specialist. Evidence and hypothesis are kept explicitly separate (Part 6).

---

## 0. Problem statement and what we are actually optimising

Metric is RMSE on a 41×41 GPM grid. Diagnostic ladder on pooled OOF (v20 arm) gives the
error budget:

| band (mm/hr) | n | mean_pred | mean_true | bias |
|---|---|---|---|---|
| 0.1–1 | 795,585 | 0.41 | 0.41 | −0.00 |
| 1–5 | 442,549 | 0.91 | 2.22 | −1.31 |
| 5–20 | 69,327 | 1.86 | 7.79 | −5.93 |
| 20–40 | 2,369 | 3.63 | 26.19 | −22.56 |
| 40+ | 276 | 3.71 | 49.46 | −45.75 |

Light rain is unbiased; everything above 1 mm/hr is severely under-predicted, and the
deficit grows monotonically with intensity. `peak_ratio 0.21` confirms systematic
flattening.

**Caveat carried into every conclusion below (see Part 6.1):** a large share of that
deficit was traced to a *composition bug* — v12/v20 formed the mixture in log space
(`pred_log = (p1−p2)·m1 + p2·m2`, then `expm1`), which multiplies log-intensity by a
probability before exponentiating and structurally caps the output near ~3.7 mm/hr.
v21/v23 compose in linear space and do not have this ceiling. **The true residual heavy-rain
deficit has not yet been re-measured on a correct-composition model.** This document
therefore designs for a deficit whose magnitude is not yet established.

---

## Part 1 — Architectures for rare events, difficult regions, and fine structure

### 1.1 PointRend (Kirillov et al., CVPR 2020) — compute only where it is hard

- **Problem.** Uniform grid prediction over-samples smooth interiors and under-samples
  boundaries, where all the error lives.
- **Idea.** Reframe segmentation as *rendering*. A small MLP head makes point-wise
  predictions at *adaptively selected* locations chosen by an iterative subdivision
  algorithm; at inference it repeatedly upsamples and refines only "the most uncertain
  points."
- **Why it works.** The hard set is spatially sparse and identifiable *before* you spend
  compute on it. Selection is by model uncertainty, not by a learned router, so there is
  nothing to collapse.
- **Reported benefit.** "An order of magnitude more efficient in floating-point
  operations" than dense high-res computation.
- **Limitations.** Assumes uncertainty correlates with error. Point-wise MLP sees limited
  spatial context. Boundary-shaped priors do not obviously transfer to blobs.
- **Transfer to precipitation: high.** Heavy rain is spatially sparse and — critically —
  we already have a free uncertainty/intensity signal from the placement tower (`p1`) and
  the intensity tower (`M`). Selecting the top-k highest-predicted pixels per tile is the
  direct analogue of "most uncertain points."

### 1.2 ClassSR (Kong et al., CVPR 2021) — route by difficulty to different-capacity subnets

- **Problem.** Uniform SR capacity wastes compute on smooth regions.
- **Idea.** A three-class classifier routes each patch to a *simple / medium / hard* subnet.
  "Different image regions have different restoration difficulties and can be processed by
  networks with different capacities."
- **Why it works.** Difficulty is estimable from the input, and capacity allocated by
  difficulty beats capacity allocated uniformly.
- **Reported benefit.** ~31% FLOP reduction at equal quality.
- **Limitations.** Patch-level granularity; classifier must be trained; class boundaries
  are arbitrary cut-offs.
- **Transfer: medium-high.** This is exactly "more capacity where it rains harder," at
  patch rather than pixel granularity. Note it was designed to *save* compute at equal
  quality, not to *raise* quality — our goal is the reverse, which is an untested direction
  for this mechanism.

### 1.3 Uncertainty-guided refinement (UCTNet, UHR-Net, PEUA — medical segmentation)

- **Idea.** Derive an entropy-based uncertainty map from a coarse probability map, then use
  it to *gate* a refinement stage: UCTNet "uses uncertainty maps to guide transformers to
  perform self-attention selectively, with uncertain regions further refined
  hierarchically"; PEUA "guides the model to focus on the feature representation learning
  of hard regions."
- **Why it works.** Uncertainty is a cheap, self-supervised difficulty signal that requires
  no labels and no learned router.
- **Limitations.** Entropy is a proxy for error, not error itself; a confidently-wrong model
  produces low entropy exactly where it is worst — a real risk for us, since our model is
  *confidently* under-predicting heavy rain.
- **Transfer: medium.** Attractive because it is free, but the confidently-wrong failure mode
  is precisely our observed pathology. Prefer routing on *predicted intensity* over routing
  on *uncertainty*.

### 1.4 Extreme-value-aware losses in precipitation

Recent work (2024–2026) converges on **metric-aligned differentiable losses** rather than
new architectures: a CGAN for 1-km extreme precipitation introduces "a differentiable
critical success index (CSI) loss function optimized for extreme precipitation thresholds";
a multi-predictor U-Net adds "an extreme-associated loss component."

- **Transfer: high, and cheap.** This is the loss-only control arm. It must be beaten before
  any expert architecture earns its complexity.

---

## Part 2 — High-resolution design principles

The question is not "which architecture" but **what invariant makes them work.** Four
principles, in descending order of evidential strength.

### P1 — Maintain resolution; do not recover it. *(HRNet)*

HRNet's two stated characteristics: "(i) connecting high-to-low resolution convolution
streams **in parallel**; and (ii) **repeatedly exchanging** information across resolutions."
The consequence is explicit: the network "maintain[s] high resolution instead of recovering
high resolution from low resolution, resulting in spatially more precise learned
representations."

**This directly validates the user's representation-loss hypothesis, with one sharpening.**
A U-Net skip connection *concatenates* a shallow feature map, but the shallow stream has
only ever seen shallow processing — it is high-resolution but semantically weak. The deep
stream is semantically strong but has already discarded fine geometry. Concatenation cannot
manufacture a representation that is *both*. HRNet's parallel stream is high-resolution
**and** deeply processed, because it is fused with the low-res streams repeatedly along its
whole length.

> **Reusable principle:** the fix for "pooling destroyed the cores" is not a bigger skip —
> it is a stream that never pooled *and* was repeatedly refreshed with global context.

### P2 — Fusion should be learned, weighted, and multi-input. *(BiFPN)*

BiFPN uses "learnable, normalized fusion weights to adaptively balance information from
different resolutions," bidirectional top-down *and* bottom-up flow, and a specific
structural rule: it "does not consist of nodes that have only one input edge. If a node has
only one input with no feature fusion, then it will contribute less."

> **Reusable principle:** every fusion point should mix ≥2 sources with learned scalar
> weights. A refinement branch whose output is simply *added* is a single-input node and,
> by BiFPN's own argument, under-contributes.

### P3 — Adaptive receptive field beats fixed dilation for small structures.

Frequency-adaptive dilated convolution "dynamically adjusts the dilation rate spatially
based on frequency components, which helps preserve the details of small objects."
Deformable convolution gives "more flexible receptive fields" via learned sampling offsets.

- **Transfer: medium, and cheap to test.** Our heavy-rain cores are high-frequency and
  small; a fixed dilation stack (our current 1,2,4,8) may be mismatched. Low priority
  relative to P1.

### P4 — Depth ≠ capacity. Scaling a uniform architecture does not buy tail skill.

DPSformer's own control: SegFormer-b2 at 27.4M parameters scored **CSI 0.046**, *worse*
than the 3.75M baseline at 0.050; the structurally-divided 16.9M model scored 0.067.

> **Reusable principle:** if a change adds parameters without adding *structure*, expect no
> tail gain. This is a live risk for our v23 depth increase (2.6M → 8.1M).

---

## Part 3 — Expert design and routing

### 3.1 The central failure mode: router collapse

"Left alone, routers collapse onto a handful of experts in a self-reinforcing manner where
popular experts see more tokens, train faster, become more attractive, and the long tail of
experts never receives gradient."

**For our problem this is close to fatal.** Heavy pixels are ~0.1% of the data. A learned
top-k router, initialised near-uniform and trained on this distribution, has every incentive
to route everything to the light-rain expert. The heavy expert would starve — the exact
long-tail dynamic the router is supposed to fix.

### 3.2 The fix the MoE literature already found: expert-choice routing

Expert-choice routing "reverse[s] the routing paradigm by having **experts select the top-k
tokens** instead of tokens selecting top-k experts... naturally balanced because each expert
selects the same number of tokens."

**This is the single most valuable transfer in this document.** Inverting the routing
direction solves our imbalance structurally:

- The heavy expert *claims* the top-k highest-intensity pixels in every tile, by
  construction, every batch.
- It therefore receives a guaranteed, constant-size gradient signal regardless of how rare
  heavy rain is globally.
- No load-balancing auxiliary loss is needed; balance is a property of the selection rule.
- Selection can be by *predicted intensity* (a hard, data-derived rule), so nothing about
  which pixels are "heavy" is learned — the learned part is only what to *do* with them.

Note the strong resonance with PointRend: both spend a fixed budget on an adaptively-chosen
hard subset. Expert-choice routing is PointRend's subdivision, generalised.

### 3.3 Hard vs soft, and where specialisation should be fixed

- **Fixed (hand-set, data-derived) specialisation** — thresholds from the empirical CDF.
  Cannot memorise climate; minimal transfer risk.
- **Learned specialisation** — a router MLP. More expressive; "most experts become strongly
  associated with one or two classes" in practice, but collapse-prone at our imbalance.
- **Recommendation for this project:** hard, CDF-derived selection of *which* pixels the
  specialist sees; learned only in *what correction it applies*. This mirrors PA-Net's
  division (hand-set budget, learned identity) and is the conservative choice given that
  **transfer, not CV, is our binding constraint.**

---

## Part 4 — Residual specialists

### 4.1 Why residual prediction stabilises optimisation

Three independent lines of evidence:

1. **SegFix** — "the first model-agnostic segmentation refinement mechanism." It predicts a
   boundary map plus a *direction/offset* map and "refines the coarse label map based on the
   offset map by replacing the labels of boundary pixels with the labels of more reliable
   interior pixels." Refinement modules generally "are designed as residual blocks that
   refine coarse segmentation maps by learning the residuals between the coarse maps and the
   ground truth."
2. **Cascade R-CNN** — see 4.2; the deepest result here.
3. **RectiCast** (from our own booklet) — direct ablation, residual target vs absolute
   target, identical model: **0.3161 vs 0.3071 CSI**. Residual wins.

Mechanistically: a residual head starts at zero, so the composite model *begins* as the
base model. The specialist can only improve on it, the optimisation problem is small and
well-posed, and there is no risk of a half-trained specialist destroying a working base.

### 4.2 Cascade R-CNN — the distribution-matching argument

This is the strongest evidence-backed support for the user's **optimisation-complexity**
hypothesis, and it comes from outside precipitation entirely.

The finding: naively applying one regressor iteratively fails because of "a mismatch between
the training distribution of the regressor and the higher quality of iteratively refined
proposals." Concretely, "a regressor trained at IoU=0.5 is suboptimal for hypotheses of
higher IoUs and **actually degrades** bounding boxes of IoU larger than 0.85."

The fix: "training stages sequentially with resampled higher quality hypotheses... ensures a
match between the quality of the detector and the hypotheses," so that "higher quality
detectors are only required to operate on higher quality hypotheses, for which they are
optimal."

**Translation to our problem.** A single intensity regressor trained on the full rain
distribution is trained on a distribution whose mass is at drizzle. Cascade R-CNN's evidence
says such a regressor is not merely *suboptimal* on the heavy regime — it can *actively
degrade* it. The prescribed fix is not "more capacity" but **a second stage whose training
distribution is resampled to match its operating distribution.**

This is a genuinely different argument from "heavy rain is rare, so re-weight it." It says
the *conditional mean the regressor converges to* is wrong for the heavy regime, and no
re-weighting of a single regressor fixes a distribution mismatch between train and operating
conditions.

### 4.3 Fusion strategy for residual experts

- Zero-initialise the residual head → composite ≡ base at step 0.
- Gate the residual by the selection mask (hard) or a learned blend (soft, BiFPN-style
  weights). Every paper that split anything needed a repair module at the seam.
- Apply the residual in **log space**, exponentiate once at the end (our v23 lesson:
  linear-space MSE backpropagated through `expm1` has gradient ∝ e^m and explodes).

---

## Part 5 — Three architecture candidates

Shared notation: input `x ∈ R^{31×144×144}`; placement tower → `ℓ_det`, `p1 = σ(ℓ_det)`;
intensity tower → `m` (log1p), soft-capped, `M = expm1(m)`; output `ŷ = AvgPool₄₁(p1·M)`.

---

### Candidate A — Conservative cascade (evolution of Oya)

**Thesis:** add exactly one thing — a distribution-matched second regression stage — and
nothing else. Directly implements Cascade R-CNN's argument (Part 4.2).

```
                 ┌──────────────────┐
   x ──────────► │ Placement Tower  │ ──► ℓ_det ──► p1
                 └──────────────────┘
                 ┌──────────────────┐
   x ──────────► │ Intensity Tower  │ ──► m₀ ──► M₀ = expm1(m₀)
                 └──────────────────┘          │
                                               │  hard select: top-q by M₀
                                               ▼      (q from train CDF)
                 ┌──────────────────┐    ┌───────────┐
   x, m₀ ──────► │ Heavy Corrector  │ ──►│ Δm (resid)│  zero-init
                 │  (small U-Net)   │    └───────────┘
                 └──────────────────┘          │
                             m = m₀ + mask·Δm ◄┘
                             ŷ = AvgPool₄₁(p1 · expm1(m))
```

**Tensor flow.** `x(31,144²) → m₀(1,144²) → M₀(1,144²)`; mask `S = 1[M₀ ≥ τ_q]`;
corrector input `concat(x, m₀.detach?, S) → (33,144²) → Δm(1,144²)`; output pooled to 41².

**Routing.** Hard threshold `τ_q` = the q-th percentile of *training* wet rain rates
(CDF-derived, not guessed). No learned router.

**Fusion.** `m = m₀ + S·Δm`. Optionally a BiFPN-style learned scalar per level; ablate it.

**Losses.**
- Placement: weighted BCE (unchanged).
- Stage-1 intensity: log-MSE on wet pixels + LDS.
- Stage-2 corrector: log-MSE **computed only on pixels in S** — this is the
  distribution match. Plus a sorted-tail term on those pixels.
- Balance stage-1 vs stage-2 with SLAW (gradient-norm equalisation without extra backward
  passes).

**Cost.** +1 small U-Net (~1–2M params). ~+25% train time. Negligible inference cost.

**Advantages.** Smallest possible delta from a working baseline. Every component is
ablation-backed elsewhere. Residual + hard gate = minimal added climate-specific machinery,
which matters because transfer is our binding constraint.

**Failure modes.**
- If `M₀` is systematically low (our current pathology), `S` selects the wrong pixels — the
  corrector never sees the true heavy set. **This is the dominant risk.** Mitigate by
  selecting on *rank* (top-q per tile) rather than absolute threshold, so selection is
  invariant to a global under-prediction bias.
- Seam discontinuity at `τ_q`.
- Corrector overfits 276 extreme pixels in fold 0.

**Ablation plan.** (1) no corrector; (2) corrector with absolute (not residual) target;
(3) corrector trained on *all* pixels vs S-only — this isolates the distribution-matching
claim, the core hypothesis; (4) rank-based vs absolute-threshold selection; (5) with/without
seam blend.

---

### Candidate B — High-resolution heavy-rain specialist

**Thesis:** the bottleneck is representational (hypothesis #2). Replace the intensity
tower's encoder-decoder with an HRNet-style parallel multi-resolution trunk so a
full-resolution stream is *maintained and repeatedly refreshed*, never reconstructed.

```
        ┌───────────────────────────────────────────────────────────┐
  x ──► │ stream @144 ──fuse──► @144 ──fuse──► @144 ──fuse──► @144  │──► m
        │      ↕               ↕              ↕                     │
        │ stream @72  ──fuse──► @72  ──fuse──► @72                  │
        │                      ↕              ↕                     │
        │              stream @36 ──fuse──► @36                     │
        │                                     ↕                     │
        │                          stream @18 (+ attention)         │
        └───────────────────────────────────────────────────────────┘
              repeated multi-resolution fusion (HRNet, P1)
```

**Tensor flow.** 4 parallel streams at 144/72/36/18 with channel widths c/2c/4c/8c. At each
of 3 fusion stages, every stream receives a learned-weighted sum of all others (strided conv
down, bilinear+1×1 up) — BiFPN-style normalised weights (P2). Head reads the 144 stream.

**Routing.** None. Capacity is uniform; the claim is purely that the *representation* is
better. This makes B a clean test of hypothesis #2 in isolation.

**Fusion.** Learned normalised scalars per (source, target) pair; no single-input nodes.

**Losses.** Unchanged from v23 (log-MSE + ω·sorted-tail, SLAW-balanced).

**Cost.** Substantial: the 144-stream never downsamples, so it dominates. Expect ~3–5× the
FLOPs of the current intensity tower and a large activation-memory footprint. Feasible on
96 GB, but batch size may need to drop.

**Advantages.** Directly attacks the mechanism HRNet identified. If heavy-rain failure is
representational, this is the principled fix rather than a patch.

**Failure modes.**
- **P4 risk:** this adds a lot of parameters and compute without adding *structural
  division*. DPSformer's 27M-vs-3.75M result is a direct warning.
- Full-res streams on a 41² target may be over-parameterised: our output is 41×41, so a
  maintained 144² stream carries ~12× more spatial detail than the label can supervise.
  **This is a real concern specific to our problem and is not addressed by the HRNet
  literature**, where output resolution matches input.
- Overfitting on 3 fold-0 locations.

**Ablation plan.** (1) v23 U-Net vs HRNet trunk, intensity tower only, everything else
frozen; (2) number of streams (2/3/4); (3) fusion count; (4) learned vs equal fusion weights;
(5) **critical:** measure whether gains concentrate in the heavy bands or are uniform — if
uniform, this is capacity, not representation.

---

### Candidate C — Expert-choice residual cascade on a high-resolution trunk

**Thesis:** combine the three strongest transfers — maintained resolution (P1), expert-choice
routing (3.2), distribution-matched residual stages (4.2) — into one design where each
element addresses a distinct, separately-argued failure.

```
                    ┌──────────────────────────┐
   x ─────────────► │  Placement Tower (U-Net) │ ──► p1
                    └──────────────────────────┘

                    ┌──────────────────────────┐
   x ─────────────► │  HR Trunk (2 streams:    │ ──► F_hi (144²)
                    │   144 maintained + 36    │     F_lo (36²)
                    │   context, 2× fusion)    │
                    └──────────────────────────┘
                              │
              ┌───────────────┼────────────────────┐
              ▼               ▼                    ▼
      ┌──────────────┐  EXPERT-CHOICE SELECT  ┌──────────────┐
      │ Base expert  │  each expert claims    │ Heavy expert │
      │ (all pixels) │  its own top-k per     │ top-k by M₀  │
      │   → m₀       │  tile (fixed budget)   │   → Δm_h     │
      └──────────────┘                        └──────────────┘
              │                                      │
              └────────► m = m₀ + w·S_h·Δm_h ◄───────┘
                         (w = learned seam blend)
                         ŷ = AvgPool₄₁(p1 · expm1(m))
```

**Tensor flow.** `x(31,144²)` → HR trunk → `F_hi(c,144²)`, `F_lo(4c,36²)` with 2 fusion
exchanges. Base head: `F_hi → m₀(1,144²)`. Selection: per tile, rank pixels by `M₀`, take
top-k (k = fixed fraction of wet pixels, from train CDF). Heavy expert: gathers the selected
positions' features from `F_hi` **plus** a bilinear sample of `F_lo` at those positions
(PointRend's point-feature construction) → small MLP → `Δm_h` at those positions only,
scattered back.

**Routing.** Expert-choice, hard, rank-based. Each expert has a *fixed budget per tile*, so
the heavy expert always receives exactly k gradients regardless of global rarity — no
collapse possible, no auxiliary balance loss.

**Fusion.** Learned per-pixel blend `w` at the seam (BiFPN-style, ablatable).

**Losses.**
- Placement: weighted BCE.
- Base: log-MSE on wet + LDS.
- Heavy expert: log-MSE **restricted to its claimed set** + sorted-tail (Huber, linear) on
  that set. Distribution-matched by construction.
- SLAW across the three terms.

**Cost.** HR trunk with only 2 streams keeps this moderate (~2× current intensity tower).
The heavy expert is an MLP on k points — nearly free (PointRend's efficiency argument).
Overall ~2–2.5× current training cost.

**Advantages.** Each mechanism has independent evidence; the point-wise expert is cheap;
routing cannot collapse; residual + zero-init means it degrades gracefully to Candidate B.

**Failure modes.**
- **Compounded complexity.** Three interacting novel parts; if it fails, attribution is hard.
  This is the most serious practical objection.
- Point-wise MLP has limited spatial context (PointRend's own limitation); heavy rain may
  need neighbourhood structure that a per-point head cannot see. Mitigate by giving each
  point a small local patch rather than a single vector.
- Rank-based selection with fixed k mis-sizes tiles whose true heavy area is much larger or
  smaller than k.
- Highest transfer risk of the three.

**Ablation plan.** Strictly incremental, each step gated on the previous: (1) v23 baseline;
(2) + HR trunk (= B); (3) + heavy expert with *dense* loss; (4) + expert-choice restriction
(isolates distribution matching); (5) + seam blend; (6) point-vector vs local-patch expert
input; (7) k sensitivity.

---

## Part 6 — Critical evaluation

### 6.1 The assumption that undermines all three candidates

**Every candidate assumes the heavy-rain deficit is architectural. That is not yet
established for our system.** The v20 band table that motivates this entire document came
from a model with a *log-space composition bug* that structurally caps predictions near
3.7 mm/hr — and the observed 40+ band mean_pred was 3.71. The agreement is close to exact.

**Required before building any of this:** re-run the band table on v23 (linear composition,
soft-capped) and measure what deficit *actually remains*. If the remaining deficit is small,
the correct conclusion is that we spent months diagnosing a bug as an architectural limit.
This is the highest-value next action in this document and it costs one training run.

### 6.2 Evidence vs hypothesis, itemised

**Evidence-backed (external, ablation-supported):**

| Claim | Evidence |
|---|---|
| Maintaining resolution beats recovering it | HRNet; explicit design rationale + broad SOTA |
| A regressor trained on distribution A degrades on distribution B | Cascade R-CNN; degrades IoU>0.85 boxes |
| Residual targets beat absolute for correctors | RectiCast ablation 0.3161 vs 0.3071 |
| Learned routers collapse under imbalance | MoE literature, well documented |
| Expert-choice routing is balanced by construction | Expert-choice routing paper |
| Conditional compute on hard subsets is efficient | PointRend (10× FLOPs), ClassSR (31%) |
| Scaling uniform capacity does not buy tail skill | DPSformer 27.4M (0.046) < 3.75M (0.050) |
| Weighted fusion > unweighted, avoid single-input nodes | BiFPN |

**Hypothesis (plausible, not established for our data):**

- *That heavy rain is a genuinely different nonlinear mapping rather than the same mapping
  under-sampled.* Only DPSformer's CH-score analysis speaks to this directly — one paper,
  one dataset, one metric. **We have not run the equivalent diagnostic on our own model.**
  Doing so (measure feature separability of heavy-rain pixels in our intensity tower's
  penultimate layer) is cheap and would move this row from hypothesis to evidence.
- *That downsampling is what destroys our heavy-rain skill.* Plausible by analogy, but our
  target is 41×41 while our internal grid is 144×144 — we are already **upsampling**
  relative to the label. himawari inputs are natively 81×81, upsampled 1.78× to reach 144.
  The claim "pooling destroys fine structure" is weaker when the label itself cannot resolve
  that structure.
- *That uncertainty correlates with heavy-rain error.* Our model is *confidently*
  under-predicting; entropy-based routing may fail precisely where needed.

### 6.3 Where the literature disagrees with itself

- **Architecture vs loss.** DPSformer: architectural fix (CH 2.5→19.7) beat every loss-only
  long-tail method. Leadsee-Precip: loss weights alone, no architecture, ETS 0.185 at 25 mm.
  Both cannot be generally true; the resolution is probably dataset-dependent, which means
  **our own loss-only control arm is mandatory**, not optional.
- **Isolated tail training.** ReFine's composition ablation found extreme-only training is
  *worse* than mixed. This argues against Candidates A and C's bin-restricted losses. The
  reconciliation is overlapping windows (train the specialist on top-30%, evaluate on
  top-5%) — already the design, but it is a genuine tension, not a solved question.
- **Loss weighting.** Uncertainty weighting "results in reduced performance compared to
  GradNorm" and is unstable as losses shrink; DWA "is unable to learn meaningful loss
  weights." Only gradient-magnitude-equalising methods (GradNorm, SLAW) are validated. Our
  multi-expert designs multiply the number of loss terms, which raises the stakes on getting
  this right.

### 6.4 Ranking, with reasoning

1. **Do 6.1 first** (re-measure the deficit on v23). Cost: one run. Could invalidate 2 and 3.
2. **Candidate A.** Smallest delta, tests the strongest evidence-backed claim (distribution
   matching), lowest transfer risk. If heavy rain is an *optimisation* problem, A finds out
   cheaply.
3. **Candidate B.** Tests the representation hypothesis in isolation, but carries the P4
   capacity risk and the 144-vs-41 resolution objection. Run only if A's gains are small
   *and* the feature-separability diagnostic (6.2) says representation is the problem.
4. **Candidate C.** Most interesting, highest risk. Only justified if both A and B show
   partial gains — i.e. if both mechanisms are real and worth combining.

### 6.5 The constraint that overrides everything

Every architecture cited here was validated **in-distribution**: train and test drawn from
the same climate. Our binding constraint is the opposite — v10 won CV and lost LB, and fold 0
has 3 locations with a near-degenerate himawari set. **None of this literature tested the
thing that binds us.** The correct decision rule remains: prefer the design that adds the
least learned, climate-specific machinery while still splitting the task, and judge every
candidate on transfer, not CV.

---

## Appendix — Sources

- HRNet — [arXiv 1908.07919](https://arxiv.org/pdf/1908.07919), [CVPR 2019](https://openaccess.thecvf.com/content_CVPR_2019/papers/Sun_Deep_High-Resolution_Representation_Learning_for_Human_Pose_Estimation_CVPR_2019_paper.pdf)
- PointRend — [arXiv 1912.08193](https://arxiv.org/abs/1912.08193)
- ClassSR — [Semantic Scholar](https://www.semanticscholar.org/paper/ClassSR:-A-General-Framework-to-Accelerate-Networks-Kong-Zhao/1bc2232a8d6e210a3ccefc473a414d6d9c08d003)
- SegFix — [arXiv 2007.04269](https://arxiv.org/pdf/2007.04269)
- CascadePSP — [CVPR 2020](https://openaccess.thecvf.com/content_CVPR_2020/papers/Cheng_CascadePSP_Toward_Class-Agnostic_and_Very_High-Resolution_Segmentation_via_Global_and_CVPR_2020_paper.pdf)
- Cascade R-CNN — [CVPR 2018](https://openaccess.thecvf.com/content_cvpr_2018/papers/Cai_Cascade_R-CNN_Delving_CVPR_2018_paper.pdf), [PAMI](http://svcl.ucsd.edu/publications/journal/2019/cascadercnn_pami.pdf)
- EfficientDet / BiFPN — [arXiv 1911.09070](https://arxiv.org/abs/1911.09070)
- Expert-choice routing — [NeurIPS 2022](https://dl.acm.org/doi/abs/10.5555/3600270.3600785)
- MoE in vision (routing/generalization) — [arXiv 2601.15021](https://arxiv.org/pdf/2601.15021)
- SLAW — [arXiv 2109.08218](https://arxiv.org/pdf/2109.08218) · GradNorm — [arXiv 1711.02257](https://arxiv.org/abs/1711.02257)
- Uncertainty-guided segmentation — [UCTNet](https://www.sciencedirect.com/science/article/abs/pii/S0031320324002425), [UHR-Net](https://arxiv.org/abs/2604.28095)
- Frequency-adaptive dilated conv — [arXiv 2403.05369](https://arxiv.org/html/2403.05369v3)
- Extreme-precipitation postprocessing (differentiable CSI loss) — [Wea. Forecasting](https://journals.ametsoc.org/view/journals/wefo/41/2/WAF-D-24-0199.1.xml)

*Method note: this is a targeted sweep (≈10 searches) across the named domains, not an
exhaustive systematic review. Claims attributed to specific papers are quoted from retrieved
sources; claims about our own system come from this project's run logs.*
