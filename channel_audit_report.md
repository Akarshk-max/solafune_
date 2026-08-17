# Channel Audit & Raw-Channel Expansion — Research Report

Scope: satellite = geostationary IR/optical imagers **AHI (Himawari-8/9)**, **ABI (GOES-16/17/18/19)**,
**FCI (MTG-I / "meteosat")**; target = GPM-IMERG rain at the 41×41 grid. No code — analysis only.
Grounded in the current pipeline (`v9a_channels.ipynb`, `v14_visible.ipynb`, `v20_channels.ipynb`) and `RUNS.md`.

---

## 1. What we use today (raw + engineered)

We pick bands **by wavelength**, not index (FCI packs 8 solar bands first, so its IR indices shift).

### 1a. Raw bands read (7) — always-available IR, common to all three imagers
| # | Wavelength | Name in code | AHI idx (1-based) | Physical meaning |
|---|-----------|--------------|-------------------|------------------|
| 1 | 10.4 µm | `window` | 13 | clean IR window → cloud-top temperature |
| 2 | 12.3 µm | `split` | 15 | split-window partner of 10.4 |
| 3 | 7.3 µm | `wv73` | 10 | low/mid-tropospheric water vapor |
| 4 | 3.9 µm | `midir39` | 7 | mid-IR; small-ice / fog / fire |
| 5 | 8.5 µm | `ir85` | 11 | cloud phase (ice vs water) |
| 6 | 6.2 µm | `wv62` | 8 | upper-tropospheric water vapor |
| 7 | 13.3 µm | `co2` | 16 | CO₂ absorption → cloud-top height |

### 1b. Engineered channels (10) fed to the net — plus the v14/v20 extras
Base 10 (`engineered()`): `window, split, wv73, midir39, sw_ratio=split/(window+1),
ir85_diff=ir85−window, wv62, co2, updraft=midir39−window, height=window−co2`, **+ `tdiff`** (temporal 10.4 diff frame0→frame2). Input = 10 × 3 frames + tdiff = **31 ch**.

Extensions already built/tried:
- **v14**: `vis` (0.64 µm) + per-frame `is_day` flag → 37 ch.
- **v20 "optical"**: `ot_wv = wv62−window` (overshoot), `sw_diff = window−split`, `wv_dry = wv73−wv62`.
- **v20 "texture"**: `txt_std`, `txt_grad` (Sobel), `core_prox`; **+ temporal** `cool_rate`, `cool_accel`.

**Transfer results (RUNS.md — this is the binding constraint):**
- v20-**texture** → LB **0.6772**, *worse* than 5-fold v12 (0.6744). Texture did **not** transfer; not promoted.
- v20-**optical** → best CV (OOF 0.2924) but only a *cousin-level* variance gain; no LB win recorded.
- The CV→LB gap is binding across the whole project (disjoint eval climates). **CV wins are not sufficient.**

---

## 2. Leftover channels **common to all three imagers**

Full nominal band sets: AHI/ABI/FCI each have **16 bands**. The intersection is what matters (the "available
with all satellites" rule). Deltas that break commonality:
- **0.51 green** — on AHI & FCI, **not ABI**. ✗ not common.
- **1.37/1.38 cirrus** — on ABI & FCI, **not AHI**. ✗ not common.
- **6.9 mid-WV** — on AHI & ABI, **not FCI** (FCI has only 6.3 + 7.35). ✗ not common → *this is why we can't just add the third WV band.*
- **11.2** — on AHI & ABI, **not FCI** (FCI window pair is 10.5 + 12.3). ✗ We already use the common pair (10.4/10.5 + 12.3).

### 2a. Always-available (day **and** night) leftover — the priority tier
| Wavelength | Common? | Currently used? | What it carries |
|-----------|---------|-----------------|-----------------|
| **9.6–9.7 µm ozone** | ✅ all three | ❌ **no** | Dynamics near the **tropopause**, day+night. Clear scenes read colder than the window due to O₃ absorption; over deep convection the O₃–window contrast flags towers **reaching/piercing the tropopause** and tropopause folds. This is the **only always-available band we're leaving on the table.** |

### 2b. Day-only reflective ("optical") leftovers — common to all three, second tier
| Wavelength | Used? | What it carries |
|-----------|-------|-----------------|
| 0.64 red VIS | ✅ v14 | optical thickness / cloud brightness |
| **1.6 µm SWIR** | ❌ | **cloud-top phase** (ice absorbs, water reflects) — *daytime* glaciation |
| **2.2–2.3 µm SWIR** | ❌ | **particle size** → small ice on tops = **strong updraft** (Rosenfeld severe-storm signal) |
| 0.86 µm NIR | ❌ | cloud/surface brightness — mostly redundant with 0.64 |
| 0.47 µm blue | ❌ | aerosol/haze — least rain-relevant, highest noise risk |

FCI-only extras (0.44, 0.51 green, 0.91 NIR-WV, 1.38 cirrus) and the 6.9 mid-WV are **excluded** by the
all-satellite rule — adding any would force per-sensor special-casing and inject noise on the sensors that lack them.

---

## 3. Redundancy screen (your "don't add noise" rule)

Checking each candidate against information **already present** in the 10-base + v20 extras:

| Candidate | Already captured by | Verdict |
|-----------|--------------------|---------|
| 6.9 mid-WV | between `wv62` and `wv73` (we bracket it) + not common | **drop** |
| 11.2 | `window`(10.4)+`split`(12.3) bracket it + not common | **drop** |
| a 2nd split-window diff | `sw_ratio` **and** `sw_diff` already | **drop** (over-covered) |
| WV−IRW overshoot BTD | `ot_wv = wv62−window` (v20) | already in |
| WV layering | `wv_dry = wv73−wv62` (v20) | already in |
| night cloud phase | `ir85_diff = ir85−window` | already in |
| emissive updraft/small-ice | `updraft = midir39−window` (3.9) | already in |
| cloud-top height | `height = window−co2` (13.3) | already in |
| **9.6 ozone** | **nothing** — no channel sees the tropopause layer | **ADD (priority)** |
| **1.6 / 2.2 SWIR** | phase/size only via *emissive* proxies (8.5, 3.9); reflective basis is independent, but **day-only** | **conditional** |
| 0.86, 0.47 | redundant / low signal | **drop** |

Net: the base already covers most convective physics. The **only genuinely additive, low-redundancy,
always-available** raw channel is **9.6 µm ozone**. Optical SWIR adds *daytime-only* microphysics on an
independent (reflective) physical basis, but must be day-gated and carries transfer risk.

---

## 4. Feature-engineering ideas per goal (web-search + intuition)

### Goal A — Deep convection / overshooting tops
- **`ot_wv = wv6.2 − window ≥ 0`** — the classic WV−IRW overshoot signal (warmer WV than window = emission
  from stratospheric vapor above a tropopause-piercing top). **Already have it** — keep it.
- **NEW `o3_win = ozone(9.6) − window(10.4)`** — independent tropopause-penetration cue; the O₃ band is the
  ozone leg of the operational **Airmass RGB**. Adds info no current channel has, and it's always-available.
- **Cloud-top cooling rate / accel** (`cool_rate`, `cool_accel`) — rate of 10.4 cooling separates vigorous
  from weak convection (UWCI / SATCAST). Already built in v20; `tdiff` is the base version. Keep temporal,
  **not** motion (see Goal C).

### Goal B — Heavy-rain pixels
- **Coldest-core** window BT (have) + **glaciation**: emissive `ir85_diff`/`updraft` (have) **+** *daytime*
  reflective **1.6 & 2.2 SWIR** (new) — small reflective ice on a cold top is the strongest severe-updraft
  proxy in the literature (Rosenfeld). Independent basis from the emissive proxies.
- **Optical thickness**: split-window (`sw_ratio`+`sw_diff`, have) — thick cold anvil vs rain core.
- Note the standing failure mode: models **under-predict the heavy tail** (v12/v20 5–20 mm/hr band ≈1.8 vs
  ~7.8 true). New channels help *placement*; they will not fix magnitude on their own — that's a loss/head issue.

### Goal C — "Cloud movement" — ⚠️ conflicts with an established finding
Memory **[[advection-motion-negligible]]**: at the 41-grid, cloud motion is sub-pixel and advecting the IR
field along measured motion **hurts** rain alignment; v5/v6 optical-flow arms were rejected. **Do not add
optical-flow / displacement channels.** The useful temporal signal is cloud **development**, not translation:
`tdiff`, `cool_rate`, `cool_accel` (temporal cooling) already capture it. Recommend we treat "movement" as
"growth/decay in place," and stop there.

---

## 5. Recommendation (small, physical, transfer-aware)

Given the binding CV→LB gap and that v20-texture already failed to transfer:

1. **Add 9.6 µm ozone as one raw channel + one BTD** (`o3_win = ozone − window`). Always-available, common to
   all three, zero redundancy, strong physical link to tropopause-penetrating deep convection. **Highest-priority,
   lowest-noise addition.** (Verify the FCI/ABI/AHI ozone band index by wavelength, same as the existing map.)
2. **Optical SWIR (1.6, 2.2) only behind `is_day`** (v14 already has the flag), as a *daytime microphysics*
   add-on — expect a CV bump, treat any LB gain as unproven until it transfers. Skip 0.47/0.86 (noise).
3. **Do not** add motion/flow channels, more split-window diffs, 6.9, or 11.2 (redundant or not-common).
4. Judge every addition by **transfer**, not CV, and log the LB row in `RUNS.md`.

---

## Sources
- [Himawari-8/9 — eoPortal](https://www.eoportal.org/satellite-missions/himawari-8-9)
- [MTG-FCI early fire detection (FCI 16-channel spec) — ScienceDirect](https://www.sciencedirect.com/science/article/pii/S2666017226000040)
- [ABI Band 12 (9.6 µm ozone) Quick Guide — NOAA/NESDIS](https://www.star.nesdis.noaa.gov/goes/documents/ABIQuickGuide_Band12.pdf)
- [ABI Band 12 ozone fact sheet — CIMSS](http://cimss.ssec.wisc.edu/goes/abi/factsheets/ABI_Band12_Ozone_Final.pdf)
- [Airmass RGB Quick Guide — EUMETSAT](https://user.eumetsat.int/resources/user-guides/airmass-rgb-quick-guide)
- [Monitoring deep convection & overshooting with METEOSAT (WV−IRW BTD) — ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0273117797000513)
- [Overshooting-Top & Enhanced-V detection — EUMETSAT Convection WG](https://cwg.eumetsat.int/overshooting-top-and-enhanced-v-detections/)
- [Cloud Phase RGB Quick Guide (1.6/2.2/phase) — EUMETSAT](https://user.eumetsat.int/resources/user-guides/cloud-phase-rgb-quick-guide)
- [Day Convective Storm RGB — JMA](https://www.jma.go.jp/jma/jma-eng/satellite/VLab/RGB-Day_Convective_Storms.pdf)
- [Rosenfeld — severe storms from retrieved microphysics (small ice / updraft) — CIRA](https://rammb2.cira.colostate.edu/wp-content/uploads/2024/07/Rosenfeld_2007JD008600.pdf)
- [Trispectral 8.5/11/12 ice-cloud technique — NASA ESPO](https://espo.nasa.gov/acclip/content/Detecting_opaque_and_nonopaque_tropical_upper_tropospheric_ice_clouds_A_trispectral)
- [Split Cloud Phase Quick Guide — NOAA VLab](https://vlab.noaa.gov/documents/1735300/3344875/Quick+Guide+Split+Cloud+Phase.pdf)
- [Box-averaged cloud-top cooling for CI nowcasting (UWCI/SATCAST) — AMS](https://journals.ametsoc.org/view/journals/apme/50/1/2010jamc2496.1.xml)
