# flashfloods — satellite precipitation nowcasting

Predicting 30-minute-ahead rainfall on a 41×41 grid (mm/hr, GPM-IMERG target) from 3 frames of
16-band geostationary satellite imagery across **Himawari (AHI)**, **GOES (ABI)** and
**Meteosat (MTG-FCI)**.

**→ Start with [`AUDIT.md`](AUDIT.md)** — a full forensic write-up of the experimental programme:
every architecture, loss, and preprocessing experiment, what it was testing, what happened, and what
it proved. Every number is tagged by evidence source.

## Result

| Submission | Leaderboard RMSE |
|---|---|
| v4 baseline (5-fold U-Net) | 0.6918 |
| v9a (+4 physics channels) | ~0.679 |
| v12 (two-rung mixture head, 5-fold) | 0.6744 |
| **ea01-blend (v12 + cascade, no training)** | **0.6737** |

## Layout

| Path | Contents |
|---|---|
| `AUDIT.md` | Full experimental audit — the main document |
| `RUNS.md` | Run log: one row per experiment, with CV, LB, and a transfer verdict |
| `v*.ipynb` | Training notebooks, v4 → v29, each opening with a "changes vs vN" changelog |
| `error_analysis/` | Measurement harness + three offline probes (error budget, calibration bound, rank-matched placement) |
| `report/`, `booklet/` | Two LaTeX literature surveys on divide-and-conquer rainfall architectures |
| `*_report.md`, `*_design.md`, `v25_proposal.md` | Architecture reports and design proposals |
| `flashfloods_source.zip` | The same source tree as a single archive |

## Not included

Prediction packs (`*.npz`) and model checkpoints (`*.pth`) are excluded — ~483 MB, and
`viz_pack_v15_val.npz` alone is 268 MB, past GitHub's 100 MB per-file limit. The scripts in
`error_analysis/` read those packs, so they will not run from a clean clone without them.
