# Universal model-output inspector

A run-agnostic version of the v12 inspector. It auto-discovers **every** viz pack in the
repo and lets you inspect any run's outputs with per-pixel hover (predicted value + true
rainfall) — no per-run code.

## Use
Open [`inspect_any_run.ipynb`](inspect_any_run.ipynb), **Run All**, then use the control panel:

- **run** — which pack to inspect (auto-discovered)
- **layer** — any prediction field in that pack (`p1`, `p2`, `rain`, `m1`, `m2`, `joint`, …) or an input (`ir`, `vis`)
- **sort + rank** — order rows by any numeric meta column (miss, peak, …) and step through, **or** type a **row #**
- **hover any pixel** → `layer value` · `truth y (mm)` · `graded (0/1)`

Markers: ✕ = truth peak, ✚ = selected layer's peak.

## What counts as a "pack"
Any `.npz` under the repo that contains at least:
- `y` — truth rainfall (N, H, W), mm
- `m` — graded mask (N, H, W), bool

Every other 3-D array is auto-classified by shape/range:
| looks like | example keys | rendered as |
|---|---|---|
| values in 0..~1 | `p1`, `p2`, `joint` | probability (Viridis/Magma) |
| values in mm | `rain`, `m1`, `m2` | amount (Turbo, log color) |
| grid ≠ truth grid | `ir`, `vis` | input (standalone, greyscale) |

The sibling `viz_meta_<name>.csv` (matched by name, row count must equal the pack's) supplies
the sortable columns and the title line. Missing/mismatched meta → a plain row index is used.

## Adding a future run (v13, v16, …)
Export the run's pack as `viz_pack_<name>.npz` (containing `y` and `m`) with a
`viz_meta_<name>.csv` beside it, anywhere under the repo. Re-run the discovery cell — it
shows up in the **run** dropdown automatically. No edits to any code.

## Files
- `inspector_core.py` — discovery + classification + Plotly figure engine (importable, no notebook needed)
- `inspect_any_run.ipynb` — thin widget UI on top of the core

Direct use without the UI:
```python
import inspector_core as ic
runs = ic.discover_runs('..')
R = ic.Run(runs['v12h']['pack'], runs['v12h']['meta'])
R.figure(108, 'p2').show()
```
