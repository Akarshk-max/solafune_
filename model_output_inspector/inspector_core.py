"""
Run-agnostic model-output inspector.

Works on ANY run that exports a viz pack, not just v12. A "pack" is an .npz that
contains at least `y` (truth, mm) and `m` (graded mask). Everything else in the
pack is auto-discovered and classified:

  * probability layer  (values in 0..~1)  -> e.g. p1, p2, joint
  * amount layer       (values in mm)      -> e.g. rain, m1, m2
  * input layer        (grid != truth grid)-> e.g. ir, vis   (shown standalone)

Each pack is paired with its sibling meta csv (viz_pack_X.npz <-> viz_meta_X.csv)
when one exists and its row count matches; otherwise a trivial index is used.

Nothing here is v12-specific. Drop a new run's pack next to the others (or anywhere
under the repo) and it shows up automatically.
"""
from __future__ import annotations
import os, glob
import numpy as np
import pandas as pd

# arrays that are structural, not selectable prediction layers
_TRUTH_KEY = "y"
_MASK_KEY  = "m"
SAT_NAMES  = {0: "him", 1: "goes", 2: "met"}


# ----------------------------------------------------------------------------- discovery
def discover_runs(roots):
    """Scan roots (recursively) for viz packs. Return {label: {'pack':.., 'meta':..}}."""
    if isinstance(roots, (str, os.PathLike)):
        roots = [roots]
    runs = {}
    seen = set()
    for root in roots:
        for npz in sorted(glob.glob(os.path.join(root, "**", "*.npz"), recursive=True)):
            npz = os.path.abspath(npz)
            if npz in seen:
                continue
            seen.add(npz)
            try:
                with np.load(npz, mmap_mode="r") as P:
                    keys = set(P.files)
            except Exception:
                continue
            if _TRUTH_KEY not in keys or _MASK_KEY not in keys:
                continue                       # not a viz pack
            meta = _sibling_meta(npz)
            label = os.path.splitext(os.path.basename(npz))[0].replace("viz_pack_", "")
            # disambiguate duplicate labels by parent folder
            if label in runs:
                label = f"{os.path.basename(os.path.dirname(npz))}/{label}"
            runs[label] = {"pack": npz, "meta": meta}
    return runs


def _sibling_meta(npz):
    """Find the meta csv that goes with a pack, by naming convention."""
    base = os.path.basename(npz)
    d = os.path.dirname(npz)
    cand = []
    if "pack" in base:
        cand.append(os.path.join(d, base.replace("pack", "meta").replace(".npz", ".csv")))
    stem = os.path.splitext(base)[0].replace("viz_pack_", "")
    cand.append(os.path.join(d, f"viz_meta_{stem}.csv"))
    for c in cand:
        if os.path.exists(c):
            return os.path.abspath(c)
    return None


# ----------------------------------------------------------------------------- one run
class Run:
    def __init__(self, pack, meta=None):
        self.pack_path = pack
        self.P = np.load(pack)                 # lazy per-key on indexing
        self.y_shape = self.P[_TRUTH_KEY].shape[1:]
        self.n = self.P[_TRUTH_KEY].shape[0]
        self.layers = self._classify()
        self.meta = self._load_meta(meta)
        self.sort_cols = [c for c in self.meta.columns
                          if pd.api.types.is_numeric_dtype(self.meta[c])]

    def _load_meta(self, meta):
        if meta and os.path.exists(meta):
            m = pd.read_csv(meta)
            if len(m) == self.n:
                return m.reset_index(drop=True)
            print(f"[warn] meta rows ({len(m)}) != pack rows ({self.n}); ignoring meta")
        return pd.DataFrame({"row": np.arange(self.n)})

    def _classify(self):
        """Look at each array's shape/range to decide how to render it."""
        info = {}
        # sample a slice to read value ranges without loading everything
        for k in self.P.files:
            if k in (_TRUTH_KEY, _MASK_KEY):
                continue
            arr = self.P[k]
            if arr.ndim != 3:
                continue
            grid = arr.shape[1:]
            if grid != self.y_shape:
                info[k] = {"kind": "input", "cmap": "Greys", "units": "val", "log": False}
                continue
            smp = arr[:: max(1, self.n // 200)].astype(np.float32)
            vmax = float(np.nanmax(smp)) if smp.size else 1.0
            if vmax <= 1.5:
                cmap = "Magma" if vmax < 0.6 else "Viridis"   # sparse prob -> magma
                info[k] = {"kind": "prob", "cmap": cmap, "units": "prob", "log": False}
            else:
                info[k] = {"kind": "amount", "cmap": "Turbo", "units": "mm", "log": True}
        return info

    def order(self, col, ascending):
        if col in (None, "row #") or col not in self.meta.columns:
            return np.arange(self.n)
        return self.meta.sort_values(col, ascending=ascending, kind="stable").index.to_numpy()

    # ------------------------------------------------------------------ figure
    def figure(self, idx, layer):
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots

        idx = int(idx)
        info = self.layers[layer]
        arr = self.P[layer][idx].astype(float)
        y = self.P[_TRUTH_KEY][idx].astype(float)
        m = self.P[_MASK_KEY][idx].astype(bool)

        if info["kind"] == "input":
            return self._input_figure(idx, layer, arr)

        # PRED | TRUTH(y) — hover on both shows layer value + truth mm + graded flag
        ym = np.where(m, y, 0.0)
        cdata = np.dstack([arr, y, m.astype(int)])
        ht = ("row %{y}, col %{x}<br>"
              f"{layer}: %{{customdata[0]:.3f}} {info['units']}<br>"
              "truth y: %{customdata[1]:.2f} mm<br>"
              "graded: %{customdata[2]}<extra></extra>")

        def field(a, log):   # what actually gets colored
            return np.log1p(a) if log else a

        zmax_amt = max(arr.max(), ym.max(), 1.0)
        fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.14,
                            subplot_titles=(f"PRED — {layer}", "TRUTH — y (mm)"))
        # pred panel: layer's own scale
        pz = field(arr, info["log"])
        pmax = np.log1p(zmax_amt) if info["log"] else max(arr.max(), 1e-3)
        fig.add_trace(go.Heatmap(z=pz, customdata=cdata, colorscale=info["cmap"],
                      zmin=0, zmax=pmax, colorbar=dict(title=info["units"], len=0.9, x=0.44),
                      hovertemplate=ht), row=1, col=1)
        # truth panel: always y in mm, log color
        fig.add_trace(go.Heatmap(z=np.log1p(ym), customdata=cdata, colorscale="Turbo",
                      zmin=0, zmax=np.log1p(zmax_amt),
                      colorbar=dict(title="log1p mm", len=0.9, x=1.02),
                      hovertemplate=ht), row=1, col=2)
        self._markers(fig, arr, y, m, cols=(1, 2))
        self._layout(fig, idx, layer)
        return fig

    def _input_figure(self, idx, layer, arr):
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
        fig = make_subplots(rows=1, cols=1, subplot_titles=(f"INPUT — {layer} ({arr.shape[0]}x{arr.shape[1]})",))
        fig.add_trace(go.Heatmap(z=arr, colorscale="Greys",
                      colorbar=dict(title="val", len=0.9),
                      hovertemplate="row %{y}, col %{x}<br>"+layer+": %{z:.3f}<extra></extra>"))
        fig.update_yaxes(autorange="reversed", scaleanchor="x", scaleratio=1)
        fig.update_layout(height=460, width=560, margin=dict(l=20, r=20, t=60, b=20),
                          title=self._title(idx, layer))
        return fig

    def _markers(self, fig, arr, y, m, cols):
        import plotly.graph_objects as go
        iT = np.unravel_index(np.argmax(np.where(m, y, 0)), y.shape)      # truth peak
        iL = np.unravel_index(np.argmax(np.where(m, arr, -np.inf)), arr.shape)  # layer peak
        for c in cols:
            fig.add_trace(go.Scatter(x=[iT[1]], y=[iT[0]], mode="markers", name="truth peak",
                          marker=dict(symbol="x", size=13, color="white", line=dict(width=2, color="black")),
                          showlegend=(c == cols[0]), hoverinfo="skip"), row=1, col=c)
            fig.add_trace(go.Scatter(x=[iL[1]], y=[iL[0]], mode="markers", name="layer peak",
                          marker=dict(symbol="cross", size=12, color="cyan", line=dict(width=2, color="black")),
                          showlegend=(c == cols[0]), hoverinfo="skip"), row=1, col=c)
        fig.update_yaxes(autorange="reversed", scaleanchor="x", scaleratio=1, row=1, col=1)
        fig.update_yaxes(autorange="reversed", scaleanchor="x2", scaleratio=1, row=1, col=2)

    def _title(self, idx, layer):
        r = self.meta.iloc[idx]
        bits = [f"row {idx}"]
        if "sat" in r:  bits.append(SAT_NAMES.get(int(r["sat"]), str(r["sat"])))
        if "peak" in r: bits.append(f"peak {r['peak']:.0f}mm")
        if "miss" in r: bits.append(f"miss {r['miss']:.1f}px")
        if "fn" in r:   bits.append(str(r["fn"]))
        return "  |  ".join(bits)

    def _layout(self, fig, idx, layer):
        fig.update_layout(height=460, width=1000, margin=dict(l=20, r=90, t=90, b=40),
                          title=self._title(idx, layer),
                          legend=dict(orientation="h", y=-0.08))
