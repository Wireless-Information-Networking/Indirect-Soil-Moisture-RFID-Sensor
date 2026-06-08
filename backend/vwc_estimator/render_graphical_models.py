#!/usr/bin/env python3
"""render_graphical_models.py
Render Pyro plate diagrams (graphical models) for all three stages of the
sequential RFID soil-moisture pipeline.

Produces one PDF per model stage in graphical_models/:
    stage1_dry.pdf        — Stage-1: dry-soil baseline (path-loss + noise)
    stage2_wet.pdf        — Stage-2: wet-soil Δα estimation (sequential prior)
    stage3_log.pdf        — Stage-3: log VWC law  Δα = a·ln(VWC%) + b  [primary]
    stage3_power.pdf      — Stage-3: power law alternative
    stage3_quadratic.pdf  — Stage-3: quadratic law alternative

Requirements
------------
    pip install graphviz
    # system package (for 'dot' binary):
    sudo apt-get install graphviz   # Debian / Ubuntu
    brew install graphviz           # macOS

Usage
-----
    cd backend/vwc_estimator
    python render_graphical_models.py [--out_dir pipeline_results]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch

SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR))

import pyro

# ── CLI ──────────────────────────────────────────────────────────────────────
def _parse():
    p = argparse.ArgumentParser(description="Render Pyro plate diagrams.")
    p.add_argument("--out_dir", default="pipeline_results",
                   help="Root pipeline output directory (for loading data/posteriors).")
    p.add_argument("--fig_dir", default="graphical_models",
                   help="Output directory for rendered PDFs.")
    p.add_argument("--fmt", default="pdf", choices=["pdf", "png", "svg"],
                   help="Render format (requires system graphviz 'dot' binary).")
    return p.parse_args()


# ── helpers ───────────────────────────────────────────────────────────────────
def _render(model_fn, name: str, fig_dir: Path, fmt: str) -> None:
    """Trace model_fn and save the plate diagram.

    pyro.render_model() returns a graphviz.Digraph.  We call .render() on it,
    which first writes the DOT source file then invokes the system 'dot' binary.
    If 'dot' is not installed, the DOT file still lands on disk — we rename it
    to .dot and print instructions for offline rendering.
    """
    out_path = fig_dir / name
    dot_path = out_path.parent / (name + ".dot")

    try:
        graph = pyro.render_model(
            model_fn,
            render_distributions=True,
            render_params=True,
        )
        graph.render(str(out_path), format=fmt, cleanup=True)
        print(f"  ✓  {out_path}.{fmt}")

    except ImportError:
        print(f"  ⚠  Python graphviz package not installed — run: pip install graphviz")

    except Exception as e:
        dot_candidate = out_path  # graphviz writes DOT to out_path (no extension) first

        # 'dot' binary missing: graphviz still writes the DOT source before failing
        if dot_candidate.exists() and "dot" in str(e).lower():
            dot_candidate.rename(dot_path)
            print(f"  ⚠  system 'dot' not found — DOT source saved:")
            print(f"       {dot_path}")
            print(f"       Render later:  dot -T{fmt} {dot_path} -o {out_path}.{fmt}")
        else:
            # Fallback: write DOT source manually
            try:
                graph = pyro.render_model(model_fn, render_distributions=True,
                                          render_params=True)
                dot_path.write_text(graph.source)
                print(f"  ⚠  {e}")
                print(f"       DOT source saved: {dot_path}")
            except Exception as e2:
                print(f"  ✗  {name}: {e2}")


def _load_pt(path: Path) -> dict:
    """Load a PyTorch .pt file, tolerating extra files appended to its ZIP."""
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except Exception:
        import zipfile, tempfile
        stem = path.stem
        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tf:
            tmp = Path(tf.name)
        try:
            with zipfile.ZipFile(path, "r") as zin:
                with zipfile.ZipFile(tmp, "w",
                                     compression=zipfile.ZIP_STORED) as zout:
                    for info in zin.infolist():
                        if info.filename.startswith(stem + "/"):
                            zout.writestr(info, zin.read(info.filename))
            return torch.load(tmp, map_location="cpu", weights_only=False)
        finally:
            tmp.unlink(missing_ok=True)


# ── Stage-3 models ────────────────────────────────────────────────────────────
def render_stage3(out_dir: Path, fig_dir: Path, fmt: str) -> None:
    print("\n── Stage-3: VWC attenuation laws ────────────────────────────────")
    from vwc_estimator import (
        model_vwc_attenuation_log,
        model_vwc_attenuation_power,
        model_vwc_attenuation_quadratic,
    )

    csv = out_dir / "regular_model/03_vwc_estimator/alpha_wet_vwc_train.csv"
    if csv.exists():
        df = pd.read_csv(csv).drop_duplicates("vwc")  # one row per level
        vwc_t   = torch.tensor(df["vwc"].values,           dtype=torch.float32)
        alpha_t = torch.tensor(df["alpha_wet"].values,     dtype=torch.float32)
        std_t   = torch.tensor(df["alpha_wet_std"].values, dtype=torch.float32)
    else:
        print("  ⚠  alpha_wet_vwc_train.csv not found — using dummy tensors")
        vwc_t   = torch.tensor([4., 8., 12., 16.], dtype=torch.float32)
        alpha_t = torch.tensor([0.003, 3.37, 4.45, 4.92], dtype=torch.float32)
        std_t   = torch.full((4,), 0.05, dtype=torch.float32)

    _render(lambda: model_vwc_attenuation_log(vwc_t, alpha_t, std_t),
            "stage3_log", fig_dir, fmt)
    _render(lambda: model_vwc_attenuation_power(vwc_t, alpha_t, std_t),
            "stage3_power", fig_dir, fmt)
    _render(lambda: model_vwc_attenuation_quadratic(vwc_t, alpha_t, std_t),
            "stage3_quadratic", fig_dir, fmt)


# ── Stage-2 model ─────────────────────────────────────────────────────────────
def render_stage2(out_dir: Path, fig_dir: Path, fmt: str) -> None:
    print("\n── Stage-2: wet-soil Δα estimation (sequential prior) ───────────")
    try:
        from full_regression_new import (
            model_stage2_direct_delta_alpha,
            make_tensors_wet,
            load_stage1_posterior,
        )

        wet_csv = out_dir / "data/wet_train.csv"
        s1_pt   = out_dir / "regular_model/01_baseline/posterior_stage1_dry.pt"
        s2_pt   = (out_dir
                   / "regular_model/02_full_regression"
                   / "posterior_stage2_direct_delta_alpha.pt")

        if not wet_csv.exists() or not s1_pt.exists():
            print("  ⚠  wet_train.csv or Stage-1 posterior not found; skipping.")
            return

        stage1 = load_stage1_posterior(s1_pt, verbose=False)

        # Load the saved mapping (antenna / tag index maps)
        tx_map = rx_map = tag_map = None
        if s2_pt.exists():
            pl      = _load_pt(s2_pt)
            mapping = pl.get("mapping", {})
            tx_map, rx_map, tag_map = (mapping.get("tx"),
                                       mapping.get("rx"),
                                       mapping.get("tag"))

        # Use a small slice so the diagram stays readable
        df = pd.read_csv(wet_csv).head(16)
        (y, ptx, lam, D, depth, vwc_obs, sigma_emp,
         tx_idx, TXA, rx_idx, RXA, tag_idx, T, _) = make_tensors_wet(
            df, tx_map, rx_map, tag_map, force_monostatic=True
        )

        _render(
            lambda: model_stage2_direct_delta_alpha(
                y, ptx, lam, D, depth, vwc_obs, sigma_emp,
                tx_idx, TXA, rx_idx, RXA, tag_idx, T,
                stage1_payload=stage1, tie_rx_to_tx=True,
            ),
            "stage2_wet", fig_dir, fmt,
        )
    except Exception as e:
        print(f"  ✗  stage2_wet: {e}")


# ── Stage-1 model ─────────────────────────────────────────────────────────────
def render_stage1(out_dir: Path, fig_dir: Path, fmt: str) -> None:
    print("\n── Stage-1: dry-soil baseline (path-loss + noise) ───────────────")
    try:
        from baseline_regression import model_stage1_dry, make_tensors

        dry_csv = out_dir / "data/baseline_train.csv"
        if not dry_csv.exists():
            print("  ⚠  baseline_train.csv not found; skipping.")
            return

        df = pd.read_csv(dry_csv).head(16)
        (y, ptx, lam, D, depth, sigma_emp,
         tx_idx, TXA, rx_idx, RXA, tag_idx, T, _) = make_tensors(
            df, force_monostatic=True
        )

        _render(
            lambda: model_stage1_dry(
                y, ptx, lam, D, depth, sigma_emp,
                tx_idx, TXA, rx_idx, RXA, tag_idx, T,
            ),
            "stage1_dry", fig_dir, fmt,
        )
    except Exception as e:
        print(f"  ✗  stage1_dry: {e}")


# ── main ──────────────────────────────────────────────────────────────────────
def main() -> None:
    args = _parse()
    out_dir = Path(args.out_dir)
    fig_dir = Path(args.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    print(f"Output directory : {fig_dir.resolve()}")
    print(f"Pipeline results : {out_dir.resolve()}")
    print(f"Render format    : {args.fmt}")

    render_stage3(out_dir, fig_dir, args.fmt)
    render_stage2(out_dir, fig_dir, args.fmt)
    render_stage1(out_dir, fig_dir, args.fmt)

    print(f"\nDone.  Files in {fig_dir.resolve()}/")
    files = sorted(fig_dir.iterdir())
    for f in files:
        print(f"  {f.name}")


if __name__ == "__main__":
    main()
