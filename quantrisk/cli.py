"""
Command line interface.

    python -m quantrisk run --config configs/nifty.yaml
    python -m quantrisk run --config configs/nifty.yaml --synthetic --fast
    python -m quantrisk backtest --config configs/us.yaml
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .pipeline import load_config, run_all, save_tables
from .report import build_report


def _apply_fast(cfg):
    """Smaller settings for a quick demo run."""
    cfg["simulation"]["n_sims"] = 2000
    cfg["portfolio"]["n_sims"] = 5000
    cfg["backtest"]["refit_every"] = 63
    return cfg


def main(argv=None):
    ap = argparse.ArgumentParser(prog="quantrisk", description="Quant Risk Lab")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, help_ in [("run", "full pipeline + HTML report"),
                        ("backtest", "print the backtest table only")]:
        p = sub.add_parser(name, help=help_)
        p.add_argument("--config", required=True)
        p.add_argument("--synthetic", action="store_true",
                       help="use the built-in simulated market (no network)")
        p.add_argument("--fast", action="store_true", help="smaller settings for a demo")
        p.add_argument("--out", default=None, help="output folder (default reports/<name>)")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    if args.fast:
        cfg = _apply_fast(cfg)
    if args.cmd == "backtest":
        cfg["backtest"]["include_portfolio"] = False
    res = run_all(cfg, synthetic=True if args.synthetic else None)

    pd.set_option("display.width", 200)
    cols = ["model", "level", "exceptions", "expected", "kupiec_p", "cc_p",
            "traffic_light", "AS_Z2", "FZ0_rank"]
    print("\nBACKTEST SUMMARY")
    print(res["backtest"][cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    if args.cmd == "backtest":
        return

    suffix = "_synthetic" if res["synthetic"] else ""
    outdir = Path(args.out or f"reports/{cfg['name']}{suffix}")
    save_tables(res, outdir)
    path = build_report(res, outdir)
    meta = {"runtime_s": res["runtime_s"], "synthetic": res["synthetic"],
            "n_returns": len(res["returns"])}
    (outdir / "run_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"\nReport: {path}")


if __name__ == "__main__":
    main()
