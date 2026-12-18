#!/usr/bin/env python3
"""
Train ML model from collected trade samples.
Usage:
  python scripts/train_ml.py
  python scripts/train_ml.py --demo          # synthetic bootstrap
  python scripts/train_ml.py --force
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Project root
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bot.ml.trainer import MLTrainer
from bot.main_loop import load_config


def main():
    parser = argparse.ArgumentParser(description="Train HistGradientBoosting model")
    parser.add_argument("--demo", action="store_true", help="Generate synthetic samples and train")
    parser.add_argument("--force", action="store_true", help="Force train even if min samples not met")
    parser.add_argument("--config", default="config/config.yaml")
    args = parser.parse_args()

    cfg = load_config(str(ROOT / args.config))
    # Fix relative paths
    ml = cfg.setdefault("ml", {})
    ml["model_path"] = str(ROOT / ml.get("model_path", "models/hgb_pipeline.joblib"))
    ml["features_path"] = str(ROOT / ml.get("features_path", "data/ml_samples.parquet"))

    trainer = MLTrainer(cfg)
    if args.demo:
        result = trainer.train_demo(n_samples=80)
    else:
        result = trainer.train_from_trades(force=args.force)

    print("Result:", result)
    if result.get("deployed"):
        print("Model deployed to", ml["model_path"])
    else:
        print("Model not deployed (gate failed or not enough data)")


if __name__ == "__main__":
    main()
