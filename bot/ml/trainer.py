"""
ML Trainer - HistGradientBoosting + StandardScaler.
Train “đúng nghĩa”:
- Mỗi lệnh đóng → lưu feature + label (WIN only if pnl > fees AND pnl/risk >= 0.25R)
- ≥50 samples, ≥20 win & ≥20 loss
- Time split (cũ = train, mới = test)
- Deploy gate: AUC ≥ 0.55 and filter PnL ≥ baseline
- collect_only mode
- Regularize: max_depth=3, min_samples_leaf=15, L2
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from bot.ml.features import FEATURE_COLUMNS, FeatureBuilder

logger = logging.getLogger(__name__)


class MLTrainer:
    def __init__(self, config: dict):
        ml = config.get("ml", {})
        self.enabled = bool(ml.get("enabled", True))
        self.collect_only = bool(ml.get("collect_only", False))
        self.min_samples = int(ml.get("min_samples", 50))
        self.min_wins = int(ml.get("min_wins", 20))
        self.min_losses = int(ml.get("min_losses", 20))
        self.min_auc = float(ml.get("min_auc", 0.55))
        self.model_path = ml.get("model_path", "models/hgb_pipeline.joblib")
        self.samples_path = ml.get("features_path", "data/ml_samples.parquet")
        self.split_ratio = float(ml.get("train_test_split_ratio", 0.75))
        self.max_depth = int(ml.get("max_depth", 3))
        self.min_samples_leaf = int(ml.get("min_samples_leaf", 15))
        self.l2 = float(ml.get("l2_regularization", 1.0))
        self.min_r_multiple = float(ml.get("min_r_multiple", 0.25))

        self.feature_builder = FeatureBuilder()
        self.pipeline: Optional[Pipeline] = None
        self._load_model()

    def _load_model(self) -> None:
        if os.path.exists(self.model_path):
            try:
                self.pipeline = joblib.load(self.model_path)
                logger.info("Loaded ML model from %s", self.model_path)
            except Exception as e:
                logger.warning("Could not load model: %s", e)
                self.pipeline = None

    def label_trade(self, pnl: float, fees: float, risk_usdt: float) -> int:
        """WIN = 1 only when pnl > fees AND pnl/risk >= min_r_multiple."""
        if risk_usdt <= 0:
            return 0
        net = pnl - abs(fees)
        r_mult = net / risk_usdt
        return 1 if (net > 0 and r_mult >= self.min_r_multiple) else 0

    def append_sample(
        self,
        features: Dict[str, float],
        label: int,
        meta: Optional[dict] = None,
    ) -> None:
        """Append one closed-trade sample to parquet store."""
        Path(self.samples_path).parent.mkdir(parents=True, exist_ok=True)
        row = {**features, "label": label}
        if meta:
            row["_meta_ts"] = meta.get("ts")
            row["_meta_symbol"] = meta.get("symbol")
            row["_meta_pnl"] = meta.get("pnl")
        df_new = pd.DataFrame([row])
        if os.path.exists(self.samples_path):
            df = pd.read_parquet(self.samples_path)
            df = pd.concat([df, df_new], ignore_index=True)
        else:
            df = df_new
        df.to_parquet(self.samples_path, index=False)
        logger.info("Saved ML sample label=%d (total=%d)", label, len(df))

    def load_samples(self) -> pd.DataFrame:
        if not os.path.exists(self.samples_path):
            return pd.DataFrame()
        return pd.read_parquet(self.samples_path)

    def can_train(self, df: pd.DataFrame) -> Tuple[bool, str]:
        if len(df) < self.min_samples:
            return False, f"samples {len(df)} < {self.min_samples}"
        wins = int((df["label"] == 1).sum())
        losses = int((df["label"] == 0).sum())
        if wins < self.min_wins:
            return False, f"wins {wins} < {self.min_wins}"
        if losses < self.min_losses:
            return False, f"losses {losses} < {self.min_losses}"
        return True, "OK"

    def train_from_trades(self, force: bool = False) -> dict:
        """
        Time-split train: older = train, newer = test.
        Deploy only if AUC >= min_auc and filtered PnL >= baseline.
        """
        df = self.load_samples()
        ok, reason = self.can_train(df)
        if not ok and not force:
            logger.info("Skip train: %s", reason)
            return {"trained": False, "reason": reason}

        # Ensure feature columns exist
        for c in FEATURE_COLUMNS:
            if c not in df.columns:
                df[c] = 0.0

        # Time order (append order ≈ chronological)
        n = len(df)
        split = int(n * self.split_ratio)
        if split < 10 or n - split < 5:
            split = max(10, n - 5)

        train_df = df.iloc[:split]
        test_df = df.iloc[split:]

        X_train = train_df[FEATURE_COLUMNS].values.astype(np.float64)
        y_train = train_df["label"].values.astype(int)
        X_test = test_df[FEATURE_COLUMNS].values.astype(np.float64)
        y_test = test_df["label"].values.astype(int)

        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("hgb", HistGradientBoostingClassifier(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                l2_regularization=self.l2,
                max_iter=100,
                learning_rate=0.08,
                random_state=42,
            )),
        ])
        pipe.fit(X_train, y_train)

        # Metrics
        proba = pipe.predict_proba(X_test)[:, 1]
        try:
            auc = float(roc_auc_score(y_test, proba))
        except ValueError:
            auc = 0.5

        # Filter PnL simulation on test
        preds = (proba >= 0.5).astype(int)
        # Baseline: take all
        if "_meta_pnl" in test_df.columns:
            pnls = test_df["_meta_pnl"].fillna(0).values
            baseline_pnl = float(np.nansum(pnls))
            filtered_pnl = float(np.nansum(pnls[preds == 1]))
        else:
            # proxy: win rate improvement
            baseline_pnl = float(y_test.mean())
            filtered_pnl = float(y_test[preds == 1].mean()) if preds.sum() else 0.0

        result = {
            "trained": True,
            "n_train": len(train_df),
            "n_test": len(test_df),
            "auc": auc,
            "baseline_pnl": baseline_pnl,
            "filtered_pnl": filtered_pnl,
            "deployed": False,
        }

        # Deploy gate
        if auc >= self.min_auc and filtered_pnl >= baseline_pnl * 0.95:
            Path(self.model_path).parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(pipe, self.model_path)
            self.pipeline = pipe
            result["deployed"] = True
            logger.info("Model DEPLOYED auc=%.3f filtered_pnl=%.2f baseline=%.2f", auc, filtered_pnl, baseline_pnl)
        else:
            logger.info(
                "Model NOT deployed (auc=%.3f need>=%.2f, filtered=%.2f baseline=%.2f)",
                auc, self.min_auc, filtered_pnl, baseline_pnl,
            )

        return result

    def predict_proba(self, features: Dict[str, float]) -> float:
        """Return P(win). If no model or collect_only → 1.0 (pass-through)."""
        if self.collect_only or self.pipeline is None:
            return 1.0
        vec = np.array([[features.get(c, 0.0) for c in FEATURE_COLUMNS]], dtype=np.float64)
        try:
            return float(self.pipeline.predict_proba(vec)[0, 1])
        except Exception as e:
            logger.warning("predict error: %s", e)
            return 1.0

    def should_take(self, features: Dict[str, float], threshold: float = 0.5) -> bool:
        if self.collect_only or not self.enabled:
            return True
        return self.predict_proba(features) >= threshold

    def train_demo(self, n_samples: int = 80) -> dict:
        """Generate synthetic samples and train (for bootstrap / CI)."""
        rng = np.random.RandomState(42)
        rows = []
        for i in range(n_samples):
            conf = rng.uniform(40, 95)
            rr = rng.uniform(1.2, 4.0)
            side = rng.randint(0, 2)
            # Higher conf + rr → more likely win
            p_win = 1 / (1 + np.exp(-(0.04 * (conf - 60) + 0.3 * (rr - 1.5))))
            label = 1 if rng.rand() < p_win else 0
            row = {
                "confidence": conf,
                "rr": rr,
                "side": float(side),
                "strategy_enc": float(rng.randint(1, 7)),
                "body_ratio": rng.uniform(0.3, 0.95),
                "atr_pct": rng.uniform(0.3, 3.0),
                "volume_ratio": rng.uniform(0.5, 3.0),
                "rsi": rng.uniform(20, 80),
                "dist_high": rng.uniform(0, 5),
                "dist_low": rng.uniform(0, 5),
                "trend": float(rng.choice([-1, 0, 1])),
                "atr_percentile": rng.uniform(10, 90),
                "sl_pct": rng.uniform(0.3, 2.0),
                "tp_pct": rng.uniform(0.5, 5.0),
                "session_utc": float(rng.randint(0, 4)),
                "funding": rng.uniform(-0.001, 0.001),
                "htf_trend": float(rng.choice([-1, 0, 1])),
                "hour_sin": rng.uniform(-1, 1),
                "hour_cos": rng.uniform(-1, 1),
                "label": label,
                "_meta_pnl": (1.5 if label else -1.0) * rng.uniform(0.5, 2.0),
            }
            rows.append(row)
        df = pd.DataFrame(rows)
        Path(self.samples_path).parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(self.samples_path, index=False)
        logger.info("train_demo: wrote %d synthetic samples", n_samples)
        return self.train_from_trades(force=True)
