"""Unit tests for ML label + train_demo."""
import os
import tempfile
import pytest
from bot.ml.trainer import MLTrainer
from bot.ml.features import FeatureBuilder, FEATURE_COLUMNS


@pytest.fixture
def trainer(tmp_path):
    cfg = {
        "ml": {
            "enabled": True,
            "collect_only": False,
            "min_samples": 50,
            "min_wins": 20,
            "min_losses": 20,
            "min_auc": 0.55,
            "model_path": str(tmp_path / "model.joblib"),
            "features_path": str(tmp_path / "samples.parquet"),
            "train_test_split_ratio": 0.75,
            "max_depth": 3,
            "min_samples_leaf": 15,
            "l2_regularization": 1.0,
            "min_r_multiple": 0.25,
        }
    }
    return MLTrainer(cfg)


def test_label_win(trainer):
    # pnl > fees and >= 0.25R
    assert trainer.label_trade(pnl=10, fees=1, risk_usdt=20) == 1  # 9/20 = 0.45R
    assert trainer.label_trade(pnl=3, fees=1, risk_usdt=20) == 0   # 2/20 = 0.1R
    assert trainer.label_trade(pnl=0.5, fees=1, risk_usdt=20) == 0


def test_feature_columns():
    fb = FeatureBuilder()
    feats = fb.from_signal({
        "confidence": 70, "rr": 2.0, "side": "long", "strategy": "engulfing",
        "body_ratio": 0.7, "atr_pct": 1.2, "volume_ratio": 1.5, "rsi": 55,
        "dist_high": 1.0, "dist_low": 2.0, "trend": "up",
    }, funding=0.0001, entry=100, sl=98, tp=104)
    assert len(feats) >= 18
    for c in FEATURE_COLUMNS:
        assert c in feats


def test_train_demo(trainer):
    result = trainer.train_demo(n_samples=80)
    assert result.get("trained") is True
    assert result.get("n_train", 0) > 0
