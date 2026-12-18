"""
Feature engineering for ML filter.
18+ dimensions: confidence, RR, side, strategy, body_ratio, ATR%, volume,
RSI, dist high/low, trend, ATR percentile, SL/TP %, session UTC, funding, HTF trend proxy.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

# Fixed feature order for pipeline
FEATURE_COLUMNS: List[str] = [
    "confidence",
    "rr",
    "side",                  # 1 long / 0 short
    "strategy_enc",          # hashed/encoded
    "body_ratio",
    "atr_pct",
    "volume_ratio",
    "rsi",
    "dist_high",
    "dist_low",
    "trend",                 # 1 up / -1 down / 0 range
    "atr_percentile",
    "sl_pct",
    "tp_pct",
    "session_utc",           # 0-3 (Asia/EU/US/Off)
    "funding",
    "htf_trend",             # 1 / -1 / 0
    "hour_sin",
    "hour_cos",
]

STRATEGY_MAP = {
    "engulfing": 1,
    "pin_bar": 2,
    "inside_bar": 3,
    "breakout": 4,
    "order_block": 5,
    "fvg": 6,
}


def _session_utc(hour: int) -> int:
    # 0 Asia (0-7), 1 EU (7-13), 2 US (13-21), 3 off
    if 0 <= hour < 7:
        return 0
    if 7 <= hour < 13:
        return 1
    if 13 <= hour < 21:
        return 2
    return 3


class FeatureBuilder:
    def __init__(self):
        self.atr_history: List[float] = []  # for percentile

    def update_atr_history(self, atr_pct: float, maxlen: int = 500) -> None:
        self.atr_history.append(atr_pct)
        if len(self.atr_history) > maxlen:
            self.atr_history = self.atr_history[-maxlen:]

    def atr_percentile(self, atr_pct: float) -> float:
        if len(self.atr_history) < 10:
            return 50.0
        arr = np.array(self.atr_history)
        return float((arr < atr_pct).mean() * 100)

    def from_signal(
        self,
        signal_dict: dict,
        funding: float = 0.0,
        htf_trend: int = 0,
        entry: Optional[float] = None,
        sl: Optional[float] = None,
        tp: Optional[float] = None,
        ts: Optional[datetime] = None,
    ) -> Dict[str, float]:
        """Build feature vector from a signal / trade context."""
        ts = ts or datetime.now(timezone.utc)
        hour = ts.hour
        entry = entry or signal_dict.get("entry", 0)
        sl = sl or signal_dict.get("sl", 0)
        tp = tp or signal_dict.get("tp", 0)

        atr_pct = float(signal_dict.get("atr_pct", 0))
        self.update_atr_history(atr_pct)

        sl_pct = abs(entry - sl) / entry * 100 if entry else 0
        tp_pct = abs(tp - entry) / entry * 100 if entry else 0

        strat = signal_dict.get("strategy", "")
        strategy_enc = float(STRATEGY_MAP.get(strat, 0))

        side_val = signal_dict.get("side", 0)
        if isinstance(side_val, str):
            side_val = 1 if side_val == "long" else 0

        trend_val = signal_dict.get("trend", 0)
        if isinstance(trend_val, str):
            trend_val = 1 if trend_val == "up" else (-1 if trend_val == "down" else 0)

        htf = signal_dict.get("htf_trend", htf_trend)
        if isinstance(htf, str):
            htf = 1 if htf == "up" else (-1 if htf == "down" else 0)

        feats = {
            "confidence": float(signal_dict.get("confidence", 50)),
            "rr": float(signal_dict.get("rr", 1.5)),
            "side": float(side_val),
            "strategy_enc": strategy_enc,
            "body_ratio": float(signal_dict.get("body_ratio", 0.5)),
            "atr_pct": atr_pct,
            "volume_ratio": float(signal_dict.get("volume_ratio", 1.0)),
            "rsi": float(signal_dict.get("rsi", 50)),
            "dist_high": float(signal_dict.get("dist_high", 0)),
            "dist_low": float(signal_dict.get("dist_low", 0)),
            "trend": float(trend_val),
            "atr_percentile": self.atr_percentile(atr_pct),
            "sl_pct": sl_pct,
            "tp_pct": tp_pct,
            "session_utc": float(_session_utc(hour)),
            "funding": float(funding),
            "htf_trend": float(htf),
            "hour_sin": float(np.sin(2 * np.pi * hour / 24)),
            "hour_cos": float(np.cos(2 * np.pi * hour / 24)),
        }
        return feats

    def vector(self, feats: Dict[str, float]) -> np.ndarray:
        return np.array([feats[c] for c in FEATURE_COLUMNS], dtype=np.float64)

    def to_dataframe(self, rows: List[Dict[str, float]]) -> pd.DataFrame:
        return pd.DataFrame(rows)[FEATURE_COLUMNS]
