"""
Full Price Action strategy suite for Binance Futures.

Strategies (pure PA / ICT-SMC inspired, no lagging indicators for entry):
  - engulfing, pin_bar, inside_bar, breakout
  - order_block, fvg (Fair Value Gap)
  - bos_choch (Break of Structure / Change of Character)
  - liquidity_sweep (equal highs/lows sweep + reclaim)

All detectors work on the last *completed* candle (iloc[-2]) unless
structure-based (BOS/CHoCH, sweep) which confirm on the current close.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Dict, Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class Signal:
    symbol: str
    side: str              # "long" | "short"
    strategy: str
    entry: float
    sl: float
    tp: float
    confidence: float      # 0-100
    rr: float
    body_ratio: float
    atr: float
    atr_pct: float
    volume_ratio: float
    rsi: float
    dist_high: float
    dist_low: float
    trend: str             # "up" | "down" | "range"
    timeframe: str = "15m"
    meta: dict = field(default_factory=dict)

    def to_feature_dict(self) -> dict:
        return {
            "confidence": self.confidence,
            "rr": self.rr,
            "side": 1 if self.side == "long" else 0,
            "strategy": self.strategy,
            "body_ratio": self.body_ratio,
            "atr_pct": self.atr_pct,
            "volume_ratio": self.volume_ratio,
            "rsi": self.rsi,
            "dist_high": self.dist_high,
            "dist_low": self.dist_low,
            "trend": 1 if self.trend == "up" else (-1 if self.trend == "down" else 0),
        }


class PriceActionEngine:
    """Scan OHLCV and emit price-action signals."""

    def __init__(self, config: dict):
        strat = config.get("strategies", {})
        self.enabled = set(strat.get("enabled", [
            "engulfing", "pin_bar", "inside_bar", "breakout",
            "order_block", "fvg", "bos_choch", "liquidity_sweep",
        ]))
        self.min_body_ratio = float(strat.get("min_body_ratio", 0.55))
        self.pin_wick_ratio = float(strat.get("pin_wick_ratio", 2.0))
        self.fvg_min_gap_pct = float(strat.get("fvg_min_gap_pct", 0.15))
        self.swing_lookback = int(strat.get("swing_lookback", 5))
        self.min_break_pct = float(strat.get("min_break_pct", 0.001))
        self.equal_tol = float(strat.get("equal_tol", 0.0015))  # 0.15% for equal H/L
        self.sweep_lookback = int(strat.get("sweep_lookback", 30))
        self.min_rr = float(config.get("risk", {}).get("min_rr", 1.5))

    # ------------------------------------------------------------------
    # Indicators helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
        high, low, close = df["high"], df["low"], df["close"]
        prev_close = close.shift(1)
        tr = pd.concat([
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ], axis=1).max(axis=1)
        return tr.rolling(period).mean()

    @staticmethod
    def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
        delta = series.diff()
        gain = delta.clip(lower=0).rolling(period).mean()
        loss = (-delta.clip(upper=0)).rolling(period).mean()
        rs = gain / loss.replace(0, np.nan)
        return 100 - (100 / (1 + rs))

    @staticmethod
    def _body_ratio(o: float, h: float, l: float, c: float) -> float:
        rng = h - l
        if rng <= 0:
            return 0.0
        return abs(c - o) / rng

    @staticmethod
    def _trend(df: pd.DataFrame, lookback: int = 20) -> str:
        if len(df) < lookback:
            return "range"
        closes = df["close"].iloc[-lookback:]
        sma = closes.mean()
        slope = (closes.iloc[-1] - closes.iloc[0]) / (closes.iloc[0] + 1e-12)
        last = closes.iloc[-1]
        if last > sma and slope > 0.005:
            return "up"
        if last < sma and slope < -0.005:
            return "down"
        return "range"

    def ohlcv_to_df(self, ohlcv: list) -> pd.DataFrame:
        df = pd.DataFrame(ohlcv, columns=["ts", "open", "high", "low", "close", "volume"])
        df["ts"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
        return df

    # ------------------------------------------------------------------
    # Market structure helpers (BOS / CHoCH)
    # ------------------------------------------------------------------
    def _find_swings(self, df: pd.DataFrame, lookback: Optional[int] = None) -> List[Dict[str, Any]]:
        """Return list of confirmed swing highs/lows.
        Each item: {idx, price, type: 'high'|'low'}
        """
        lb = lookback or self.swing_lookback
        swings: List[Dict[str, Any]] = []
        highs = df["high"].values
        lows = df["low"].values
        n = len(df)
        for i in range(lb, n - lb):
            window_h = highs[i - lb: i + lb + 1]
            window_l = lows[i - lb: i + lb + 1]
            if highs[i] >= window_h.max() - 1e-12:
                swings.append({"idx": i, "price": float(highs[i]), "type": "high"})
            if lows[i] <= window_l.min() + 1e-12:
                swings.append({"idx": i, "price": float(lows[i]), "type": "low"})
        swings.sort(key=lambda x: x["idx"])
        return swings

    def _analyze_structure(self, swings: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """Determine recent structure trend from swing sequence."""
        if len(swings) < 4:
            return None
        recent = swings[-6:]  # last few swings
        highs = [s for s in recent if s["type"] == "high"]
        lows = [s for s in recent if s["type"] == "low"]
        if len(highs) < 2 or len(lows) < 2:
            return None

        last_sh = highs[-1]
        prev_sh = highs[-2]
        last_sl = lows[-1]
        prev_sl = lows[-2]

        # Higher highs + higher lows → bullish
        hh = last_sh["price"] > prev_sh["price"]
        hl = last_sl["price"] > prev_sl["price"]
        lh = last_sh["price"] < prev_sh["price"]
        ll = last_sl["price"] < prev_sl["price"]

        if hh and hl:
            trend = "bullish"
        elif lh and ll:
            trend = "bearish"
        else:
            # Mixed – use last swing type bias
            trend = "bullish" if recent[-1]["type"] == "low" else "bearish"

        return {
            "trend": trend,
            "last_swing_high": last_sh,
            "last_swing_low": last_sl,
            "prev_swing_high": prev_sh,
            "prev_swing_low": prev_sl,
        }

    # ------------------------------------------------------------------
    # Strategy detectors (last completed bar = -2 for candle patterns)
    # ------------------------------------------------------------------
    def detect_engulfing(self, df: pd.DataFrame) -> Optional[Tuple[str, float]]:
        if len(df) < 3:
            return None
        prev = df.iloc[-3]
        cur = df.iloc[-2]
        body_prev = abs(prev["close"] - prev["open"])
        body_cur = abs(cur["close"] - cur["open"])
        if body_cur < body_prev * 1.1:
            return None
        # Bullish engulfing
        if prev["close"] < prev["open"] and cur["close"] > cur["open"]:
            if cur["open"] <= prev["close"] and cur["close"] >= prev["open"]:
                return "long", self._body_ratio(cur["open"], cur["high"], cur["low"], cur["close"])
        # Bearish
        if prev["close"] > prev["open"] and cur["close"] < cur["open"]:
            if cur["open"] >= prev["close"] and cur["close"] <= prev["open"]:
                return "short", self._body_ratio(cur["open"], cur["high"], cur["low"], cur["close"])
        return None

    def detect_pin_bar(self, df: pd.DataFrame) -> Optional[Tuple[str, float]]:
        if len(df) < 2:
            return None
        c = df.iloc[-2]
        o, h, l, cl = c["open"], c["high"], c["low"], c["close"]
        body = abs(cl - o)
        upper = h - max(o, cl)
        lower = min(o, cl) - l
        rng = h - l
        if rng <= 0:
            return None
        # Bullish pin (long lower wick)
        if lower >= body * self.pin_wick_ratio and lower > upper * 1.5:
            return "long", body / rng if rng else 0.0
        # Bearish pin
        if upper >= body * self.pin_wick_ratio and upper > lower * 1.5:
            return "short", body / rng if rng else 0.0
        return None

    def detect_inside_bar(self, df: pd.DataFrame) -> Optional[Tuple[str, float]]:
        if len(df) < 3:
            return None
        mother = df.iloc[-3]
        inside = df.iloc[-2]
        if inside["high"] >= mother["high"] or inside["low"] <= mother["low"]:
            return None
        # Direction bias from close relative to mother midpoint
        mid = (mother["high"] + mother["low"]) / 2
        br = self._body_ratio(inside["open"], inside["high"], inside["low"], inside["close"])
        if inside["close"] > mid:
            return "long", br
        if inside["close"] < mid:
            return "short", br
        return None

    def detect_breakout(self, df: pd.DataFrame, lookback: int = 20) -> Optional[Tuple[str, float]]:
        if len(df) < lookback + 2:
            return None
        window = df.iloc[-(lookback + 2):-2]
        cur = df.iloc[-2]
        hh = float(window["high"].max())
        ll = float(window["low"].min())
        br = self._body_ratio(cur["open"], cur["high"], cur["low"], cur["close"])
        # Close breakout with volume preference handled in confidence
        if cur["close"] > hh and cur["open"] <= hh:
            return "long", max(br, 0.4)
        if cur["close"] < ll and cur["open"] >= ll:
            return "short", max(br, 0.4)
        return None

    def detect_order_block(self, df: pd.DataFrame) -> Optional[Tuple[str, float]]:
        """Last opposite candle before a strong impulsive move = order block zone."""
        if len(df) < 8:
            return None
        atr = float(self._atr(df).iloc[-2] or 0)
        if atr <= 0:
            return None
        # Look for impulsive move in last 3-5 bars
        for i in range(-5, -2):
            impulse = df.iloc[i]
            prev = df.iloc[i - 1]
            move = abs(impulse["close"] - impulse["open"])
            if move < atr * 1.2:
                continue
            # Bullish OB: last bearish candle before bullish impulse
            if impulse["close"] > impulse["open"] and prev["close"] < prev["open"]:
                # Price should still be near the OB (not too far)
                if abs(df.iloc[-2]["close"] - prev["close"]) < atr * 2.5:
                    br = self._body_ratio(prev["open"], prev["high"], prev["low"], prev["close"])
                    return "long", max(br, 0.35)
            # Bearish OB
            if impulse["close"] < impulse["open"] and prev["close"] > prev["open"]:
                if abs(df.iloc[-2]["close"] - prev["close"]) < atr * 2.5:
                    br = self._body_ratio(prev["open"], prev["high"], prev["low"], prev["close"])
                    return "short", max(br, 0.35)
        return None

    def detect_fvg(self, df: pd.DataFrame) -> Optional[Tuple[str, float]]:
        """3-candle Fair Value Gap (imbalance)."""
        if len(df) < 4:
            return None
        c0 = df.iloc[-4]  # older
        c1 = df.iloc[-3]
        c2 = df.iloc[-2]  # most recent completed
        atr = float(self._atr(df).iloc[-2] or 0)
        if atr <= 0:
            return None
        min_gap = atr * (self.fvg_min_gap_pct / 100.0) * 10  # scale sensibly
        min_gap = max(min_gap, atr * 0.15)

        # Bullish FVG: gap between c0.high and c2.low (price jumped up)
        if c2["low"] > c0["high"]:
            gap = c2["low"] - c0["high"]
            if gap >= min_gap:
                # Prefer when current price is still near the gap
                price = float(c2["close"])
                if price >= c0["high"] and price <= c2["low"] + atr:
                    return "long", min(0.8, gap / atr)
        # Bearish FVG
        if c2["high"] < c0["low"]:
            gap = c0["low"] - c2["high"]
            if gap >= min_gap:
                price = float(c2["close"])
                if price <= c0["low"] and price >= c2["high"] - atr:
                    return "short", min(0.8, gap / atr)
        return None

    def detect_bos_choch(self, df: pd.DataFrame) -> Optional[Tuple[str, float, str]]:
        """
        BOS = continuation break of structure.
        CHoCH = change of character (potential reversal).
        Returns (side, strength, subtype) or None.
        """
        if len(df) < 60:
            return None
        swings = self._find_swings(df)
        if len(swings) < 4:
            return None
        structure = self._analyze_structure(swings)
        if structure is None:
            return None

        last = df.iloc[-1]
        atr = float(self._atr(df).iloc[-1] or 0)
        if atr <= 0:
            return None

        trend = structure["trend"]
        last_sh = structure["last_swing_high"]
        last_sl = structure["last_swing_low"]
        close = float(last["close"])

        # ----- CHoCH (reversal) -----
        # Bullish CHoCH: was bearish → break above last swing high
        if trend == "bearish" and last_sh is not None:
            if close > last_sh["price"] * (1 + self.min_break_pct):
                if close > last_sh["price"] + atr * 0.25:
                    strength = min(1.0, (close - last_sh["price"]) / atr)
                    return "long", max(0.4, strength), "choch"
        # Bearish CHoCH
        if trend == "bullish" and last_sl is not None:
            if close < last_sl["price"] * (1 - self.min_break_pct):
                if close < last_sl["price"] - atr * 0.25:
                    strength = min(1.0, (last_sl["price"] - close) / atr)
                    return "short", max(0.4, strength), "choch"

        # ----- BOS (continuation) -----
        if trend == "bullish" and last_sh is not None:
            if close > last_sh["price"] * (1 + self.min_break_pct):
                if close > last_sh["price"] + atr * 0.2:
                    strength = min(1.0, (close - last_sh["price"]) / atr)
                    return "long", max(0.35, strength), "bos"
        if trend == "bearish" and last_sl is not None:
            if close < last_sl["price"] * (1 - self.min_break_pct):
                if close < last_sl["price"] - atr * 0.2:
                    strength = min(1.0, (last_sl["price"] - close) / atr)
                    return "short", max(0.35, strength), "bos"

        return None

    def detect_liquidity_sweep(self, df: pd.DataFrame) -> Optional[Tuple[str, float]]:
        """Equal highs/lows liquidity sweep then reclaim (wick beyond + close back)."""
        if len(df) < self.sweep_lookback + 3:
            return None
        window = df.iloc[-(self.sweep_lookback + 1):-1]
        last = df.iloc[-1]
        atr = float(self._atr(df).iloc[-1] or 0)
        if atr <= 0:
            return None

        highs = window["high"].values
        lows = window["low"].values
        max_high = float(highs.max())
        min_low = float(lows.min())

        # Equal highs count
        equal_highs = np.where(np.abs(highs - max_high) / (max_high + 1e-12) < self.equal_tol)[0]
        equal_lows = np.where(np.abs(lows - min_low) / (min_low + 1e-12) < self.equal_tol)[0]

        # Sweep equal highs → bearish reclaim
        if len(equal_highs) >= 2:
            if float(last["high"]) > max_high * (1 + self.equal_tol / 2) and float(last["close"]) < max_high:
                # Strong rejection wick
                upper_wick = float(last["high"]) - max(float(last["open"]), float(last["close"]))
                if upper_wick >= atr * 0.3:
                    strength = min(0.9, upper_wick / atr)
                    return "short", max(0.45, strength)

        # Sweep equal lows → bullish reclaim
        if len(equal_lows) >= 2:
            if float(last["low"]) < min_low * (1 - self.equal_tol / 2) and float(last["close"]) > min_low:
                lower_wick = min(float(last["open"]), float(last["close"])) - float(last["low"])
                if lower_wick >= atr * 0.3:
                    strength = min(0.9, lower_wick / atr)
                    return "long", max(0.45, strength)

        return None

    # ------------------------------------------------------------------
    # Main scan
    # ------------------------------------------------------------------
    def scan(
        self,
        symbol: str,
        ohlcv: list,
        timeframe: str = "15m",
        style_tp_atr: float = 2.0,
        style_sl_atr: float = 1.0,
    ) -> List[Signal]:
        if not ohlcv or len(ohlcv) < 30:
            return []
        df = self.ohlcv_to_df(ohlcv)
        if len(df) < 30:
            return []

        atr_s = self._atr(df)
        atr = float(atr_s.iloc[-2] if len(atr_s) >= 2 else atr_s.iloc[-1] or 0)
        if atr <= 0:
            return []

        price = float(df["close"].iloc[-2])
        atr_pct = atr / price * 100 if price else 0
        vol = df["volume"]
        vol_ratio = float(vol.iloc[-2] / (vol.iloc[-20:].mean() + 1e-12)) if len(vol) >= 20 else 1.0
        rsi_s = self._rsi(df["close"])
        rsi = float(rsi_s.iloc[-2]) if len(rsi_s) >= 2 else 50.0
        trend = self._trend(df)

        hh = float(df["high"].iloc[-20:].max())
        ll = float(df["low"].iloc[-20:].min())
        dist_high = (hh - price) / price * 100 if price else 0
        dist_low = (price - ll) / price * 100 if price else 0

        # Standard candle-pattern detectors → (side, body_ratio)
        detectors = {
            "engulfing": self.detect_engulfing,
            "pin_bar": self.detect_pin_bar,
            "inside_bar": self.detect_inside_bar,
            "breakout": self.detect_breakout,
            "order_block": self.detect_order_block,
            "fvg": self.detect_fvg,
            "liquidity_sweep": self.detect_liquidity_sweep,
        }

        signals: List[Signal] = []

        for name, fn in detectors.items():
            if name not in self.enabled:
                continue
            try:
                res = fn(df)
            except Exception as e:
                logger.debug("detector %s error: %s", name, e)
                continue
            if res is None:
                continue
            side, body_ratio = res
            if body_ratio < self.min_body_ratio * 0.4:
                continue

            if side == "long":
                sl = price - style_sl_atr * atr
                tp = price + style_tp_atr * atr
            else:
                sl = price + style_sl_atr * atr
                tp = price - style_tp_atr * atr

            risk = abs(price - sl)
            reward = abs(tp - price)
            rr = reward / risk if risk > 0 else 0
            if rr < self.min_rr:
                continue

            conf = self._confidence(side, body_ratio, vol_ratio, rsi, trend, name)
            sig = Signal(
                symbol=symbol,
                side=side,
                strategy=name,
                entry=price,
                sl=float(sl),
                tp=float(tp),
                confidence=conf,
                rr=float(rr),
                body_ratio=float(body_ratio),
                atr=float(atr),
                atr_pct=atr_pct,
                volume_ratio=vol_ratio,
                rsi=float(rsi) if not np.isnan(rsi) else 50.0,
                dist_high=dist_high,
                dist_low=dist_low,
                trend=trend,
                timeframe=timeframe,
            )
            signals.append(sig)

        # BOS / CHoCH (uses live close, structure-based SL)
        if "bos_choch" in self.enabled:
            try:
                res = self.detect_bos_choch(df)
            except Exception as e:
                logger.debug("bos_choch error: %s", e)
                res = None
            if res is not None:
                side, strength, subtype = res
                # Use structure-aware SL when possible
                swings = self._find_swings(df)
                structure = self._analyze_structure(swings) if swings else None
                entry = float(df["close"].iloc[-1])
                if side == "long":
                    if structure and structure.get("last_swing_low"):
                        sl = float(structure["last_swing_low"]["price"])
                        if entry - sl < atr * 0.4:
                            sl = entry - style_sl_atr * atr
                    else:
                        sl = entry - style_sl_atr * atr
                    risk = entry - sl
                    tp = entry + max(risk * self.min_rr, style_tp_atr * atr)
                else:
                    if structure and structure.get("last_swing_high"):
                        sl = float(structure["last_swing_high"]["price"])
                        if sl - entry < atr * 0.4:
                            sl = entry + style_sl_atr * atr
                    else:
                        sl = entry + style_sl_atr * atr
                    risk = sl - entry
                    tp = entry - max(risk * self.min_rr, style_tp_atr * atr)

                risk = abs(entry - sl)
                reward = abs(tp - entry)
                rr = reward / risk if risk > 0 else 0
                if rr >= self.min_rr:
                    conf = self._confidence(side, strength, vol_ratio, rsi, trend, "bos_choch")
                    conf = min(100.0, conf + (10 if subtype == "choch" else 5))
                    signals.append(Signal(
                        symbol=symbol,
                        side=side,
                        strategy=f"bos_choch_{subtype}",
                        entry=entry,
                        sl=float(sl),
                        tp=float(tp),
                        confidence=conf,
                        rr=float(rr),
                        body_ratio=float(strength),
                        atr=float(atr),
                        atr_pct=atr_pct,
                        volume_ratio=vol_ratio,
                        rsi=float(rsi) if not np.isnan(rsi) else 50.0,
                        dist_high=dist_high,
                        dist_low=dist_low,
                        trend=trend,
                        timeframe=timeframe,
                        meta={"subtype": subtype},
                    ))

        return signals

    def _confidence(
        self,
        side: str,
        body_ratio: float,
        vol_ratio: float,
        rsi: float,
        trend: str,
        strategy: str,
    ) -> float:
        conf = 48.0
        conf += min(22, body_ratio * 22)
        conf += min(12, max(0, vol_ratio - 0.8) * 6)
        if (side == "long" and trend == "up") or (side == "short" and trend == "down"):
            conf += 15
        elif trend == "range":
            conf += 3
        else:
            conf -= 8  # counter-trend penalty
        if 35 < rsi < 65:
            conf += 5
        elif (side == "long" and rsi < 30) or (side == "short" and rsi > 70):
            conf += 8  # extreme RSI + PA = stronger
        # Strategy base boost
        boost = {
            "engulfing": 4,
            "pin_bar": 5,
            "order_block": 6,
            "fvg": 5,
            "liquidity_sweep": 8,
            "bos_choch": 7,
            "breakout": 3,
            "inside_bar": 2,
        }
        conf += boost.get(strategy.split("_")[0] if strategy.startswith("bos") else strategy, 0)
        return float(np.clip(conf, 0, 100))
