"""
Full Price Action strategy suite for Binance Futures.

Strategies (pure PA / ICT-SMC + classic chart patterns):
  - engulfing, pin_bar, inside_bar, breakout
  - order_block, fvg (Fair Value Gap)
  - bos_choch (Break of Structure / Change of Character)
  - liquidity_sweep (equal highs/lows sweep + reclaim)
  - double_top_bottom (classic price pattern)

Filters (aligned with PA theory – S/R + structure):
  - S/R zone filter: prefer entries near swing support/resistance
  - Trend structure gate: HH/HL only long (except CHoCH), LH/LL only short
  - Confluence score: pattern + S/R + trend + volume → confidence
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
    """Scan OHLCV and emit price-action signals with S/R + structure filters."""

    def __init__(self, config: dict):
        strat = config.get("strategies", {})
        self.enabled = set(strat.get("enabled", [
            "engulfing", "pin_bar", "inside_bar", "breakout",
            "order_block", "fvg", "bos_choch", "liquidity_sweep",
            "double_top_bottom",
        ]))
        self.min_body_ratio = float(strat.get("min_body_ratio", 0.55))
        self.pin_wick_ratio = float(strat.get("pin_wick_ratio", 2.0))
        self.fvg_min_gap_pct = float(strat.get("fvg_min_gap_pct", 0.15))
        self.swing_lookback = int(strat.get("swing_lookback", 5))
        self.min_break_pct = float(strat.get("min_break_pct", 0.001))
        self.equal_tol = float(strat.get("equal_tol", 0.0015))
        self.sweep_lookback = int(strat.get("sweep_lookback", 30))
        self.min_rr = float(config.get("risk", {}).get("min_rr", 1.5))

        # --- PA filters (from Price Action theory) ---
        self.require_sr = bool(strat.get("require_sr", False))
        self.sr_atr_mult = float(strat.get("sr_atr_mult", 1.2))
        self.sr_lookback = int(strat.get("sr_lookback", 60))
        self.trend_gate = bool(strat.get("trend_gate", True))
        self.confluence_boost = bool(strat.get("confluence_boost", True))
        self.dtb_tol = float(strat.get("dtb_tol", 0.004))
        self.dtb_min_bars = int(strat.get("dtb_min_bars", 8))
        self.dtb_max_bars = int(strat.get("dtb_max_bars", 40))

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

    def _find_swings(self, df: pd.DataFrame, lookback: Optional[int] = None) -> List[Dict[str, Any]]:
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
        if len(swings) < 4:
            return None
        recent = swings[-6:]
        highs = [s for s in recent if s["type"] == "high"]
        lows = [s for s in recent if s["type"] == "low"]
        if len(highs) < 2 or len(lows) < 2:
            return None
        last_sh, prev_sh = highs[-1], highs[-2]
        last_sl, prev_sl = lows[-1], lows[-2]
        hh = last_sh["price"] > prev_sh["price"]
        hl = last_sl["price"] > prev_sl["price"]
        lh = last_sh["price"] < prev_sh["price"]
        ll = last_sl["price"] < prev_sl["price"]
        if hh and hl:
            trend = "bullish"
        elif lh and ll:
            trend = "bearish"
        else:
            trend = "bullish" if recent[-1]["type"] == "low" else "bearish"
        return {
            "trend": trend,
            "last_swing_high": last_sh,
            "last_swing_low": last_sl,
            "prev_swing_high": prev_sh,
            "prev_swing_low": prev_sl,
            "hh": hh, "hl": hl, "lh": lh, "ll": ll,
        }

    def _sr_zones(self, df: pd.DataFrame, atr: float, lookback: Optional[int] = None) -> Dict[str, List[Dict[str, float]]]:
        lb = lookback or self.sr_lookback
        sub = df.iloc[-min(len(df), lb):]
        swings = self._find_swings(sub, lookback=max(2, self.swing_lookback - 1))
        half = max(atr * self.sr_atr_mult, atr * 0.5)
        supports: List[Dict[str, float]] = []
        resistances: List[Dict[str, float]] = []
        for s in swings:
            z = {"price": s["price"], "lo": s["price"] - half, "hi": s["price"] + half}
            if s["type"] == "low":
                supports.append(z)
            else:
                resistances.append(z)
        if len(sub) >= 10:
            rh = float(sub["high"].iloc[-30:].max()) if len(sub) >= 30 else float(sub["high"].max())
            rl = float(sub["low"].iloc[-30:].min()) if len(sub) >= 30 else float(sub["low"].min())
            resistances.append({"price": rh, "lo": rh - half, "hi": rh + half})
            supports.append({"price": rl, "lo": rl - half, "hi": rl + half})
        return {"support": supports, "resistance": resistances}

    def _near_sr(self, price: float, side: str, zones: Dict[str, List[Dict[str, float]]]) -> Tuple[bool, float, str]:
        candidates = zones["support"] if side == "long" else zones["resistance"]
        best_score = 0.0
        best_type = ""
        for z in candidates:
            lo, hi = z["lo"], z["hi"]
            if lo <= price <= hi:
                mid = z["price"]
                width = max(hi - lo, 1e-12)
                proximity = 1.0 - abs(price - mid) / width
                score = 0.6 + 0.4 * max(0.0, min(1.0, proximity))
                if score > best_score:
                    best_score = score
                    best_type = "support" if side == "long" else "resistance"
            else:
                dist = min(abs(price - lo), abs(price - hi))
                width = max(hi - lo, 1e-12)
                if dist < width * 0.5:
                    score = 0.35 * (1.0 - dist / (width * 0.5))
                    if score > best_score:
                        best_score = score
                        best_type = "support" if side == "long" else "resistance"
        return best_score >= 0.35, best_score, best_type

    def _structure_allows(self, side: str, structure: Optional[Dict[str, Any]], strategy: str) -> bool:
        if not self.trend_gate:
            return True
        if structure is None:
            return True
        trend = structure.get("trend", "")
        is_reversal = (
            "choch" in strategy
            or strategy in ("double_bottom", "double_top", "double_top_bottom")
            or strategy.startswith("double_")
        )
        if side == "long":
            if trend == "bullish":
                return True
            if trend == "bearish" and is_reversal:
                return True
            if trend not in ("bullish", "bearish"):
                return True
            return False
        if side == "short":
            if trend == "bearish":
                return True
            if trend == "bullish" and is_reversal:
                return True
            if trend not in ("bullish", "bearish"):
                return True
            return False
        return True

    def detect_engulfing(self, df: pd.DataFrame) -> Optional[Tuple[str, float]]:
        if len(df) < 3:
            return None
        prev = df.iloc[-3]
        cur = df.iloc[-2]
        body_prev = abs(prev["close"] - prev["open"])
        body_cur = abs(cur["close"] - cur["open"])
        if body_cur < body_prev * 1.1:
            return None
        if prev["close"] < prev["open"] and cur["close"] > cur["open"]:
            if cur["open"] <= prev["close"] and cur["close"] >= prev["open"]:
                return "long", self._body_ratio(cur["open"], cur["high"], cur["low"], cur["close"])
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
        if lower >= body * self.pin_wick_ratio and lower > upper * 1.5:
            return "long", body / rng if rng else 0.0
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
        if cur["close"] > hh and cur["open"] <= hh:
            return "long", max(br, 0.4)
        if cur["close"] < ll and cur["open"] >= ll:
            return "short", max(br, 0.4)
        return None

    def detect_order_block(self, df: pd.DataFrame) -> Optional[Tuple[str, float]]:
        if len(df) < 8:
            return None
        atr = float(self._atr(df).iloc[-2] or 0)
        if atr <= 0:
            return None
        for i in range(-5, -2):
            impulse = df.iloc[i]
            prev = df.iloc[i - 1]
            move = abs(impulse["close"] - impulse["open"])
            if move < atr * 1.2:
                continue
            if impulse["close"] > impulse["open"] and prev["close"] < prev["open"]:
                if abs(df.iloc[-2]["close"] - prev["close"]) < atr * 2.5:
                    br = self._body_ratio(prev["open"], prev["high"], prev["low"], prev["close"])
                    return "long", max(br, 0.35)
            if impulse["close"] < impulse["open"] and prev["close"] > prev["open"]:
                if abs(df.iloc[-2]["close"] - prev["close"]) < atr * 2.5:
                    br = self._body_ratio(prev["open"], prev["high"], prev["low"], prev["close"])
                    return "short", max(br, 0.35)
        return None

    def detect_fvg(self, df: pd.DataFrame) -> Optional[Tuple[str, float]]:
        if len(df) < 4:
            return None
        c0, c2 = df.iloc[-4], df.iloc[-2]
        atr = float(self._atr(df).iloc[-2] or 0)
        if atr <= 0:
            return None
        min_gap = max(atr * (self.fvg_min_gap_pct / 100.0) * 10, atr * 0.15)
        if c2["low"] > c0["high"]:
            gap = c2["low"] - c0["high"]
            if gap >= min_gap:
                price = float(c2["close"])
                if price >= c0["high"] and price <= c2["low"] + atr:
                    return "long", min(0.8, gap / atr)
        if c2["high"] < c0["low"]:
            gap = c0["low"] - c2["high"]
            if gap >= min_gap:
                price = float(c2["close"])
                if price <= c0["low"] and price >= c2["high"] - atr:
                    return "short", min(0.8, gap / atr)
        return None

    def detect_bos_choch(self, df: pd.DataFrame) -> Optional[Tuple[str, float, str]]:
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
        if trend == "bearish" and last_sh is not None:
            if close > last_sh["price"] * (1 + self.min_break_pct):
                if close > last_sh["price"] + atr * 0.25:
                    strength = min(1.0, (close - last_sh["price"]) / atr)
                    return "long", max(0.4, strength), "choch"
        if trend == "bullish" and last_sl is not None:
            if close < last_sl["price"] * (1 - self.min_break_pct):
                if close < last_sl["price"] - atr * 0.25:
                    strength = min(1.0, (last_sl["price"] - close) / atr)
                    return "short", max(0.4, strength), "choch"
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
        if len(df) < self.sweep_lookback + 5:
            return None
        atr = float(self._atr(df).iloc[-2] or 0)
        if atr <= 0:
            return None
        window = df.iloc[-(self.sweep_lookback + 2):-2]
        last = df.iloc[-2]
        highs = window["high"].values
        lows = window["low"].values
        tol = self.equal_tol
        eq_highs = []
        for h in highs:
            if sum(1 for x in highs if abs(x - h) / h <= tol) >= 2:
                eq_highs.append(float(h))
        if eq_highs:
            level = max(eq_highs)
            if float(last["high"]) > level * (1 + tol * 0.5) and float(last["close"]) < level:
                upper_wick = float(last["high"]) - max(float(last["open"]), float(last["close"]))
                if upper_wick >= atr * 0.3:
                    return "short", max(0.45, min(0.9, upper_wick / atr))
        eq_lows = []
        for l in lows:
            if sum(1 for x in lows if abs(x - l) / max(l, 1e-12) <= tol) >= 2:
                eq_lows.append(float(l))
        if eq_lows:
            level = min(eq_lows)
            if float(last["low"]) < level * (1 - tol * 0.5) and float(last["close"]) > level:
                lower_wick = min(float(last["open"]), float(last["close"])) - float(last["low"])
                if lower_wick >= atr * 0.3:
                    return "long", max(0.45, min(0.9, lower_wick / atr))
        return None

    def detect_double_top_bottom(self, df: pd.DataFrame) -> Optional[Tuple[str, float, str]]:
        if len(df) < 40:
            return None
        atr = float(self._atr(df).iloc[-2] or 0)
        if atr <= 0:
            return None
        swings = self._find_swings(df, lookback=max(2, self.swing_lookback - 1))
        if len(swings) < 4:
            return None
        highs = [s for s in swings if s["type"] == "high"]
        lows = [s for s in swings if s["type"] == "low"]
        cur = df.iloc[-2]
        close = float(cur["close"])
        if len(highs) >= 2:
            h2, h1 = highs[-1], highs[-2]
            bars_apart = h2["idx"] - h1["idx"]
            if self.dtb_min_bars <= bars_apart <= self.dtb_max_bars:
                avg_h = (h1["price"] + h2["price"]) / 2
                if abs(h1["price"] - h2["price"]) / max(avg_h, 1e-12) <= self.dtb_tol:
                    mid = df.iloc[h1["idx"]: h2["idx"] + 1]
                    if len(mid) >= 2:
                        neck = float(mid["low"].min())
                        near_top = abs(float(cur["high"]) - avg_h) / avg_h <= self.dtb_tol * 2
                        broke_neck = close < neck
                        rejected = float(cur["high"]) >= h2["price"] * (1 - self.dtb_tol) and close < avg_h
                        if (near_top and rejected) or broke_neck:
                            eq = 1.0 - abs(h1["price"] - h2["price"]) / max(avg_h, 1e-12) / max(self.dtb_tol, 1e-6)
                            br = self._body_ratio(cur["open"], cur["high"], cur["low"], cur["close"])
                            strength = max(0.4, min(0.95, 0.5 * eq + 0.5 * max(br, 0.3)))
                            return "short", strength, "double_top"
        if len(lows) >= 2:
            l2, l1 = lows[-1], lows[-2]
            bars_apart = l2["idx"] - l1["idx"]
            if self.dtb_min_bars <= bars_apart <= self.dtb_max_bars:
                avg_l = (l1["price"] + l2["price"]) / 2
                if abs(l1["price"] - l2["price"]) / max(avg_l, 1e-12) <= self.dtb_tol:
                    mid = df.iloc[l1["idx"]: l2["idx"] + 1]
                    if len(mid) >= 2:
                        neck = float(mid["high"].max())
                        near_bot = abs(float(cur["low"]) - avg_l) / max(avg_l, 1e-12) <= self.dtb_tol * 2
                        broke_neck = close > neck
                        rejected = float(cur["low"]) <= l2["price"] * (1 + self.dtb_tol) and close > avg_l
                        if (near_bot and rejected) or broke_neck:
                            eq = 1.0 - abs(l1["price"] - l2["price"]) / max(avg_l, 1e-12) / max(self.dtb_tol, 1e-6)
                            br = self._body_ratio(cur["open"], cur["high"], cur["low"], cur["close"])
                            strength = max(0.4, min(0.95, 0.5 * eq + 0.5 * max(br, 0.3)))
                            return "long", strength, "double_bottom"
        return None

    def scan(self, symbol: str, ohlcv: list, timeframe: str = "15m", style_tp_atr: float = 2.0, style_sl_atr: float = 1.0) -> List[Signal]:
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
        swings = self._find_swings(df)
        structure = self._analyze_structure(swings) if swings else None
        zones = self._sr_zones(df, atr)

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

        def _build_signal(side, strategy, body_ratio, entry=None, sl=None, tp=None, conf_bonus=0.0, meta_extra=None):
            if not self._structure_allows(side, structure, strategy):
                return None
            e = float(entry if entry is not None else price)
            if side == "long":
                s_sl = float(sl if sl is not None else e - style_sl_atr * atr)
                risk = e - s_sl
                if risk <= 0:
                    return None
                s_tp = float(tp if tp is not None else e + max(risk * self.min_rr, style_tp_atr * atr))
            else:
                s_sl = float(sl if sl is not None else e + style_sl_atr * atr)
                risk = s_sl - e
                if risk <= 0:
                    return None
                s_tp = float(tp if tp is not None else e - max(risk * self.min_rr, style_tp_atr * atr))
            risk = abs(e - s_sl)
            reward = abs(s_tp - e)
            rr = reward / risk if risk > 0 else 0
            if rr < self.min_rr:
                return None
            near, sr_score, zone_type = self._near_sr(e, side, zones)
            if self.require_sr and not near:
                return None
            conf = self._confidence(side, body_ratio, vol_ratio, rsi, trend, strategy)
            conf += conf_bonus
            if self.confluence_boost:
                if near:
                    conf += 8 + 6 * sr_score
                if structure:
                    st = structure.get("trend", "")
                    if (side == "long" and st == "bullish") or (side == "short" and st == "bearish"):
                        conf += 8
                    elif (side == "long" and st == "bearish") or (side == "short" and st == "bullish"):
                        conf -= 6
                if vol_ratio >= 1.3:
                    conf += 4
            conf = float(np.clip(conf, 0, 100))
            meta = {"near_sr": near, "sr_score": round(sr_score, 3), "sr_zone": zone_type,
                    "structure": structure.get("trend") if structure else None}
            if meta_extra:
                meta.update(meta_extra)
            return Signal(symbol=symbol, side=side, strategy=strategy, entry=e, sl=float(s_sl), tp=float(s_tp),
                          confidence=conf, rr=float(rr), body_ratio=float(body_ratio), atr=float(atr),
                          atr_pct=atr_pct, volume_ratio=vol_ratio, rsi=float(rsi) if not np.isnan(rsi) else 50.0,
                          dist_high=dist_high, dist_low=dist_low, trend=trend, timeframe=timeframe, meta=meta)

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
            if body_ratio < self.min_body_ratio * 0.4 and name not in ("liquidity_sweep", "fvg", "order_block"):
                continue
            sig = _build_signal(side, name, body_ratio)
            if sig:
                signals.append(sig)

        if "double_top_bottom" in self.enabled:
            try:
                dtb = self.detect_double_top_bottom(df)
            except Exception as e:
                logger.debug("double_top_bottom error: %s", e)
                dtb = None
            if dtb is not None:
                side, strength, subtype = dtb
                if side == "short":
                    swings_h = [s for s in swings if s["type"] == "high"]
                    peak = max(swings_h[-2]["price"], swings_h[-1]["price"]) if len(swings_h) >= 2 else price + atr
                    entry, sl = price, peak + atr * 0.15
                    risk = sl - entry
                    tp = entry - max(risk * self.min_rr, style_tp_atr * atr)
                else:
                    swings_l = [s for s in swings if s["type"] == "low"]
                    trough = min(swings_l[-2]["price"], swings_l[-1]["price"]) if len(swings_l) >= 2 else price - atr
                    entry, sl = price, trough - atr * 0.15
                    risk = entry - sl
                    tp = entry + max(risk * self.min_rr, style_tp_atr * atr)
                sig = _build_signal(side, subtype, strength, entry=entry, sl=sl, tp=tp, conf_bonus=6.0,
                                    meta_extra={"subtype": subtype})
                if sig:
                    signals.append(sig)

        if "bos_choch" in self.enabled:
            try:
                bos = self.detect_bos_choch(df)
            except Exception as e:
                logger.debug("bos_choch error: %s", e)
                bos = None
            if bos is not None:
                side, strength, subtype = bos
                entry = float(df["close"].iloc[-1])
                if side == "long":
                    last_sl = structure["last_swing_low"]["price"] if structure else entry - style_sl_atr * atr
                    sl = min(last_sl, entry - atr * 0.3)
                    risk = entry - sl
                    tp = entry + max(risk * self.min_rr, style_tp_atr * atr)
                else:
                    last_sh = structure["last_swing_high"]["price"] if structure else entry + style_sl_atr * atr
                    sl = max(last_sh, entry + atr * 0.3)
                    risk = sl - entry
                    tp = entry - max(risk * self.min_rr, style_tp_atr * atr)
                sig = _build_signal(side, f"bos_choch_{subtype}", strength, entry=entry, sl=sl, tp=tp,
                                    conf_bonus=10.0 if subtype == "choch" else 5.0,
                                    meta_extra={"subtype": subtype})
                if sig:
                    signals.append(sig)
        return signals

    def _confidence(self, side: str, body_ratio: float, vol_ratio: float, rsi: float, trend: str, strategy: str) -> float:
        conf = 48.0
        conf += min(22, body_ratio * 22)
        conf += min(12, max(0, vol_ratio - 0.8) * 6)
        if (side == "long" and trend == "up") or (side == "short" and trend == "down"):
            conf += 15
        elif trend == "range":
            conf += 3
        else:
            conf -= 8
        if 35 < rsi < 65:
            conf += 5
        elif (side == "long" and rsi < 30) or (side == "short" and rsi > 70):
            conf += 8
        boost = {
            "engulfing": 4, "pin_bar": 5, "order_block": 6, "fvg": 5,
            "liquidity_sweep": 8, "bos_choch": 7, "breakout": 3, "inside_bar": 2,
            "double_top": 7, "double_bottom": 7, "double_top_bottom": 7,
        }
        key = "bos_choch" if strategy.startswith("bos_choch") else strategy
        conf += boost.get(key, 0)
        return float(np.clip(conf, 0, 100))
