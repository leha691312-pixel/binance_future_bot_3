"""Tests for Price Action engine (including BOS/CHoCH & liquidity sweep)."""
import numpy as np
from bot.strategies.price_action import PriceActionEngine, Signal


def _make_ohlcv(n=100, trend=1.0, seed=42):
    """Synthetic OHLCV with mild trend + noise."""
    rng = np.random.RandomState(seed)
    t0 = 1_700_000_000_000
    price = 100.0
    rows = []
    for i in range(n):
        o = price
        c = price + trend * 0.1 + rng.randn() * 0.3
        h = max(o, c) + abs(rng.randn() * 0.2)
        l = min(o, c) - abs(rng.randn() * 0.2)
        v = 1000 + rng.rand() * 500
        rows.append([t0 + i * 900_000, o, h, l, c, v])
        price = c
    return rows


def _make_bullish_structure(n=80):
    """Zigzag HH/HL structure so swing detector finds clear pivots."""
    t0 = 1_700_000_000_000
    rows = []
    # Explicit swing sequence: L-H-L-H-L-H with rising extremes
    pivots = [
        # (base, amplitude pattern over 8 bars: down then up)
        100.0, 102.0, 101.0, 104.0, 102.5, 106.0, 104.0, 108.0,
        106.0, 110.0, 108.0, 113.0, 110.5, 116.0, 113.0, 119.0,
    ]
    # Expand to n bars by interpolating small noise between pivots
    import math
    for i in range(n):
        seg = i / max(n - 1, 1) * (len(pivots) - 1)
        i0 = int(seg)
        i1 = min(i0 + 1, len(pivots) - 1)
        frac = seg - i0
        mid = pivots[i0] * (1 - frac) + pivots[i1] * frac
        # Add local wave so each pivot becomes a true local extreme
        wave = 0.6 * math.sin(i * 0.9)
        o = mid
        c = mid + wave * 0.3
        h = max(o, c) + abs(wave) + 0.15
        l = min(o, c) - abs(wave) * 0.5 - 0.1
        rows.append([t0 + i * 900_000, o, h, l, c, 1200.0])
    # Force final break above recent high
    last_high = max(r[2] for r in rows[-25:-3])
    rows[-1] = [rows[-1][0], last_high - 0.2, last_high + 1.5, last_high - 0.5, last_high + 1.2, 2500.0]
    return rows


def _make_liquidity_sweep_long(n=50):
    """equal lows then sweep low + close back above."""
    t0 = 1_700_000_000_000
    rows = []
    base = 100.0
    equal_low = 99.0
    for i in range(n - 1):
        o = base + 0.5
        c = base + 0.3
        h = base + 1.0
        if i in (10, 20, 30, 40):
            l = equal_low
        else:
            l = base - 0.2
        rows.append([t0 + i * 900_000, o, h, l, c, 1000])
    o, h, l, c = equal_low + 0.2, equal_low + 1.0, equal_low - 0.8, equal_low + 0.5
    rows.append([t0 + (n - 1) * 900_000, o, h, l, c, 2500])
    return rows


def test_scan_returns_list():
    cfg = {
        "strategies": {
            "enabled": [
                "engulfing", "pin_bar", "breakout", "inside_bar",
                "order_block", "fvg", "bos_choch", "liquidity_sweep",
            ],
            "min_body_ratio": 0.3,
            "pin_wick_ratio": 1.5,
            "fvg_min_gap_pct": 0.05,
            "swing_lookback": 3,
            "equal_tol": 0.002,
            "sweep_lookback": 40,
        },
        "risk": {"min_rr": 1.0},
    }
    eng = PriceActionEngine(cfg)
    ohlcv = _make_ohlcv(120)
    sigs = eng.scan("BTC/USDT:USDT", ohlcv)
    assert isinstance(sigs, list)
    for s in sigs:
        assert isinstance(s, Signal)
        assert s.side in ("long", "short")
        assert s.rr >= 1.0
        assert 0 <= s.confidence <= 100


def test_atr_rsi():
    cfg = {"strategies": {}, "risk": {}}
    eng = PriceActionEngine(cfg)
    ohlcv = _make_ohlcv(50)
    df = eng.ohlcv_to_df(ohlcv)
    atr = eng._atr(df)
    rsi = eng._rsi(df["close"])
    assert len(atr) == len(df)
    assert not np.isnan(atr.iloc[-1])


def test_find_swings():
    cfg = {"strategies": {"swing_lookback": 3}, "risk": {}}
    eng = PriceActionEngine(cfg)
    ohlcv = _make_bullish_structure(60)
    df = eng.ohlcv_to_df(ohlcv)
    swings = eng._find_swings(df, lookback=3)
    assert isinstance(swings, list)
    assert len(swings) >= 2


def test_bos_choch_runs():
    cfg = {
        "strategies": {
            "enabled": ["bos_choch"],
            "swing_lookback": 3,
            "min_break_pct": 0.0005,
        },
        "risk": {"min_rr": 1.0},
    }
    eng = PriceActionEngine(cfg)
    ohlcv = _make_bullish_structure(80)
    sigs = eng.scan("ETH/USDT:USDT", ohlcv, style_tp_atr=2.0, style_sl_atr=1.0)
    assert isinstance(sigs, list)
    for s in sigs:
        assert "bos_choch" in s.strategy


def test_liquidity_sweep_detect():
    cfg = {
        "strategies": {
            "enabled": ["liquidity_sweep"],
            "equal_tol": 0.002,
            "sweep_lookback": 45,
        },
        "risk": {"min_rr": 1.0},
    }
    eng = PriceActionEngine(cfg)
    ohlcv = _make_liquidity_sweep_long(50)
    df = eng.ohlcv_to_df(ohlcv)
    res = eng.detect_liquidity_sweep(df)
    assert res is not None
    side, strength = res
    assert side == "long"
    assert strength > 0

    sigs = eng.scan("SOL/USDT:USDT", ohlcv)
    assert any(s.strategy == "liquidity_sweep" and s.side == "long" for s in sigs)


def test_engulfing_detect():
    cfg = {"strategies": {"enabled": ["engulfing"], "min_body_ratio": 0.2}, "risk": {"min_rr": 1.0}}
    eng = PriceActionEngine(cfg)
    t0 = 1_700_000_000_000
    rows = []
    price = 100.0
    for i in range(40):
        rows.append([t0 + i * 900_000, price, price + 0.5, price - 0.5, price + 0.1, 1000])
        price += 0.05
    rows.append([t0 + 40 * 900_000, 102.0, 102.2, 100.5, 100.6, 1100])
    rows.append([t0 + 41 * 900_000, 100.5, 103.0, 100.4, 102.5, 1500])
    rows.append([t0 + 42 * 900_000, 102.5, 102.8, 102.2, 102.6, 900])
    res = eng.detect_engulfing(eng.ohlcv_to_df(rows))
    assert res is not None
    assert res[0] == "long"
