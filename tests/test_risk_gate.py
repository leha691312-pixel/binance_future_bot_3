"""Basic unit tests for RiskGate."""
import time
import pytest
from bot.risk_gate import RiskGate, TradeRecord


@pytest.fixture
def risk():
    cfg = {
        "risk": {
            "max_daily_loss_pct": 3.0,
            "max_drawdown_pct": 8.0,
            "max_risk_per_trade_pct": 1.0,
            "max_open_risk_pct": 4.0,
            "kill_switch": False,
            "anti_duplicate_seconds": 2,
            "min_rr": 1.5,
            "default_style": "day",
            "styles": {
                "scalp": {"max_hold_minutes": 30, "tp_atr_mult": 1.0, "sl_atr_mult": 0.6},
                "day": {"max_hold_minutes": 240, "tp_atr_mult": 2.0, "sl_atr_mult": 1.0},
                "swing": {"max_hold_minutes": 1440, "tp_atr_mult": 3.5, "sl_atr_mult": 1.5},
            },
        },
        "trading": {"max_positions": 3},
    }
    rg = RiskGate(cfg)
    rg.update_equity(10_000.0)
    return rg


def test_can_open_ok(risk):
    ok, reason, meta = risk.can_open("BTC/USDT:USDT", "long", 50000, 49000, 52000)
    assert ok
    assert meta["rr"] >= 1.5


def test_rr_reject(risk):
    ok, reason, _ = risk.can_open("BTC/USDT:USDT", "long", 50000, 49000, 50500)
    assert not ok
    assert "RR" in reason


def test_kill_switch(risk):
    risk.set_kill_switch(True)
    ok, reason, _ = risk.can_open("BTC/USDT:USDT", "long", 50000, 49000, 52000)
    assert not ok
    assert "Kill" in reason or "kill" in reason.lower()


def test_anti_duplicate(risk):
    ok, _, meta = risk.can_open("ETH/USDT:USDT", "long", 3000, 2900, 3200)
    assert ok
    trade = TradeRecord(
        symbol="ETH/USDT:USDT", side="long", entry_price=3000, amount=1,
        leverage=5, sl=2900, tp=3200, risk_usdt=meta["risk_usdt"],
        style="day", strategy="test", open_ts=time.time(),
    )
    risk.register_open(trade)
    ok2, reason, _ = risk.can_open("ETH/USDT:USDT", "long", 3000, 2900, 3200)
    assert not ok2


def test_max_hold_styles(risk):
    assert risk.get_max_hold_minutes("scalp") == 30
    assert risk.get_max_hold_minutes("day") == 240
    assert risk.get_max_hold_minutes("swing") == 1440


def test_register_close(risk):
    ok, _, meta = risk.can_open("SOL/USDT:USDT", "short", 100, 105, 90)
    trade = TradeRecord(
        symbol="SOL/USDT:USDT", side="short", entry_price=100, amount=10,
        leverage=5, sl=105, tp=90, risk_usdt=meta["risk_usdt"],
        style="day", strategy="test", open_ts=time.time(),
    )
    risk.register_open(trade)
    closed = risk.register_close("SOL/USDT:USDT", pnl=15.0, fees=0.5)
    assert closed is not None
    assert closed.pnl == 15.0
    assert "SOL/USDT:USDT" not in risk.open_trades
