"""
Risk Gate - Mandatory risk control layer.
- Anti-duplicate orders
- Kill switch (daily loss / max DD / manual)
- Position sizing
- max_hold_minutes auto-adjust by style (scalp / day / swing)
- Track PnL and open risk
"""
from __future__ import annotations

import logging
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional, Set

logger = logging.getLogger(__name__)


@dataclass
class TradeRecord:
    symbol: str
    side: str
    entry_price: float
    amount: float
    leverage: int
    sl: float
    tp: float
    risk_usdt: float
    style: str
    strategy: str
    open_ts: float
    order_id: Optional[str] = None
    sl_order_id: Optional[str] = None
    tp_order_id: Optional[str] = None
    closed: bool = False
    pnl: float = 0.0
    fees: float = 0.0


class RiskGate:
    """Central risk authority. All orders must pass through here."""

    def __init__(self, config: dict):
        risk_cfg = config.get("risk", {})
        self.max_daily_loss_pct = float(risk_cfg.get("max_daily_loss_pct", 3.0))
        self.max_drawdown_pct = float(risk_cfg.get("max_drawdown_pct", 8.0))
        self.max_risk_per_trade_pct = float(risk_cfg.get("max_risk_per_trade_pct", 1.0))
        self.max_open_risk_pct = float(risk_cfg.get("max_open_risk_pct", 4.0))
        self.kill_switch = bool(risk_cfg.get("kill_switch", False))
        self.anti_duplicate_seconds = int(risk_cfg.get("anti_duplicate_seconds", 60))
        self.min_rr = float(risk_cfg.get("min_rr", 1.5))
        self.styles = risk_cfg.get("styles", {})
        self.default_style = risk_cfg.get("default_style", "day")
        self.max_positions = int(config.get("trading", {}).get("max_positions", 5))
        # Margin management
        self.margin_buffer_pct = float(risk_cfg.get("margin_buffer_pct", 20.0))  # giữ lại % free margin
        self.max_margin_usage_pct = float(risk_cfg.get("max_margin_usage_pct", 70.0))  # max % equity dùng làm margin

        # State
        self.equity_start_day: float = 0.0
        self.peak_equity: float = 0.0
        self.current_equity: float = 0.0
        self.free_margin: float = 0.0
        self.used_margin: float = 0.0
        self.daily_pnl: float = 0.0
        self.open_trades: Dict[str, TradeRecord] = {}  # symbol -> TradeRecord
        self.recent_entries: Dict[str, float] = {}     # symbol -> timestamp
        self.closed_pnls: List[float] = []
        self._day_key: str = ""

    def update_equity(self, equity: float, free_margin: Optional[float] = None, used_margin: Optional[float] = None) -> None:
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        if today != self._day_key:
            self._day_key = today
            self.equity_start_day = equity
            self.daily_pnl = 0.0
            logger.info("New trading day. Equity start: %.2f", equity)
        self.current_equity = equity
        if free_margin is not None:
            self.free_margin = max(0.0, float(free_margin))
        if used_margin is not None:
            self.used_margin = max(0.0, float(used_margin))
        if equity > self.peak_equity:
            self.peak_equity = equity

    def available_margin(self) -> float:
        """Free margin after buffer (không dùng hết)."""
        buf = self.margin_buffer_pct / 100.0
        return max(0.0, self.free_margin * (1.0 - buf))

    def can_use_margin(self, required_margin: float) -> tuple[bool, str]:
        """Check if we can allocate required_margin USDT."""
        avail = self.available_margin()
        if required_margin <= 0:
            return False, "required_margin <= 0"
        if required_margin > avail:
            return False, f"Need margin {required_margin:.2f} USDT > available {avail:.2f} (free={self.free_margin:.2f}, buffer={self.margin_buffer_pct}%)"
        # Cap total margin usage
        if self.current_equity > 0:
            usage_pct = (self.used_margin + required_margin) / self.current_equity * 100.0
            if usage_pct > self.max_margin_usage_pct:
                return False, f"Margin usage {usage_pct:.1f}% > max {self.max_margin_usage_pct}%"
        return True, "OK"

    def is_killed(self) -> tuple[bool, str]:
        if self.kill_switch:
            return True, "Manual kill switch ON"
        if self.equity_start_day > 0:
            dd_daily = (self.equity_start_day - self.current_equity) / self.equity_start_day * 100
            if dd_daily >= self.max_daily_loss_pct:
                return True, f"Daily loss {dd_daily:.2f}% >= {self.max_daily_loss_pct}%"
        if self.peak_equity > 0:
            dd = (self.peak_equity - self.current_equity) / self.peak_equity * 100
            if dd >= self.max_drawdown_pct:
                return True, f"Max DD {dd:.2f}% >= {self.max_drawdown_pct}%"
        return False, ""

    def set_kill_switch(self, on: bool) -> None:
        self.kill_switch = on
        logger.warning("Kill switch set to %s", on)

    def unkill(self) -> dict:
        """
        Clear ALL kill locks so new entries are allowed again:
        - manual kill_switch OFF
        - reset equity_start_day to current (clears daily-loss lock)
        - reset peak_equity to current (clears max-DD lock)
        Does not close open positions.
        """
        before, reason_before = self.is_killed()
        self.kill_switch = False
        eq = float(self.current_equity or 0.0)
        if eq > 0:
            self.equity_start_day = eq
            self.peak_equity = eq
        self.daily_pnl = 0.0
        self._day_key = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        after, reason_after = self.is_killed()
        logger.warning(
            "UNKILL: before_killed=%s (%s) → after_killed=%s (%s) equity_start=%.2f peak=%.2f",
            before, reason_before or "-", after, reason_after or "-",
            self.equity_start_day, self.peak_equity,
        )
        return {
            "before_killed": before,
            "before_reason": reason_before,
            "after_killed": after,
            "after_reason": reason_after,
            "equity_start_day": self.equity_start_day,
            "peak_equity": self.peak_equity,
            "current_equity": self.current_equity,
        }

    def can_open(
        self,
        symbol: str,
        side: str,
        entry: float,
        sl: float,
        tp: float,
        style: Optional[str] = None,
    ) -> tuple[bool, str, dict]:
        """
        Check if a new trade is allowed.
        Returns (ok, reason, meta)
        """
        killed, reason = self.is_killed()
        if killed:
            return False, reason, {}

        if symbol in self.open_trades:
            return False, f"Already have open position on {symbol}", {}

        # Anti-duplicate
        last = self.recent_entries.get(symbol, 0)
        if time.time() - last < self.anti_duplicate_seconds:
            return False, f"Anti-duplicate: {symbol} entered {time.time()-last:.0f}s ago", {}

        if len(self.open_trades) >= self.max_positions:
            return False, f"Max positions ({self.max_positions}) reached", {}

        # RR check
        risk = abs(entry - sl)
        reward = abs(tp - entry)
        if risk <= 0:
            return False, "Invalid SL (risk=0)", {}
        rr = reward / risk
        if rr < self.min_rr:
            return False, f"RR {rr:.2f} < min {self.min_rr}", {}

        style = style or self.default_style
        style_cfg = self.styles.get(style, self.styles.get(self.default_style, {}))
        max_hold = int(style_cfg.get("max_hold_minutes", 240))

        # Risk sizing
        risk_pct = self.max_risk_per_trade_pct
        risk_usdt = self.current_equity * (risk_pct / 100.0)

        # Open risk check
        open_risk = sum(t.risk_usdt for t in self.open_trades.values())
        if open_risk + risk_usdt > self.current_equity * (self.max_open_risk_pct / 100.0):
            return False, "Max open risk exceeded", {}

        meta = {
            "rr": rr,
            "risk_usdt": risk_usdt,
            "max_hold_minutes": max_hold,
            "style": style,
            "style_cfg": style_cfg,
        }
        return True, "OK", meta

    def register_open(self, trade: TradeRecord) -> None:
        self.open_trades[trade.symbol] = trade
        self.recent_entries[trade.symbol] = time.time()
        logger.info(
            "Registered OPEN %s %s entry=%.6f SL=%.6f TP=%.6f risk=%.2f style=%s",
            trade.side, trade.symbol, trade.entry_price, trade.sl, trade.tp,
            trade.risk_usdt, trade.style,
        )

    def register_close(self, symbol: str, pnl: float, fees: float = 0.0) -> Optional[TradeRecord]:
        trade = self.open_trades.pop(symbol, None)
        if trade is None:
            return None
        trade.closed = True
        trade.pnl = pnl
        trade.fees = fees
        self.daily_pnl += pnl
        self.closed_pnls.append(pnl)
        logger.info("Registered CLOSE %s PnL=%.4f fees=%.4f", symbol, pnl, fees)
        return trade

    def get_max_hold_minutes(self, style: Optional[str] = None) -> int:
        style = style or self.default_style
        cfg = self.styles.get(style, {})
        return int(cfg.get("max_hold_minutes", 240))

    def get_style_atr_mults(self, style: Optional[str] = None) -> tuple[float, float]:
        style = style or self.default_style
        cfg = self.styles.get(style, {})
        return float(cfg.get("tp_atr_mult", 2.0)), float(cfg.get("sl_atr_mult", 1.0))

    def open_symbols(self) -> Set[str]:
        return set(self.open_trades.keys())

    def status_dict(self) -> dict:
        killed, reason = self.is_killed()
        return {
            "kill_switch": self.kill_switch,
            "is_killed": killed,
            "kill_reason": reason,
            "equity": self.current_equity,
            "free_margin": self.free_margin,
            "available_margin": self.available_margin(),
            "used_margin": self.used_margin,
            "daily_pnl": self.daily_pnl,
            "open_positions": len(self.open_trades),
            "max_positions": self.max_positions,
            "open_symbols": list(self.open_trades.keys()),
        }
