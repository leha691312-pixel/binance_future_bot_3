"""Excel logger for orders, TP, SL, PnL – easy audit."""
from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from bot.risk_gate import TradeRecord
from bot.strategies.price_action import Signal

logger = logging.getLogger(__name__)


class ExcelLogger:
    def __init__(self, path: str = "data/trades.xlsx"):
        self.path = path
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._ensure_file()

    def _ensure_file(self) -> None:
        if os.path.exists(self.path):
            return
        cols = [
            "timestamp", "event", "symbol", "side", "strategy", "style",
            "entry", "sl", "tp", "amount", "leverage", "rr", "confidence",
            "pnl", "fees", "order_id", "sl_order_id", "tp_order_id", "notes",
        ]
        pd.DataFrame(columns=cols).to_excel(self.path, index=False, sheet_name="trades")

    def _append(self, row: dict) -> None:
        try:
            if os.path.exists(self.path):
                df = pd.read_excel(self.path, sheet_name="trades")
            else:
                df = pd.DataFrame()
            df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
            df.to_excel(self.path, index=False, sheet_name="trades")
        except Exception as e:
            logger.error("Excel append failed: %s", e)

    def log_open(self, trade: TradeRecord, signal: Optional[Signal] = None) -> None:
        self._append({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event": "OPEN",
            "symbol": trade.symbol,
            "side": trade.side,
            "strategy": trade.strategy,
            "style": trade.style,
            "entry": trade.entry_price,
            "sl": trade.sl,
            "tp": trade.tp,
            "amount": trade.amount,
            "leverage": trade.leverage,
            "rr": signal.rr if signal else "",
            "confidence": signal.confidence if signal else "",
            "pnl": "",
            "fees": "",
            "order_id": trade.order_id,
            "sl_order_id": trade.sl_order_id,
            "tp_order_id": trade.tp_order_id,
            "notes": "",
        })

    def log_close(self, trade: Optional[TradeRecord], pnl: float, fees: float) -> None:
        if trade is None:
            return
        self._append({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event": "CLOSE",
            "symbol": trade.symbol,
            "side": trade.side,
            "strategy": trade.strategy,
            "style": trade.style,
            "entry": trade.entry_price,
            "sl": trade.sl,
            "tp": trade.tp,
            "amount": trade.amount,
            "leverage": trade.leverage,
            "rr": "",
            "confidence": "",
            "pnl": pnl,
            "fees": fees,
            "order_id": trade.order_id,
            "sl_order_id": trade.sl_order_id,
            "tp_order_id": trade.tp_order_id,
            "notes": "auto",
        })
