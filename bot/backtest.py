"""
Vectorized Backtest Engine – fast NumPy/Pandas based.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from bot.strategies.price_action import PriceActionEngine, Signal

logger = logging.getLogger(__name__)


class BacktestEngine:
    def __init__(self, config: dict):
        self.config = config
        self.pa = PriceActionEngine(config)
        risk = config.get("risk", {})
        self.min_rr = float(risk.get("min_rr", 1.5))
        self.fee_rate = 0.0004  # taker per side

    def run(
        self,
        ohlcv: list,
        symbol: str = "BTC/USDT:USDT",
        timeframe: str = "15m",
        style: str = "day",
        initial_equity: float = 10_000.0,
    ) -> dict:
        """
        Vectorized-ish backtest: walk forward bar-by-bar but vectorized indicators.
        Returns summary + trade list.
        """
        df = self.pa.ohlcv_to_df(ohlcv)
        if len(df) < 50:
            return {"error": "not enough bars", "trades": []}

        styles = self.config.get("risk", {}).get("styles", {})
        scfg = styles.get(style, styles.get("day", {}))
        tp_mult = float(scfg.get("tp_atr_mult", 2.0))
        sl_mult = float(scfg.get("sl_atr_mult", 1.0))

        atr = self.pa._atr(df).values
        closes = df["close"].values
        highs = df["high"].values
        lows = df["low"].values
        n = len(df)

        trades: List[dict] = []
        equity = initial_equity
        equity_curve = [equity]
        in_pos = False
        pos = {}

        # Pre-compute signals every bar (using history up to i)
        for i in range(30, n - 1):
            if in_pos:
                # Check SL / TP hit on bar i
                sl = pos["sl"]
                tp = pos["tp"]
                side = pos["side"]
                hit = None
                if side == "long":
                    if lows[i] <= sl:
                        hit = "sl"
                        exit_px = sl
                    elif highs[i] >= tp:
                        hit = "tp"
                        exit_px = tp
                else:
                    if highs[i] >= sl:
                        hit = "sl"
                        exit_px = sl
                    elif lows[i] <= tp:
                        hit = "tp"
                        exit_px = tp
                if hit:
                    if side == "long":
                        pnl = (exit_px - pos["entry"]) * pos["amount"]
                    else:
                        pnl = (pos["entry"] - exit_px) * pos["amount"]
                    fees = pos["entry"] * pos["amount"] * self.fee_rate * 2
                    net = pnl - fees
                    equity += net
                    trades.append({
                        "entry_i": pos["entry_i"],
                        "exit_i": i,
                        "side": side,
                        "entry": pos["entry"],
                        "exit": exit_px,
                        "pnl": net,
                        "hit": hit,
                        "strategy": pos.get("strategy", ""),
                    })
                    in_pos = False
                    pos = {}
                equity_curve.append(equity)
                continue

            # Generate signal on bar i (use data[:i+1])
            window = df.iloc[: i + 1]
            ohlcv_window = window[["ts", "open", "high", "low", "close", "volume"]].copy()
            ohlcv_window["ts"] = (ohlcv_window["ts"].astype(np.int64) // 10**6)  # back to ms approx
            # Simpler: call scan on reconstructed list
            sub = [
                [int(df["ts"].iloc[j].timestamp() * 1000),
                 df["open"].iloc[j], df["high"].iloc[j],
                 df["low"].iloc[j], df["close"].iloc[j], df["volume"].iloc[j]]
                for j in range(i + 1)
            ]
            sigs = self.pa.scan(symbol, sub, timeframe, tp_mult, sl_mult)
            if not sigs:
                equity_curve.append(equity)
                continue
            sig = max(sigs, key=lambda s: s.confidence)
            if sig.rr < self.min_rr:
                equity_curve.append(equity)
                continue

            # Size
            risk_usdt = equity * 0.01
            stop = abs(sig.entry - sig.sl)
            if stop <= 0:
                equity_curve.append(equity)
                continue
            amount = risk_usdt / stop
            in_pos = True
            pos = {
                "side": sig.side,
                "entry": sig.entry,
                "sl": sig.sl,
                "tp": sig.tp,
                "amount": amount,
                "entry_i": i,
                "strategy": sig.strategy,
            }
            equity_curve.append(equity)

        # Summary
        pnls = [t["pnl"] for t in trades]
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p <= 0]
        return {
            "symbol": symbol,
            "n_trades": len(trades),
            "win_rate": len(wins) / len(trades) if trades else 0,
            "total_pnl": sum(pnls),
            "avg_win": np.mean(wins) if wins else 0,
            "avg_loss": np.mean(losses) if losses else 0,
            "final_equity": equity,
            "max_dd": self._max_dd(equity_curve),
            "trades": trades,
        }

    @staticmethod
    def _max_dd(curve: List[float]) -> float:
        if not curve:
            return 0.0
        peak = curve[0]
        max_dd = 0.0
        for e in curve:
            if e > peak:
                peak = e
            dd = (peak - e) / peak if peak else 0
            if dd > max_dd:
                max_dd = dd
        return max_dd * 100
