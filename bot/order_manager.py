"""
Order Manager:
- Auto place market entry + algo TP/SL
- On TP or SL fill → cancel the other protection order
- Register PnL to RiskGate
- Log to Excel
- Sync positions from exchange
"""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional

from bot.exchange import BinanceFuturesExchange
from bot.risk_gate import RiskGate, TradeRecord
from bot.excel_logger import ExcelLogger
from bot.ml.trainer import MLTrainer
from bot.ml.features import FeatureBuilder
from bot.strategies.price_action import Signal

logger = logging.getLogger(__name__)


class OrderManager:
    def __init__(
        self,
        exchange: BinanceFuturesExchange,
        risk_gate: RiskGate,
        excel: ExcelLogger,
        ml: MLTrainer,
        config: dict,
    ):
        self.ex = exchange
        self.risk = risk_gate
        self.excel = excel
        self.ml = ml
        self.config = config
        self.trading = config.get("trading", {})
        self.fb = FeatureBuilder()
        # Local map: symbol -> {entry_order, sl_order_id, tp_order_id, features, ...}
        self._local: Dict[str, dict] = {}

    def compute_leverage(self, symbol: str, atr_pct: float) -> int:
        """Auto set reasonable leverage based on volatility + free margin."""
        max_lev = int(self.trading.get("max_leverage", 20))
        default = int(self.trading.get("default_leverage", 5))
        if atr_pct > 3.0:
            lev = min(3, max_lev)
        elif atr_pct > 1.5:
            lev = min(5, max_lev)
        elif atr_pct > 0.8:
            lev = min(8, max_lev)
        else:
            lev = min(default, max_lev)
        # If free margin low relative to equity → reduce leverage
        eq = self.risk.current_equity
        free = self.risk.free_margin
        if eq > 0 and free / eq < 0.35:
            lev = min(lev, 3)
        elif eq > 0 and free / eq < 0.55:
            lev = min(lev, 5)
        return max(1, lev)

    def size_position(
        self,
        equity: float,
        entry: float,
        sl: float,
        leverage: int,
    ) -> tuple[float, float]:
        """
        Size by risk% and cap by available margin.
        Returns (amount_base, required_margin_usdt).
        """
        if entry <= 0 or leverage <= 0:
            return 0.0, 0.0

        risk_pct = float(self.config.get("risk", {}).get("max_risk_per_trade_pct", 1.0))
        risk_usdt = equity * (risk_pct / 100.0)
        stop_dist = abs(entry - sl)
        if stop_dist <= 0:
            return 0.0, 0.0

        # Risk-based size
        amount = risk_usdt / stop_dist

        # Cap notional by position_size_pct
        pos_pct = float(self.trading.get("position_size_pct", 2.0))
        max_notional = equity * (pos_pct / 100.0) * leverage
        amount = min(amount, max_notional / entry)

        # Cap by available margin (notional / leverage <= available)
        avail = self.risk.available_margin()
        if avail > 0:
            max_notional_by_margin = avail * leverage
            amount = min(amount, max_notional_by_margin / entry)

        notional = amount * entry
        required_margin = notional / leverage if leverage else notional
        return amount, required_margin

    def open_trade(self, signal: Signal, style: Optional[str] = None) -> Optional[dict]:
        """Full open flow: risk check → ML filter → margin check → leverage → entry + SL/TP."""
        ok, reason, meta = self.risk.can_open(
            signal.symbol, signal.side, signal.entry, signal.sl, signal.tp, style
        )
        if not ok:
            logger.info("RiskGate blocked %s: %s", signal.symbol, reason)
            return None

        # Refresh margin before sizing
        try:
            mi = self.ex.fetch_margin_info()
            self.risk.update_equity(
                mi["equity"] or self.risk.current_equity,
                free_margin=mi["free"],
                used_margin=mi["used"],
            )
        except Exception as e:
            logger.debug("margin refresh: %s", e)

        if self.risk.available_margin() <= 0:
            logger.warning("Skip %s: no available margin (free=%.2f)", signal.symbol, self.risk.free_margin)
            return None

        # Features + ML filter
        funding = 0.0
        try:
            funding = self.ex.fetch_funding_rate(signal.symbol)
        except Exception:
            pass
        feats = self.fb.from_signal(
            signal.to_feature_dict() | {
                "entry": signal.entry,
                "sl": signal.sl,
                "tp": signal.tp,
                "strategy": signal.strategy,
                "htf_trend": signal.meta.get("htf_trend", signal.trend),
            },
            funding=funding,
            entry=signal.entry,
            sl=signal.sl,
            tp=signal.tp,
        )
        if not self.ml.should_take(feats):
            logger.info("ML filter rejected %s (p=%.3f)", signal.symbol, self.ml.predict_proba(feats))
            return None

        equity = self.risk.current_equity
        lev = self.compute_leverage(signal.symbol, signal.atr_pct)
        try:
            self.ex.set_leverage(signal.symbol, lev)
        except Exception as e:
            logger.warning("set_leverage: %s", e)

        amount, required_margin = self.size_position(equity, signal.entry, signal.sl, lev)
        amount = self.ex.amount_to_precision(signal.symbol, amount)
        # Recompute margin after precision
        notional = amount * signal.entry
        required_margin = notional / lev if lev else notional

        min_notional = float(self.trading.get("min_notional", 5.0))
        if notional < min_notional:
            logger.info(
                "Notional too small for %s (%.2f < %.2f) – margin/equity quá thấp",
                signal.symbol, notional, min_notional,
            )
            return None

        margin_ok, margin_reason = self.risk.can_use_margin(required_margin)
        if not margin_ok:
            logger.warning("Skip %s: %s", signal.symbol, margin_reason)
            return None

        logger.info(
            "Size %s: amt=%.6f notional=%.2f margin=%.2f lev=%dx free=%.2f avail=%.2f",
            signal.symbol, amount, notional, required_margin, lev,
            self.risk.free_margin, self.risk.available_margin(),
        )

        side = "buy" if signal.side == "long" else "sell"
        close_side = "sell" if signal.side == "long" else "buy"

        # Try place; on margin insufficient → shrink 50% once then give up
        attempts = [amount, self.ex.amount_to_precision(signal.symbol, amount * 0.5)]
        last_err = None
        for try_amt in attempts:
            if try_amt <= 0:
                continue
            try_notional = try_amt * signal.entry
            if try_notional < min_notional:
                continue
            try_margin = try_notional / lev if lev else try_notional
            ok_m, reason_m = self.risk.can_use_margin(try_margin)
            if not ok_m:
                last_err = reason_m
                continue
            try:
                order = self.ex.create_order(signal.symbol, side, try_amt, "market")
                order_id = str(order.get("id", ""))
                fill_price = float(order.get("average") or order.get("price") or signal.entry)

                sl_price = self.ex.price_to_precision(signal.symbol, signal.sl)
                tp_price = self.ex.price_to_precision(signal.symbol, signal.tp)

                sl_order = self.ex.create_stop_order(
                    signal.symbol, close_side, try_amt, sl_price, "STOP_MARKET"
                )
                tp_order = self.ex.create_stop_order(
                    signal.symbol, close_side, try_amt, tp_price, "TAKE_PROFIT_MARKET"
                )

                risk_usdt = meta.get("risk_usdt", 0)
                trade = TradeRecord(
                    symbol=signal.symbol,
                    side=signal.side,
                    entry_price=fill_price,
                    amount=try_amt,
                    leverage=lev,
                    sl=sl_price,
                    tp=tp_price,
                    risk_usdt=risk_usdt,
                    style=meta.get("style", "day"),
                    strategy=signal.strategy,
                    open_ts=time.time(),
                    order_id=order_id,
                    sl_order_id=str(sl_order.get("id", "")),
                    tp_order_id=str(tp_order.get("id", "")),
                )
                self.risk.register_open(trade)
                # Local margin estimate until next fetch
                self.risk.free_margin = max(0.0, self.risk.free_margin - try_margin)
                self.risk.used_margin = self.risk.used_margin + try_margin
                self._local[signal.symbol] = {
                    "trade": trade,
                    "features": feats,
                    "sl_order_id": trade.sl_order_id,
                    "tp_order_id": trade.tp_order_id,
                }

                self.excel.log_open(trade, signal)
                logger.info(
                    "OPENED %s %s amt=%.6f entry=%.6f SL=%.6f TP=%.6f lev=%dx margin=%.2f",
                    signal.side, signal.symbol, try_amt, fill_price, sl_price, tp_price, lev, try_margin,
                )
                return {"order": order, "trade": trade}
            except Exception as e:
                last_err = str(e)
                err_l = last_err.lower()
                if "margin" in err_l or "-2019" in last_err or "insufficient" in err_l:
                    logger.warning("Margin insufficient for %s amt=%.6f – retry smaller", signal.symbol, try_amt)
                    # Refresh real margin
                    try:
                        mi = self.ex.fetch_margin_info()
                        self.risk.update_equity(mi["equity"] or equity, mi["free"], mi["used"])
                    except Exception:
                        pass
                    continue
                logger.error("open_trade %s failed: %s", signal.symbol, e)
                return None

        logger.warning("open_trade %s aborted (margin): %s", signal.symbol, last_err)
        return None

    def check_and_cleanup(self) -> None:
        """
        Each cycle:
        - Sync positions from exchange
        - Detect closed positions (hit TP/SL)
        - Cancel remaining protection order
        - Register PnL to RiskGate + ML sample + Excel
        """
        try:
            positions = self.ex.fetch_positions(raise_on_error=True)
        except Exception as e:
            # IMPORTANT: on API error do nothing – never assume positions are closed
            logger.warning("fetch_positions failed, skip cleanup this cycle: %s", e)
            return

        open_on_exchange = set()
        for p in positions:
            sym = p.get("symbol") or ""
            # Normalize
            sym = self.ex._normalize_symbol(sym)
            contracts = abs(float(p.get("contracts") or 0))
            if contracts > 0:
                open_on_exchange.add(sym)

        # Symbols we think are open but exchange says closed
        for sym in list(self.risk.open_trades.keys()):
            if sym in open_on_exchange:
                continue
            # Position closed → cleanup
            self._handle_close(sym)

        # Safety net: cancel leftover TP/SL on symbols that have no position
        self._sweep_orphan_orders(open_on_exchange)

        # Also check max_hold
        now = time.time()
        for sym, trade in list(self.risk.open_trades.items()):
            max_hold_sec = self.risk.get_max_hold_minutes(trade.style) * 60
            if now - trade.open_ts > max_hold_sec:
                logger.warning("Max hold reached for %s – attempting close", sym)
                self._force_close(sym, trade)

    def _cancel_protection(self, symbol: str, local: dict, trade: TradeRecord) -> None:
        """Cancel SL+TP by id, then cancel-all as backup, then verify none is left."""
        for oid_key in ("sl_order_id", "tp_order_id"):
            oid = local.get(oid_key) or getattr(trade, oid_key, None)
            if oid:
                self.ex.cancel_order(str(oid), symbol)
        self.ex.cancel_all_orders(symbol)
        for attempt in range(3):
            try:
                left = self.ex.fetch_open_orders(symbol)
            except Exception as e:
                logger.warning("verify open orders %s: %s", symbol, e)
                return
            if not left:
                logger.info("Protection orders of %s cancelled", symbol)
                return
            logger.warning("%s still has %d open order(s) – retry cancel (%d)", symbol, len(left), attempt + 1)
            for o in left:
                self.ex.cancel_order(str(o.get("id")), symbol)
            self.ex.cancel_all_orders(symbol)
            time.sleep(0.5)
        logger.error("Could NOT cancel all orders of %s – sweep will retry next cycle", symbol)

    def _sweep_orphan_orders(self, open_symbols: set) -> None:
        """Any open (incl. algo) order on a symbol with no position = orphan → cancel.
        Runs every cycle, so a missed cancel is fixed within one interval."""
        try:
            orders = self.ex.fetch_open_orders(None)
        except Exception as e:
            logger.debug("sweep fetch_open_orders: %s", e)
            return
        orphan_syms = set()
        for o in orders:
            sym = self.ex._normalize_symbol(o.get("symbol") or "")
            if sym and sym not in open_symbols and sym not in self.risk.open_trades:
                orphan_syms.add(sym)
        for sym in orphan_syms:
            logger.warning("Orphan orders on %s (no position) – cancelling", sym)
            self.ex.cancel_all_orders(sym)

    def _handle_close(self, symbol: str) -> None:
        local = self._local.get(symbol, {})
        trade: Optional[TradeRecord] = local.get("trade") or self.risk.open_trades.get(symbol)
        if trade is None:
            return

        # Cancel leftover protection orders (algo TP/SL) – verify, never swallow silently
        self._cancel_protection(symbol, local, trade)

        # Estimate PnL (prefer exchange realized if available)
        pnl = 0.0
        fees = 0.0
        try:
            # Rough mark: use last price vs entry
            ticker = self.ex.fetch_ticker(symbol)
            last = float(ticker.get("last") or trade.entry_price)
            if trade.side == "long":
                pnl = (last - trade.entry_price) * trade.amount
            else:
                pnl = (trade.entry_price - last) * trade.amount
            # Approximate fees ~ 0.04% round trip taker
            fees = trade.entry_price * trade.amount * 0.0004 * 2
        except Exception:
            pass

        closed = self.risk.register_close(symbol, pnl, fees)
        if closed and self.ml.enabled:
            feats = local.get("features") or {}
            label = self.ml.label_trade(pnl, fees, trade.risk_usdt)
            self.ml.append_sample(feats, label, {
                "ts": time.time(),
                "symbol": symbol,
                "pnl": pnl,
            })
            # Auto retrain check
            df = self.ml.load_samples()
            ok, _ = self.ml.can_train(df)
            if ok:
                self.ml.train_from_trades()

        self.excel.log_close(trade, pnl, fees)
        self._local.pop(symbol, None)
        logger.info("Cleaned up closed position %s PnL≈%.4f", symbol, pnl)

    def _force_close(self, symbol: str, trade: TradeRecord) -> None:
        try:
            side = "sell" if trade.side == "long" else "buy"
            self.ex.create_order(symbol, side, trade.amount, "market", params={"reduceOnly": True})
            time.sleep(0.5)
            self._handle_close(symbol)
        except Exception as e:
            logger.error("force_close %s: %s", symbol, e)

    def sync_positions_on_start(self) -> None:
        """Sync existing exchange positions into RiskGate on bot start."""
        try:
            positions = self.ex.fetch_positions()
        except Exception as e:
            logger.warning("sync on start: %s", e)
            return
        for p in positions:
            contracts = abs(float(p.get("contracts") or 0))
            if contracts <= 0:
                continue
            sym = self.ex._normalize_symbol(p.get("symbol") or "")
            if sym in self.risk.open_trades:
                continue
            side = "long" if float(p.get("contracts") or 0) > 0 else "short"
            entry = float(p.get("entryPrice") or p.get("average") or 0)
            # No SL/TP known – register minimal
            trade = TradeRecord(
                symbol=sym,
                side=side,
                entry_price=entry,
                amount=contracts,
                leverage=int(p.get("leverage") or 1),
                sl=entry * 0.97 if side == "long" else entry * 1.03,
                tp=entry * 1.03 if side == "long" else entry * 0.97,
                risk_usdt=0,
                style=self.risk.default_style,
                strategy="synced",
                open_ts=time.time(),
            )
            self.risk.register_open(trade)
            self._local[sym] = {"trade": trade, "features": {}, "synced": True}
            logger.info("Synced existing position %s %s", side, sym)
