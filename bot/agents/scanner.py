"""
Scanner Agent: scan top symbols, score signals, rank them.
"""
from __future__ import annotations

import logging
from typing import List, Optional

from bot.exchange import BinanceFuturesExchange
from bot.risk_gate import RiskGate
from bot.strategies.price_action import PriceActionEngine, Signal

logger = logging.getLogger(__name__)


class ScannerAgent:
    def __init__(
        self,
        exchange: BinanceFuturesExchange,
        pa_engine: PriceActionEngine,
        risk_gate: RiskGate,
        config: dict,
    ):
        self.exchange = exchange
        self.pa = pa_engine
        self.risk = risk_gate
        self.config = config
        scanner_cfg = config.get("scanner", {})
        self.min_score = float(scanner_cfg.get("min_score", 55))
        self.min_volume = float(scanner_cfg.get("min_volume_usdt", 5_000_000))
        self.usdt_only = bool(scanner_cfg.get("usdt_only", True))
        # rank_by: volatility (default) | volume | mixed
        self.rank_by = str(scanner_cfg.get("rank_by", "volatility")).lower().strip()
        self.blacklist: List[str] = list(scanner_cfg.get("blacklist", []))
        self.whitelist: List[str] = list(scanner_cfg.get("whitelist", []))
        self.top_n = int(config.get("trading", {}).get("top_n", 20))
        self.timeframe = config.get("trading", {}).get("timeframe", "15m")
        self.htf = config.get("trading", {}).get("higher_timeframe", "1h")

    def add_blacklist(self, symbol: str) -> None:
        norm = self.exchange._normalize_symbol(symbol)
        if norm not in self.blacklist:
            self.blacklist.append(norm)
            logger.info("Blacklist + %s", norm)

    def remove_blacklist(self, symbol: str) -> None:
        norm = self.exchange._normalize_symbol(symbol)
        if norm in self.blacklist:
            self.blacklist.remove(norm)
            logger.info("Blacklist - %s", norm)

    def get_blacklist(self) -> List[str]:
        return list(self.blacklist)

    def scan_and_rank(self, style: Optional[str] = None) -> List[Signal]:
        """Full scan pipeline: top symbols → PA signals → score → rank."""
        symbols = self.exchange.get_top_symbols(
            top_n=self.top_n,
            min_volume_usdt=self.min_volume,
            blacklist=self.blacklist,
            whitelist=self.whitelist or None,
            usdt_only=self.usdt_only,
            rank_by=self.rank_by,
        )
        if not symbols:
            logger.warning("No symbols from get_top_symbols")
            return []

        tp_mult, sl_mult = self.risk.get_style_atr_mults(style)
        all_signals: List[Signal] = []

        for sym in symbols:
            if sym in self.risk.open_symbols():
                continue
            try:
                ohlcv = self.exchange.fetch_ohlcv(sym, self.timeframe, limit=120)
                sigs = self.pa.scan(sym, ohlcv, self.timeframe, tp_mult, sl_mult)
                # Optional HTF trend filter
                try:
                    htf_ohlcv = self.exchange.fetch_ohlcv(sym, self.htf, limit=50)
                    htf_df = self.pa.ohlcv_to_df(htf_ohlcv)
                    htf_trend = self.pa._trend(htf_df)
                    for s in sigs:
                        s.meta["htf_trend"] = htf_trend
                        if (s.side == "long" and htf_trend == "down") or (
                            s.side == "short" and htf_trend == "up"
                        ):
                            s.confidence *= 0.7  # penalize counter-HTF
                except Exception:
                    pass
                all_signals.extend(sigs)
            except Exception as e:
                logger.debug("Scan %s failed: %s", sym, e)

        # Filter by min score & rank
        filtered = [s for s in all_signals if s.confidence >= self.min_score]
        filtered.sort(key=lambda s: (s.confidence, s.rr), reverse=True)
        logger.info("Scanner: %d signals after filter (from %d raw)", len(filtered), len(all_signals))
        return filtered
