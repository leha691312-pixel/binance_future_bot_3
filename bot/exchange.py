"""
Exchange wrapper for Binance Futures (demo + live) via CCXT.
Symbol format on Futures: BTC/USDT:USDT
"""
from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import ccxt
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)


class BinanceFuturesExchange:
    """Unified interface for demo (testnet) and live Binance Futures."""

    def __init__(self, mode: str = "demo", config: Optional[dict] = None):
        self.mode = mode.lower()
        self.config = config or {}
        self.exchange = self._create_exchange()
        self._markets_loaded = False
        self._symbol_cache: Dict[str, dict] = {}

    def _resolve_credentials(self) -> tuple[str, str]:
        """Resolve API key/secret with multiple env name fallbacks."""
        cfg_ex = self.config.get("exchange", {})
        if self.mode == "demo":
            api_key = (
                os.getenv("BINANCE_DEMO_API_KEY")
                or os.getenv("BINANCE_API_KEY")
                or os.getenv("API_KEY")
                or cfg_ex.get("demo", {}).get("api_key")
                or ""
            )
            api_secret = (
                os.getenv("BINANCE_DEMO_API_SECRET")
                or os.getenv("BINANCE_API_SECRET")
                or os.getenv("API_SECRET")
                or cfg_ex.get("demo", {}).get("api_secret")
                or ""
            )
        else:
            api_key = (
                os.getenv("BINANCE_LIVE_API_KEY")
                or os.getenv("BINANCE_API_KEY")
                or os.getenv("API_KEY")
                or cfg_ex.get("live", {}).get("api_key")
                or ""
            )
            api_secret = (
                os.getenv("BINANCE_LIVE_API_SECRET")
                or os.getenv("BINANCE_API_SECRET")
                or os.getenv("API_SECRET")
                or cfg_ex.get("live", {}).get("api_secret")
                or ""
            )
        return (api_key or "").strip(), (api_secret or "").strip()

    def _create_exchange(self) -> ccxt.binanceusdm:
        api_key, api_secret = self._resolve_credentials()
        if not api_key or not api_secret:
            logger.warning(
                "API credentials empty for mode=%s. "
                "Set BINANCE_DEMO_API_KEY / BINANCE_DEMO_API_SECRET "
                "(or BINANCE_API_KEY / BINANCE_API_SECRET) in .env",
                self.mode,
            )
        else:
            logger.info("API credentials loaded for mode=%s (key starts with %s...)", self.mode, api_key[:6])

        # Binance Futures: old testnet/sandbox is DEAD.
        # Demo mode must use enable_demo_trading(True) + keys from demo.binance.com
        exchange = ccxt.binanceusdm({
            "apiKey": api_key,
            "secret": api_secret,
            "enableRateLimit": True,
            "options": {
                "defaultType": "future",
                "adjustForTimeDifference": True,
            },
        })

        if self.mode == "demo":
            # Preferred: native CCXT demo trading (routes to demo-fapi.binance.com)
            enabled = False
            if hasattr(exchange, "enable_demo_trading"):
                try:
                    exchange.enable_demo_trading(True)
                    enabled = True
                    logger.info("Demo trading enabled via enable_demo_trading(True)")
                except Exception as e:
                    logger.warning("enable_demo_trading failed: %s – fallback URL rewrite", e)

            if not enabled:
                # Fallback: rewrite fapi hosts to demo-fapi (do NOT use set_sandbox_mode)
                try:
                    api_urls = exchange.urls.get("api") or {}
                    if isinstance(api_urls, dict):
                        for k, v in list(api_urls.items()):
                            if isinstance(v, str) and "fapi.binance.com" in v:
                                api_urls[k] = v.replace("fapi.binance.com", "demo-fapi.binance.com")
                            elif isinstance(v, str) and "dapi.binance.com" in v:
                                api_urls[k] = v.replace("dapi.binance.com", "demo-dapi.binance.com")
                        exchange.urls["api"] = api_urls
                    logger.info("Demo trading enabled via URL rewrite → demo-fapi.binance.com")
                except Exception as e:
                    logger.error("Failed to configure demo endpoints: %s", e)
        else:
            # Live: ensure sandbox/demo is off
            if hasattr(exchange, "enable_demo_trading"):
                try:
                    exchange.enable_demo_trading(False)
                except Exception:
                    pass

        return exchange

    def load_markets(self, reload: bool = False) -> dict:
        if self._markets_loaded and not reload:
            return self.exchange.markets
        try:
            markets = self.exchange.load_markets(reload=reload)
            self._markets_loaded = True
            self._symbol_cache = {
                s: m for s, m in markets.items()
                if m.get("swap") or m.get("future") or m.get("type") in ("swap", "future")
            }
            logger.info("Loaded %d futures markets (%s)", len(self._symbol_cache), self.mode)
            return markets
        except Exception as e:
            logger.error("load_markets failed: %s", e)
            raise

    def get_top_symbols(
        self,
        top_n: int = 20,
        min_volume_usdt: float = 5_000_000,
        blacklist: Optional[List[str]] = None,
        whitelist: Optional[List[str]] = None,
        usdt_only: bool = True,
    ) -> List[str]:
        """
        Return top-N TRADING symbols ranked by volume + volatility.
        Only USDT-margined linear pairs by default (BTC/USDT:USDT).
        Score = 0.6 * volume_rank + 0.4 * volatility_rank
        """
        blacklist = set(blacklist or [])
        whitelist = set(whitelist or [])

        self.load_markets()
        tickers = self.exchange.fetch_tickers()

        # Collect raw candidates: (norm_symbol, quote_vol, volatility_pct)
        raw: List[Tuple[str, float, float]] = []
        for symbol, market in self._symbol_cache.items():
            # ----- USDT only -----
            quote = (market.get("quote") or "").upper()
            settle = (market.get("settle") or market.get("info", {}).get("marginAsset") or "").upper()
            norm = self._normalize_symbol(symbol)
            is_usdt = (
                norm.endswith("/USDT:USDT")
                or norm.endswith("/USDT")
                or quote == "USDT"
                or settle == "USDT"
            )
            # Exclude coin-margined / non-USDT (e.g. BTCUSD_PERP, ETH/USD:ETH)
            if usdt_only and not is_usdt:
                continue
            if "USDC" in norm or "/BUSD" in norm:
                continue

            # Status: must be TRADING / active
            info = market.get("info", {}) or {}
            status = str(info.get("status") or "").upper()
            if status and status not in ("TRADING",):
                continue
            if market.get("active") is False:
                continue

            if norm in blacklist:
                continue
            if whitelist and norm not in whitelist:
                continue

            ticker = tickers.get(symbol) or tickers.get(norm)
            if not ticker:
                continue

            quote_vol = float(
                ticker.get("quoteVolume")
                or (ticker.get("info") or {}).get("quoteVolume")
                or 0
            )
            if quote_vol < min_volume_usdt:
                continue

            # Volatility proxy: |% change| or (high-low)/last
            pct = ticker.get("percentage")
            if pct is not None:
                vol_pct = abs(float(pct))
            else:
                last = float(ticker.get("last") or ticker.get("close") or 0)
                high = float(ticker.get("high") or 0)
                low = float(ticker.get("low") or 0)
                if last > 0 and high > low:
                    vol_pct = (high - low) / last * 100.0
                else:
                    vol_pct = 0.0

            raw.append((norm, quote_vol, vol_pct))

        if not raw:
            logger.warning("get_top_symbols: no USDT candidates (mode=%s)", self.mode)
            return []

        # Rank by volume and by volatility (higher = better)
        vols = [r[1] for r in raw]
        vlt = [r[2] for r in raw]
        max_vol = max(vols) or 1.0
        max_vlt = max(vlt) or 1.0

        scored: List[Tuple[str, float, float, float]] = []
        for norm, qv, vp in raw:
            vol_score = qv / max_vol
            vlt_score = vp / max_vlt
            composite = 0.6 * vol_score + 0.4 * vlt_score
            scored.append((norm, composite, qv, vp))

        scored.sort(key=lambda x: x[1], reverse=True)
        # Dedupe (keep highest score)
        seen = set()
        result: List[str] = []
        for norm, comp, qv, vp in scored:
            if norm in seen:
                continue
            seen.add(norm)
            result.append(norm)
            if len(result) >= top_n:
                break

        logger.info(
            "get_top_symbols (%s): %d USDT symbols (vol+volatility ranked). Top: %s",
            self.mode,
            len(result),
            ", ".join(result[:5]) if result else "—",
        )
        return result

    def _normalize_symbol(self, symbol: str) -> str:
        """Ensure BTC/USDT:USDT format for USDM futures."""
        if ":USDT" in symbol:
            return symbol
        if symbol.endswith("/USDT"):
            return symbol + ":USDT"
        if symbol.endswith("USDT") and "/" not in symbol:
            base = symbol[:-4]
            return f"{base}/USDT:USDT"
        return symbol

    def fetch_ohlcv(self, symbol: str, timeframe: str = "15m", limit: int = 200) -> List[list]:
        symbol = self._normalize_symbol(symbol)
        return self.exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)

    def fetch_ticker(self, symbol: str) -> dict:
        symbol = self._normalize_symbol(symbol)
        return self.exchange.fetch_ticker(symbol)

    def fetch_balance(self) -> dict:
        return self.exchange.fetch_balance()

    def fetch_margin_info(self) -> dict:
        """
        Return wallet equity, free margin, used margin (USDT).
        Keys: equity, free, used, available
        """
        out = {"equity": 0.0, "free": 0.0, "used": 0.0, "available": 0.0}
        try:
            bal = self.exchange.fetch_balance()
            info = bal.get("info") or {}

            # Prefer futures wallet fields from raw info
            equity = float(
                info.get("totalWalletBalance")
                or info.get("totalMarginBalance")
                or 0
            )
            available = float(
                info.get("availableBalance")
                or info.get("maxWithdrawAmount")
                or 0
            )

            usdt = bal.get("USDT") or {}
            if isinstance(usdt, dict):
                if equity <= 0:
                    equity = float(usdt.get("total") or 0)
                free = float(usdt.get("free") or available or 0)
                used = float(usdt.get("used") or 0)
            else:
                free = available
                used = max(0.0, equity - free)

            if available > 0:
                free = max(free, available)

            # Fallback: if still zero, try total/free from balance structure
            if equity <= 0:
                total = bal.get("total") or {}
                if isinstance(total, dict):
                    equity = float(total.get("USDT") or 0)
            if free <= 0 and equity > 0:
                free = equity  # assume all free if unknown

            out = {
                "equity": equity,
                "free": free,
                "used": used if used > 0 else max(0.0, equity - free),
                "available": free,
            }
        except Exception as e:
            logger.warning("fetch_margin_info: %s", e)
        return out

    def fetch_positions(self, symbols: Optional[List[str]] = None, raise_on_error: bool = False) -> List[dict]:
        """Non-zero positions. raise_on_error=True: do NOT return [] on API failure
        (otherwise caller thinks every position is closed)."""
        try:
            positions = self.exchange.fetch_positions(symbols)
            return [p for p in positions if abs(float(p.get("contracts") or p.get("contractSize") or 0)) > 0]
        except Exception as e:
            logger.warning("fetch_positions: %s", e)
            if raise_on_error:
                raise
            return []

    def set_leverage(self, symbol: str, leverage: int) -> dict:
        symbol = self._normalize_symbol(symbol)
        try:
            return self.exchange.set_leverage(leverage, symbol)
        except Exception as e:
            logger.warning("set_leverage %s %dx: %s", symbol, leverage, e)
            return {}

    def create_order(
        self,
        symbol: str,
        side: str,
        amount: float,
        order_type: str = "market",
        price: Optional[float] = None,
        params: Optional[dict] = None,
    ) -> dict:
        symbol = self._normalize_symbol(symbol)
        params = params or {}
        return self.exchange.create_order(symbol, order_type, side, amount, price, params)

    def create_stop_order(
        self,
        symbol: str,
        side: str,
        amount: float,
        stop_price: float,
        order_type: str = "STOP_MARKET",
        params: Optional[dict] = None,
    ) -> dict:
        """Place SL (STOP_MARKET) or TP (TAKE_PROFIT_MARKET)."""
        symbol = self._normalize_symbol(symbol)
        params = params or {}
        params["stopPrice"] = stop_price
        # reduceOnly for protection orders
        params.setdefault("reduceOnly", True)
        return self.exchange.create_order(symbol, order_type, side, amount, None, params)

    def cancel_order(self, order_id: str, symbol: str) -> bool:
        """Cancel one order. TP/SL are ALGO (conditional) orders on Binance Futures,
        so try the algo endpoint first, then the normal one.
        Returns True if cancelled (or already gone)."""
        symbol = self._normalize_symbol(symbol)
        last_err = None
        for params in ({"trigger": True}, {}):
            try:
                self.exchange.cancel_order(order_id, symbol, params)
                return True
            except ccxt.OrderNotFound:
                last_err = None  # not there on this endpoint, try next
                continue
            except Exception as e:
                msg = str(e)
                if "-2011" in msg or "-2013" in msg or "Unknown order" in msg or "does not exist" in msg:
                    last_err = None
                    continue
                last_err = e
        if last_err is not None:
            logger.warning("cancel_order %s %s: %s", symbol, order_id, last_err)
            return False
        return True  # not found on either endpoint = already filled/cancelled

    def cancel_all_orders(self, symbol: str) -> bool:
        """Cancel ALL open orders of a symbol: normal orders AND algo TP/SL orders."""
        symbol = self._normalize_symbol(symbol)
        ok = True
        for params in ({}, {"trigger": True}):
            try:
                self.exchange.cancel_all_orders(symbol, params)
            except Exception as e:
                logger.warning("cancel_all_orders %s %s: %s", symbol, params or "normal", e)
                ok = False
        return ok

    def fetch_open_orders(self, symbol: Optional[str] = None, include_algo: bool = True) -> List[dict]:
        """Open orders incl. algo TP/SL orders (ccxt needs trigger=True for those)."""
        if symbol:
            symbol = self._normalize_symbol(symbol)
        out: List[dict] = []
        out += self.exchange.fetch_open_orders(symbol)
        if include_algo:
            try:
                out += self.exchange.fetch_open_orders(symbol, None, None, {"trigger": True})
            except Exception as e:
                logger.warning("fetch_open_orders(algo) %s: %s", symbol, e)
        return out

    def fetch_funding_rate(self, symbol: str) -> float:
        symbol = self._normalize_symbol(symbol)
        try:
            fr = self.exchange.fetch_funding_rate(symbol)
            return float(fr.get("fundingRate") or 0)
        except Exception:
            return 0.0

    def amount_to_precision(self, symbol: str, amount: float) -> float:
        symbol = self._normalize_symbol(symbol)
        return float(self.exchange.amount_to_precision(symbol, amount))

    def price_to_precision(self, symbol: str, price: float) -> float:
        symbol = self._normalize_symbol(symbol)
        return float(self.exchange.price_to_precision(symbol, price))

    def market(self, symbol: str) -> dict:
        symbol = self._normalize_symbol(symbol)
        self.load_markets()
        return self.exchange.market(symbol)
