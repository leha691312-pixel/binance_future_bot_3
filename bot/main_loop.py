"""
Main Trading Bot loop.
- Sync positions on start + every cycle
- Scanner → rank → RiskGate → ML → OrderManager
- Cleanup TP/SL
- Ctrl+C does NOT flatten positions
"""
from __future__ import annotations

import logging
import subprocess
import signal
import sys
import time
from pathlib import Path
from typing import Optional

import yaml
from dotenv import load_dotenv

from bot.exchange import BinanceFuturesExchange
from bot.risk_gate import RiskGate
from bot.strategies.price_action import PriceActionEngine
from bot.agents.scanner import ScannerAgent
from bot.order_manager import OrderManager
from bot.excel_logger import ExcelLogger
from bot.ml.trainer import MLTrainer

load_dotenv()
logger = logging.getLogger(__name__)


def load_config(path: str = "config/config.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    # Override mode from env
    import os
    mode = os.getenv("MODE", cfg.get("mode", "demo"))
    cfg["mode"] = mode
    return cfg


class TradingBot:
    def __init__(self, config_path: str = "config/config.yaml"):
        self.config = load_config(config_path)
        self.mode = self.config.get("mode", "demo")
        self._setup_logging()
        self.running = False
        self._restart_requested = False

        self.exchange = BinanceFuturesExchange(self.mode, self.config)
        self.risk = RiskGate(self.config)
        self.pa = PriceActionEngine(self.config)
        self.scanner = ScannerAgent(self.exchange, self.pa, self.risk, self.config)
        self.excel = ExcelLogger(self.config.get("logging", {}).get("excel_path", "data/trades.xlsx"))
        self.ml = MLTrainer(self.config)
        self.orders = OrderManager(self.exchange, self.risk, self.excel, self.ml, self.config)

        self.cycle_interval = int(self.config.get("cycle", {}).get("interval_seconds", 30))
        self.style = self.config.get("risk", {}).get("default_style", "day")

        # Graceful shutdown – do NOT flatten
        signal.signal(signal.SIGINT, self._on_sigint)
        signal.signal(signal.SIGTERM, self._on_sigint)

    def _setup_logging(self) -> None:
        log_dir = Path(self.config.get("logging", {}).get("log_dir", "logs"))
        log_dir.mkdir(parents=True, exist_ok=True)
        level = getattr(logging, self.config.get("logging", {}).get("level", "INFO"))
        logging.basicConfig(
            level=level,
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            handlers=[
                logging.StreamHandler(sys.stdout),
                logging.FileHandler(log_dir / "bot.log", encoding="utf-8"),
            ],
        )

    def _on_sigint(self, signum, frame):
        logger.warning("Received signal %s – stopping loop (positions LEFT OPEN)", signum)
        self.running = False

    def request_restart(self):
        self._restart_requested = True
        self.running = False

    def _update_equity(self) -> None:
        try:
            # Correct API on BinanceFuturesExchange
            mi = self.exchange.fetch_margin_info()
            equity = float(mi.get("equity") or 0)
            free = float(mi.get("free") or mi.get("available") or 0)
            used = float(mi.get("used") or 0)
            if equity <= 0 and free > 0:
                equity = free + used
            self.risk.update_equity(equity, free_margin=free, used_margin=used)
            logger.info(
                "Margin: equity=%.2f free=%.2f used=%.2f available=%.2f",
                equity, free, used, free,
            )
        except Exception as e:
            logger.warning("equity update: %s", e)
            if self.risk.current_equity <= 0:
                # last-resort fallback so sizing does not crash; prefer real balance
                self.risk.update_equity(1_000.0, free_margin=1_000.0, used_margin=0.0)

    def run_once(self) -> None:
        self._update_equity()
        self.orders.check_and_cleanup()
        self.orders.sync_positions_on_start()  # light re-sync

        killed, reason = self.risk.is_killed()
        if killed:
            logger.warning("Killed: %s – skip new entries", reason)
            return

        signals = self.scanner.scan_and_rank(style=self.style)
        slots = self.risk.max_positions - len(self.risk.open_trades)
        for sig in signals[: max(0, slots)]:
            self.orders.open_trade(sig, style=self.style)

    def start(self) -> None:
        logger.info("=== Binance Futures Bot starting (mode=%s) ===", self.mode)
        self.exchange.load_markets()
        self._update_equity()
        self.orders.sync_positions_on_start()

        # Optional Discord
        disc = self.config.get("discord", {})
        if disc.get("enabled"):
            try:
                from bot.discord_bot import DiscordController
                import os
                token = os.getenv("DISCORD_TOKEN") or disc.get("token", "")
                ch = os.getenv("DISCORD_CHANNEL_ID") or disc.get("channel_id", "")
                admins = os.getenv("DISCORD_ADMIN_IDS", "")
                admin_list = [x.strip() for x in admins.split(",") if x.strip()] or disc.get("admin_ids", [])
                dc = DiscordController(self, token, ch, admin_list)
                dc.run_in_thread()
                logger.info("Discord controller started")
            except Exception as e:
                logger.warning("Discord start failed: %s", e)

        self.running = True
        while self.running:
            try:
                self.run_once()
            except Exception as e:
                logger.exception("Cycle error: %s", e)
            time.sleep(self.cycle_interval)

        logger.info("Bot loop stopped. Positions were NOT closed.")
        if self._restart_requested:
            # Windows-safe restart: absolute path to main.py (paths may contain spaces)
            root = Path(__file__).resolve().parent.parent
            main_py = root / "main.py"
            cmd = [sys.executable, str(main_py), "--mode", str(self.mode)]
            if getattr(self, "style", None):
                cmd += ["--style", str(self.style)]
            logger.info("Restart requested – spawning: %s (cwd=%s)", cmd, root)
            try:
                subprocess.Popen(
                    cmd,
                    cwd=str(root),
                    close_fds=True,
                    start_new_session=True,
                )
            except Exception as e:
                logger.exception("Failed to spawn restart process: %s", e)
            # Exit current process cleanly
            raise SystemExit(0)


def main():
    bot = TradingBot()
    bot.start()


if __name__ == "__main__":
    main()
