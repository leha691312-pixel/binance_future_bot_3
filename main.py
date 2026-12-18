#!/usr/bin/env python3
"""
Binance Futures Multi-Agent Trading Bot
Entry point.

Usage:
  python main.py
  python main.py --mode demo
  python main.py --mode live
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from bot.main_loop import TradingBot, load_config


def main():
    parser = argparse.ArgumentParser(description="Binance Futures Trading Bot")
    parser.add_argument("--mode", choices=["demo", "live"], default=None)
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--style", choices=["scalp", "day", "swing"], default=None)
    args = parser.parse_args()

    os.chdir(ROOT)
    if args.mode:
        os.environ["MODE"] = args.mode

    bot = TradingBot(config_path=args.config)
    if args.style:
        bot.style = args.style
        bot.risk.default_style = args.style
    bot.start()


if __name__ == "__main__":
    main()
