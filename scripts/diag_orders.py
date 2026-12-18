"""Chẩn đoán lệnh TP/SL. Chạy: python scripts/diag_orders.py [--cancel]"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ccxt, logging
logging.basicConfig(level=logging.INFO)
from bot.exchange import BinanceFuturesExchange

print("ccxt version:", ccxt.__version__)
ex = BinanceFuturesExchange(mode=os.getenv("MODE", "demo"))
ex.load_markets()

print("\n=== Vị thế đang mở ===")
pos = ex.fetch_positions(raise_on_error=True)
for p in pos:
    print(p.get("symbol"), p.get("side"), p.get("contracts"))
if not pos:
    print("(không có)")

print("\n=== Lệnh thường ===")
normal = ex.exchange.fetch_open_orders(None)
for o in normal:
    print(o.get("symbol"), o.get("type"), o.get("side"), o.get("stopPrice"), "id=", o.get("id"))
if not normal:
    print("(không có)")

print("\n=== Lệnh ALGO (TP/SL) ===")
try:
    algo = ex.exchange.fetch_open_orders(None, None, None, {"trigger": True})
    for o in algo:
        print(o.get("symbol"), o.get("type"), o.get("side"), o.get("stopPrice") or o.get("triggerPrice"), "id=", o.get("id"))
    if not algo:
        print("(không có)")
except Exception as e:
    print("LỖI fetch algo:", repr(e))
    algo = []

if "--cancel" in sys.argv:
    print("\n=== Hủy lệnh treo ở symbol không có vị thế ===")
    open_syms = {ex._normalize_symbol(p.get("symbol") or "") for p in pos}
    for o in normal + algo:
        sym = ex._normalize_symbol(o.get("symbol") or "")
        if sym in open_syms:
            continue
        try:
            ex.exchange.cancel_order(str(o["id"]), sym, {"trigger": True} if o in algo else {})
            print("Đã hủy", sym, o["id"])
        except Exception as e:
            print("LỖI hủy", sym, o["id"], repr(e))
