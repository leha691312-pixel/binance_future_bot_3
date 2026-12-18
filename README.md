# Binance Futures Multi-Agent Trading Bot

Bot trade Binance Futures (demo + live) với:

- **Price Action** đầy đủ: Engulfing, Pin Bar, Inside Bar, Breakout, Order Block, FVG, **BOS/CHoCH**, **Liquidity Sweep**
- **Multi-agent**: Scanner (quét → chấm điểm → xếp hạng)
- **Risk Gate** bắt buộc: anti-duplicate, kill switch, max hold theo style (scalp/day/swing)
- **Machine Learning**: HistGradientBoosting + StandardScaler, train đúng nghĩa từ lệnh đóng
- **Auto TP/SL algo**, hủy lệnh bảo vệ còn lại khi chạm TP hoặc SL
- **Excel log** mọi lệnh / TP / SL / PnL
- **Discord control panel** (nút bấm, blacklist, restart, pull&restart)
- **Ctrl+C không flatten** vị thế
- Symbol Futures đúng chuẩn CCXT: `BTC/USDT:USDT`

---

## 1. Cài đặt

### Windows (PowerShell)

```powershell
# Clone / vào thư mục project
cd binance_futures_bot

# Tạo virtualenv
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Cài dependency
pip install -r requirements.txt

# Copy env
copy .env.example .env
# Mở .env và điền API key (demo hoặc live)
notepad .env
```

### Ubuntu / Linux

```bash
cd binance_futures_bot
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
nano .env   # điền API keys
```

---

## 2. Cấu hình `.env`

```env
MODE=demo

# Demo (testnet futures) – lấy key tại https://demo.binance.com hoặc testnet
BINANCE_DEMO_API_KEY=your_demo_key
BINANCE_DEMO_API_SECRET=your_demo_secret

# Live (chỉ khi sẵn sàng)
BINANCE_LIVE_API_KEY=
BINANCE_LIVE_API_SECRET=

# Discord (tùy chọn)
DISCORD_TOKEN=
DISCORD_CHANNEL_ID=
DISCORD_ADMIN_IDS=123456789,987654321
```

Chỉnh thêm trong `config/config.yaml`:

- `trading.top_n` – số coin quét
- `risk.*` – risk %, kill switch thresholds, styles
- `scanner.blacklist` – danh sách không quét
- `ml.collect_only: true` – chỉ gom sample, không filter bằng model
- `discord.enabled: true` – bật Discord panel

---

## 3. Chạy bot

### Demo (Binance Demo Trading)

> **Quan trọng:** Futures testnet/sandbox đã bị tắt.  
> Tạo API key tại **https://demo.binance.com** (Demo Trading), bật quyền Futures.  
> **Không** dùng key từ `testnet.binancefuture.com` cũ.  
> Bot dùng `enable_demo_trading(True)` → `demo-fapi.binance.com`.

```powershell
# PowerShell
.\.venv\Scripts\Activate.ps1
$env:MODE="demo"
python main.py --mode demo --style day
```

```bash
# Ubuntu
source .venv/bin/activate
export MODE=demo
python main.py --mode demo --style day
```

### Live

```bash
export MODE=live
python main.py --mode live --style day
```

**Style**: `scalp` | `day` | `swing` → tự chỉnh `max_hold_minutes`, TP/SL ATR multiplier.

### Train ML

```bash
# Bootstrap synthetic (lần đầu)
python scripts/train_ml.py --demo

# Train từ sample thật (sau khi có ≥50 lệnh đóng, ≥20 win & ≥20 loss)
python scripts/train_ml.py
python scripts/train_ml.py --force
```

### Unit test

```bash
pytest tests/ -v
```

---

## 4. Chạy 24/7 trên Ubuntu (systemd)

Tạo service:

```bash
sudo nano /etc/systemd/system/binance-bot.service
```

Nội dung:

```ini
[Unit]
Description=Binance Futures Trading Bot
After=network.target

[Service]
Type=simple
User=YOUR_USER
WorkingDirectory=/home/YOUR_USER/binance_futures_bot
Environment=MODE=demo
EnvironmentFile=/home/YOUR_USER/binance_futures_bot/.env
ExecStart=/home/YOUR_USER/binance_futures_bot/.venv/bin/python main.py --mode demo
Restart=on-failure
RestartSec=10
# Ctrl+C / stop không gửi flatten – chỉ dừng process
KillMode=process
KillSignal=SIGTERM

[Install]
WantedBy=multi-user.target
```

Kích hoạt:

```bash
sudo systemctl daemon-reload
sudo systemctl enable binance-bot
sudo systemctl start binance-bot
sudo systemctl status binance-bot

# Log
journalctl -u binance-bot -f
# hoặc
tail -f logs/bot.log
```

### Screen / tmux (đơn giản hơn)

```bash
tmux new -s bot
source .venv/bin/activate
python main.py --mode demo
# Ctrl+B rồi D để detach
# tmux attach -t bot  để quay lại
```

---

## 5. Discord Control Panel

1. Tạo bot tại [Discord Developer Portal](https://discord.com/developers/applications)
2. Enable Message Content Intent
3. Mời bot vào server, copy Token + Channel ID
4. Trong `config/config.yaml` set `discord.enabled: true`
5. Điền `.env` → restart bot
6. Gõ `/panel` hoặc xem message control panel với các nút:

| Nút | Chức năng |
|-----|-----------|
| 📊 Status | Equity, PnL, open positions |
| 🛑 Kill Switch | Dừng mở lệnh mới |
| ✅ Resume | Tắt kill switch |
| blacklist | Xem danh sách |
| ➕ Add BL / ➖ Remove BL | Quản lý blacklist |
| ⚙️ Params | Sửa top_n, max positions, risk %, style |
| 🔄 Restart | Restart process |
| ⬇️ Pull & Restart | `git pull` + restart |

---

## 6. Kiến trúc

```
main.py
 └── TradingBot (main_loop)
      ├── BinanceFuturesExchange  (demo / live, symbol BTC/USDT:USDT)
      ├── RiskGate                (kill, anti-dup, sizing, max_hold)
      ├── ScannerAgent            (get_top_symbols → PA → score → rank)
      ├── PriceActionEngine       (8 strategies: PA + ICT/SMC)
      ├── OrderManager            (entry + SL/TP algo, cleanup, sync)
      ├── MLTrainer               (features 18+, HGB, time-split, deploy gate)
      ├── ExcelLogger             (data/trades.xlsx)
      └── DiscordController       (optional UI)
```

### Vòng lặp mỗi cycle

1. Update equity → RiskGate  
2. Sync positions từ sàn  
3. Check vị thế đã đóng (TP/SL) → hủy lệnh bảo vệ còn lại → ghi PnL + ML sample + Excel  
4. Nếu không kill → Scanner top N → filter RiskGate + ML → mở lệnh  
5. Sleep `cycle.interval_seconds`

### ML pipeline

- Mỗi lệnh **đóng** → lưu feature vector + label  
- Label **WIN** chỉ khi `pnl > fees` **và** `pnl/risk ≥ 0.25R`  
- Đủ ≥50 sample, ≥20 win, ≥20 loss → `train_from_trades`  
- Time split (cũ = train, mới = test)  
- Deploy chỉ khi AUC ≥ 0.55 và filtered PnL ≥ baseline  
- `collect_only: true` → chỉ gom sample, không filter  

---

## 7. Lưu ý quan trọng

- **Demo vs Live**: `MODE=demo` dùng sandbox CCXT + demo-fapi. Kiểm tra kỹ key trước khi `live`.
- **Symbol**: luôn `BTC/USDT:USDT` (USDM futures). Bộ lọc đã chuẩn hóa.
- **Ctrl+C**: chỉ dừng loop, **không** đóng vị thế / flatten.
- **Risk Gate** là lớp bắt buộc – không bypass.
- Backtest: `from bot.backtest import BacktestEngine`
- File Excel: `data/trades.xlsx` – mở bằng Excel / LibreOffice để audit.

---

## 8. Cấu trúc thư mục

```
binance_futures_bot/
├── main.py
├── requirements.txt
├── .env.example
├── config/config.yaml
├── bot/
│   ├── exchange.py
│   ├── risk_gate.py
│   ├── order_manager.py
│   ├── excel_logger.py
│   ├── backtest.py
│   ├── main_loop.py
│   ├── discord_bot.py
│   ├── agents/scanner.py
│   ├── strategies/price_action.py
│   └── ml/
│       ├── features.py
│       └── trainer.py
├── scripts/train_ml.py
├── tests/
├── data/          # trades.xlsx, ml_samples.parquet
├── models/        # hgb_pipeline.joblib
└── logs/
```

---

## 9. Disclaimer

Phần mềm chỉ mang tính giáo dục / nghiên cứu. Trade futures có rủi ro cao. Tự chịu trách nhiệm khi chạy live. Luôn test kỹ trên **demo** trước.
