import asyncio
import json
from datetime import datetime

import pandas as pd
import websockets
from pathlib import Path
import signal


from polygon import RESTClient

HISTORICAL_CAPTURE_DURATION_SECONDS = 800

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)


class PolygonLiveCapture:
    def __init__(self, api_key, tickers, output_file="live_data.csv"):
        self.api_key = api_key
        self.tickers = tickers
        self.output_file = Path(output_file)
        self.df = []
        self._lock = asyncio.Lock()
        self._stop = False
        self._task = None
        self._ws = None

        self._first_live_ts = None
        self._historical_downloaded = False
        self._historical_rows = []

        self.columns = [
            "conditions", "correction", "exchange", "id", "participant_timestamp",
            "price", "sequence_number", "sip_timestamp", "size", "tape",
            "trf_id", "trf_timestamp", "ticker", "timestamp", "type",
            "ask_exchange", "ask_price", "ask_size",
            "bid_exchange", "bid_price", "bid_size",
            "indicators"
        ]

    async def _run_ws(self):
        url = "wss://socket.polygon.io/stocks"
        async with websockets.connect(url) as ws:
            self._ws = ws
            await ws.send(json.dumps({"action": "auth", "params": self.api_key}))

            subs = [f"T.{t}" for t in self.tickers] + [f"Q.{t}" for t in self.tickers]
            await ws.send(json.dumps({"action": "subscribe", "params": ",".join(subs)}))
            print("[WebSocket] Connected and subscribed")

            while not self._stop:
                try:
                    msg = await asyncio.wait_for(ws.recv(), timeout=2)
                    if self._stop:
                        print("[WebSocket] Stop flag set after recv, exiting loop.")
                        break
                    await self._process_msg(msg)
                except asyncio.TimeoutError:
                    continue
                except websockets.exceptions.ConnectionClosed:
                    print("[WebSocket] Connection closed by server/client.")
                    break
                except Exception as e:
                    print(f"[WebSocket error] {e}")
                    break

    async def _fetch_historical_data(self):
        await asyncio.sleep(30)  # Wait 30 seconds before starting
        if self._first_live_ts is None:
            print("[Historical] First timestamp not yet available after 30 seconds.")
            return

        start_time = self._first_live_ts - pd.Timedelta(seconds=HISTORICAL_CAPTURE_DURATION_SECONDS)
        end_time = self._first_live_ts + pd.Timedelta(seconds=3)

        print(f"[Historical] Downloading historical data from {start_time} to {end_time}")
        rest = RESTClient(self.api_key)
        start_ns = int(start_time.timestamp() * 1e9)
        end_ns = int(end_time.timestamp() * 1e9)
        step = int(1.1 * 60 * 60 * 1e9)  # Same step as your second script

        hist_rows = []

        for symbol in self.tickers:
            for dtype in ["trades", "quotes"]:
                current_ns = start_ns
                while current_ns < end_ns:
                    try:
                        upper = min(end_ns, current_ns + step)
                        if dtype == "trades":
                            data = rest.list_trades(symbol, timestamp_gte=current_ns, timestamp_lt=upper)
                        else:
                            data = rest.list_quotes(symbol, timestamp_gte=current_ns, timestamp_lt=upper)

                        for d in data:
                            rec = {f: getattr(d, f) for f in dir(d)
                                   if not f.startswith("_") and not callable(getattr(d, f))}
                            rec["ticker"] = symbol
                            rec["timestamp"] = pd.to_datetime(
                                rec.get("sip_timestamp") or rec.get("t", 0),
                                unit="ns",
                                utc=True
                            )
                            rec["type"] = dtype

                            row = {
                                "conditions": (
                                    ",".join(str(c) for c in rec.get("conditions", []))
                                    if isinstance(rec.get("conditions"), list)
                                    else str(rec.get("conditions")) if rec.get("conditions") is not None
                                    else ""
                                ),
                                "correction": "",
                                "exchange": str(rec.get("exchange")) if dtype == "trades" and rec.get(
                                    "exchange") is not None else "",
                                "id": str(rec.get("id")) if dtype == "trades" and rec.get("id") is not None else "",
                                "participant_timestamp": "",
                                "price": float(rec.get("price")) if dtype == "trades" and rec.get(
                                    "price") is not None else -1,
                                "sequence_number": "",
                                "sip_timestamp": rec["timestamp"],
                                "size": int(rec.get("size")) if dtype == "trades" and rec.get(
                                    "size") is not None else -1,
                                "tape": str(rec.get("tape")) if rec.get("tape") is not None else "",
                                "trf_id": "",
                                "trf_timestamp": "",
                                "ticker": rec["ticker"],
                                "timestamp": rec["timestamp"],
                                "type": dtype,
                                "ask_exchange": str(rec.get("ask_exchange")) if dtype == "quotes" and rec.get(
                                    "ask_exchange") is not None else "",
                                "ask_price": float(rec.get("ask_price")) if dtype == "quotes" and rec.get(
                                    "ask_price") is not None else -1,
                                "ask_size": int(rec.get("ask_size")) if dtype == "quotes" and rec.get(
                                    "ask_size") is not None else -1,
                                "bid_exchange": str(rec.get("bid_exchange")) if dtype == "quotes" and rec.get(
                                    "bid_exchange") is not None else "",
                                "bid_price": float(rec.get("bid_price")) if dtype == "quotes" and rec.get(
                                    "bid_price") is not None else -1,
                                "bid_size": int(rec.get("bid_size")) if dtype == "quotes" and rec.get(
                                    "bid_size") is not None else -1,
                                "indicators": ""
                            }

                            hist_rows.append(row)
                    except Exception as e:
                        print(f"[Historical] Error fetching {dtype} for {symbol}: {e}")
                    current_ns += step

        hist_rows = sorted(hist_rows, key=lambda r: r["timestamp"])

        async with self._lock:
            first_ts = self._first_live_ts
            filtered = [r for r in hist_rows if r["timestamp"] < first_ts]
            self.df = filtered + self.df
            self._historical_downloaded = True
            print(f"[Historical] Inserted {len(filtered)} historical rows before live data")

    async def _process_msg(self, msg):
        try:
            records = json.loads(msg)
            if not isinstance(records, list):
                records = [records]

            new_rows = []
            for rec in records:
                ts_raw = rec.get("sip_timestamp") or rec.get("t")
                if ts_raw is None:
                    continue

                ts = pd.to_datetime(ts_raw, unit="ns" if len(str(ts_raw)) > 13 else "ms", utc=True)
                if self._first_live_ts is None:
                    self._first_live_ts = ts

                base = {
                    "conditions": (
                        ",".join(str(c) for c in rec["c"])
                        if isinstance(rec.get("c"), list)
                        else str(rec.get("c")) if rec.get("c") is not None
                        else ""
                    ),
                    "correction": "",
                    "exchange": str(rec.get("x")) if rec.get("ev") == "T" and rec.get("x") is not None else "",
                    "id": str(rec.get("i")) if rec.get("ev") == "T" and rec.get("i") is not None else "",
                    "participant_timestamp": "",
                    "price": float(rec.get("p")) if rec.get("ev") == "T" and rec.get("p") is not None else -1,
                    "sequence_number": "",
                    "sip_timestamp": ts,
                    "size": int(rec.get("s")) if rec.get("ev") == "T" and rec.get("s") is not None else -1,
                    "tape": str(rec.get("z")) if rec.get("z") is not None else "",
                    "trf_id": "",
                    "trf_timestamp": "",
                    "ticker": str(rec.get("sym")) if rec.get("sym") is not None else "",
                    "timestamp": ts,
                    "type": "trades" if rec.get("ev") == "T" else "quotes",
                    "ask_exchange": str(rec.get("ax")) if rec.get("ev") == "Q" and rec.get("ax") is not None else "",
                    "ask_price": float(rec.get("ap")) if rec.get("ev") == "Q" and rec.get("ap") is not None else -1,
                    "ask_size": int(rec.get("as")) if rec.get("ev") == "Q" and rec.get("as") is not None else -1,
                    "bid_exchange": str(rec.get("bx")) if rec.get("ev") == "Q" and rec.get("bx") is not None else "",
                    "bid_price": float(rec.get("bp")) if rec.get("ev") == "Q" and rec.get("bp") is not None else -1,
                    "bid_size": int(rec.get("bs")) if rec.get("ev") == "Q" and rec.get("bs") is not None else -1,
                    "indicators": ""
                }

                new_rows.append(base)

            async with self._lock:
                for row in new_rows:
                    ts = row["timestamp"]
                    if not self.df or ts >= self.df[-1]["timestamp"]:
                        self.df.append(row)
                    else:
                        latest_ts = self.df[-1]["timestamp"]
                        if (latest_ts - ts).total_seconds() <= 0.5:
                            insert_window = 1000
                            search_start = max(0, len(self.df) - insert_window)
                            insert_index = None

                            for i in range(len(self.df) - 1, search_start - 1, -1):
                                if self.df[i]["timestamp"] <= ts:
                                    insert_index = i + 1
                                    break

                            if insert_index is None:
                                insert_index = search_start
                            self.df.insert(insert_index, row)
                        else:
                            print(f"[Out of Order] Skipping row with timestamp {ts} (last: {self.df[-1]['timestamp']})")

                if len(self.df) % 3000 == 0:
                    print(f"[{pd.Timestamp.utcnow().strftime('%H:%M:%S')}] Captured {len(self.df)} market data lines")

        except Exception as e:
            print(f"[Processing Error] {e}")
            import traceback
            traceback.print_exc()

    async def save(self):
        try:
            async with self._lock:
                if not self.df:
                    return
                df_copy = pd.DataFrame(self.df, columns=self.columns)

            #df_copy.to_csv(self.output_file, index=False)
            parquet_path = self.output_file.with_suffix(".parquet")
            df_copy.to_parquet(parquet_path, index=False)

            print(f"[Saved] {len(df_copy)} records to {self.output_file}")
        except Exception as e:
            print(f"[Save Error] {e}")

    async def stop(self):
        print("[Shutdown] Stopping stream...")
        self._stop = True

        if self._ws:
            try:
                await self._ws.close()
                print("[Shutdown] WebSocket closed.")
            except Exception as e:
                print(f"[Shutdown] Error closing WebSocket: {e}")

        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        print("[Shutdown] Stream stopped. Saving data...")

    async def start(self):
        self._stop = False
        self._task = asyncio.create_task(self._run_ws())
        asyncio.create_task(self._fetch_historical_data())

        loop = asyncio.get_running_loop()
        stop_event = asyncio.Event()

        def _handle_signal():
            asyncio.create_task(self.stop())
            stop_event.set()

        signal.signal(signal.SIGINT, lambda s, f: _handle_signal())
        signal.signal(signal.SIGTERM, lambda s, f: _handle_signal())

        print("[Start] Capture started. Press Ctrl+C to stop.")
        await stop_event.wait()

    def get_frame(self):
        return pd.DataFrame(self.df, columns=self.columns)


if __name__ == "__main__":
    async def main():
        tickers = [
                "NVDA", "MSFT", "AAPL", "AMZN", "META", "AVGO", "GOOGL", "TSLA", "GOOG",
                "BRK B", "JPM", "V", "LLY", "NFLX", "XOM", "MA", "COST", "WMT", "ORCL",
                "JNJ", "PG", "HD", "ABBV", "PLTR", "BAC", "CVX", "PM", "GE", "CSCO",
                "KO", "IBM", "WFC", "UNH", "AMD", "CRM", "LIN", "DIS", "GS", "ABT",
                "INTU", "MCD", "RTX", "MRK", "NOW", "T", "TXN", "PEP", "CAT", "UBER",
                "ISRG", "BKNG", "VZ", "ACN", "QCOM", "MS", "C", "BA", "AXP", "SCHW",
                "SPGI", "BLK", "AMGN", "NEE", "ADBE", "AMAT", "GEV", "BSX", "TMO", "HON",
                "ETN", "PGR", "TJX", "COF", "PFE", "UNP", "GILD", "SYK", "PANW", "CMCSA",
                "LRCX", "MU", "DE", "APH", "KLAC", "LOW", "ADP", "BX", "CRWD", "DHR",
                "ADI", "VRTX", "MDT", "ANET", "COP", "TMUS", "SNPS", "AMT", "SBUX", "SO",
                "ICE", "MMC", "CB", "INTC", "PLD", "CEG", "WELL", "MO", "CME", "TT",
                "KKR", "LMT", "BMY", "DUK", "FI", "PH", "MDLZ", "MCK", "TDG", "COIN",
                "NKE", "RCL", "CDNS", "WM", "DASH", "MMM", "ORLY", "EMR", "AJG", "CI",
                "SHW", "PNC", "MCO", "EQIX", "CVS", "CTAS", "AON", "HWM", "GD", "PYPL",
                "UPS", "USB", "JCI", "CMG", "WMB", "BK", "MSI", "CL", "NOC", "FTNT",
                "ITW", "ECL", "APO", "NEM", "ZTS", "APD", "FCX", "CSX", "HLT", "VST",
                "EOG", "ADSK", "HCA", "ELV", "NSC", "AZO", "MAR", "CARR", "TRV", "ABNB",
                "ROP", "PWR", "TFC", "AEP", "NXPI", "REGN", "DLR", "AXON", "MPC"
            ]

        capture = PolygonLiveCapture(
            api_key="eF7CD5HgjMk8ONb5LCW7ysnpa9htPkIA",
            tickers=tickers,
            output_file="live_data.csv"
        )

        async def periodic_save(capture):
            stop_event = asyncio.Event()

            def handle_signal(*_):
                print("[Signal] Received termination signal, stopping periodic save.")
                stop_event.set()
                asyncio.create_task(capture.stop())

            signal.signal(signal.SIGINT, handle_signal)
            signal.signal(signal.SIGTERM, handle_signal)

            while not stop_event.is_set():
                now = datetime.now()
                cutoff = now.replace(hour=22, minute=0, second=3, microsecond=0)

                if now >= cutoff:
                    print("[Time] Reached 22:00:03 local time. Initiating shutdown.")
                    stop_event.set()
                    await capture.stop()
                    break

                try:
                    # Sleep until either signal or timeout (50s)
                    await asyncio.wait_for(stop_event.wait(), timeout=50)
                except asyncio.TimeoutError:
                    await capture.save()

        await asyncio.gather(
            capture.start(),
            periodic_save(capture)
        )
        await capture.save()

    asyncio.run(main())
