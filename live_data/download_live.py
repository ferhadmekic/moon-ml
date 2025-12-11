import asyncio
import datetime
import json
import time

import pandas as pd
import websockets
from pathlib import Path

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)


class PolygonLiveCapture:
    def __init__(self, api_key, tickers, output_file="live_data.csv"):
        self._start_dt = None
        self.api_key = api_key
        self.tickers = tickers
        self.output_file = Path(output_file)
        self.df = []
        self._lock = asyncio.Lock()
        self._stop = False

        # Define the column order to match historical API
        self.columns = [
            "conditions", "correction", "exchange", "id", "participant_timestamp",
            "price", "sequence_number", "sip_timestamp", "size", "tape",
            "trf_id", "trf_timestamp", "ticker", "timestamp", "type",
            "ask_exchange", "ask_price", "ask_size",
            "bid_exchange", "bid_price", "bid_size",
            "indicators"
        ]

    async def start(self):
        self._start_dt = datetime.datetime.now()
        await asyncio.gather(
            self._run_ws(),
            self._periodic_save()
        )

    async def _run_ws(self):
        url = "wss://socket.polygon.io/stocks"
        async with websockets.connect(url) as ws:
            await ws.send(json.dumps({"action": "auth", "params": self.api_key}))

            subs = [f"T.{t}" for t in self.tickers] + [f"Q.{t}" for t in self.tickers]
            await ws.send(json.dumps({"action": "subscribe", "params": ",".join(subs)}))
            print("[WebSocket] Connected and subscribed")

            while not self._stop:
                try:
                    msg = await asyncio.wait_for(ws.recv(), timeout=2)
                    await self._process_msg(msg)
                except asyncio.TimeoutError:
                    continue
                except Exception as e:
                    print(f"[WebSocket error] {e}")
                    break

    async def _process_msg(self, msg):
        try:
            records = json.loads(msg)
            if not isinstance(records, list):
                records = [records]

            new_rows = []
            for rec in records:
                ts_raw = rec.get("sip_timestamp") or rec.get("t")
                if ts_raw is None:
                    continue  # drop row without timestamp

                ts = pd.to_datetime(ts_raw, unit="ns" if len(str(ts_raw)) > 13 else "ms", utc=True)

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
                    # Fast path: list is empty or row is newer than last item
                    if not self.df or ts >= self.df[-1]["timestamp"]:
                        self.df.append(row)
                    else:
                        # Check if it's within 0.5 seconds of the last row
                        latest_ts = self.df[-1]["timestamp"]
                        if (latest_ts - ts).total_seconds() <= 0.5:
                            # Search only within a trailing window
                            insert_window = 1000  # Reasonable guess for ~0.5s of data
                            search_start = max(0, len(self.df) - insert_window)
                            insert_index = None

                            # Find where to insert (preserve order)
                            for i in range(len(self.df) - 1, search_start - 1, -1):
                                if self.df[i]["timestamp"] <= ts:
                                    insert_index = i + 1
                                    break

                            if insert_index is None:
                                insert_index = search_start  # insert at the start of window
                            self.df.insert(insert_index, row)
                        else:
                            print(f"[Out of Order] Skipping row with timestamp {ts} (last: {self.df[-1]['timestamp']})")

        except Exception as e:
            print(f"[Processing Error] {e}")
            # print stack trace
            import traceback
            traceback.print_exc()


    async def _periodic_save(self):
        while not self._stop:
            await asyncio.sleep(100)
            dt = datetime.datetime.now()
            print(f"[{dt}] Periodic save triggered")
            await self._save_to_disk()

    async def _convert_to_df_and_sometimes_save_to_disk(self):
        try:
            async with self._lock:
                if not self.df:
                    return
                # time how long this takes
                start = time.perf_counter()  # High-resolution timer
                df_copy = pd.DataFrame(self.df, columns=self.columns)
                end = time.perf_counter()

                elapsed_ms = (end - start) * 1000
                df_copy = pd.DataFrame(self.df, columns=self.columns)
            #df_copy.to_csv(self.output_file, index=False)

            print(f"[Saving] {len(df_copy)} records to {self.output_file} and Parquet; took {elapsed_ms:.2f} ms")
            current_dt = datetime.datetime.now()
            if self._start_dt and (current_dt - self._start_dt).total_seconds() > 3650:
                parquet_path = self.output_file.with_suffix(".parquet")
                df_copy.to_parquet(parquet_path, index=False)
                self._stop = True

            print(f"[Saved] {len(df_copy)} records to {self.output_file}")
        except Exception as e:
            print(f"[Save Error] {e}")

    def get_frame(self):
        return pd.DataFrame(self.df, columns=self.columns)

    async def shutdown(self):
        print("[Shutdown] Stopping stream and saving...")
        self._stop = True
        await self._save_to_disk()


# Entry point
if __name__ == "__main__":
    import signal

    async def main():
        capture = PolygonLiveCapture(
            api_key="eF7CD5HgjMk8ONb5LCW7ysnpa9htPkIA",  # Replace with your actual key
            tickers=[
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
            ],
            output_file="live_data.csv"
        )
        task = asyncio.create_task(capture.start())

        def handle_sigint():
            asyncio.create_task(capture.shutdown())
            task.cancel()

        signal.signal(signal.SIGINT, lambda s, f: handle_sigint())

        try:
            await task
        except asyncio.CancelledError:
            pass

    asyncio.run(main())
