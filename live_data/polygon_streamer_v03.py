import asyncio
import datetime as dtm
import json
import time
from datetime import datetime

import numpy as np
import pandas as pd
import websockets
from pathlib import Path
import signal


from polygon import RESTClient

HISTORICAL_CAPTURE_DURATION_SECONDS = 280
LAST_HOUR = 21

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

TIMESTAMP_INDEX = 7
OUT_OF_ORDER_LOOKBACK_IN_SECONDS = 3
OUT_OF_ORDER_LOOKBACK_COUNT = 5000
COLUMN_HEADERS = [
    "conditions",      # 0, string
    "correction",      # 1, string
    "exchange",        # 2, string
    "id",              # 3, string
    "participant_timestamp", # 4, str
    "price",           # 5, float
    "sequence_number", # 6, string
    "sip_timestamp",   # 7, pd_datetime
    "size",            # 8, int
    "tape",            # 9, string
    "trf_id",          # 10, string
    "trf_timestamp",   # 11, string
    "ticker",          # 12, string
    "timestamp",       # 13, pd_datetime
    "type",            # 14, string
    "ask_exchange",    # 15, string
    "ask_price",       # 16, float
    "ask_size",        # 17, int
    "bid_exchange",    # 18, string
    "bid_price",       # 19, float
    "bid_size",        # 20, float
    "indicators"       # 21, str
]

TOTAL_ROWS = 12000000

def calculate_historical_duration_seconds():
    current_dt = dtm.datetime.now()
    result = HISTORICAL_CAPTURE_DURATION_SECONDS
    if current_dt.hour == LAST_HOUR:
        result = 60 *(current_dt.minute + 5)
        print(f"In last hour, using {result} seconds of historical data")
        return result

    print("Using default historical capture duration", HISTORICAL_CAPTURE_DURATION_SECONDS)
    return result

def allocate_df(rows_count):
    start = time.perf_counter()
    result = pd.DataFrame({
        "conditions": pd.Series([""] * rows_count, dtype="object"),
        "correction": pd.Series([""] * rows_count, dtype="object"),
        "exchange": pd.Series([""] * rows_count, dtype="object"),
        "id": pd.Series([""] * rows_count, dtype="object"),
        "participant_timestamp": pd.Series([""] * rows_count, dtype="object"),
        "price": pd.Series([0.0] * rows_count, dtype="float64"),
        "sequence_number": pd.Series([""] * rows_count, dtype="object"),
        "sip_timestamp": pd.Series([pd.NaT] * rows_count, dtype="datetime64[ns]"),
        "size": pd.Series([0] * rows_count, dtype="Int64"),
        "tape": pd.Series([""] * rows_count, dtype="object"),
        "trf_id": pd.Series([""] * rows_count, dtype="object"),
        "trf_timestamp": pd.Series([""] * rows_count, dtype="datetime64[ns]"),
        "ticker": pd.Series([""] * rows_count, dtype="object"),
        "timestamp": pd.Series([pd.NaT] * rows_count, dtype="datetime64[ns]"),
        "type": pd.Series([""] * rows_count, dtype="object"),
        "ask_exchange": pd.Series([""] * rows_count, dtype="object"),
        "ask_price": pd.Series([0.0] * rows_count, dtype="float64"),
        "ask_size": pd.Series([0] * rows_count, dtype="Int64"),
        "bid_exchange": pd.Series([""] * rows_count, dtype="object"),
        "bid_price": pd.Series([0.0] * rows_count, dtype="float64"),
        "bid_size": pd.Series([0] * rows_count, dtype="Int64"),
        "indicators": pd.Series([""] * rows_count, dtype="object")
    })
    elapsed_ms = (time.perf_counter() - start) * 1000
    print(f"DF[{rows_count}] allocated with shape {result.shape} in {elapsed_ms:.2f} ms")

    return result

def build_historical_row(d, symbol, dtype):
    try:
        rec = {f: getattr(d, f) for f in dir(d)
               if not f.startswith("_") and not callable(getattr(d, f))}
        rec["ticker"] = symbol
        rec["timestamp"] = pd.to_datetime(
            rec.get("sip_timestamp"),
            unit="ns",
            utc=True
        )
        rec["trf_timestamp"] = pd.to_datetime(
            rec.get("trf_timestamp", 0),
            unit="ns",
            utc=True
        )
        rec["type"] = dtype
        row_conditions = (
                ",".join(str(c) for c in rec.get("conditions", []))
                if isinstance(rec.get("conditions"), list)
                else str(rec.get("conditions")) if rec.get("conditions") is not None
                else ""
            )
        row = [
                    row_conditions,
                    "",
                    str(rec.get("exchange")) if dtype == "trades" and rec.get("exchange") is not None else "",
                    str(rec.get("id")) if dtype == "trades" and rec.get("id") is not None else "",
                    "",
                    float(rec.get("price")) if dtype == "trades" and rec.get("price") is not None else -1,
                    "",
                    rec["timestamp"],
                    int(rec.get("size")) if dtype == "trades" and rec.get("size") is not None else -1,
                    str(rec.get("tape")) if rec.get("tape") is not None else "",
                    "",
                    rec["trf_timestamp"],
                    rec["ticker"],
                    rec["timestamp"],
                    dtype,
                    str(rec.get("ask_exchange")) if dtype == "quotes" and rec.get("ask_exchange") is not None else "",
                    float(rec.get("ask_price")) if dtype == "quotes" and rec.get("ask_price") is not None else -1,
                    int(rec.get("ask_size")) if dtype == "quotes" and rec.get("ask_size") is not None else -1,
                    str(rec.get("bid_exchange")) if dtype == "quotes" and rec.get("bid_exchange") is not None else "",
                    float(rec.get("bid_price")) if dtype == "quotes" and rec.get("bid_price") is not None else -1,
                    int(rec.get("bid_size")) if dtype == "quotes" and rec.get("bid_size") is not None else -1,
                    ""
               ]
        return row
    except Exception as e:
        return []

def build_live_row(rec):
    ts_raw = rec.get("sip_timestamp") or rec.get("t")
    if ts_raw is None:
        return []

    ts = pd.to_datetime(ts_raw, unit="ns" if len(str(ts_raw)) > 13 else "ms", utc=True)
    conditions = (
            ",".join(str(c) for c in rec["c"])
            if isinstance(rec.get("c"), list)
            else str(rec.get("c")) if rec.get("c") is not None
            else ""
        )
    result = [
            conditions,
            "",
            str(rec.get("x")) if rec.get("ev") == "T" and rec.get("x") is not None else "",
            str(rec.get("i")) if rec.get("ev") == "T" and rec.get("i") is not None else "",
            "",
            float(rec.get("p")) if rec.get("ev") == "T" and rec.get("p") is not None else -1,
            "",
            ts,
            int(rec.get("s")) if rec.get("ev") == "T" and rec.get("s") is not None else -1,
            str(rec.get("z")) if rec.get("z") is not None else "",
            "",
            "",
            str(rec.get("sym")) if rec.get("sym") is not None else "",
            ts,
            "trades" if rec.get("ev") == "T" else "quotes",
            str(rec.get("ax")) if rec.get("ev") == "Q" and rec.get("ax") is not None else "",
            float(rec.get("ap")) if rec.get("ev") == "Q" and rec.get("ap") is not None else -1,
            int(rec.get("as")) if rec.get("ev") == "Q" and rec.get("as") is not None else -1,
            str(rec.get("bx")) if rec.get("ev") == "Q" and rec.get("bx") is not None else "",
            float(rec.get("bp")) if rec.get("ev") == "Q" and rec.get("bp") is not None else -1,
            int(rec.get("bs")) if rec.get("ev") == "Q" and rec.get("bs") is not None else -1,
            ""
    ]

    return result


class PolygonDataStreamer:
    def __init__(self, api_key, tickers, output_file="live_data.csv"):
        self.api_key = api_key
        self.tickers = tickers
        self.output_file = Path(output_file)
        self.all_rows = []
        self._lock = asyncio.Lock()
        self._stop = False
        self._live_data_task = None
        self._background_task = None
        self._shutdown_task = None
        self._ws = None
        self._do_fetch_historical_data = True
        self._run_background_task = True
        self._first_non_processed_row = 0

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

    def is_ready(self):
        if not self._historical_downloaded:
            return False

        return True

    async def _perform_background_work(self):
        try:
            print("[Background] Background task started")
            await self._fetch_historical_data()
            print("[Background] Download historical data done")
            while self._run_background_task and not self._stop:
                await self._append_processed_rows()
                for i in range(10):
                    if self._stop:
                        self._run_background_task = False
                        break
                    await asyncio.sleep(0.5)

            await asyncio.sleep(5)
            print(f"[Background] Stop requested; cleaning up.")
            if self._ws:
                try:
                    await self._ws.close()
                    print("[Shutdown] WebSocket closed.")
                except Exception as e:
                    print(f"[Shutdown] Error closing WebSocket: {e}")

            if self._live_data_task:
                self._live_data_task.cancel()
                try:
                    await self._live_data_task
                except asyncio.CancelledError:
                    pass
            print("[Shutdown] Stream stopped. Exiting shutdown task")

            await self.save()
            print("[Background] Background task exiting")
        except Exception as e:
            print(f"[Background Error]: {e}")
            # print stack trace
            import traceback
            traceback.print_exc()
            raise e

    async def _append_processed_rows(self):
        if not self._historical_downloaded:
            return

        start = time.perf_counter()
        async with self._lock:
            try:
                last_row_to_process = len(self.all_rows) - OUT_OF_ORDER_LOOKBACK_COUNT - 2
                if last_row_to_process <= self._first_non_processed_row:
                    return

                processed_count = last_row_to_process - self._first_non_processed_row
                rows_to_process = self.all_rows[self._first_non_processed_row:last_row_to_process]
                np_array = np.asarray(rows_to_process, dtype=object)
                for col_idx, col_name in enumerate(self._big_df.columns):
                    self._big_df[col_name].values[self._first_non_processed_row:last_row_to_process] = np_array[:, col_idx]
                    if processed_count > 100000:
                        time.sleep(0.5)  # Yield to event loop for large batches
                self._filled_rows += processed_count
                self._first_non_processed_row = last_row_to_process
            except Exception as e:
                print(f"[Background] Error in _append_processed_rows {col_idx=} {col_name=}: {e}")
                return

        elapsed_ms = (time.perf_counter() - start) * 1000
        print(f"[Background] Appended {processed_count} rows to big_df in {elapsed_ms:.2f} ms")

    async def get_most_recent_rows(self):
        async with self._lock:
            try:
                rows_to_process = self.all_rows[self._first_non_processed_row:]
                result_length = len(rows_to_process)
                np_array = np.asarray(rows_to_process, dtype=object)
                np_array_copy = np_array.copy()
                return np_array_copy
            except Exception as e:
                print(f"[get_most_recent_rows] Error in get_most_recent_rows: {e}")
                raise e
        
    async def _fetch_historical_data(self):
        WARMUP_TIME_IN_SECONDS = 30
        wait_count = 0
        while self._do_fetch_historical_data and wait_count < WARMUP_TIME_IN_SECONDS:
            await asyncio.sleep(1)
            wait_count += 1

        if self._first_live_ts is None:
            print("[Historical] First timestamp not yet available after 30 seconds.")
            return

        hds = calculate_historical_duration_seconds()
        start_time = self._first_live_ts - pd.Timedelta(seconds=hds)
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

                        rows_count = 0
                        for d in data:
                            row =  build_historical_row(d, symbol, dtype)
                            if not row:
                                continue
                            hist_rows.append(row)
                            rows_count += 1
                        print(f"[Historical] Processed {rows_count} {dtype} rows for {symbol} from {pd.to_datetime(current_ns, unit='ns', utc=True)} to {pd.to_datetime(upper, unit='ns', utc=True)}")
                        await asyncio.sleep(0.5)  # To respect rate limits
                    except Exception as e:
                        print(f"[Historical] Error fetching {dtype} for {symbol}: {e}")
                    current_ns += step

        start = time.perf_counter()
        hist_rows = sorted(hist_rows, key=lambda r: r[TIMESTAMP_INDEX])
        elapsed_ms = (time.perf_counter() - start) * 1000
        print(f"[Historical] Sorted {len(hist_rows)} rows in {elapsed_ms:.2f} ms")

        async with self._lock:
            first_ts = self._first_live_ts
            filtered = [r for r in hist_rows if r[TIMESTAMP_INDEX] < first_ts]
            self.all_rows = filtered + self.all_rows
            self._historical_downloaded = True
            print(f"[Historical] Inserted {len(filtered)} historical rows before live data")

    async def _process_msg(self, msg):
        try:
            records = json.loads(msg)
            if not isinstance(records, list):
                records = [records]

            new_rows = []
            for rec in records:
                if self._first_live_ts is None:
                    ts_raw = rec.get("sip_timestamp") or rec.get("t")
                    if ts_raw is None:
                        continue
                    ts = pd.to_datetime(ts_raw, unit="ns" if len(str(ts_raw)) > 13 else "ms", utc=True)
                    self._first_live_ts = ts

                base = build_live_row(rec)
                new_rows.append(base)

            async with self._lock:
                for row in new_rows:
                    if not row:
                        continue
                    ts = row[TIMESTAMP_INDEX]
                    if not self.all_rows or ts >= self.all_rows[-1][TIMESTAMP_INDEX]:
                        self.all_rows.append(row)
                    else:
                        latest_ts = self.all_rows[-1][TIMESTAMP_INDEX]
                        if (latest_ts - ts).total_seconds() <= OUT_OF_ORDER_LOOKBACK_IN_SECONDS:
                            insert_window = OUT_OF_ORDER_LOOKBACK_COUNT
                            search_start = max(0, len(self.all_rows) - insert_window)
                            insert_index = None

                            for i in range(len(self.all_rows) - 1, search_start - 1, -1):
                                if self.all_rows[i][TIMESTAMP_INDEX] <= ts:
                                    insert_index = i + 1
                                    break

                            if insert_index is None:
                                insert_index = search_start
                            self.all_rows.insert(insert_index, row)
                        else:
                            print(f"[Out of Order] Skipping row with timestamp {ts} (last: {self.all_rows[-1][TIMESTAMP_INDEX]})")

                if len(self.all_rows) % 3000 == 0:
                    print(f"[{pd.Timestamp.utcnow().strftime('%H:%M:%S')}] Captured {len(self.all_rows)} market data lines")

        except Exception as e:
            print(f"[Processing Error] {e}")
            import traceback
            traceback.print_exc()

    async def save(self):
        if not self.output_file:
            print("[Save] No output file specified, skipping save.")
            return
        try:
            truncated_df, latest_df = await self.get_frame()
            print("Saving data...")
            parquet_path = self.output_file.with_suffix(".parquet")
            truncated_df.to_parquet(parquet_path, index=False)
            print(f"[Saved] parquet")
            print(f"Saving as .csv")
            truncated_df.to_csv(self.output_file, index=False)
            print(f"[Saved] {len(self._big_df)} records to {self.output_file}")
        except Exception as e:
            print(f"[Save Error] {e}")

    def stop(self):
        print("[Stop] Stop requested")
        self._stop = True
        self._do_fetch_historical_data = False

    def initialize(self):
        print(f"Allocating BIG DF")
        self._big_df = allocate_df(TOTAL_ROWS)
        self._filled_rows = 0

    def start(self):
        self._stop = False
        self._live_data_task = asyncio.create_task(self._run_ws())
        self._background_task = asyncio.create_task(self._perform_background_work())

    async def check_graceful_close(self):
        print(f"Checking background task status...")
        while True:
            if self._background_task:
                if self._background_task.done():
                    break
                else:
                    print("[Check Graceful Close] Background task still running...")
                    await asyncio.sleep(1)
            else:
                print(f"[Check Graceful Close] No background task to monitor")
                break
        print("[Graceful Close] Checking live data task status...")
        while True:
            if self._live_data_task:
                if self._live_data_task.done():
                    break
                else:
                    print("[Check Graceful Close] Live data task still running...")
                    await asyncio.sleep(1)
            else:
                print(f"[Check Graceful Close] No live data task to monitor")
                break
        print(f"[Graceful Close] All tasks completed.")

    async def get_frame(self):
        if not self._historical_downloaded:
            return None, None

        start = time.perf_counter()
        df_filled_view = self._big_df.iloc[:self._filled_rows]
        length = len(df_filled_view)
        copy_ms = (time.perf_counter() - start) * 1000
        start = time.perf_counter()
        df_latest = await self.get_most_recent_rows()
        latest_ms = (time.perf_counter() - start) * 1000

        print(f"get_frame: zero-copy view of {length} rows in {copy_ms:.2f} ms; {len(df_latest)} latest rows copied in {latest_ms:.2f} ms")

        return df_filled_view, df_latest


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
        # tickers = [
        #         "NVDA", "MSFT", "AAPL", "AMZN", "META", "AVGO", "GOOGL", "TSLA", "GOOG",
        #         "BRK B", "JPM", "V", "LLY", "NFLX", "XOM", "MA", "COST", "WMT", "ORCL",
        #         "JNJ", "PG", "HD", "ABBV", "PLTR", "BAC", "CVX", "PM", "GE", "CSCO",
        #         "KO", "IBM", "WFC", "UNH", "AMD", "CRM", "LIN", "DIS", "GS", "ABT",
        #     ]

        capture = PolygonDataStreamer(
            api_key="eF7CD5HgjMk8ONb5LCW7ysnpa9htPkIA",
            tickers=tickers,
            output_file="live_data.csv"
        )

        async def periodic_save(capture):
            stop_event = asyncio.Event()

            def handle_signal(*_):
                print("[Signal] Received termination signal, stopping periodic save.")
                stop_event.set()
                asyncio.create_task(capture.graceful_shutdown())

            signal.signal(signal.SIGINT, handle_signal)
            signal.signal(signal.SIGTERM, handle_signal)

            while not stop_event.is_set():
                now = datetime.now()
                cutoff = now.replace(hour=22, minute=0, second=3, microsecond=0)

                if now >= cutoff:
                    print("[Time] Reached 22:00:03 local time. Initiating shutdown.")
                    stop_event.set()
                    await capture.graceful_shutdown()
                    break

                try:
                    # Sleep until either signal or timeout (50s)
                    await asyncio.wait_for(stop_event.wait(), timeout=50)
                except asyncio.TimeoutError:
                    await capture.get_frame()

        capture.initialize()
        capture.start()
        await asyncio.gather(
            periodic_save(capture)
        )
        await capture.save()

    asyncio.run(main())
