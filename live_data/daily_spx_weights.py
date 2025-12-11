import requests
import pandas as pd
import io
import yfinance as yf
import os
import re
from datetime import datetime


# compare files: meld old.csv new.csv

EXCLUDE_CASH = True
FILTER_ABOVE = 0.001
EXTRA_ETFS = [
    {"Symbol": "VOO", "Weight": 0, "Exchange": "NASDAQ"},
    {"Symbol": "SSO", "Weight": 0, "Exchange": "NASDAQ"},
    {"Symbol": "SPXL", "Weight": 0, "Exchange": "NASDAQ"},
    {"Symbol": "QQQ", "Weight": 0, "Exchange": "NASDAQ"},
]


def fetch_exchange(ticker):
    try:
        info = yf.Ticker(ticker).info
        exchange = info.get("exchange", "").upper()
        if exchange in ["NAS", "NMS"]:
            return "NASDAQ"
        elif exchange == "NYQ":
            return "NYSE"
        return exchange
    except Exception:
        return ""

def is_valid_ticker(ticker):
    return isinstance(ticker, str) and ticker.strip() and ticker.strip() != "-"

def load_latest_exchange_cache(folder):
    # Find all spx_weights_yyyymmdd.csv files
    pattern = re.compile(r"spx_weights_(\d{8})\.csv")
    files = [(f, pattern.search(f)) for f in os.listdir(folder)]
    dated_files = [(f, m.group(1)) for f, m in files if m]

    if not dated_files:
        return {}

    # Sort by date descending
    latest_file = sorted(dated_files, key=lambda x: x[1], reverse=True)[0][0]
    path = os.path.join(folder, latest_file)

    try:
        df_prev = pd.read_csv(path)
        return dict(zip(df_prev["Symbol"], df_prev["Exchange"]))
    except Exception as e:
        print(f"⚠️ Failed to load previous file {path}: {e}")
        return {}

def run_safety_checks(df_new, previous_file_path):
    try:
        df_old = pd.read_csv(previous_file_path)
    except Exception as e:
        raise ValueError(f"Could not load previous file '{previous_file_path}': {e}")

    new_weights = dict(zip(df_new["Symbol"], df_new["Weight"]))
    old_weights = dict(zip(df_old["Symbol"], df_old["Weight"]))
    all_symbols = set(new_weights) | set(old_weights)
    new_only = set(new_weights) - set(old_weights)
    old_only = set(old_weights) - set(new_weights)
    common = set(new_weights) & set(old_weights)

    # 1. Check total weight
    total_weight = sum(new_weights.values())
    print(f"Total weight of new weights: {total_weight:.5f}")
    if not (0.68 <= total_weight <= 1.03):
        raise ValueError(f"Total weight {total_weight:.4f} is outside acceptable range (0.68–1.03).")

    # 2a. Weight sum of newly added tickers
    new_add_weight = sum(new_weights[sym] for sym in new_only)
    if new_add_weight > 0.1:
        raise ValueError(f"Weight sum of new tickers ({new_add_weight:.4f}) exceeds limit of 0.1.")

    # 2b. Weight sum of removed tickers
    removed_weight = sum(old_weights[sym] for sym in old_only)
    if removed_weight > 0.1:
        raise ValueError(f"Weight sum of removed tickers ({removed_weight:.4f}) exceeds limit of 0.1.")

    # 2c. Compare common tickers
    for sym in common:
        old_w, new_w = old_weights[sym], new_weights[sym]
        abs_diff = abs(new_w - old_w)
        threshold = max(0.01, 0.28 * old_w)
        if abs_diff > threshold:
            raise ValueError(f"Ticker {sym}: weight changed from {old_w:.5f} to {new_w:.5f} (Δ={abs_diff:.5f}) exceeds threshold {threshold:.5f}.")

    # 3. Ensure no negative weights
    negatives = [sym for sym, w in new_weights.items() if w < 0]
    if negatives:
        raise ValueError(f"❌ Negative weights found for tickers: {negatives}")

    print("✅ Safety checks passed.")

def build_daily_weights():
    # Output directory
    output_dir = "../static_data/spx_weights"
    os.makedirs(output_dir, exist_ok=True)

    # Today's filename
    today_str = datetime.today().strftime("%Y%m%d")
    output_file = os.path.join(output_dir, f"spx_weights_{today_str}.csv")
    if os.path.exists(output_file):
        print(f"File {output_file} already exists. Skipping download.")
        return

    # Load exchange cache from previous file
    exchange_cache = load_latest_exchange_cache(output_dir)

    # Download SPY holdings Excel file
    url = "https://www.ssga.com/library-content/products/fund-data/etfs/us/holdings-daily-us-en-spy.xlsx"
    resp = requests.get(url)
    resp.raise_for_status()

    # Load and clean DataFrame
    df_raw = pd.read_excel(io.BytesIO(resp.content), skiprows=4)
    df_raw.columns = df_raw.columns.str.strip()

    if "Ticker" not in df_raw.columns or "Weight" not in df_raw.columns:
        raise ValueError("Expected 'Ticker' and 'Weight' columns not found.")

    df = df_raw[["Ticker", "Weight"]].copy()
    #df = df[df["Ticker"].apply(is_valid_ticker)].dropna(subset=["Ticker"])
    df.columns = ["Symbol", "Weight"]
    df["Weight"] = (df["Weight"] / 100).round(5)
    df = df[df["Weight"] > FILTER_ABOVE]

    # Handle BRK.B → BRK B display override
    display_override = {"BRK.B": "BRK B", "-": "__CASH"}
    reverse_map = {v: k for k, v in display_override.items()}
    df["Symbol"] = df["Symbol"].replace(display_override)

    # Build full symbol list including SPY
    all_symbols = ["SPY"] + df["Symbol"].unique().tolist()

    # Lookup exchanges using cache first, then yfinance
    exchange_map = {}
    for sym in all_symbols:
        if sym == "__CASH":
            exchange_map[sym] = "CASH"
            continue
        raw_symbol = reverse_map.get(sym, sym)
        if sym == "SPY":
            exchange_map[sym] = "NASDAQ"
        elif sym == "BRK B":
            exchange_map[sym] = "NYSE"
        elif sym in exchange_cache:
            exchange_map[sym] = exchange_cache[sym]
        else:
            fetched = fetch_exchange(raw_symbol)
            exchange_map[sym] = fetched or ""

    # Build final output rows
    final_rows = [{"Symbol": "SPY", "Weight": 0.0000, "Exchange": exchange_map["SPY"]}]
    for _, row in df.iterrows():
        final_rows.append({
            "Symbol": row["Symbol"],
            "Weight": row["Weight"],
            "Exchange": exchange_map.get(row["Symbol"], "")
        })

    final_df = pd.DataFrame(final_rows)
    final_df = pd.concat([final_df, pd.DataFrame(EXTRA_ETFS)], ignore_index=True)

    # exclude __CASH row if it exists
    if EXCLUDE_CASH and "__CASH" in final_df["Symbol"].values:
        final_df = final_df[final_df["Symbol"] != "__CASH"]

    # Run safety checks before saving
    previous_file_path = os.path.join(output_dir, sorted(os.listdir(output_dir))[-1])
    run_safety_checks(final_df, previous_file_path)

    final_df.to_csv(output_file, index=False)
    print(f"✅ File saved to {output_file}")


if __name__ == "__main__":
    build_daily_weights()