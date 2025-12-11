import pandas as pd
import pytz
from datetime import datetime, timedelta
from polygon import RESTClient

def download_hist_10min(api_key, symbols):
    rest = RESTClient(api_key)

    end_dt = datetime.now(pytz.UTC)
    start_dt = end_dt - timedelta(minutes=3)
    print(f"[Download started at] {start_dt.isoformat()}")

    start_ns = int(start_dt.timestamp() * 1e9)
    end_ns = int(end_dt.timestamp() * 1e9)
    step = int(1.1 * 60 * 60 * 1e9)  # 1.1 hours in nanoseconds

    all_rows = []

    for symbol in symbols:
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
                        all_rows.append(rec)

                except Exception as e:
                    print(f"[{dtype}] Error fetching data for {symbol}: {e}")
                current_ns += step

    df = pd.DataFrame(all_rows)
    df = df.sort_values("timestamp").reset_index(drop=True)
    df.to_csv("historical.csv", index=False)
    print(f"[Saved] {len(df)} rows to historical.csv")

if __name__ == "__main__":
    API_KEY = "eF7CD5HgjMk8ONb5LCW7ysnpa9htPkIA"  # Replace with your real key
    #SYMBOLS = ["AAPL", "MSFT", "GOOGL", "NVDA", "JPM", "XOM"]  # Add more tickers as needed
    SYMBOLS = [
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
    download_hist_10min(API_KEY, SYMBOLS)