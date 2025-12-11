import argparse, ast, os, glob
import bisect
import pandas as pd
import numpy as np
import datetime as dt
from polygon import RESTClient
from tqdm import tqdm
from scipy.optimize import minimize
from cvxopt import matrix, solvers
import exchange_calendars as mcal
import pandas.api.types as ptypes

from spx_index_components import SPIndexComposition


class conf:
    get_listing_exchange = True
    target_date = '2025-06-26'
    snp_data_folder = "../../data/fcb_ml_data/polygon_historical_aggs_snp_2"
    spx_data_folder = "../../data/fcb_ml_data/polygon_historical_data_spx_1s_2"
    snp_daily_aggs_data_folder = "../../data/fcb_ml_data/polygon_historical_daily_aggs_snp"
    outfolder = '../../data/fcb_ml_data/snp_weights_2'
    lag = 600
    subsample_every_n = 7
    prev_days = 5
    init_approx_col = 'weight_market_cap'
    use_methods = ['slsqp', 'l-bfgs-b', 'cvxopt']
    api_key = 'eF7CD5HgjMk8ONb5LCW7ysnpa9htPkIA'

os.makedirs(conf.snp_data_folder, exist_ok=True)
os.makedirs(conf.outfolder, exist_ok=True)
os.makedirs(conf.spx_data_folder, exist_ok=True)

def get_previous_files(folder, pattern, target_filename, n=2):
    files = sorted(glob.glob(os.path.join(folder, pattern)))
    idx = bisect.bisect_left(files, os.path.join(folder, target_filename))
    return files[max(0, idx - n):idx]

def get_trading_days(start, end):
    calendar = mcal.get_calendar("NYSE")
    schedule = calendar.schedule.loc[start:end]
    return [d.strftime("%Y-%m-%d") for d in schedule.index]

def load_daily_aggregates_live(tickers, date, client):
    results = []
    for ticker in tqdm(tickers, desc=f"📈 Downloading daily closes for {date}"):
        try:
            agg = client.get_daily_open_close_agg(ticker, date, adjusted=True)
            results.append({"ticker": ticker, "date": date, "close": agg.close})
        except Exception as e:
            if "NOT_FOUND" not in str(e):
                print(f"⚠️ Failed for {ticker}: {e}")
    return pd.DataFrame(results)

def compute_weights_for_day(date, prev_date, client, spx_builder, daily_agg_df):
    components = spx_builder.get_composition(dt.datetime.strptime(date, "%Y-%m-%d").date())
    snp_df = pd.DataFrame(components, columns=["Symbol"])
    snp_df["date"] = date

    ticker_details = {}
    listing_map = {}
    for ticker in tqdm(snp_df["Symbol"], desc=f"Fetching market cap info for {date}"):
        try:
            details = client.get_ticker_details(ticker, date=date)
            if details and details.weighted_shares_outstanding is not None:
                ticker_details[ticker] = details
                listing_map[ticker] = details.primary_exchange
        except Exception as e:
            if "NOT_FOUND" in str(e):
                continue
            print(f"\u26a0\ufe0f Error fetching {ticker}: {e}")

    snp_df["listed"] = snp_df["Symbol"].map(listing_map)

    prices = daily_agg_df[daily_agg_df["date"] == dt.datetime.strptime(prev_date, "%Y-%m-%d").date()]
    price_map = prices.set_index("ticker")["close"].to_dict()

    valid_symbols = []
    market_caps = []
    closes = []

    for ticker in snp_df["Symbol"]:
        details = ticker_details.get(ticker)
        if not details or details.weighted_shares_outstanding is None:
            continue
        price = price_map.get(ticker)
        if price is None:
            continue
        market_caps.append(price * details.weighted_shares_outstanding)
        closes.append(price)
        valid_symbols.append(ticker)

    snp_df = snp_df[snp_df["Symbol"].isin(valid_symbols)].copy()
    snp_df["market_cap"] = market_caps
    snp_df["close"] = closes
    snp_df["weight_market_cap"] = snp_df["market_cap"] / np.nansum(market_caps)

    tickers = snp_df["Symbol"].tolist()
    target_snp_file = f"snp_aggs_{date}.pkt"
    target_spx_file = f"I_SPX_aggs_{date}.pkt"

    snp_files = get_previous_files(conf.snp_data_folder, "snp_aggs_*.pkt", target_snp_file, n=conf.prev_days)
    snp_files.append(os.path.join(conf.snp_data_folder, target_snp_file))  # include target day

    spx_files = get_previous_files(conf.spx_data_folder, "I_SPX_aggs_*.pkt", target_spx_file, n=conf.prev_days)
    spx_files.append(os.path.join(conf.spx_data_folder, target_spx_file))

    print(f"📂 Using SNP files: {snp_files}")
    print(f"📂 Using SPX files: {spx_files}")
    print(f"📂 SNP files: {snp_files}, SPX files: {spx_files}")
    if not snp_files or not spx_files:
        print(f"\u26a0\ufe0f Missing data files for {date}. Skipping regression.")
        return snp_df

    df_snp_list = []
    for f in snp_files:
        df = pd.read_parquet(f)
        df['timestamp'] = pd.to_datetime(df['timestamp'] * 1000000, utc=True)
        df_snp_list.append(df)
    df_snp = pd.concat(df_snp_list)
    print(f"📅 Timestamp range df_snp: {df_snp.index.min()} to {df_snp.index.max()}")

    df_spx_list = []
    for f in spx_files:
        df = pd.read_parquet(f)
        if not ptypes.is_datetime64_any_dtype(df['timestamp']):
            df['timestamp'] = pd.to_datetime(df['timestamp'] * 1_000_000, utc=True)
        df_spx_list.append(df)
    df_spx = pd.concat(df_spx_list)
    print(f"📅 Timestamp range df_spx: {df_spx.index.min()} to {df_spx.index.max()}")

    if not ptypes.is_datetime64_any_dtype(df_snp['timestamp']):
        df_snp['timestamp'] = pd.to_datetime(df_snp['timestamp'] * 1_000_000, utc=True)
    if not ptypes.is_datetime64_any_dtype(df_spx['timestamp']):
        df_spx['timestamp'] = pd.to_datetime(df_spx['timestamp'] * 1_000_000, utc=True)

    cutoff_time = pd.to_datetime(f"{date} 19:58:00+00:00")
    target_day = dt.datetime.strptime(date, "%Y-%m-%d").date()
    df_snp = df_snp[
        (df_snp['timestamp'].dt.date != target_day) |
        (df_snp['timestamp'] <= cutoff_time)
        ]
    df_spx = df_spx[
        (df_spx['timestamp'].dt.date != target_day) |
        (df_spx['timestamp'] <= cutoff_time)
        ]
    print(f"✅ Rows remaining in df_snp after cutoff: {len(df_snp):,}")
    print(f"✅ Rows remaining in df_spx after cutoff: {len(df_spx):,}")

    df_snp_p = df_snp.pivot_table(index='timestamp', columns='ticker', values='close', aggfunc='first')
    print(f"🟢 After pivot: {df_snp_p.shape[0]:,} timestamps, {df_snp_p.shape[1]:,} tickers")
    print(f"📅 Date range in df_snp_p: {df_snp_p.index.min()} to {df_snp_p.index.max()}")

    df_snp_p = df_snp_p.fillna(0.0).reset_index()
    print(f"🟢 After fillna(0.0) + reset_index: {df_snp_p.shape}")

    df_snp_p = df_snp_p.merge(df_spx[['timestamp', 'close']], on='timestamp', how='left').rename(columns={'close': 'SPX'})
    print(f"🟢 After merge with SPX: {df_snp_p.shape}")
    print(f"❓ Null SPX values: {df_snp_p['SPX'].isna().sum():,}")

    df_snp_p.dropna(subset=['SPX'], inplace=True)
    print(f"🟢 After dropping NaNs in SPX: {df_snp_p.shape}")

    df_snp_p.set_index('timestamp', inplace=True)
    print(f"🟢 After setting timestamp as index: {df_snp_p.shape}")

    df_snp_p = df_snp_p.replace(0.0, np.nan)
    print(f"❓ Null values before ffill: {df_snp_p.isna().sum().sum():,}")
    df_snp_p = df_snp_p.ffill()
    print(f"❓ Null values after ffill: {df_snp_p.isna().sum().sum():,}")
    df_snp_p = df_snp_p.dropna()
    print(f"✅ Final shape after dropna: {df_snp_p.shape}")
    print(f"📅 Final timestamp range: {df_snp_p.index.min()} to {df_snp_p.index.max()}")

    snp_cols = [c for c in df_snp_p.columns if c != 'SPX']
    X = df_snp_p[snp_cols].pct_change(conf.lag).dropna()
    y = df_snp_p['SPX'].pct_change(conf.lag).dropna()

    snp_cols = [t for t in snp_cols if t in snp_df['Symbol'].values]
    if len(snp_cols) == 0:
        print(f"⚠️ No valid tickers with initial weights found for {date}. Skipping regression.")
        return snp_df

    X = X.iloc[::conf.subsample_every_n].copy()
    y = y.iloc[::conf.subsample_every_n].copy()
    print(f"Lengths: X: {len(X)}, y: {len(y)}")

    # Filter X to only include tickers that are in snp_df['Symbol']
    valid_symbols = set(snp_df['Symbol'])
    X = X[[col for col in X.columns if col in valid_symbols]].copy()
    print(f"✅ After filtering, X has {X.shape[1]} columns (tickers in snp_df)")

    x0 = np.array([float(snp_df.loc[snp_df['Symbol'] == t, conf.init_approx_col].values[0]) for t in snp_cols])
    n_features = X.shape[1]

    def objective(w): return np.sum((X @ w - y) ** 2)
    constraints = {'type': 'eq', 'fun': lambda w: np.sum(w) - 1}
    bounds = [(0, None) for _ in range(n_features)]

    for method in conf.use_methods:
        if method in ["slsqp", "l-bfgs-b"]:
            result = minimize(objective, x0, method=method, bounds=bounds, constraints=constraints)
            snp_df[f"weight_reg_{method}"] = [result.x[snp_cols.index(t)] if t in snp_cols else None for t in snp_df['Symbol']]
        elif method == "cvxopt":
            Q = 2 * X.values.T @ X.values
            c = 2 * X.values.T @ y.values
            G = -np.eye(n_features)
            h = np.zeros(n_features)
            A = np.ones((1, n_features))
            b = np.array([1.0])
            sol = solvers.qp(matrix(Q), matrix(-c), matrix(G), matrix(h), matrix(A), matrix(b))
            weights = np.array(sol['x']).ravel()
            snp_df[f"weight_reg_{method}"] = [weights[snp_cols.index(t)] if t in snp_cols else None for t in snp_df['Symbol']]

    # SPX components summary file
    out_date_fmt = date.replace('-', '')
    weight_cols = [f'weight_reg_{m}' for m in conf.use_methods]

    snp_df['Weight'] = snp_df[weight_cols].mean(axis=1)
    snp_df['Weight'] = snp_df['Weight'].round(4)
    exchange_map = {'XNYS': 'NYSE', 'XNAS': 'NASDAQ'}
    snp_df['Exchange'] = snp_df['listed'].map(exchange_map).fillna(snp_df['listed'])

    components_df = snp_df[['Symbol', 'Weight', 'Exchange']]
    components_df = components_df.sort_values(by='Weight', ascending=False)
    out_path_components = f"{conf.outfolder}/spx_components_{out_date_fmt}.csv"
    components_df.to_csv(out_path_components, index=False)
    print(f"📄 SPX components summary written to {out_path_components}")

    return snp_df

def main():
    target_date = conf.target_date
    all_days = get_trading_days("2000-01-01", target_date)
    if target_date not in all_days:
        print(f"\u26a0\ufe0f Target date {target_date} is not a valid trading day.")
        return

    idx = all_days.index(target_date)
    if idx == 0:
        print(f"\u26a0\ufe0f No previous trading day available for {target_date}.")
        return
    prev_date = all_days[idx - 1]

    client = RESTClient(conf.api_key)
    spx_builder = SPIndexComposition()
    tickers = spx_builder.get_composition(dt.datetime.strptime(target_date, "%Y-%m-%d").date())
    daily_agg_df = load_daily_aggregates_live(tickers, prev_date, client)
    daily_agg_df["date"] = pd.to_datetime(daily_agg_df["date"]).dt.date
    snp_df = compute_weights_for_day(target_date, prev_date, client, spx_builder, daily_agg_df)

    out_date = target_date.replace('-', '_')
    out_path = f"{conf.outfolder}/snp_weights_{out_date}.csv"
    snp_df.to_csv(out_path, index=False)
    print(f"\u2705 Output written to {out_path}")

if __name__ == "__main__":
    main()