import os
import pandas as pd
from polygon import RESTClient
from tqdm import tqdm
import exchange_calendars as mcal

from spx_index_components import SPIndexComposition

STOCK_API_KEY = "eF7CD5HgjMk8ONb5LCW7ysnpa9htPkIA"
INDEX_API_KEY = "qButxKbONLsJ67wdgB3iMJqc6yXOfLaQ"

SNP_DATA_FOLDER = "../../data/fcb_ml_data/polygon_historical_aggs_snp_2"
SPX_DATA_FOLDER = "../../data/fcb_ml_data/polygon_historical_data_spx_1s_2"

TARGET_DATE = "2024-10-28"
PREV_DAYS = 5

ADJUSTED = False  # Polygon adjusted flag

os.makedirs(SNP_DATA_FOLDER, exist_ok=True)
os.makedirs(SPX_DATA_FOLDER, exist_ok=True)

def get_recent_trading_days(target_date_str, prev_days):
    calendar = mcal.get_calendar('NASDAQ')
    target_date = pd.Timestamp(target_date_str)
    schedule = calendar.schedule.loc[:target_date]
    trading_days = schedule.index[-prev_days:]
    return trading_days

def sanitize_ticker(ticker):
    return ticker.replace(":", "_")

def download_aggs(client, ticker, date):
    try:
        aggs = client.list_aggs(
            ticker,
            multiplier=1,
            timespan='second',
            adjusted=ADJUSTED,
            from_=date,
            to=date,
            limit=50000,
            sort='asc'
        )
        df = pd.DataFrame([{k: getattr(row, k) for k in row.__dict__} for row in aggs])
        return df
    except Exception as e:
        print(f"❌ Failed to download {ticker} on {date}: {e}")
        return pd.DataFrame()

def main():
    os.makedirs(SNP_DATA_FOLDER, exist_ok=True)
    os.makedirs(SPX_DATA_FOLDER, exist_ok=True)

    stock_client = RESTClient(STOCK_API_KEY)
    index_client = RESTClient(INDEX_API_KEY)

    composer = SPIndexComposition()
    trading_days = get_recent_trading_days(TARGET_DATE, PREV_DAYS)

    for date in trading_days:
        date_str = date.strftime('%Y-%m-%d')
        print(f"\n📅 Processing {date_str}")

        snp_path = os.path.join(SNP_DATA_FOLDER, f"snp_aggs_{date_str}.pkt")
        spx_path = os.path.join(SPX_DATA_FOLDER, f"{sanitize_ticker('I:SPX')}_aggs_{date_str}.pkt")

        # Check if both files already exist
        if os.path.exists(snp_path) and os.path.exists(spx_path):
            print(f"⏭️ Skipping {date_str} — already downloaded.")
            continue

        tickers = composer.get_composition(date.date())
        daily_data = []

        for ticker in tqdm(tickers, desc=f"Downloading SNP tickers for {date_str}"):
            df = download_aggs(stock_client, ticker, date_str)
            if not df.empty:
                df['ticker'] = ticker
                daily_data.append(df)

        if daily_data and not os.path.exists(snp_path):
            combined = pd.concat(daily_data).reset_index(drop=True)
            combined.to_parquet(snp_path, index=False)
            print(f"✅ Saved SNP data to {snp_path}")
        else:
            print(f"⚠️ No new SNP data or already exists for {date_str}")

        # Download SPX index data
        if not os.path.exists(spx_path):
            spx_df = download_aggs(index_client, "I:SPX", date_str)
            if not spx_df.empty:
                spx_df.to_parquet(spx_path, index=False)
                print(f"✅ Saved SPX data to {spx_path}")
            else:
                print(f"⚠️ No SPX data for {date_str}")
        else:
            print(f"⏭️ SPX file already exists for {date_str}")

def download_data_for_date(date_str):
    os.makedirs(SNP_DATA_FOLDER, exist_ok=True)
    os.makedirs(SPX_DATA_FOLDER, exist_ok=True)

    stock_client = RESTClient(STOCK_API_KEY)
    index_client = RESTClient(INDEX_API_KEY)

    composer = SPIndexComposition()
    tickers = composer.get_composition(pd.Timestamp(date_str).date())

    snp_path = os.path.join(SNP_DATA_FOLDER, f"snp_aggs_{date_str}.pkt")
    spx_path = os.path.join(SPX_DATA_FOLDER, f"{sanitize_ticker('I:SPX')}_aggs_{date_str}.pkt")

    if os.path.exists(snp_path) and os.path.exists(spx_path):
        print(f"⏭️ Skipping download for {date_str} — files already exist.")
        return

    daily_data = []
    for ticker in tqdm(tickers, desc=f"⬇️ Downloading SNP data for {date_str}"):
        df = download_aggs(stock_client, ticker, date_str)
        if not df.empty:
            df['ticker'] = ticker
            daily_data.append(df)

    if daily_data and not os.path.exists(snp_path):
        pd.concat(daily_data).reset_index(drop=True).to_parquet(snp_path, index=False)
        print(f"✅ Saved SNP to {snp_path}")
    elif not daily_data:
        print(f"⚠️ No SNP data collected for {date_str}")

    if not os.path.exists(spx_path):
        spx_df = download_aggs(index_client, "I:SPX", date_str)
        if not spx_df.empty:
            spx_df.to_parquet(spx_path, index=False)
            print(f"✅ Saved SPX to {spx_path}")
        else:
            print(f"⚠️ No SPX data for {date_str}")

if __name__ == "__main__":
    main()