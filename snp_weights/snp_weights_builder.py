import os
import datetime as dt
from polygon import RESTClient
import pandas as pd

from download_polygon_historical import download_data_for_date
from spx_index_components import SPIndexComposition
from spx_weights_calculator import compute_weights_for_day, load_daily_aggregates_live, get_trading_days, conf

START_DATE = "2025-07-14"
END_DATE = "2025-07-17"

def output_exists_for_date(date_str):
    out_date = date_str.replace("-", "_")
    path = os.path.join(conf.outfolder, f"snp_weights_{out_date}.csv")
    return os.path.exists(path)

def process_day(date_str, client, spx_builder):
    if output_exists_for_date(date_str):
        print(f"⏭️ Skipping {date_str} — output already exists.")
        return

    trading_days = get_trading_days("2000-01-01", date_str)
    if date_str not in trading_days:
        print(f"⚠️ {date_str} is not a trading day. Skipping.")
        return

    idx = trading_days.index(date_str)
    if idx == 0:
        print(f"⚠️ No previous trading day for {date_str}. Skipping.")
        return
    prev_date = trading_days[idx - 1]

    try:
        print(f"\n📅 Processing {date_str} (prev: {prev_date})")

        download_data_for_date(date_str)

        tickers = spx_builder.get_composition(dt.datetime.strptime(date_str, "%Y-%m-%d").date())
        daily_agg_df = load_daily_aggregates_live(tickers, prev_date, client)
        daily_agg_df["date"] = pd.to_datetime(daily_agg_df["date"]).dt.date

        snp_df = compute_weights_for_day(date_str, prev_date, client, spx_builder, daily_agg_df)

        out_date = date_str.replace("-", "_")
        out_path = os.path.join(conf.outfolder, f"snp_weights_{out_date}.csv")
        snp_df.to_csv(out_path, index=False)
        print(f"✅ Output saved: {out_path}")

    except Exception as e:
        print(f"❌ Error processing {date_str}: {e}")

def main():
    client = RESTClient(conf.api_key)
    spx_builder = SPIndexComposition()

    all_days = get_trading_days(START_DATE, END_DATE)
    print(f"\n🚀 Processing {len(all_days)} trading days between {START_DATE} and {END_DATE}\n")

    for date_str in all_days:
        process_day(date_str, client, spx_builder)

if __name__ == "__main__":
    main()