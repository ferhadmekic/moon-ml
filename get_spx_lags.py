import pandas as pd
import numpy as np
from datetime import datetime, timedelta, time
import pytz
import glob
from tqdm import tqdm

min_time = time(9, 30, 1) ### time(15, 0, 0) ### time(15, 49, 0)
max_time = time(15, 59, 59)
drop_incomplete_dates = False
lags_spx = [600] + [i for i in range(120, 0, -1)]
lags_snp = [600, 300, 240, 180, 120, 60, 30, 20, 10, 5, 2, 1]
do_spx = True
do_snp = False

def fill_missing_seconds_old(df, index_cols = [], date_col = 'date', timestamp_col = 'timestamp', fillna_cols = [], ffill_cols = []):
    assert date_col in df.columns and timestamp_col in df.columns
    result = []
    if ffill_cols is None or len(ffill_cols) == 0:
        ffill_cols = [c for c in df.columns if c not in index_cols + fillna_cols + [date_col, timestamp_col]]
    if len(ffill_cols) == 0 and len(fillna_cols) == 0:
        return df
    eastern = pytz.timezone('US/Eastern')
    for date, group in df.groupby(date_col):
        min_sec = eastern.localize(datetime.combine(date, time(9, 30, 1))) ### group[timestamp_col].min()
        max_sec = eastern.localize(datetime.combine(date, time(15, 59, 59))) ### group[timestamp_col].max()
        full_seconds = pd.DataFrame({timestamp_col: pd.date_range(start=min_sec, end=max_sec, freq='s')})
        full_group = full_seconds.merge(group, on=timestamp_col, how='left')
        full_group[date_col] = date
        if len(fillna_cols) > 0:
            full_group[fillna_cols] = full_group[fillna_cols].fillna(0.0)
        if len(ffill_cols) > 0:
            full_group[ffill_cols] = full_group[ffill_cols].ffill()
        result.append(full_group)
    return pd.concat(result).reset_index(drop=True)

def fill_missing_seconds(df, min_time, max_time,
                         date_col = 'date', timestamp_col = 'timestamp',
                         groupby_cols = [], fillna_cols = [], ffill_cols = []):
    assert date_col in df.columns and timestamp_col in df.columns
    for col in groupby_cols:
        assert col in df.columns
    result = []
    if ffill_cols is None or len(ffill_cols) == 0:
        ffill_cols = [c for c in df.columns if c not in groupby_cols + fillna_cols + [date_col, timestamp_col]]
    if len(ffill_cols) == 0 and len(fillna_cols) == 0:
        return df
    eastern = pytz.timezone('US/Eastern')
    for gbcols, group in df.groupby([date_col] + groupby_cols): ### tqdm
        date = gbcols[0]
        min_sec = eastern.localize(datetime.combine(date, min_time)) ### group[timestamp_col].min()
        max_sec = eastern.localize(datetime.combine(date, max_time)) ### group[timestamp_col].max()
        full_seconds = pd.DataFrame({timestamp_col: pd.date_range(start=min_sec, end=max_sec, freq='s')})
        full_group = full_seconds.merge(group, on=timestamp_col, how='left')
        full_group[date_col] = date
        if len(groupby_cols) > 0:
            for (col_idx, col) in enumerate(groupby_cols):
                full_group[col] = gbcols[col_idx + 1]
        if len(fillna_cols) > 0:
            full_group[fillna_cols] = full_group[fillna_cols].fillna(0.0)
        if len(ffill_cols) > 0:
            full_group[ffill_cols] = full_group[ffill_cols].ffill()
###        print(full_group)
        result.append(full_group)
    return pd.concat(result).reset_index(drop=True)

if do_spx:
    all_spx = []
    for f in tqdm(sorted(glob.glob('polygon_historical_data_spx_1s/*'))):
        df = pd.read_parquet(f, columns = ['timestamp', 'close']).rename(columns = {'close': 'spx_close'})
        df['timestamp'] = pd.to_datetime(df['timestamp'] * 1e6, utc = True)
        df['timestamp'] = df['timestamp'].dt.tz_convert('US/Eastern')
        df['date'] = df['timestamp'].dt.date
        df = df[df['timestamp'].dt.time.between(min_time, max_time)].reset_index(drop = True)
        all_spx.append(df)
    
    df = pd.concat(all_spx).reset_index(drop = True)
    del all_spx

    if drop_incomplete_dates:
        ### Some dates are incomplete. For instance, SPX reporting only started in Polygon on 2023-02-14, and on this date, we have data beginning at 13:22:33.
        ### Since this is not enough to accurately regress weights, we could ignore this date.
        ### For the purposes of getting the price 10 mins before auction, this is not a problem (it will be set to NaN by fill_missing_seconds() if we don't have any data before 15:50)
        ### So this flag is disabled by default
        start_dates = df.groupby('date')['timestamp'].min().reset_index()
        drop_dates_start_late = list(start_dates.loc[(start_dates['timestamp'].dt.hour > 9), 'date'].values)
        end_dates = df.groupby('date')['timestamp'].max().reset_index()
        drop_dates_end_early = list(end_dates.loc[end_dates['timestamp'].dt.hour < 16, 'date'].values)
        drop_dates = drop_dates_start_late + drop_dates_end_early
        df = df[~df['date'].isin(drop_dates)].reset_index(drop = True)
    
    df = fill_missing_seconds(df, min_time = min_time, max_time = max_time, date_col = 'date', timestamp_col = 'timestamp', groupby_cols = [], ffill_cols = ['spx_close'])
    df['seconds_to_close'] = 16 * 3600 - (df['timestamp'].dt.hour * 3600 + df['timestamp'].dt.minute * 60 + df['timestamp'].dt.second)
    df = df[df['seconds_to_close'].isin(lags_spx)].reset_index(drop = True)
    assert df.isna().sum().max() == 0
    df.to_parquet('spx_close_all_lags.pkt', index = False)

if do_snp:
    all_snp = []
    for f in tqdm(sorted(glob.glob('polygon_historical_aggs_snp/snp_aggs_*'))):
        df = pd.read_parquet(f, columns = ['timestamp', 'ticker', 'close'])
        df['timestamp'] = pd.to_datetime(df['timestamp'] * 1e6, utc = True)
        df['timestamp'] = df['timestamp'].dt.tz_convert('US/Eastern')
        df['date'] = df['timestamp'].dt.date
        df = df[df['timestamp'].dt.time.between(min_time, max_time)].reset_index(drop = True)
        if len(df) == 0:
            continue
        df = fill_missing_seconds(df, min_time = min_time, max_time = max_time, date_col = 'date', timestamp_col = 'timestamp', groupby_cols = ['ticker'], ffill_cols = ['close'])
        df['seconds_to_close'] = 16 * 3600 - (df['timestamp'].dt.hour * 3600 + df['timestamp'].dt.minute * 60 + df['timestamp'].dt.second)
        df = df[df['seconds_to_close'].isin(lags_snp)].reset_index(drop = True)
        if df.isna().sum().max() > 0:
            print(df.isna().sum())
            df.to_parquet('lag_tmp.pkt')
            assert False
        all_snp.append(df)
    
    df = pd.concat(all_snp).reset_index(drop = True)
    del all_snp
    df.to_parquet('snp_close_lags.pkt', index = False)

