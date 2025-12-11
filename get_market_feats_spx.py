import pandas as pd
import numpy as np
import glob
import gc
import pytz
from datetime import datetime, timedelta, time

class conf:
    tickers = ['SPY', 'I:SPX']
    adjusted = False
    version = 8

def fill_missing_seconds(df):
    result = []
    index_cols = ['date', 'second', 'spy_volume', 'seconds_to_close']
    fillna_cols = [c for c in df.columns if 'volume' in c or '_ret' in c or 'varret' in c or 'volatility' in c]
    ffill_cols = [c for c in df.columns if c not in index_cols + fillna_cols]
    print('fillna_cols = %s, ffill_cols = %s'%(fillna_cols, ffill_cols))
    eastern = pytz.timezone('US/Eastern')
    for date, group in df.groupby('date'):
        min_sec = eastern.localize(datetime.combine(date, time(9, 30, 1))) ### group['second'].min()
        max_sec = eastern.localize(datetime.combine(date, time(15, 59, 59))) ### group['second'].max()
        full_seconds = pd.DataFrame({'second': pd.date_range(start=min_sec, end=max_sec, freq='s')})
        full_group = full_seconds.merge(group, on='second', how='left')
        full_group['date'] = date
        full_group[fillna_cols] = full_group[fillna_cols].fillna(0.0)
        full_group[ffill_cols] = full_group[ffill_cols].ffill()
        result.append(full_group)
    return pd.concat(result).reset_index(drop=True)

def fill_missing_seconds_2(df, min_time, max_time,
                         date_col = 'date', timestamp_col = 'timestamp',
                         groupby_cols = [], fillna_cols = [], ffill_cols = [], copy_columns = []):
    assert date_col in df.columns and timestamp_col in df.columns
    for col in groupby_cols:
        assert col in df.columns
    result = []
    if ffill_cols is None or len(ffill_cols) == 0:
        ffill_cols = [c for c in df.columns if c not in groupby_cols + fillna_cols + copy_columns + [date_col, timestamp_col]]
    if len(ffill_cols) == 0 and len(fillna_cols) == 0:
        return df
    print('fillna_cols = %s, ffill_cols = %s'%(fillna_cols, ffill_cols))
    eastern = pytz.timezone('US/Eastern')
    for gbcols, group in df.groupby([date_col] + groupby_cols):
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
        result.append(full_group)
    return pd.concat(result).reset_index(drop=True)


def compute_returns_and_volatilities(df, prices = ['close'], groupby_cols = 'date', prefix = '',
                                     lag_returns = [1, 5, 10, 30, 60, 120, 300, 600, 3000],
                                     vol_samples = [1, 30]): ### ['ticker', 'date'] ### 'spx_'
    ### Returns:
    new_cols = []
    for price in prices:
        ### Returns:
        if price in ['ref_price', 'cont_book_clr_price', 'auct_interest_clr_price']:
            lag_returns = [1, 10, 30]
            vol_samples = [1]
        else:
            lag_returns = [1, 5, 10, 30, 60, 120, 300, 600, 3000]
            vol_samples = [1, 30]
        for lag in lag_returns:
            shifted = df.groupby(groupby_cols)[price].shift(lag)
            new_cols.append(((df[price] - shifted) / shifted).rename('%s%s_ret_%d'%(prefix, price, lag)).astype('float32'))
        ### Log returns (temporary, for volatilities):
        for vol_sample in vol_samples:
            with np.errstate(divide='ignore'):
                logrets = np.log(df[price] / df.groupby(groupby_cols)[price].shift(vol_sample)).rename('%s%s_logret_%d_'%(prefix, price, vol_sample)).astype('float32')
            logrets[np.isinf(logrets)] = np.nan
            new_cols.append(logrets)
            new_cols.append(logrets.where(logrets >= 0).rename('%s%s_logret_%d_up_'%(prefix, price, vol_sample)).astype('float32'))
            new_cols.append(logrets.where(logrets < 0).rename('%s%s_logret_%d_down_'%(prefix, price, vol_sample)).astype('float32'))
    
    df = df.join(pd.concat(new_cols, axis = 1))
    
    ### Volatilities:
    new_cols = []
    for price in prices:
        if price in ['ref_price', 'cont_book_clr_price', 'auct_interest_clr_price']:
            vol_sample_lags = [(1, 10), (1, 60)]
        else:
            vol_sample_lags = [(1, 10), (1, 60), (1, 600), (30, 3000)]
        for (vol_sample, lag) in vol_sample_lags:
            new_cols.append(df.groupby(groupby_cols)['%s%s_logret_%d_'%(prefix, price, vol_sample)].rolling(window=lag, min_periods=min(lag, 20)).std().reset_index(level=[0,1], drop=True).rename('%s%s_volatility_%d_%d'%(prefix, price, lag, vol_sample)).astype('float32'))
            up_vols = df.groupby(groupby_cols)['%s%s_logret_%d_up_'%(prefix, price, vol_sample)].rolling(window=lag, min_periods=min(lag, 20)).std().reset_index(level=[0,1], drop=True).rename('%s%s_upvolatility_%d_%d'%(prefix, price, lag, vol_sample)).astype('float32')
            new_cols.append(up_vols)
            down_vols = df.groupby(groupby_cols)['%s%s_logret_%d_down_'%(prefix, price, vol_sample)].rolling(window=lag, min_periods=min(lag, 20)).std().reset_index(level=[0,1], drop=True).rename('%s%s_downvolatility_%d_%d'%(prefix, price, lag, vol_sample)).astype('float32')
            new_cols.append(down_vols)
            new_cols.append(pd.Series(np.where(up_vols.isna() & down_vols.notna(), np.inf,
                    np.where(down_vols.isna() & up_vols.notna(), -1.0, ### -1.0 to differentiate between cases where vol_down == NaN versus vol_down == 0
                             down_vols / up_vols))).rename('%s%s_volatility_asymmetry_%d_%d'%(prefix, price, lag, vol_sample)).astype('float32')) ### .replace([-np.inf, np.inf], np.nan)
        
    df.drop([c for c in df.columns if 'logret' in c and c.endswith('_')], axis = 1, inplace = True)
    gc.collect()
    
    df = df.join(pd.concat(new_cols, axis = 1))    
    del new_cols
    del up_vols
    del down_vols
    gc.collect()
    
    return df

def compute_varrets(df, prices = ['close'], groupby_cols = 'date', prefix = '', lag_multipliers = [1.0, 0.5, 2.0]): ### ['ticker', 'date']
###    print('Computing variable lag returns (%s) * Horizon for prices: %s...'%(str(lag_multipliers), str(prices)))
    
    for col in prices:
        for lag_mult in lag_multipliers:
    ###        df['%s%s_varlag_%.1fH'%(prefix, col, lag_mult)] = np.nan
            df['%s%s_varret_%.1fH'%(prefix, col, lag_mult)] = np.full(len(df), np.nan, dtype=np.float32)
          
    for ticker, group in df.groupby(groupby_cols):
        group_idx = group.index
        n_rows = len(group)
        base_shifts = group['seconds_to_close'].values.astype(int)
        idx = np.arange(n_rows)
    
        price_matrix = group[prices].values  # shape: (n_rows, len(prices))
    
        for lag_mult in lag_multipliers:
            shifts = np.round(base_shifts * lag_mult).astype(int)
            past_idx = idx - shifts
            valid_mask = (past_idx >= 0) & (shifts > 0)
            
            var_lags = np.full_like(price_matrix, np.nan, dtype='float32')
            backward_returns = np.full_like(price_matrix, np.nan, dtype='float32')
            
            valid_rows = np.where(valid_mask)[0]
            valid_past_idx = past_idx[valid_mask]
            
            var_lags[valid_rows] = price_matrix[valid_past_idx]
            with np.errstate(divide='ignore', invalid='ignore'):
                backward_returns[valid_rows] = (price_matrix[valid_rows] - var_lags[valid_rows]) / var_lags[valid_rows]
            backward_returns[np.isinf(backward_returns)] = np.nan
            
            for i, col in enumerate(prices):
    ###            df.loc[group_idx, '%s%s_varlag_%.1f'%(prefix, col, lag_mult)] = var_lags[:, i]
                df.loc[group_idx, '%s%s_varret_%.1fH'%(prefix, col, lag_mult)] = backward_returns[:, i]
    return df

dfs = {}
for ticker in conf.tickers:
    ticker_name = ticker.replace('I:', '').lower()
    infolder = 'polygon_historical_aggs_%s_1s_adj%d'%(ticker_name, conf.adjusted) if ticker_name == 'spy' else 'polygon_historical_data_spx_1s'
    print('infolder=', infolder)
    
    df = []
    for f in sorted(glob.glob('%s/%s_aggs*'%(infolder, ticker))):
        df.append(pd.read_parquet(f, columns = ['timestamp', 'close', 'open', 'vwap', 'volume'] if ticker == 'SPY' else  ['timestamp', 'close', 'open']).rename(columns = {'timestamp': 'second'}))
    
    df = pd.concat(df).reset_index(drop = True)
        
    df['second'] = pd.to_datetime(df['second'] * 1000000, utc = True)
    df['second'] = df['second'].dt.tz_convert('US/Eastern')
    df['date'] = df['second'].dt.date
    df['seconds_to_close'] = 16 * 3600 - (df['second'].dt.hour * 3600 + df['second'].dt.minute * 60 + df['second'].dt.second)
    df = df[df['seconds_to_close'] > 0].reset_index(drop = True)
    df = df.sort_values('second').reset_index(drop = True)
    df = df.merge(df.groupby('date')['open'].agg(day_open='first').reset_index(), on='date', how = 'left')
    df['%s_ret_open'%(ticker_name)] = ((df['close'] - df['day_open']) / df['day_open']).astype('float32')
    df.drop(['open', 'day_open'], axis = 1, inplace = True)
    if ticker == 'SPY':
        df.rename(columns = {'close': '%s_close'%(ticker_name), 'vwap': '%s_vwap'%(ticker_name), 'volume': '%s_volume'%(ticker_name)}, inplace = True)
    else:
        df.rename(columns = {'close': '%s_close'%(ticker_name)}, inplace = True)
    df = fill_missing_seconds_2(df, min_time = time(9, 30, 1), max_time = time(15, 59, 59),
                                date_col = 'date', timestamp_col = 'second', groupby_cols = [],
                                fillna_cols = [c for c in df.columns if 'volume' in c or '_ret' in c or 'varret' in c or 'volatility' in c],
                                copy_columns = ['seconds_to_close'], ffill_cols = None)
    df['seconds_to_close'] = 16 * 3600 - (df['second'].dt.hour * 3600 + df['second'].dt.minute * 60 + df['second'].dt.second)
    df.to_parquet('%s_1s_%d.pkt'%(ticker_name, conf.version), index = False)
    ### df = df[df['seconds_to_close'] <= 4000].reset_index(drop = True)
    
    if ticker == 'SPY':
        ret_prices = ['%s_close'%(ticker_name), '%s_vwap'%(ticker_name)]
        df[ret_prices] = df[ret_prices] * 10.0
    else:
        ret_prices = ['%s_close'%(ticker_name)]
    
    df = compute_returns_and_volatilities(df, prices = ret_prices, groupby_cols = 'date', prefix = '')
    
    df = compute_varrets(df, prices = ret_prices, groupby_cols = 'date', prefix = '')
    
    df.to_parquet('%s_1s_market_feats_%d.pkt'%(ticker_name, conf.version), index = False)
    
    dfs[ticker_name] = df

df = dfs['spy']
df = df.merge(dfs['spx'][[c for c in dfs['spx'].columns if c not in ['second']]], on = ['date', 'seconds_to_close'], how = 'left')

ma_start_gaps = 23400 ### 26 * 60
ma_start_arb = 26 * 60 ### 1560 ### 23400
ma_end = 6 * 60 ### 360

assert ma_start_arb <= ma_start_gaps

spx_cols = [c for c in df.columns if c.startswith('spx')]
spy_cols = [c.replace('spx_', 'spy_') for c in spx_cols]
df = pd.concat([df, (df[spx_cols] - df[spy_cols].values).rename(columns = {c: c.replace('spx_', 'arb_') for c in spx_cols})], axis = 1)
df = df[df['seconds_to_close'] < ma_start_gaps].reset_index(drop = True)
df = df.merge(df[df['seconds_to_close'] > ma_end].groupby('date')['arb_close'].mean().rename('arb_close_min54_mean').reset_index(), on = 'date', how = 'left')
df = df.merge(df[df['seconds_to_close'] > ma_end].groupby('date')['arb_close'].std().rename('arb_close_min54_std').reset_index(), on = 'date', how = 'left')
df = df.merge(df[df['seconds_to_close'] > ma_end].groupby('date')['arb_close'].min().rename('arb_close_min54_min').reset_index(), on = 'date', how = 'left')
df = df.merge(df[df['seconds_to_close'] > ma_end].groupby('date')['arb_close'].max().rename('arb_close_min54_max').reset_index(), on = 'date', how = 'left')
df['arb_close_norm_range'] = (df['arb_close'] - df['arb_close_min54_min']) / (df['arb_close_min54_max'] - df['arb_close_min54_min'])
df['arb_close_zscore'] = (df['arb_close'] - df['arb_close_min54_mean']) / df['arb_close_min54_std']
lags = [5, 10, 30, 60, 120, 300]
for lag in lags:
   df['arb_close_norm_range_rm%d'%(lag)] = df.groupby('date')['arb_close_norm_range'].rolling(window=lag, min_periods=lag).mean().reset_index(drop = True)
   df['arb_close_zscore_rm%d'%(lag)] = df.groupby('date')['arb_close_zscore'].rolling(window=lag, min_periods=lag).mean().reset_index(drop = True)

if ma_start_arb < ma_start_gaps:
   df = df[df['seconds_to_close'] < ma_start_arb].reset_index(drop = True) 

df['ARB_ratio'] = df['spx_close'] / df['spy_close']
df = df.merge(df[df['seconds_to_close'] > ma_end].groupby('date')['ARB_ratio'].mean().rename('ARB_ratio_min54_mean').reset_index(), on = 'date', how = 'left')
df['spy_based_spx'] = df['ARB_ratio_min54_mean'] * df['spy_close']
df['ARB_opportunity_spy'] = df['spy_based_spx'] - df['spx_close']
df = compute_returns_and_volatilities(df, prices = ['ARB_opportunity_spy'], groupby_cols = 'date', prefix = '',
                                     lag_returns = [1, 5, 10, 30, 60],
                                     vol_samples = [1])
df = compute_varrets(df, prices = ['ARB_opportunity_spy'], groupby_cols = 'date', prefix = '')

df.drop([c for c in df.columns if c.startswith('spx_') or c.startswith('spy_')], axis = 1, inplace = True)

df.to_parquet('all_1s_market_feats_%d.pkt'%(conf.version), index = False)

print(df)
