import pandas as pd
import numpy as np
import argparse
import ast
import glob
from tqdm import tqdm

class conf:
    train_file = 'train_202_v9_mid_0.00_mid_wap_vwa_price_vwap_ref_cont_a_sv_smag_v_samb_v_rel_vol_rel_od_rel_rmcv20_ref_cont_a_a_-1_2_0_11_f32.pkt'
    snp_weights_file = 'snp_weights23/snp_all_weights_2023-03-01_2025-08-05_weight_market_cap_4_ols_ridge_w1_s0.pkt' ### 'snp_weights15/snp_const_weights_2023-03-01_2025-08-05_weight_market_cap_4__w1_s0_600.pkt' ### 'snp_weights15/snp_all_weights_2024-01-02_2025-08-05_weight_market_cap_4_ols_ridge_w1_s0.pkt' ### 'snp_weights_2024_2025_redo_all_shares5_slsqp_nonadj/snp_const_weights_2024-01-02_2025-06-23_weight_market_cap_slsqp.pkt'
    snp_weight_method = 'weight_reg_ridge_l600' ### 'weight_reg_ols_l600' ### 'market_cap' ### 'weight_reg_ols_l120' ### 'market_cap' ### 'slsqp'
    use_polygon_mcap = True
    spx_daily_folder = 'polygon_historical_data_spx_daily'
    non_feats = ['daily_close_size', 'snp_market_cap', 'weighted_shares_outstanding']
    normalize_by_weight = True
    drop_tickers = "['BF.B', 'BRK.B', 'CBOE']" ### []

parser = argparse.ArgumentParser()
parser.add_argument("--train_file", type=str, default=conf.train_file)
parser.add_argument("--snp_weights_file", type=str, default=conf.snp_weights_file)
parser.add_argument("--snp_weight_method", type=str, default=conf.snp_weight_method)
parser.add_argument("--use_polygon_mcap", type=ast.literal_eval, default=conf.use_polygon_mcap)
parser.add_argument("--non_feats", type=ast.literal_eval, default=conf.non_feats)
parser.add_argument("--normalize_by_weight", type=ast.literal_eval, default=conf.normalize_by_weight)
parser.add_argument("--drop_tickers", type=ast.literal_eval, default=conf.drop_tickers)
args = parser.parse_args()

print('args=', args)

for key in [k for k in args.__dict__.keys() if '__' not in k]:
    args_val = getattr(args, key)
    setattr(conf, key, args_val if args_val != 'None' else None)


def compute_targets_local(df, target_types = None):
    if target_types is None or 'target_spx_ret_current' in target_types or 'target_spx_ret_current_norm_arthm' in target_types:
        df['target_spx_ret_current'] = (df['target_spx_daily_close'] - df['spx_close']) / df['spx_close']
    if target_types is None or 'spx_logret_current' in target_types:
        df['target_spx_logret_current'] = np.log(1.0 + (df['target_spx_daily_close'] - df['spx_close']) / df['spx_close'])
    
    if target_types is None or 'target_spx_zscore_10m' in target_types or 'target_spx_zscore_10m_norm' in target_types:
        df = df.merge(df.set_index('second').sort_index().groupby('date')['spx_close'].rolling('10min').agg(['mean', 'std']).rename(columns={'mean': 'spx_close_rmean_10m', 'std': 'spx_close_rstd_10m'}).reset_index(),
                 on = ['date', 'second'], how = 'left')
        df['target_spx_zscore_10m'] = np.where(df['spx_close_rstd_10m'] != 0.0, (df['target_spx_daily_close'] - df['spx_close_rmean_10m']) / df['spx_close_rstd_10m'], np.nan)
    
    if target_types is None or 'target_spx_ret_current_norm_arthm' in target_types:
        df['target_spx_ret_current_norm_arthm'] = df['target_spx_ret_current'] / df['seconds_to_close']
        if target_types is not None and 'target_spx_ret_current' not in target_types:
            df.drop(['target_spx_ret_current'], axis = 1, inplace = True)
    if target_types is None or 'target_spx_logret_current_norm_geom' in target_types:
        df['target_spx_logret_current_norm_geom'] = np.log(df['target_spx_daily_close'] / df['spx_close']) / df['seconds_to_close']
    if target_types is None or 'target_spx_zscore_10m_norm' in target_types:
        df['target_spx_zscore_10m_norm'] = df['target_spx_zscore_10m'] / np.sqrt(df['seconds_to_close'])
        if target_types is not None and 'target_spx_zscore_10m' not in target_types:
            df.drop(['target_spx_zscore_10m'], axis = 1, inplace = True)
    
    return df

 
conf_str = '%s_%d%d_d%d'%(conf.snp_weight_method, conf.use_polygon_mcap, conf.normalize_by_weight, len(conf.drop_tickers))
    
df = pd.read_parquet(conf.train_file)

if len(conf.drop_tickers) > 0:
    df = df[~df['ticker'].isin(conf.drop_tickers)].reset_index(drop = True)

### df = df[df['date'].isin(df['date'].unique()[-2:])].reset_index(drop = True)

df = df.sort_values(['second', 'ticker']).reset_index(drop=True)

market_cap_weight_col = 'market_cap_4' if conf.use_polygon_mcap else 'market_cap'
if 'market_cap' in conf.snp_weight_method or conf.snp_weight_method == 'slsqp':
    keep_columns = ['ticker', 'date', 'weight_reg_slsqp', 'market_cap', 'market_cap_4', 'weighted_shares_outstanding']
else:
    keep_columns = ['ticker', 'date', conf.snp_weight_method]
snpw_df = pd.read_parquet(conf.snp_weights_file).rename(columns={'Symbol': 'ticker'})
keep_columns = [c for c in keep_columns if c in snpw_df.columns]
snpw_df = snpw_df[keep_columns].copy()
snpw_df['date'] = pd.to_datetime(snpw_df['date']).dt.date
snpw_df = snpw_df.sort_values(['date', 'ticker']).reset_index(drop = True)
if 'market_cap' in conf.snp_weight_method or conf.snp_weight_method == 'slsqp':
    snpw_df[['market_cap', 'market_cap_4', 'weighted_shares_outstanding']] = snpw_df.groupby('ticker')[['market_cap', 'market_cap_4', 'weighted_shares_outstanding']].ffill()
    snpw_df['snp_market_cap'] = snpw_df['date'].map(snpw_df.groupby('date')[market_cap_weight_col].sum().to_dict())
    snpw_df['snp_weight'] = snpw_df[market_cap_weight_col] / snpw_df['snp_market_cap']
    snpw_df.drop(['market_cap', 'market_cap_4'], axis = 1, inplace = True)
    if snpw_df['snp_weight'].isna().sum() > 0:
        snpw_df['snp_weight'] = snpw_df.groupby('ticker')['snp_weight'].ffill()
    if conf.snp_weight_method == 'slsqp':
        if snpw_df['weight_reg_slsqp'].isna().sum() > 0:
            snpw_df['weight_ratio'] = snpw_df['weight_reg_slsqp'] / snpw_df['snp_weight']
            snpw_df['weight_ratio'] = snpw_df.groupby('ticker')['weight_ratio'].ffill()
            mask = snpw_df['weight_reg_slsqp'].isna()
            snpw_df.loc[mask, 'weight_reg_slsqp'] = snpw_df.loc[mask, 'weight_ratio'] * snpw_df.loc[mask, 'snp_weight']
        snpw_df.drop(['weight_ratio', 'snp_weight'], axis = 1, inplace = True)
        snpw_df.rename(columns={'weight_reg_slsqp': 'snp_weight'}, inplace = True)
    elif conf.snp_weight_method == 'market_cap':
        if 'weight_reg_slsqp' in snpw_df.columns:
            snpw_df.drop('weight_reg_slsqp', axis = 1, inplace = True)
else:
    snpw_df.rename(columns={conf.snp_weight_method: 'snp_weight'}, inplace = True)
snpw_df['snp_weight'] = snpw_df['snp_weight'].astype('float32')
    
df = df.merge(snpw_df, on = ['date', 'ticker'], how = 'left')
nan_weight_mask = df['snp_weight'].isna()
df_nan = df[nan_weight_mask].reset_index(drop = True)
missing_tickers = df_nan.groupby('date')['ticker'].nunique().sort_values()
drop_dates = list(missing_tickers[missing_tickers > 50].index)
print('Dropping %d dates with > 50 missing ticker weights: '%(len(drop_dates)), drop_dates)
df = df[~df['date'].isin(drop_dates)].reset_index(drop = True)
nan_weight_mask = df['snp_weight'].isna()
print('We have %d rows (%d days, %d tickers) with NaN snp_weight: '%(nan_weight_mask.sum(),
                                                                         df.loc[nan_weight_mask, 'date'].nunique(),
                                                                         df.loc[nan_weight_mask, 'ticker'].nunique()),
                                                                         df[nan_weight_mask])
df['snp_weight'] = df['snp_weight'].fillna(0.0)
min_total_snp_weight = float(df.groupby('second')['snp_weight'].sum().min())
print('Min total SnP weight per second: %.2f'%(min_total_snp_weight))
assert min_total_snp_weight > 0.0

num_cols = list(df.dtypes[df.dtypes == 'float32'].index) + list(df.dtypes[df.dtypes == 'int32'].index)
feature_cols = [c for c in num_cols if 'target' not in c and c not in (conf.non_feats + ['snp_weight', 'seconds_to_close'])]

for col in tqdm(feature_cols):
    df[col] = df[col] * df['snp_weight']
    
df_snp = df.groupby('second')[feature_cols + ['snp_weight']].sum()

print('Min total SnP weight per second: %.2f'%(df_snp['snp_weight'].min()))

if conf.normalize_by_weight and df_snp['snp_weight'].min() < 1.0:
    for col in tqdm(feature_cols):
        df_snp[col] = df_snp[col] / df_snp['snp_weight']
        
df_snp = df_snp.merge(df.drop_duplicates('second')[['second', 'date', 'seconds_to_close', 'use_for_training']], on = 'second', how = 'left')

df_snp.to_parquet('%s_%s.pkt'%(conf.train_file.replace('train_', 'trains_').replace('.pkt', ''), conf_str), index = False)

mf_files = ['spx_1s_market_feats_7.pkt', 'spy_1s_market_feats_7.pkt', 'all_1s_market_feats_7.pkt']
for market_df_file in mf_files:
    market_df = pd.read_parquet(market_df_file)
    keep_market_feats = [c for c in market_df.columns if c not in ['second']] ### [c for c in market_df.columns if c in conf.include_market_feats] + ['date', 'seconds_to_close']
    df_snp = df_snp.merge(market_df[keep_market_feats], on = ['date', 'seconds_to_close'], how = 'left')

spx_daily_df = []
for f in sorted(glob.glob('%s/*'%(conf.spx_daily_folder))):
    spx_daily_df.append(pd.read_parquet(f))

spx_daily_df = pd.concat(spx_daily_df).rename(columns={'from_': 'date'}).sort_values('date').reset_index(drop = True)
spx_daily_df['date'] = pd.to_datetime(spx_daily_df['date']).dt.date
df_snp['target_spx_daily_close'] = df_snp['date'].map(spx_daily_df[['date', 'close']].set_index('date')['close'].to_dict())

df_snp = compute_targets_local(df_snp)

df_snp.dropna(subset=['spx_close'], inplace = True)

float_cols = df_snp.dtypes[df_snp.dtypes == 'float64'].index
df_snp[float_cols] = df_snp[float_cols].astype('float32')

df_snp.to_parquet('%s_%s_mf5.pkt'%(conf.train_file.replace('train_', 'trains_').replace('.pkt', ''), conf_str), index = False)

print(df_snp[[c for c in df_snp.columns if 'target' in c]].isna().mean().sort_values())





