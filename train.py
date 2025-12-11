import pandas as pd
import numpy as np
### from scipy.stats import kurtosis, skew
import glob
from tqdm import tqdm
import time
import argparse
import ast
import seaborn as sns
import matplotlib.pyplot as plt
from datetime import datetime, timedelta, timezone
import pytz
import sys
import scipy.cluster.hierarchy as sch
from scipy.cluster.hierarchy import dendrogram
from scipy import stats
import lightgbm as lgb
from lightgbm.callback import EarlyStopException
import shap
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score
from collections import Counter
import argparse
import ast
import random
### import warnings
### from pandas.errors import PerformanceWarning
### with warnings.catch_warnings():
###    warnings.simplefilter("ignore", PerformanceWarning)
### from numba import njit
from cv import get_cv_indices
import gc
import os
import psutil
import copy


class conf:
    aggression_cutoff = 'mid_price' ### 'wap' 'vwap'
    aggression_margin = 0.0
    return_prices = ['mid_close', 'wap_close', 'vwa_mid', 'price_close', 'vwap', 'ref_price', 'cont_book_clr_price'] ### 'auct_interest_clr_price' ### Note: 'auct_interest_clr_price' sometimes has 0.0 values even when 'cont_book_clr_price' is OK; it is also much more static than auct_interest_clr_price, do not include
    return_prices_train = None
    aggression_types = ['sign', 'mag', 'hard', 'sq', 'nl']
    aggression_types_train = None
    signed_vol_types = ['signed_volume', 'signed_magnitude_volume', 'signed_ambiguous_volume'] ### ['signed_sq_magnitude_volume'] ### ['signed_volume', 'signed_magnitude_volume', 'signed_hard_magnitude_volume', 'signed_sq_magnitude_volume', 'signed_nl_magnitude_volume', 'signed_ambiguous_volume', 'hard_signed_volume']
    signed_vol_types_train = None
    signed_vol_norm_types = ['rel_vol', 'rel_opposite_depth', 'rel_rmcv20']
    signed_vol_norm_types_train = None
    ### Continuous and auction prices to use for computing convergence, convergence attribution and "signed auction volume" features:
    ref_prices_conv = ['ref_price'] ### ['ref_price', 'price_close', 'mid_close', 'wap_close', 'vwap']
    auc_prices_conv = ['cont_book_clr_price'] ### ['cont_book_clr_price', 'auct_interest_clr_price']
    price_auc_imbalances = ['rel_imbalance_ref_far', 'rel_imbalance_ref_close', 'rel_imbalance_price_close_far', 'rel_imbalance_price_mean_far', 'rel_imbalance_mid_close_far', 'rel_imbalance_wap_close_far', 'rel_imbalance_wap_mean_far', 'rel_imbalance_vwap_far', 'rel_imbalance_vwa_mid_far'] ### ['rel_imbalance_ref_far', 'rel_imbalance_ref_close'] ### ['rel_imbalance_ref_far', 'rel_imbalance_ref_close', 'rel_imbalance_price_close_far', 'rel_imbalance_price_mean_far', 'rel_imbalance_mid_close_far', 'rel_imbalance_wap_close_far', 'rel_imbalance_wap_mean_far', 'rel_imbalance_vwap_far', 'rel_imbalance_vwa_mid_far']
    price_auc_imbalances_train = None
    ref_prices_agg = ['price_close', 'price_mean', 'mid_close', 'wap_close', 'wap_mean', 'vwap', 'vwa_mid']
    vol_auc_imbalances = ['auc_imbalance_rel_rmcv20', 'auc_imbalance_paired', 'auc_imbalance_log_ratio'] ### ['auc_imbalance_rel_rmcv20', 'auc_imbalance_paired'] ### ['auc_imbalance_paired', 'auc_imbalance_log_ratio']
    vol_auc_imbalances_train = None
    non_feats = ['daily_close_size', 'snp_market_cap', 'weighted_shares_outstanding']
    leaks = ['horizon_mean', 'horizon_std', 'ticker_horizon_mean', 'ticker_horizon_std']
    target = 'daily_close_target'
    keep_seconds_before_close = -1 ### 1200 ### 1800
    keep_training_rows_only = True ### False
    train_minutes_before_close_start = 10
    train_minutes_before_close_end = 0
    fit_seconds_before_close_start = 10
    fit_seconds_before_close_end = 0
    drop_irregular = True
    convert_to_f16 = False ### True
    date_prefix = '2025-02'
    start_date = None
    end_date = None
    day_tail_seconds = 3600
    ra_windows_seconds = [10, 30] ### , 60
    features_version = 9
    market_feats_version = 1
    do_corrs = True
    do_train = False
    do_plot_shap_values = False ### True
    
    cv_method = 'cpcv' ### 'group_kfold_time' ### 'kfold' ### 'group_kfold_time' ### 'purged_ts' 'purged_ts2' ### 'ts' 'stratified_kfold_time' 'stratified_kfold_time_span' ### "kfold" "group" "stratified" "time" "group_time" ### 'stratified' ### 'group' ## 'stratified_kfold'
    kfold_shuffle = False ### True
    folds = 5
    folds_head = -1
    ensemble_nested_folds = -1
    cpcv_test_groups = 1
    max_train_group_size = -1
    max_valid_group_size = -1
    max_test_group_size = -1
    embargo_train_test = 0
    stratify_on = None
    
    objective = 'Huber' ### 'mse'
    metric = 'mae' ### 'mse'
    max_depth = 10
    num_leaves = 14
    learning_rate = 0.05
    lambda_l1 = 0.0 ### 2.075804475607886e-10, ### 1.0169164622749952e-12 ### 0.19540840752259567 ### 0.003470896120248852
    lambda_l2 = 0.0 ### 7.217156937347726, ### 6.978370829803733e-07 ### 1.6828440897320154e-11 ### 0.5211823020583847
    feature_fraction = 1.0
    subsample = 1.0
    min_child_weight = 1e3
    n_estimators = 3000
    early_stopping_rounds = 400
    huber_delta = -1
    use_gpu = False
    gpuid = 0
    seed = 42
    
    drop_tickers = [] ### ['BF.B', 'BRK.B', 'CBOE'] ### These tickers have very low volume on the main listed exchange auction ### [] ### ['FAST', 'ADBE'] ### These tickers have a > 1 USD difference between closing price as obtained from "closing prints" vs closing price as obtained from daily aggregates
    use_rets = False
    use_varrets = True
    use_leaks = False
    exclude_feat_particles = []
    exclude_feat_prefixes = []
    exclude_feat_suffixes = []
    use_weight_as_feature = True
    use_market_feats = False
    include_market_feats = []
    normalize_by_market = False
    normalize_by_market_index = 'spy'
    beta_adjust_by_market = False
    use_exchange = None
    snp_weight_method = 'slsqp' ### 'market_cap'
    use_polygon_mcap = True ### False
    empty_seconds_quantile = 0.0
    volume_sum_quantile = 0.0
    snp_weight_quantile = 0.0
    drop_nan_rolling_windows = False
    normalize_by_weight = True
    input_folder = 'polygon_historical_data_snp_1hr_f2_1s_agf_5' ### 'polygon_historical_data_snp_1hr_f_1s_4'
    snp_weights_file = 'snp_weights23/snp_all_weights_2023-03-01_2025-08-05_weight_market_cap_4_ols_ridge_w1_s0.pkt' ### 'snp_weights15/snp_const_weights_2023-03-01_2025-08-05_weight_market_cap_4__w1_s0_600.pkt' ### 'snp_weights15/snp_all_weights_2024-01-02_2025-08-05_weight_market_cap_4_ols_ridge_w1_s0.pkt' ### 'snp_weights15/snp_all_weights_2024-01-02_2025-05-19_weight_market_cap_4_ols_ridge_w1_s0.pkt' ### 'snp_weights_2024_2025_redo_all_shares5_slsqp_nonadj/snp_const_weights_2024-01-02_2025-06-23_weight_market_cap_slsqp.pkt' ### 'snp_weights_2025_redo_all_shares4_nonadj/snp_const_weights_2024-11-15_2025-05-21_weight_market_cap_.pkt' ### 'snp_weights_2025_redo_all_shares3/snp_const_weights_2024-01-02_2025-06-23_weight_market_cap_.pkt' ### 'snp_weights/snp_const_weights_2025-01-02_2025-05-19_weight_market_cap_slsqp.pkt'
    set_nans = True

parser = argparse.ArgumentParser()
parser.add_argument("--aggression_cutoff", type=str, default=conf.aggression_cutoff, help="")
parser.add_argument("--aggression_margin", type=float, default=conf.aggression_margin, help="")
parser.add_argument("--return_prices", type=ast.literal_eval, default=conf.return_prices, help="")
parser.add_argument("--return_prices_train", type=ast.literal_eval, default=conf.return_prices_train, help="")
parser.add_argument("--aggression_types", type=ast.literal_eval, default=conf.aggression_types, help="")
parser.add_argument("--aggression_types_train", type=ast.literal_eval, default=conf.aggression_types_train, help="")
parser.add_argument("--signed_vol_types", type=ast.literal_eval, default=conf.signed_vol_types, help="")
parser.add_argument("--signed_vol_types_train", type=ast.literal_eval, default=conf.signed_vol_types_train, help="")
parser.add_argument("--signed_vol_norm_types", type=ast.literal_eval, default=conf.signed_vol_norm_types, help="")
parser.add_argument("--signed_vol_norm_types_train", type=ast.literal_eval, default=conf.signed_vol_norm_types_train, help="")
parser.add_argument("--ref_prices_conv", type=ast.literal_eval, default=conf.ref_prices_conv, help="")
parser.add_argument("--auc_prices_conv", type=ast.literal_eval, default=conf.auc_prices_conv, help="")
parser.add_argument("--price_auc_imbalances", type=ast.literal_eval, default=conf.price_auc_imbalances, help="")
parser.add_argument("--price_auc_imbalances_train", type=ast.literal_eval, default=conf.price_auc_imbalances_train, help="")
parser.add_argument("--vol_auc_imbalances", type=ast.literal_eval, default=conf.vol_auc_imbalances, help="")
parser.add_argument("--vol_auc_imbalances_train", type=ast.literal_eval, default=conf.vol_auc_imbalances_train, help="")
parser.add_argument("--non_feats", type=ast.literal_eval, default=conf.non_feats, help="")
parser.add_argument("--target", type=str, default=conf.target, help="")
parser.add_argument("--keep_seconds_before_close", type=int, default=conf.keep_seconds_before_close, help="")
parser.add_argument("--keep_training_rows_only", type=ast.literal_eval, default=conf.keep_training_rows_only, help="")
parser.add_argument("--train_minutes_before_close_start", type=int, default=conf.train_minutes_before_close_start, help="")
parser.add_argument("--train_minutes_before_close_end", type=int, default=conf.train_minutes_before_close_end, help="")
parser.add_argument("--fit_seconds_before_close_start", type=int, default=conf.fit_seconds_before_close_start, help="")
parser.add_argument("--fit_seconds_before_close_end", type=int, default=conf.fit_seconds_before_close_end, help="")
parser.add_argument("--drop_irregular", type=ast.literal_eval, default=conf.drop_irregular, help="")
parser.add_argument("--convert_to_f16", type=ast.literal_eval, default=conf.convert_to_f16, help="")
parser.add_argument("--date_prefix", type=str, default=conf.date_prefix, help="")
parser.add_argument("--day_tail_seconds", type=int, default=conf.day_tail_seconds, help="")
parser.add_argument("--ra_windows_seconds", type=ast.literal_eval, default=conf.ra_windows_seconds, help="")
parser.add_argument("--do_corrs", type=ast.literal_eval, default=conf.do_corrs, help="")
parser.add_argument("--do_train", type=ast.literal_eval, default=conf.do_train, help="")
parser.add_argument("--do_plot_shap_values", type=ast.literal_eval, default=conf.do_plot_shap_values, help="")

parser.add_argument("--cv_method", type=str, default=conf.cv_method, help="")
parser.add_argument("--kfold_shuffle", type=ast.literal_eval, default=conf.kfold_shuffle, help="")
parser.add_argument("--folds", type=int, default=conf.folds, help="")
parser.add_argument("--folds_head", type=int, default=conf.folds_head, help="")
parser.add_argument("--ensemble_nested_folds", type=int, default=conf.ensemble_nested_folds, help="")
parser.add_argument("--cpcv_test_groups", type=int, default=conf.cpcv_test_groups, help="")
parser.add_argument("--max_train_group_size", type=int, default=conf.max_train_group_size, help="")
parser.add_argument("--max_valid_group_size", type=int, default=conf.max_valid_group_size, help="")
parser.add_argument("--max_test_group_size", type=int, default=conf.max_test_group_size, help="")
parser.add_argument("--embargo_train_test", type=int, default=conf.embargo_train_test, help="")
parser.add_argument("--stratify_on", type=str, default=conf.stratify_on, help="")

parser.add_argument("--objective", type=str, default=conf.objective)
parser.add_argument("--metric", type=str, default=conf.metric)
parser.add_argument("--max_depth", type=int, default=conf.max_depth)
parser.add_argument("--num_leaves", type=int, default=conf.num_leaves)
parser.add_argument("--learning_rate", type=float, default=conf.learning_rate)
parser.add_argument("--lambda_l1", type=float, default=conf.lambda_l1)
parser.add_argument("--lambda_l2", type=float, default=conf.lambda_l2)
parser.add_argument("--feature_fraction", type=float, default=conf.feature_fraction)
parser.add_argument("--subsample", type=float, default=conf.subsample)
parser.add_argument("--n_estimators", type=int, default=conf.n_estimators)
parser.add_argument("--min_child_weight", type=float, default=conf.min_child_weight)
parser.add_argument("--early_stopping_rounds", type=int, default=conf.early_stopping_rounds)
parser.add_argument("--seed", type=int, default=conf.seed)

parser.add_argument("--drop_tickers", type=ast.literal_eval, default=conf.drop_tickers, help="")
parser.add_argument("--use_rets", type=ast.literal_eval, default=conf.use_rets, help="")
parser.add_argument("--use_varrets", type=ast.literal_eval, default=conf.use_varrets, help="")
parser.add_argument("--use_leaks", type=ast.literal_eval, default=conf.use_leaks, help="")
parser.add_argument("--exclude_feat_particles", type=ast.literal_eval, default=conf.exclude_feat_particles, help="")
parser.add_argument("--exclude_feat_prefixes", type=ast.literal_eval, default=conf.exclude_feat_prefixes, help="")
parser.add_argument("--exclude_feat_suffixes", type=ast.literal_eval, default=conf.exclude_feat_suffixes, help="")
parser.add_argument("--use_exchange", type=str, default=conf.use_exchange)
parser.add_argument("--use_weight_as_feature", type=ast.literal_eval, default=conf.use_weight_as_feature, help="")
parser.add_argument("--use_market_feats", type=ast.literal_eval, default=conf.use_market_feats, help="")
parser.add_argument("--include_market_feats", type=ast.literal_eval, default=conf.include_market_feats, help="")
parser.add_argument("--normalize_by_market", type=ast.literal_eval, default=conf.normalize_by_market, help="")
parser.add_argument("--normalize_by_market_index", type=str, default=conf.normalize_by_market_index)
parser.add_argument("--beta_adjust_by_market", type=ast.literal_eval, default=conf.beta_adjust_by_market, help="")
parser.add_argument("--snp_weight_method", type=str, default=conf.snp_weight_method)
parser.add_argument("--use_polygon_mcap", type=ast.literal_eval, default=conf.use_polygon_mcap)
parser.add_argument("--features_version", type=int, default=conf.features_version, help="")
parser.add_argument("--market_feats_version", type=int, default=conf.market_feats_version, help="")
parser.add_argument("--input_folder", type=str, default=conf.input_folder)
parser.add_argument("--snp_weights_file", type=str, default=conf.snp_weights_file)
parser.add_argument("--empty_seconds_quantile", type=float, default=conf.empty_seconds_quantile, help="")
parser.add_argument("--volume_sum_quantile", type=float, default=conf.volume_sum_quantile, help="")
parser.add_argument("--snp_weight_quantile", type=float, default=conf.snp_weight_quantile, help="")
parser.add_argument("--drop_nan_rolling_windows", type=ast.literal_eval, default=conf.drop_nan_rolling_windows, help="")
parser.add_argument("--start_date", type=str, default=conf.start_date)
parser.add_argument("--end_date", type=str, default=conf.end_date)
parser.add_argument("--set_nans", type=ast.literal_eval, default=conf.set_nans, help="")

args = parser.parse_args()

print('args=', args)

for key in [k for k in args.__dict__.keys() if '__' not in k]:
    args_val = getattr(args, key)
    setattr(conf, key, args_val if args_val != 'None' else None)

def find_indices_str(lookup_list, main_list):
    main_arr = np.array(main_list)
    return ''.join([str(np.where(main_arr == item)[0][0]) for item in lookup_list])

all_aggression_cutoffs = ['mid_price', 'wap', 'vwap']
all_return_prices = ['mid_close', 'wap_close', 'vwa_mid', 'price_close', 'vwap']
all_aggression_types = ['sign', 'mag', 'hard', 'sq', 'nl']
all_signed_vol_types = ['signed_volume', 'signed_magnitude_volume', 'signed_hard_magnitude_volume', 'signed_sq_magnitude_volume', 'signed_nl_magnitude_volume', 'signed_ambiguous_volume', 'hard_signed_volume']
all_signed_vol_norm_types = ['rel_vol', 'rel_rvol', 'rel_opposite_depth']
all_ref_prices_raw = ['ref_price', 'price_close', 'mid_close', 'wap_close', 'vwap', 'price_mean', 'wap_mean', 'vwa_mid']
all_auc_prices_raw = ['cont_book_clr_price', 'auct_interest_clr_price']
all_price_auc_imbalances = ['rel_imbalance_ref_far', 'rel_imbalance_ref_close', 'rel_imbalance_price_close_far', 'rel_imbalance_price_mean_far', 'rel_imbalance_mid_close_far', 'rel_imbalance_wap_close_far', 'rel_imbalance_wap_mean_far', 'rel_imbalance_vwap_far', 'rel_imbalance_vwa_mid_far']
all_vol_auc_imbalances = ['auc_imbalance_rel_rmcv20', 'auc_imbalance_paired', 'auc_imbalance_log_ratio']

conf_str = '%s_v%d_%s_%.2f_%s_%s_%s_%s_%s_%s_%s_%s_%d_%d_%d_%d%d%d_%s'%(conf.date_prefix, conf.features_version, conf.aggression_cutoff.split('_')[0], conf.aggression_margin,
                                        '_'.join([p.split('_')[0] for p in conf.return_prices]),
                                        'a' if conf.aggression_types == all_aggression_types else find_indices_str(conf.aggression_types, all_aggression_types),
                                        '_'.join([p.replace('signed_', 's').replace('volume', 'v').replace('magnitude', 'mag').replace('ambiguous', 'amb') for p in conf.signed_vol_types]),
                                        '_'.join([p.replace('opposite_depth', 'od') for p in conf.signed_vol_norm_types]),
                                        '_'.join([p.split('_')[0] for p in conf.ref_prices_conv]),
                                        '_'.join([p.split('_')[0] for p in conf.auc_prices_conv]),
                                        'a' if conf.price_auc_imbalances == all_price_auc_imbalances else find_indices_str(conf.price_auc_imbalances, all_price_auc_imbalances),
                                        'a' if conf.vol_auc_imbalances == all_vol_auc_imbalances else find_indices_str(conf.vol_auc_imbalances, all_vol_auc_imbalances),
###                                        '_%s'%('_'.join(conf.exclude_feat_prefixes)) if len(conf.exclude_feat_prefixes) > 0 else '',
                                        conf.keep_seconds_before_close, conf.train_minutes_before_close_start, conf.train_minutes_before_close_end,
                                        int(conf.keep_training_rows_only), int(conf.drop_irregular), int(conf.set_nans),
                                        'f16' if conf.convert_to_f16 else 'f32')

if conf.return_prices_train is None:
    conf.return_prices_train = conf.return_prices

if conf.aggression_types_train is None:
    conf.aggression_types_train = conf.aggression_types
    
if conf.signed_vol_types_train is None:
    conf.signed_vol_types_train = conf.signed_vol_types
    
if conf.signed_vol_norm_types_train is None:
    conf.signed_vol_norm_types_train = conf.signed_vol_norm_types

if conf.price_auc_imbalances_train is None:
    conf.price_auc_imbalances_train = conf.price_auc_imbalances

if conf.vol_auc_imbalances_train is None:
    conf.vol_auc_imbalances_train = conf.vol_auc_imbalances

tparams = {
    'objective': conf.objective,
    'metric': conf.metric,
    'max_depth': conf.max_depth,
    'num_leaves': conf.num_leaves,
    'learning_rate': conf.learning_rate,
    'lambda_l1': conf.lambda_l1,
    'lambda_l2': conf.lambda_l2,
    'feature_fraction': conf.feature_fraction,
    'subsample': conf.subsample,
    'n_estimators': conf.n_estimators,
    'min_child_weight': conf.min_child_weight,
    'early_stopping_rounds': conf.early_stopping_rounds,
#    'boosting_type': 'gbdt',
    'num_threads': psutil.cpu_count(logical=True), ### 32, ### 16
#    'device': 'gpu' if (conf.use_gpu) else 'cpu', ### 'cpu', ### 'gpu'
    'verbosity': -1,
    'random_state': conf.seed
    }

short_cv_names = {'stratified_group': 'sg', 'group': 'g', 'stratified': 's', 'stratified_kfold': 's', 'cpcv': 'cpcv', 'purged_ts': 'pts', 'kfold':'kf', 'time': 'ts', 'group_time': 'gts', 'group_kfold_time': 'gkft', 'pgts': 'pgts', 'cpcv_pgts_nested': 'cpcvn', 'pgts_nested': 'pgtsn'}
short_target_name = conf.target.replace('target_', '').replace('_norm', 'n').replace('_arthm', 'a').replace('_geom', 'g').replace('_logret', 'lr').replace('_ret', 'r').replace('_spx', 's').replace('_current', 'c').replace('_auc_start', 'a').replace('_zscore', 'z')

feat_str = '%s_v%d_%s_%.2f_%s_%s_%s_%s_%s_%s_%s_%s%s_%s%d_%d_%d_%d%s_%s_%s'%(conf.date_prefix, conf.features_version, conf.aggression_cutoff.split('_')[0], conf.aggression_margin,
                                        '_'.join([p.split('_')[0] for p in conf.aggression_types_train]),
                                        '_'.join([p.split('_')[0] for p in conf.return_prices_train]),
                                        '_'.join([p.replace('signed_', 's').replace('volume', 'v').replace('magnitude', 'mag').replace('ambiguous', 'amb') for p in conf.signed_vol_types_train]),
                                        '_'.join([p.replace('opposite_depth', 'od') for p in conf.signed_vol_norm_types_train]),
                                        '_'.join([p.split('_')[0] for p in conf.ref_prices_conv]),
                                        '_'.join([p.split('_')[0] for p in conf.auc_prices_conv]),
                                        find_indices_str(conf.price_auc_imbalances_train, all_price_auc_imbalances),
                                        short_target_name,
                                        '_%s'%('_'.join(conf.exclude_feat_prefixes)) if len(conf.exclude_feat_prefixes) > 0 else '',
                                        conf.snp_weight_method.replace('market_cap', 'mcap'), conf.use_polygon_mcap,
                                        conf.fit_seconds_before_close_start, conf.fit_seconds_before_close_end,
                                        int(conf.drop_irregular),
                                        '_d%d'%(len(conf.drop_tickers)) if len(conf.drop_tickers) > 0 else '', conf.use_exchange,
                                        'f16' if conf.convert_to_f16 else 'f32')

mpath='%.2f_%d_%d_%.3f'%(conf.learning_rate, conf.max_depth, conf.num_leaves, conf.min_child_weight)
cv_str = ''
if conf.cv_method in ['pgts', 'cpcv_pgts_nested']:
    cv_str = '_%d_%d'%(conf.max_train_group_size, conf.max_test_group_size)
elif conf.cv_method == 'pgts_nested':
    cv_str = '_%d_%d_%d'%(conf.max_train_group_size, conf.max_valid_group_size, conf.max_test_group_size)
msave_path='%s_%s_%s_%d_%s_%d%s%s%s'%(feat_str, 'lgb', mpath, conf.early_stopping_rounds, 
                               short_cv_names[conf.cv_method], conf.folds, '_%d'%(conf.ensemble_nested_folds) if conf.cv_method == 'cpcv_pgts_nested' else '',
                               '_%d'%(conf.folds_head) if conf.folds_head > 0 else '',
                               cv_str) ### conf.use_polygon_mcap
print('msave_path=', msave_path)

idx_cols = ['ticker', 'second', 'use_for_training']
drop_cols = ['bid_high', 'ask_high', 'wap_high', 'bid_low', 'ask_low', 'wap_low', 'symbol', 'ts_event', 'reporting_delay_mean', 'daily_close_size'] ### [] ### , 'ratio_irregular_price_skew', 'ratio_irregular_volume_skew'
raw_high_prices = ['price_high', 'bid_high', 'ask_high', 'wap_high']
raw_low_prices = ['price_low', 'bid_low', 'ask_low', 'wap_low']
raw_open_prices = ['price_open']
raw_prices = ['bid_close', 'ask_close', 'mid_close', 'wap_close', 'wap_mean', 'vwa_mid', 'price_close', 'vwap',
              'price_mean', 'ref_price', 'cont_book_clr_price', 'auct_interest_clr_price',
              'vwa_bid', 'vwa_ask']
all_prices = list(set(raw_high_prices + raw_low_prices + raw_open_prices + raw_prices))
raw_price_stds = ['price_std', 'wap_std']
raw_price_skews = ['price_skew', 'wap_skew']
raw_volumes = ['volume_sum', 'volume_mean', 'volume_std', 'volume_skew', 'volume_max',
               'bid_size_mean', 'bid_size_std', 'bid_size_skew',
               'ask_size_mean', 'ask_size_std', 'ask_size_skew']
raw_signed_volumes = ['signed_magnitude_volume_%s_%.1f'%(conf.aggression_cutoff, conf.aggression_margin),
                      'signed_magnitude_volume_%s_%.1f_std'%(conf.aggression_cutoff, conf.aggression_margin),
                      'signed_ambiguous_volume_%s_%.1f'%(conf.aggression_cutoff, conf.aggression_margin)] ### [c for c in df.columns if 'signed' in c and not 'rel' in c]
raw_spreads = ['spread_mean', 'spread_std', 'spread_skew', 'spread_mean_rmedian_20m']
raw_imbalances = ['paired_qty', 'total_imbalance_qty']

raw_cols = all_prices + raw_price_stds + raw_price_skews + raw_volumes + raw_signed_volumes + raw_spreads + raw_imbalances
target_ref_prices = ['price_close', 'spread_mean_rmedian_20m']
market_cap_cols = ['snp_market_cap', 'weighted_shares_outstanding']

### Normalize: no_updates, bid|ask_size_*

if conf.features_version >= 8:
    static_exclude_features = []
    if conf.use_exchange == 'XNAS':
        static_exclude_features = ['e_volume_ref', 'no_updates', 'no_trades', 'avg_trade_size']
    elif not 'target_spx' in conf.target:
        static_exclude_features = ['e_volume_ref']
    if len(static_exclude_features) > 0:
        conf.exclude_feat_particles = list(set(conf.exclude_feat_particles + static_exclude_features))

class SaveModelCallback:
    def __init__(self, msave_path, i, early_stopping_rounds, greater_is_better):
        self.msave_path = msave_path
        self.i = i
        self.early_stopping_rounds = early_stopping_rounds        
        self.best_score = -1
        self.best_iteration = 0
        self.no_non_improved_rounds = 0
        self.order = 0
        self.before_iteration = False
        self.greater_is_better = greater_is_better

    def __call__(self, env):
        iteration = env.iteration
        score = env.evaluation_result_list[0][2]
        if iteration % 100 == 0:
            print('iteration {}, score= {:.05f}'.format(iteration, score))
        if self.best_score == -1 or (self.greater_is_better and score > self.best_score) or (not self.greater_is_better and score < self.best_score):
            self.best_score = score
            self.best_iteration = iteration
            env.model.save_model('%s_%d'%(self.msave_path, self.i), num_iteration=iteration-1)
            self.no_non_improved_rounds = 0
        if (iteration - self.best_iteration >= self.early_stopping_rounds) or (iteration == env.end_iteration - 1):
            print('[%d]     valid_0\'s metric: %7f'%(self.best_iteration + 1, self.best_score))
            print('Model saved at iteration %d, score = %.5f, at %s..'%(self.best_iteration, self.best_score, '%s_%d'%(self.msave_path, self.i)))
            raise EarlyStopException(self.best_iteration, [('valid_0', 'metric', self.best_score, self.greater_is_better)])

def set_seed(seed = 42):
    print('Setting seed to %d'%(seed))
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

def getQuasiDiag(link):
    # Sort clustered items by distance
    link=link.astype(int)
    sortIx=pd.Series([link[-1,0],link[-1,1]])
    numItems=link[-1,3] # number of original items
    while sortIx.max()>=numItems:
        sortIx.index=range(0,sortIx.shape[0]*2,2) # make space
        df0=sortIx[sortIx>=numItems] # find clusters
        i=df0.index;j=df0.values-numItems
        sortIx[i]=link[j,0] # item 1
        df0=pd.Series(link[j,1],index=i+1)
###        sortIx=sortIx.append(df0) # item 2
        sortIx = pd.concat([sortIx, df0])
        sortIx=sortIx.sort_index() # re-sort
        sortIx.index=range(sortIx.shape[0]) # re-index
    return sortIx.tolist()

def cluster_corr(corr_array, inplace=False):
    pairwise_distances = sch.distance.pdist(corr_array)
    linkage = sch.linkage(pairwise_distances, method='complete')
    cluster_distance_threshold = pairwise_distances.max()/2
    idx_to_cluster_array = sch.fcluster(linkage, cluster_distance_threshold, 
                                        criterion='distance')
    
    clusters = {i:[] for i in range(1, max(idx_to_cluster_array) + 1)}
    for (i, col) in enumerate(corr_array.columns):
        clusters[idx_to_cluster_array[i]].append(col)
        
    for cluster in clusters.values():
        print(cluster, corr_array.loc[cluster,cluster].min().min())
        
    for cluster in clusters.values():
        print(corr_array.loc[cluster,cluster])
        
    idx = np.argsort(idx_to_cluster_array)
    
    if not inplace:
        corr_array = corr_array.copy()
        
    if isinstance(corr_array, pd.DataFrame):
        return corr_array.iloc[idx, :].T.iloc[idx, :]
    return corr_array[idx, :][:, idx]


### Note: price_close_before_auction, target_logret_auc_start, target_zscore_10m, target_zscore_10m_norm -> invalid if recalculated post aggregation, due to only 5 minutes kept => re-aggregate

def compute_targets_local(df, target_types = None):
    ### Normalize targets (intraday feats):
    if target_types is None or 'target_ret_current' in target_types or 'target_ret_current_norm_arthm' in target_types:
        df['target_ret_current'] = (df['daily_close_target'] - df['price_close']) / df['price_close']
    if target_types is None or 'target_logret_current' in target_types:
        df['target_logret_current'] = np.log(1.0 + (df['daily_close_target'] - df['price_close']) / df['price_close'])
    if target_types is None or 'target_ret_auc_start' in target_types:
        df = df.merge(df[(df['second'].dt.minute == 49) & (df['second'].dt.second == 59)].groupby(['ticker', 'date'])['price_close'].first().rename('price_close_before_auction').reset_index(), on = ['ticker', 'date'], how = 'left')
        df['target_ret_auc_start'] = (df['daily_close_target'] - df['price_close_before_auction']) / df['price_close_before_auction']
    if target_types is None or 'target_logret_auc_start' in target_types:
        if not 'price_close_before_auction' in df.columns:
            df = df.merge(df[(df['second'].dt.minute == 49) & (df['second'].dt.second == 59)].groupby(['ticker', 'date'])['price_close'].first().rename('price_close_before_auction').reset_index(), on = ['ticker', 'date'], how = 'left')
        df['target_logret_auc_start'] = np.log(1.0 + (df['daily_close_target'] - df['price_close_before_auction']) / df['price_close_before_auction'])
    
    if target_types is None or 'target_zscore_10m' in target_types or 'target_zscore_10m_norm' in target_types:
        df = df.merge(df.set_index('second').sort_index().groupby(['ticker', 'date'])['price_close'].rolling('10min').agg(['mean', 'std']).rename(columns={'mean': 'price_close_rmean_10m', 'std': 'price_close_rstd_10m'}).reset_index(),
                 on = ['ticker', 'date', 'second'], how = 'left')
        df['target_zscore_10m'] = np.where(df['price_close_rstd_10m'] != 0.0, (df['daily_close_target'] - df['price_close_rmean_10m']) / df['price_close_rstd_10m'], np.nan)
    
    if target_types is None or 'target_ret_current_norm_arthm' in target_types:
        df['target_ret_current_norm_arthm'] = df['target_ret_current'] / df['seconds_to_close']
        if target_types is not None and 'target_ret_current' not in target_types:
            df.drop(['target_ret_current'], axis = 1, inplace = True)
    if target_types is None or 'target_logret_current_norm_geom' in target_types:
        df['target_logret_current_norm_geom'] = np.log(df['daily_close_target'] / df['price_close']) / df['seconds_to_close']
    if target_types is None or 'target_zscore_10m_norm' in target_types:
        df['target_zscore_10m_norm'] = df['target_zscore_10m'] / np.sqrt(df['seconds_to_close'])
        if target_types is not None and 'target_zscore_10m' not in target_types:
            df.drop(['target_zscore_10m'], axis = 1, inplace = True)
    
    return df

def compute_targets_global(df, target_types = None):
    ### Normalize targets (interday per-horizon a/o per-ticker mean / std): 
    added_current = False
    if not 'target_ret_current' in df.columns:
         df['target_ret_current'] = (df['daily_close_target'] - df['price_close']) / df['price_close']
         added_current = True
    ### TO DO: Do this per train / validation set:
    if target_types is None or 'target_ret_current_zscore_horizon' in target_types:
        df['horizon_mean'] = df['seconds_to_close'].map(df.groupby('seconds_to_close')['target_ret_current'].mean().to_dict())
        df['horizon_std'] = df['seconds_to_close'].map(df.groupby('seconds_to_close')['target_ret_current'].std().to_dict())
        df['target_ret_current_zscore_horizon'] = (df['target_ret_current'] - df['horizon_mean']) / df['horizon_std']
    
    if target_types is None or 'target_ret_current_zscore_ticker_horizon' in target_types:
        df = df.merge(df.groupby(['ticker', 'seconds_to_close'])['target_ret_current'].agg(['mean', 'std']).reset_index().rename(columns={'mean': 'ticker_horizon_mean', 'std': 'ticker_horizon_std'}), on=['ticker', 'seconds_to_close'], how = 'left')
        df['target_ret_current_zscore_ticker_horizon'] = np.where(df['ticker_horizon_std'] != 0.0, (df['target_ret_current'] - df['ticker_horizon_mean']) / df['ticker_horizon_std'], np.nan)
        
    if added_current:
        df.drop(['target_ret_current'], axis = 1, inplace = True)
    return df

def compute_returns_and_volatilities(df, prices = ['close'], groupby_cols = 'date', prefix = ''): ### ['ticker', 'date'] ### 'spx_'
    lag_returns = [1, 5, 10, 30, 60, 120, 300, 600, 3000]
    vol_samples = [1, 30]
    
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

def compute_features(df, return_prices, daily_closing_volumes_df, daily_agg_df):
    df = df.sort_values(['ticker', 'second']).reset_index(drop=True)
    df['date'] = df['second'].dt.date

    fillna_cols = ['no_trades', 'no_updates', 'volume_sum', 'volume_max']
    fillna_cols = list(set(fillna_cols))
    
    ### Fill in missing seconds:
    ffill_cols = all_prices + ['paired_qty', 'total_imbalance_qty', 'daily_close_target', 'daily_close_size', 'spread_mean', 'norm_spread_mean', 'spread_times_imbalance_mean'] + [c for c in df.columns if c.startswith('auc_imbalance_')]
    ffill_cols = list(set(ffill_cols))
    ffill_cols_ = [c for c in ffill_cols if c in df.columns]
    
    assert len([c for c in ffill_cols_ if c in fillna_cols]) == 0

    df[fillna_cols] = df[fillna_cols].fillna(0.0)   
    df[ffill_cols_] = df.groupby(['ticker', 'date'])[ffill_cols_].ffill()
    
    assert len([c for c in conf.ref_prices_agg if c not in ffill_cols_]) == 0
    
    ### Sometimes auct_interest_clr_price and cont_book_clr_price are 0.0, which should be treated as NaN:
    if conf.set_nans:
        df.loc[df['auct_interest_clr_price'] == 0.0, 'auct_interest_clr_price'] = np.nan
        df.loc[df['cont_book_clr_price'] == 0.0, 'cont_book_clr_price'] = np.nan
    
    ### We will recompute these columns:
    df.drop([c for c in df.columns if c.startswith('rel_imbalance_')], axis = 1, inplace = True)
    
    ### Recompute price imbalance features after ffilling prices:
            
    df['rel_imbalance_ref_close'] = (df['ref_price'] - df['auct_interest_clr_price']) / df['ref_price']
    df['rel_imbalance_ref_far'] = (df['ref_price'] - df['cont_book_clr_price']) / df['ref_price']
    
    for ref_price in conf.ref_prices_agg:
        df['rel_imbalance_%s_far'%(ref_price)] = (df[ref_price] - df['cont_book_clr_price']) / df[ref_price]
                
    ### Mark rows to use for training:
    df['second_est'] = df['second'].dt.tz_convert('US/Eastern')
    df['seconds_to_close'] = 16 * 3600 - (df['second_est'].dt.hour * 3600 + df['second_est'].dt.minute * 60 + df['second_est'].dt.second)
    df['use_for_training'] = (df['second_est'].dt.hour * 3600 + df['second_est'].dt.minute * 60 + df['second_est'].dt.second >= (16 * 3600 - conf.train_minutes_before_close_start * 60 + 1)) & \
                            (df['second_est'].dt.hour * 3600 + df['second_est'].dt.minute * 60 + df['second_est'].dt.second <= (16 * 3600 - conf.train_minutes_before_close_end * 60)) & \
                            (~df['price_close'].isna()) & \
                            (~df['bid_close'].isna()) & \
                            (df['seconds_to_close'] > 0)
    df.drop('second_est', axis = 1, inplace = True)
    
    ### Closing prices from Polygon "closing prints" are missing days. Merge in closing prices from daily aggregates before computing targets:
    df.drop(['daily_close_target'], axis = 1, inplace = True)
    df = df.merge(daily_agg_df, on = ['ticker', 'date'], how = 'left')
    
    if (df.loc[df['seconds_to_close'] < 120, return_prices] <= 0.0).sum().sum() > 0:
        print((df.loc[df['seconds_to_close'] < 120, return_prices] <= 0.0).sum())
        df.to_parquet('tmp.pkt', index = False)
        assert False

    ### Merge in rolling median for 20 days of daily close volume (for normalization):
    df = df.merge(daily_closing_volumes_df, on = ['ticker', 'date'], how = 'left')
    
    df['paired_rel_rmcv20'] = df['paired_qty'] / df['daily_close_size_rmedian20']
        
    ### Signed volumes based on ref_price / cont_book_clr_price signed and (normalized) paired quantity:
    for ref_price in conf.ref_prices_conv:
        for auc_price in conf.auc_prices_conv:
            df['signed_volume_%s_%s_paired_rel_rmcv20'%(ref_price, auc_price)] = np.sign(df[ref_price] - df[auc_price]) * df['paired_rel_rmcv20']
            df['signed_magnitude_volume_%s_%s_paired_rel_rmcv20'%(ref_price, auc_price)] = (df[ref_price] - df[auc_price]) / df[ref_price] * df['paired_rel_rmcv20']
    
    ### (Fixed lag) returns:
    new_cols = []
    for price in return_prices:
###        print('Computing returns for %s...'%(price))
        ### Returns:
        if price in ['ref_price', 'cont_book_clr_price', 'auct_interest_clr_price']:
            lag_returns = [1, 10, 30]
            vol_samples = [1]
        else:
            lag_returns = [1, 5, 10, 30, 60, 120, 300, 600, 3000]
            vol_samples = [1, 30]
        for lag in lag_returns:
            shifted = df.groupby(['ticker', 'date'])[price].shift(lag)
            new_cols.append(((df[price] - shifted) / shifted).rename('%s_ret_%d'%(price, lag)).astype('float32'))
        ### Log returns (temporary, for volatilities):
        for vol_sample in vol_samples:
            with np.errstate(divide='ignore'):
                logrets = np.log(df[price] / df.groupby(['ticker', 'date'])[price].shift(vol_sample)).rename('%s_logret_%d_'%(price, vol_sample)).astype('float32')
            logrets[np.isinf(logrets)] = np.nan
            new_cols.append(logrets)
            new_cols.append(logrets.where(logrets >= 0).rename('%s_logret_%d_up_'%(price, vol_sample)).astype('float32'))
            new_cols.append(logrets.where(logrets < 0).rename('%s_logret_%d_down_'%(price, vol_sample)).astype('float32'))
    
    df = df.join(pd.concat(new_cols, axis = 1))
    
    ### Volatilities:
    new_cols = []
    for price in return_prices:
        if price in ['ref_price', 'cont_book_clr_price', 'auct_interest_clr_price']:
            vol_sample_lags = [(1, 10), (1, 60)]
        else:
            vol_sample_lags = [(1, 10), (1, 60), (1, 600), (30, 3000)]
###        print('Computing volatilities for %s...'%(price))
        for (vol_sample, lag) in vol_sample_lags:
            new_cols.append(df.groupby(['ticker', 'date'])['%s_logret_%d_'%(price, vol_sample)].rolling(window=lag, min_periods=min(lag, 20)).std().reset_index(level=[0,1], drop=True).rename('%s_volatility_%d_%d'%(price, lag, vol_sample)).astype('float32'))
            up_vols = df.groupby(['ticker', 'date'])['%s_logret_%d_up_'%(price, vol_sample)].rolling(window=lag, min_periods=min(lag, 20)).std().reset_index(level=[0,1], drop=True).rename('%s_upvolatility_%d_%d'%(price, lag, vol_sample)).astype('float32')
            new_cols.append(up_vols)
            down_vols = df.groupby(['ticker', 'date'])['%s_logret_%d_down_'%(price, vol_sample)].rolling(window=lag, min_periods=min(lag, 20)).std().reset_index(level=[0,1], drop=True).rename('%s_downvolatility_%d_%d'%(price, lag, vol_sample)).astype('float32')
            new_cols.append(down_vols)
            new_cols.append(pd.Series(np.where(up_vols.isna() & down_vols.notna(), np.inf,
                     np.where(down_vols.isna() & up_vols.notna(), -1.0, ### -1.0 to differentiate between cases where vol_down == NaN versus vol_down == 0
                              down_vols / up_vols))).rename('%s_volatility_asymmetry_%d_%d'%(price, lag, vol_sample)).astype('float32')) ### .replace([-np.inf, np.inf], np.nan)

    df.drop([c for c in df.columns if 'logret' in c and c.endswith('_')], axis = 1, inplace = True)
    gc.collect()

    df = df.join(pd.concat(new_cols, axis = 1))    
    del new_cols
    del up_vols
    del down_vols
    gc.collect()
    
###    print('Computing targets (intraday feats)..')
    df = compute_targets_local(df)
    
    df['spread_mean_rmedian_20m'] = df.groupby('ticker')['spread_mean'].rolling(window=1200, min_periods=10).median().reset_index(level=0, drop = True)
    
    # Variable lag returns (for each dataframe row with horizon seconds_to_close, we add backward returns with variable lags: seconds_to_close, seconds_to_close // 2 and 2 * seconds_to_close):
    
    lag_multipliers = [1.0, 0.5, 2.0]
    
    ### At this point, we only need data of at most max(max(lag_multipliers) * conf.train_minutes_before_close_start * 60, max(conf.ra_windows_seconds)) before close for the longest lag, so drop the rest for faster processing:
    max_needed_lag = max(max(lag_multipliers) * conf.train_minutes_before_close_start * 60, max(conf.ra_windows_seconds)) + 1
    max_needed_range = (conf.train_minutes_before_close_start * 60) + max_needed_lag
    assert df.loc[df['seconds_to_close'] > max_needed_range, 'use_for_training'].sum() == 0
    df = df[df['seconds_to_close'] <= max_needed_range].reset_index(drop = True)
    
###    print('Computing variable lag returns (%s) * Horizon for prices: %s...'%(str(lag_multipliers), str(return_prices)))
    
    for col in return_prices:
        for lag_mult in lag_multipliers:
            df['%s_varret_%.1fH'%(col, lag_mult)] = np.full(len(df), np.nan, dtype=np.float32)
          
    for ticker, group in df.groupby(['ticker', 'date']):
        group_idx = group.index
        n_rows = len(group)
        base_shifts = group['seconds_to_close'].values.astype(int)
        idx = np.arange(n_rows)
    
        price_matrix = group[return_prices].values  # shape: (n_rows, len(return_prices))
    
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
            
            for i, col in enumerate(return_prices):
    ###            df.loc[group_idx, '%s_varlag_%.1f'%(col, lag_mult)] = var_lags[:, i]
                df.loc[group_idx, '%s_varret_%.1fH'%(col, lag_mult)] = backward_returns[:, i]    
                
    if 'auc_imbalance_rel_rmcv20' in conf.vol_auc_imbalances:
        df['auc_imbalance_rel_rmcv20'] = df['total_imbalance_qty'] / df['daily_close_size_rmedian20']
    df['volume_sum_rel_rmcv20'] = df['volume_sum'] / df['daily_close_size_rmedian20']
    df.drop(['total_imbalance_qty', 'paired_qty'], axis = 1, inplace = True)
    if 'rel_rmcv20' in conf.signed_vol_norm_types:
        raw_signed_vol_cols = [c for c in df.columns if 'signed_' in c and 'rel' not in c]
        for signed_vol_col in raw_signed_vol_cols:
            df['%s_rel_rmcv20'%(signed_vol_col)] = df[signed_vol_col] / df['daily_close_size_rmedian20']
            
    ### Convergence and convergence attribution features:
    ### TO DO: Add variable lag diffs for below attribution feats
    
    for w in set([1] + conf.ra_windows_seconds):
        ### delta(gap) ~= rel_imbalance_ref_far_diff10 (normalized by ref price) (and/or other rel_imbalance_*_diff*)
        for col in conf.price_auc_imbalances + conf.vol_auc_imbalances:
            if not '%s_diff%d'%(col, w) in df.columns:
                df['%s_diff%d'%(col, w)] = df.groupby(['ticker', 'date'])[col].diff(w)
                
        ### Convergence attribution feats: 
        for col in conf.ref_prices_conv + conf.auc_prices_conv:
            df['%s_absdiff%d_'%(col, w)] = df.groupby(['ticker', 'date'])[col].diff(w).abs()
        ### "Return-based": (|diff(auc)| - |diff(cont)|) / (|diff(auc)| - |diff(cont)|) for each lag
        for auc_price in conf.auc_prices_conv:
            for ref_price in conf.ref_prices_conv:
                df['ca_%s_%s_%d'%(auc_price, ref_price, w)] = (df['%s_absdiff%d_'%(auc_price, w)] - df['%s_absdiff%d_'%(ref_price, w)]) / (df['%s_absdiff%d_'%(auc_price, w)] + df['%s_absdiff%d_'%(ref_price, w)])
                
    ### "Volatility-based": (SUM_l(|diff(auc)|) - SUM_l(|diff(cont)|)) / (SUM_l(|diff(auc)|) - SUM_l(|diff(cont)|)) for each lag l
    for w in [lag for lag in conf.ra_windows_seconds if lag != 1]:
        for col in conf.ref_prices_conv + conf.auc_prices_conv:
            df['%s_sumabsdiff%d_'%(col, w)] = df.groupby(['date', 'ticker'])['%s_absdiff1_'%(col)].rolling(window=w, min_periods=w).sum().reset_index(level=[0,1], drop=True)
        for auc_price in conf.auc_prices_conv:
            for ref_price in conf.ref_prices_conv:
                df['cav_%s_%s_%d'%(auc_price, ref_price, w)] = (df['%s_sumabsdiff%d_'%(auc_price, w)] - df['%s_sumabsdiff%d_'%(ref_price, w)]) / (df['%s_sumabsdiff%d_'%(auc_price, w)] + df['%s_sumabsdiff%d_'%(ref_price, w)])
                
    df.drop([c for c in df.columns if 'absdiff' in c and c.endswith('_')], axis = 1, inplace = True) 
                
    ### These are columns we compute rolling averages (or EMAs) for:
    ra_vol_imb_cols = conf.vol_auc_imbalances + ['paired_rel_rmcv20', 'volume_sum_rel_rmcv20']
    ra_price_imb_cols = conf.price_auc_imbalances ### [c for c in df.columns if c.startswith('rel_imbalance') and not c.endswith('diff10')]
    ra_signed_volume_cols = [c for c in df.columns if 'signed' in c and 'rel' in c and not 'opposite_depth' in c]
    ra_aggression_cols = [c for c in df.columns if 'aggression' in c]
    ra_ratio_cols = [c for c in df.columns if c.startswith('ratio')]
    ra_pct_cols = [c for c in df.columns if c.startswith('pct') and not 'aggression' in c]
    ra_other_cols = ['norm_spread_mean', 'ob_imbalance_mean', 'spread_times_imbalance_mean', 'avg_trade_size', 'no_updates', 'no_trades']
    ra_all_cols = ra_vol_imb_cols + ra_price_imb_cols + ra_signed_volume_cols + ra_aggression_cols + ra_ratio_cols + ra_pct_cols + ra_other_cols
###    print('Computing rolling averages for %d features: '%(len(ra_all_cols)), ra_all_cols)
    if len(ra_all_cols) != len(set(ra_all_cols)):
        print('Err: Duplicate cols:', [(item, count) for (item, count) in Counter(ra_all_cols).items() if count > 1])
        assert False
    new_cols = []
    for col in ra_all_cols:
        for w in conf.ra_windows_seconds:
            new_cols.append(df.groupby(['date', 'ticker'])[col].rolling(window=w, min_periods=3).mean().reset_index(level=[0,1], drop=True).rename('%s_rm%d'%(col, w)).astype('float32'))
    df = df.join(pd.concat(new_cols, axis = 1))
    del new_cols
    gc.collect()
        
    return df

def compute_metrics_snp(df, target_name):
    d = {}
    gt = df['target_spx_daily_close']
    preds = df['preds']
    raw_preds = df['raw_preds']
    raw_gt = df[target_name]
    
    d['mae_price'] = mean_absolute_error(gt, preds)
    d['mape_price'] = mean_absolute_percentage_error(gt, preds)
    mask = df['spread_mean_rmedian_20m'] > 0
    d['mae_price_rel_spread'] = float(((gt - preds).abs() / df['spread_mean_rmedian_20m'])[mask].mean())
###    mask = df['spx_close_volatility_600_1'] > 0
###    d['mae_ret_rel_vol'] = float((np.abs(raw_gt - raw_preds) / df['spx_close_volatility_600_1'])[mask].mean())
    mae_rw = mean_absolute_error(gt, df['spx_close'])
    mape_rw = mean_absolute_percentage_error(gt, df['spx_close'])
    d['mae_price_rw_impr'] = mae_rw - d['mae_price']
    d['mape_price_rw_impr'] = mape_rw - d['mape_price']
    d['mae_price_rw'] = mae_rw
    d['mape_price_rw'] = mape_rw
    d['mse_price'] = mean_squared_error(gt, preds)
    d['r2_price'] = r2_score(gt, preds)
       
    return d


def compute_metrics(df, target_name):
    d = {}
    gt = df['daily_close_target']
    preds = df['preds']
    raw_preds = df['raw_preds']
    raw_gt = df[target_name]
    
    d['mae_price'] = mean_absolute_error(gt, preds)
    d['mape_price'] = mean_absolute_percentage_error(gt, preds)
    mask = df['spread_mean_rmedian_20m'] > 0
    d['mae_price_rel_spread'] = float(((gt - preds).abs() / df['spread_mean_rmedian_20m'])[mask].mean())
    mask = df['price_close_volatility_600_1'] > 0
    d['mae_ret_rel_vol'] = float((np.abs(raw_gt - raw_preds) / df['price_close_volatility_600_1'])[mask].mean())
    mae_rw = mean_absolute_error(gt, df['price_close'])
    mape_rw = mean_absolute_percentage_error(gt, df['price_close'])
    d['mae_price_rw_impr'] = mae_rw - d['mae_price']
    d['mape_price_rw_impr'] = mape_rw - d['mape_price']
    d['mae_price_rw'] = mae_rw
    d['mape_price_rw'] = mape_rw
    ### np.where(df['price_close_rstd_10m'] != 0.0, (df['daily_close_target'] - df['price_close_rmean_10m']) / df['price_close_rstd_10m'], np.nan)
    d['mse_price'] = mean_squared_error(gt, preds)
    d['r2_price'] = r2_score(gt, preds)
    
    df['weighted_gt'] = df['daily_close_target'] * df['snp_weight']
    df['weighted_preds'] = df['preds'] * df['snp_weight']
    df['weighted_rw_preds'] = df['price_close'] * df['snp_weight']
    
    grouped = df.groupby(['date', 'seconds_to_close'])
    
    df_snp_gt = grouped['daily_close_target'].mean()
    df_snp_preds = grouped['preds'].mean()
    df_snp_rw_preds = grouped['price_close'].mean()
    d['mae_snp_mean'] = float((df_snp_gt - df_snp_preds).abs().mean())
    d['mape_snp_mean'] = float(((df_snp_gt - df_snp_preds).abs() / df_snp_gt).mean())
    d['mae_snp_mean_rw'] = float((df_snp_gt - df_snp_rw_preds).abs().mean())
    d['mape_snp_mean_rw'] = float(((df_snp_gt - df_snp_rw_preds).abs() / df_snp_gt).mean())
    d['mae_snp_mean_rw_impr'] = d['mae_snp_mean_rw'] - d['mae_snp_mean']
    d['mape_snp_mean_rw_impr'] = d['mape_snp_mean_rw'] - d['mape_snp_mean']
    
    weight_sum = grouped['snp_weight'].sum()
    df_snp_gt = grouped['weighted_gt'].sum()
    df_snp_preds = grouped['weighted_preds'].sum()
    df_snp_rw_preds = grouped['weighted_rw_preds'].sum()
    d['mae_snp'] = float((df_snp_gt - df_snp_preds).abs().mean())
    d['mape_snp'] = float(((df_snp_gt - df_snp_preds).abs() / df_snp_gt).mean())
    d['mae_snp_rw'] = float((df_snp_gt - df_snp_rw_preds).abs().mean())
    d['mape_snp_rw'] = float(((df_snp_gt - df_snp_rw_preds).abs() / df_snp_gt).mean())
    d['mae_snp_rw_impr'] = d['mae_snp_rw'] - d['mae_snp']
    d['mape_snp_rw_impr'] = d['mape_snp_rw'] - d['mape_snp']
    
    return d


def eval_per_stock_model(y_pred, y_true, d, df, target_name, i):
    d['mae'] = mean_absolute_error(y_true, y_pred)
    d['mse'] = mean_squared_error(y_true, y_pred)
    d['r2'] = r2_score(y_true, y_pred)
    
    if target_name == 'target_ret_current':
        ref = df['price_close']
        preds = ((1.0 + y_pred) * ref) 
    elif target_name == 'target_logret_current':
        ref = df['price_close']
        preds = ref * np.exp(y_pred)
    elif target_name == 'target_ret_current_norm_arthm':
        ref = df['price_close']
        preds = ((1.0 + y_pred * df['seconds_to_close']) * ref)
    elif target_name == 'target_logret_current_norm_geom':
        ref = df['price_close']
        preds = ref * np.exp(y_pred * df['seconds_to_close'])
    elif target_name == 'target_zscore_10m':
        mean = df['price_close_rmean_10m']
        std = df['price_close_rstd_10m']
        preds = y_pred * std + mean
    elif target_name == 'target_zscore_10m_norm':
        mean = df['price_close_rmean_10m']
        std = df['price_close_rstd_10m']
        preds = (y_pred * df['seconds_to_close'] * std + mean)
    if target_name == 'target_ret_auc_start':
        ref = df['price_close_before_auction']
        preds = ((1.0 + y_pred) * ref) 
    elif target_name == 'target_logret_auc_start':
        ref = df['price_close_before_auction']
        preds = ref * np.exp(y_pred)
    elif target_name == 'target_ret_current_zscore_horizon':
        mean = df['horizon_mean']
        std = df['horizon_std']
        preds = y_pred * std + mean
    elif target_name == 'target_ret_current_zscore_ticker_horizon':
        mean = df['ticker_horizon_mean']
        std = df['ticker_horizon_std']
        preds = y_pred * std + mean
    elif target_name == 'daily_close_target':
        preds = y_pred
        
    select_cols = ['date', 'ticker', 'seconds_to_close', target_name, 'price_close', 'snp_weight', 'spread_mean_rmedian_20m', 'price_close_volatility_600_1']
    if target_name != 'daily_close_target':
        select_cols = select_cols + ['daily_close_target']

    df_tmp = df[select_cols].copy()
    df_tmp['preds'] = preds
    df_tmp['raw_preds'] = y_pred
        
    d.update(compute_metrics(df_tmp, target_name))
    df_tmp['fold'] = i
    df_tmp.to_parquet('preds_df_%s_f%d.pkt'%(msave_path, i), index = False)
    
    mid = (conf.fit_seconds_before_close_start + conf.fit_seconds_before_close_end) // 2
    
    d1 = compute_metrics(df_tmp.loc[df_tmp['seconds_to_close'] <= mid, :].copy(), target_name)
    d2 = compute_metrics(df_tmp.loc[df_tmp['seconds_to_close'] > mid, :].copy(), target_name)
    
    d.update({'%s_h1'%(k):v for (k, v) in d1.items()})
    d.update({'%s_h2'%(k):v for (k, v) in d2.items()})

    return d

def eval_index_model(y_pred, y_true, d, df, target_name, i):
    d['mae'] = mean_absolute_error(y_true, y_pred)
    d['mse'] = mean_squared_error(y_true, y_pred)
    d['r2'] = r2_score(y_true, y_pred)
    
    if target_name == 'target_spx_ret_current':
        ref = df['spx_close']
        preds = ((1.0 + y_pred) * ref) 
    elif target_name == 'target_spx_logret_current':
        ref = df['spx_close']
        preds = ref * np.exp(y_pred)
    elif target_name == 'target_spx_ret_current_norm_arthm':
        ref = df['spx_close']
        preds = ((1.0 + y_pred * df['seconds_to_close']) * ref)
    elif target_name == 'target_spx_logret_current_norm_geom':
        ref = df['spx_close']
        preds = ref * np.exp(y_pred * df['seconds_to_close'])
    elif target_name == 'target_spx_zscore_10m':
        mean = df['spx_close_rmean_10m']
        std = df['spx_close_rstd_10m']
        preds = y_pred * std + mean
    elif target_name == 'target_spx_zscore_10m_norm':
        mean = df['spx_close_rmean_10m']
        std = df['spx_close_rstd_10m']
        preds = (y_pred * df['seconds_to_close'] * std + mean)
    elif target_name == 'target_spx_daily_close':
        preds = y_pred
        
    select_cols = ['date', 'seconds_to_close', target_name, 'spx_close', 'spread_mean_rmedian_20m'] ### , 'spx_close_volatility_600_1'
    if target_name != 'target_spx_daily_close':
        select_cols = select_cols + ['target_spx_daily_close']
    df_tmp = df[select_cols].copy()
    df_tmp['preds'] = preds
    df_tmp['raw_preds'] = y_pred
        
    d.update(compute_metrics_snp(df_tmp, target_name))
    df_tmp['fold'] = i
    df_tmp.to_parquet('preds_snp_df_%s_f%d.pkt'%(msave_path, i), index = False)
    
    mid = (conf.fit_seconds_before_close_start + conf.fit_seconds_before_close_end) // 2
    
    d1 = compute_metrics_snp(df_tmp.loc[df_tmp['seconds_to_close'] <= mid, :].copy(), target_name)
    d2 = compute_metrics_snp(df_tmp.loc[df_tmp['seconds_to_close'] > mid, :].copy(), target_name)
    
    d.update({'%s_h1'%(k):v for (k, v) in d1.items()})
    d.update({'%s_h2'%(k):v for (k, v) in d2.items()})

    return d


def aggregate_fold_results(output_jsons):
    out = {}
    for k in output_jsons[0].keys():
        out[k] = float(np.mean([output_jsons[i][k] for i in range(len(output_jsons))]))
    return out

def print_feature_importances(features_columns, feature_imps, label_txt):
    cv_varimp_df = pd.DataFrame([[i for i in range(len(features_columns))], features_columns, feature_imps]).T
    cv_varimp_df.columns = ['feature_idx', 'feature_name', 'varimp']
    cv_varimp_df.sort_values(by='varimp', ascending=False, inplace=True)
    
    with open('%s.txt'%(label_txt), 'w') as outfile:
        print('Feature importance (%s):'%(label_txt), file=outfile)
        for line in range(len(cv_varimp_df)):
            print(cv_varimp_df.iloc[line].varimp, cv_varimp_df.iloc[line].feature_idx, cv_varimp_df.iloc[line].feature_name, file=outfile)
    cv_varimp_df.to_parquet('%s.pkt'%(label_txt), index = False)
    print('Feature imp output in %s.[pkt, txt]'%(label_txt))

def plot_shap_values(df, i, model, best_ntree_limit, valid_idx, feature_cols, target, suffix, subsample_shap_data = 1.0): ### 0.01
    if subsample_shap_data < 1.0:
        valid_idx_shap = np.sort(np.random.choice(valid_idx, size=int(subsample_shap_data * len(valid_idx)), replace = False))
    else:
        valid_idx_shap = valid_idx

    val_pool_data = df.loc[valid_idx_shap,feature_cols]
    val_pool_label = df.loc[valid_idx_shap,target]
    
    explainer = shap.TreeExplainer(model)
    shap_values_val = explainer(val_pool_data) # [0]

    if len(shap_values_val.shape) == 3:
        assert shap_values_val.shape[2] == 2 ## Assume binary classification model
        shap_values_val = shap_values_val[:,:,0]
       
    print('shap_values_val[%d]='%(i), shap_values_val, shap_values_val.values.shape, shap_values_val.base_values.shape)
    shap_val_df = pd.DataFrame({'feat': feature_cols, 'shap_val_%d'%(i): shap_values_val.values.mean(axis=0)})
    shap_val_df.to_parquet('shapeley_%s_%s_%d.pkt'%(suffix, target, i), index = False)
           
    suffix = 'shap_%s_%s_f%d'%(suffix, target, i)
        
    shap.plots.beeswarm(shap_values_val, max_display=10, show=False) ### 1000
    plt.tight_layout()
    plt.gcf().savefig('shapley_swarm_%s.png'%(suffix), format='png')
    plt.close()

    print_feature_importances(feature_cols, np.abs(shap_values_val.values).mean(axis=0), label_txt = "shapeley_%s_mean_%s_%d"%(suffix, target, i))
    print_feature_importances(feature_cols, shap_values_val.values.std(axis=0), label_txt = "shapeley_%s_std_%s_%d"%(suffix, target, i))
    print_feature_importances(feature_cols, (shap_values_val.values.max(axis=0) - shap_values_val.values.min(axis=0)), label_txt = "shapeley_%s_rng_%s_%d"%(suffix, target, i))
    
    return shap_values_val ### np.abs(shap_values_val.values).mean(axis=0)

def aggregate_and_print_fold_shap_values(shap_values, feature_cols, suffix):
    values_ = np.mean(np.stack(shap_values, axis = 0), axis = 0)
    print_feature_importances(feature_cols, values_, label_txt = "shapeley_%s_mean"%(suffix))
    
def aggregate_and_plot_fold_shap_values(shap_values, suffix):
    values_ = np.concatenate([shap_values[i].values for i in range(len(shap_values))], axis = 0)
    base_values_ = np.concatenate([shap_values[i].base_values for i in range(len(shap_values))], axis = 0)
    data_ = np.concatenate([shap_values[i].data for i in range(len(shap_values))], axis = 0)
    mean_shap = copy.deepcopy(shap_values[0])
    mean_shap.values = values_
    mean_shap.base_values = base_values_
    mean_shap.data = data_
    shap.plots.beeswarm(mean_shap, max_display=10, show=False) ### 100 ### 1000
    plt.tight_layout()
    plt.gcf().savefig('shapley_swarm_%s.png'%(suffix), format='png')
    plt.close()
    
def merge_eval_dfs(no_folds, conf, suffix=''):
    eval_dfs = []
    is_index_model = 'target_spx' in conf.target
    for i in range(no_folds):
        eval_df_name = 'preds%s_df_%s_f%d.pkt'%('_snp' if is_index_model else '', msave_path, i)
        print('Looking for %s'%(eval_df_name))
        if os.path.exists(eval_df_name):
            eval_dfs.append(pd.read_parquet(eval_df_name))
            os.remove(eval_df_name)
    eval_dfs = pd.concat(eval_dfs).reset_index(drop = True)
    eval_dfs.to_parquet('preds%s_df_%s%s.pkt'%('_snp' if is_index_model else '', msave_path, suffix), index = False)


start_time_all = time.time()

set_seed(conf.seed)

if os.path.exists('daily_closing_volumes.pkt'):
    daily_closing_volumes_df = pd.read_parquet('daily_closing_volumes.pkt')
else:
    print('daily_closing_volumes.pkt doesn\'t exist. Run get_daily_closing_volumes.py before running this script to create it.')
    assert False

if os.path.exists('daily_closing_aggregates.pkt'):
    daily_agg_df = pd.read_parquet('daily_closing_aggregates.pkt', columns = ['ticker', 'date', 'close']).rename(columns={'close': 'daily_close_target'})
    daily_agg_df['date'] = pd.to_datetime(daily_agg_df['date']).dt.date
else:
    print('daily_closing_aggregates.pkt doesn\'t exist. Run get_daily_closing_aggregates.py before running this script to create it.')
    assert False

is_per_stock_model = not 'target_spx' in conf.target
train_filename = 'train_%s.pkt'%(conf_str) if is_per_stock_model else 'trains_%s_%s_%d%d_d%d_mf%d.pkt'%(conf_str, conf.snp_weight_method, conf.use_polygon_mcap, conf.normalize_by_weight, len(conf.drop_tickers), conf.market_feats_version)
print(train_filename)
if os.path.exists(train_filename):
    df = pd.read_parquet(train_filename)
else:
    df = []
    all_files = sorted(glob.glob('%s/*%s*'%(conf.input_folder, conf.date_prefix)))
    if len(all_files) == 0:
        print('Error: No input files matching %s/*%s*'%(conf.input_folder, conf.date_prefix))
        assert False
    normalized_cols = None
    for (idx, f) in tqdm(enumerate(all_files), total=len(all_files)): ### [:1]
        print('Processing %s [%d / %d]...'%(f, idx+1, len(all_files)))
        cache_name = f.split('/')[-1].replace('.pkt', '_%s.pkt'%(conf_str.replace('%s_'%(conf.date_prefix), '')))
        if os.path.exists(cache_name):
            print('Reading cached features from %s'%(cache_name))
            df_ = pd.read_parquet(cache_name)
            if len([c for c in df_.columns if 'target' in c]) > 0:
                to_drop = ['horizon_mean', 'horizon_std', 'ticker_horizon_mean', 'ticker_horizon_std', 'price_close_rmean_10m', 'price_close_rstd_10m']
                df_.drop([c for c in df_.columns if 'target' in c or c in to_drop], axis = 1, inplace = True)
        else:
            df_ = pd.read_parquet(f)
            if normalized_cols is None:
                normalized_cols = ['norm_spread_mean', 'norm_spread_std', 'norm_spread_skew', 'no_updates', 'no_trades', 'avg_trade_size', 'seconds_to_close'] +\
                            [c for c in df_.columns if 'aggression' in c] +\
                            [c for c in df_.columns if 'pct' in c] +\
                            [c for c in df_.columns if 'signed' in c and 'rel' in c] +\
                            [c for c in df_.columns if 'rel_imbalance' in c] +\
                            [c for c in df_.columns if 'auc_imbalance' in c] +\
                            [c for c in df_.columns if 'ob_imbalance' in c] +\
                            [c for c in df_.columns if 'spread_times_imbalance' in c] +\
                            [c for c in df_.columns if c.startswith('ratio')]
                for unused_col in [ct for ct in all_aggression_cutoffs if ct != conf.aggression_cutoff]:
                    drop_cols = drop_cols + [c for c in df_.columns if '_%s_%.1f'%(unused_col, conf.aggression_margin) in c]
                for unused_col in [c for c in all_aggression_types if c not in conf.aggression_types]:
                    if unused_col == 'sign':
                        drop_cols_ = [c for c in df_.columns if c.startswith('aggression_') and not 'magnitude' in c]
                    elif unused_col == 'mag':
                        drop_cols_ = [c for c in df_.columns if c.startswith('aggression_') and 'magnitude' in c]
                    elif unused_col == 'hard':
                        drop_cols_ = [c for c in df_.columns if c.startswith('hard_aggression_')]
                    elif unused_col == 'sq':
                        drop_cols_ = [c for c in df_.columns if c.startswith('sq_aggression_')]
                    elif unused_col == 'nl':
                        drop_cols_ = [c for c in df_.columns if c.startswith('nl_aggression_')]
                    else:
                        assert False
                    print('Dropping %d features related to aggression type %s: '%(len(drop_cols_), unused_col), drop_cols_)
                    drop_cols = drop_cols + drop_cols_
                for unused_col in [ct for ct in all_signed_vol_types if ct not in conf.signed_vol_types]:
                    drop_cols = drop_cols + [c for c in df_.columns if c.startswith(unused_col)]
                for unused_col in [ct for ct in all_signed_vol_norm_types if ct not in conf.signed_vol_norm_types]:
                    print('Dropping %d signed vol norm type (%s): '%(len([c for c in df_.columns if unused_col in c]), unused_col), [c for c in df_.columns if unused_col in c])
                    drop_cols = drop_cols + [c for c in df_.columns if c.endswith(unused_col)]
                for unused_col in [ct for ct in all_price_auc_imbalances if ct not in conf.price_auc_imbalances]:
                    print('Dropping price_auc_imbalances (%s): '%(unused_col), [c for c in df_.columns if unused_col in c])
                    drop_cols = drop_cols + [c for c in df_.columns if unused_col in c]
                for unused_col in [ct for ct in all_vol_auc_imbalances if ct not in conf.vol_auc_imbalances]:
                    print('Dropping vol_auc_imbalances (%s): '%(unused_col), [c for c in df_.columns if unused_col in c])
                    drop_cols = drop_cols + [c for c in df_.columns if unused_col in c]
                if conf.drop_irregular:
                    drop_cols = drop_cols + [c for c in df_.columns if 'irregular' in c]
                assert len([c for c in normalized_cols if c in raw_cols]) == 0
                raw_cols = [c for c in raw_cols if c not in drop_cols]
                normalized_cols = [c for c in normalized_cols if c not in drop_cols]
                drop_cols = list(set(drop_cols))
                print('drop_cols=', drop_cols)
                print('Dropping %d cols, we have %d raw cols and %d normalized cols'%(len(drop_cols), len(raw_cols), len(normalized_cols)))
            df_.drop(drop_cols, axis = 1, inplace = True)
    
            df_ = compute_features(df_, conf.return_prices, daily_closing_volumes_df, daily_agg_df)
            
            if conf.keep_training_rows_only:
                df_ = df_[df_['use_for_training']].reset_index(drop = True)
            elif conf.keep_seconds_before_close > 0:
                ### Only keep last conf.keep_seconds_before_close seconds (by default 30 mins):
                df_ = df_[df_['seconds_to_close'] <= conf.keep_seconds_before_close].reset_index(drop = True)
            if not conf.drop_irregular:
                df_[['ratio_irregular_volume_skew', 'ratio_irregular_price_skew']] = df_[['ratio_irregular_volume_skew', 'ratio_irregular_price_skew']].clip(lower=-2, upper=2)
            float_cols = df_.dtypes[df_.dtypes == 'float64'].index
            if conf.convert_to_f16:
                ranges = (df_[float_cols].max() - df_[float_cols].min())
                float_cols_f32 = list(ranges[ranges > 1e3].index)
                float_cols_f32 = float_cols_f32 + [c for c in float_cols if 'norm_spread' in c]
                float_cols_f16 = [c for c in float_cols if c not in float_cols_f32]
                df_[float_cols_f32] = df_[float_cols_f32].astype('float32')
                df_[float_cols_f16] = df_[float_cols_f16].astype('float16')
            else:
                df_[float_cols] = df_[float_cols].astype('float32')
            df_.to_parquet(cache_name, index = False)
        df.append(df_)
    del df_
    df = pd.concat(df).reset_index(drop = True)
    gc.collect()
    
    df = df.sort_values(['ticker', 'second']).reset_index(drop=True)
            
    ### Rolling mean for 20 days of norm_spread (2 * (ask - bid) / (ask + bid) == spread / midpoint), no_updates and no_trades:
    seconds_per_day_array = df.groupby(['date', 'ticker'])['second'].nunique().unique()
    assert len(seconds_per_day_array) == 1
    seconds_per_day = int(seconds_per_day_array[0])
    df['norm_spread_rmean20'] = df.groupby('ticker')['norm_spread_mean'].apply(lambda x: x.shift(1).rolling(window=20 * seconds_per_day, min_periods=10 * seconds_per_day).mean()).reset_index(drop=True)
    df['no_updates_rmean20'] = df.groupby('ticker')['no_updates'].apply(lambda x: x.shift(1).rolling(window=20 * seconds_per_day, min_periods=10 * seconds_per_day).mean()).reset_index(drop=True)
    df['no_trades_rmean20'] = df.groupby('ticker')['no_trades'].apply(lambda x: x.shift(1).rolling(window=20 * seconds_per_day, min_periods=10 * seconds_per_day).mean()).reset_index(drop=True)
    for col in [c for c in df.columns if c.startswith('no_updates') and c != 'no_updates_rmean20']:
        df[col] = df[col] / df['no_updates_rmean20']
    for col in [c for c in df.columns if c.startswith('no_trades') and c != 'no_trades_rmean20']:
        df[col] = df[col] / df['no_trades_rmean20']
    df.drop(['no_updates_rmean20', 'no_trades_rmean20'], axis = 1, inplace = True)
    
    float_cols = df.dtypes[df.dtypes == 'float64'].index
    df[float_cols] = df[float_cols].astype('float32')
    
    print(df)
    
    print(df.loc[df['use_for_training'], [c for c in df.columns if conf.target in c]].isna().sum())
    
    print('Writing output in train_%s.pkt...'%(conf_str))
    df.to_parquet(train_filename, index = False)
 
print('Feature engineering took %.2f minutes'%((time.time() - start_time_all) / 60))
    
assert df['use_for_training'].mean() == 1.0

if conf.start_date is not None:
    df = df[df['date'] >= pd.to_datetime(conf.start_date).date()].reset_index(drop = True)

if conf.end_date is not None:
    df = df[df['date'] <= pd.to_datetime(conf.end_date).date()].reset_index(drop = True)

if conf.do_corrs:
    print('Computing corrs...')
    
    num_cols = list(df.dtypes[df.dtypes == 'float32'].index) + list(df.dtypes[df.dtypes == 'int32'].index)
    targets = [c for c in num_cols if 'target' in c]
    feats = [c for c in num_cols if 'target' not in c and c not in conf.non_feats]
    max_corrs = {}
    top_feats = {}

    with pd.option_context('display.max_rows', None):
        print(df.isna().sum().sort_values())
    
    corr_cols = num_cols ### feats + [target]
    xCorr = df[corr_cols].corr()
    xCorr.to_parquet('corrs_%s.pkt'%(conf_str))
    xCorr.abs().to_parquet('corrs_abs_%s.pkt'%(conf_str))
    xCorr_abs = xCorr.abs()
    
    ### For clustering to work, iteratively remove variables with most NaN correlations, until we find a maximal subset of variables with non-NaN correlations among them:
    invalid = []
    valid = list(xCorr_abs.columns)
    max_nan = xCorr_abs.loc[valid, valid].isna().sum().max()
    while max_nan > 0:
###        print('max_nan=%d, len(valid)=%d, len(invalid)=%d'%(max_nan, len(valid), len(invalid)))
        nan_corrs = xCorr_abs.loc[valid, valid].isna().sum()
        invalid = invalid + list(nan_corrs[nan_corrs == max_nan].index)
        valid = [c for c in xCorr_abs.columns if c not in invalid]
        max_nan = xCorr_abs.loc[valid, valid].isna().sum().max()
        
    print('Keeping %d variables, after ignoring %d variables with many NaN correlations: '%(len(valid), len(invalid)), invalid)  
    corr_cols = valid
    feats = [c for c in feats if c in valid]
    
    for target in targets:
        with pd.option_context('display.max_rows', None):
            xCorr[target].sort_values(ascending = False)
        xCorr_abs_ = xCorr_abs.loc[feats + [target],feats + [target]]
        max_corrs[target] = float(xCorr_abs_[xCorr_abs_!=1.0][target].max())
        top_feats[target] = xCorr_abs_[xCorr_abs_!=1.0][target].sort_values(ascending = False).head(10).to_dict()
        
    xCorr_abs = xCorr_abs.loc[valid, valid]

    pairwise_distances = sch.distance.pdist(xCorr_abs)
    linkage = sch.linkage(pairwise_distances, method='complete')
    idx = getQuasiDiag(linkage)
    diag = xCorr_abs.iloc[idx, :].T.iloc[idx, :]
    print(diag)
    sns.set(rc={'figure.figsize':(140.4, 99.24)}) ### 23.4, 16.54
    ax = sns.heatmap(diag)
    target_cols = [c for c in xCorr_abs.columns if 'target' in c]
    for label in ax.get_xticklabels():
        if label.get_text() in target_cols:
            label.set_color('red')
###            label.set_fontweight('bold')
    for label in ax.get_yticklabels():
        if label.get_text() in target_cols:
            label.set_color('red')
###            label.set_fontweight('bold')
    plt.gcf().savefig('corr_abs_clustered_1_%s.png'%(conf_str), format='png')
    plt.close()
    
    sns.set(rc={'figure.figsize':(140.4, 99.24)})
    dendrogram(linkage, labels=corr_cols)
    ax = plt.gca()
    for label in ax.get_xticklabels():
        if label.get_text() in target_cols:
            label.set_color('red')
###            label.set_fontweight('bold')
    plt.title("Hierarchical Clustering Dendrogram")
    plt.xlabel("Sample index or (cluster size)")
    plt.ylabel("Distance")
    plt.gcf().savefig('dendogram_%s.png'%(conf_str), format='png')
    plt.close()
    
    clusters = cluster_corr(xCorr_abs)
    sns.set(rc={'figure.figsize':(140.4, 99.24)})
    ax = sns.heatmap(clusters)
    for label in ax.get_xticklabels():
        if label.get_text() in target_cols:
            label.set_color('red')
###            label.set_fontweight('bold')
    for label in ax.get_yticklabels():
        if label.get_text() in target_cols:
            label.set_color('red')
###            label.set_fontweight('bold')
    plt.gcf().savefig('corr_abs_clustered_2_pearson_%s.png'%(conf_str), format='png')
    plt.close()

    max_corrs = dict(sorted(max_corrs.items(), key=lambda item: item[1], reverse=True)) 
    print('max_corrs=', max_corrs)
    print('top_feats=', {k:top_feats[k] for k in max_corrs.keys()})

if conf.do_train:
    if conf.fit_seconds_before_close_start < conf.train_minutes_before_close_start * 60 or conf.fit_seconds_before_close_end > conf.train_minutes_before_close_end * 60:
        df = df[(df['seconds_to_close'] <= conf.fit_seconds_before_close_start) & (df['seconds_to_close'] >= conf.fit_seconds_before_close_end)].reset_index(drop = True)
    
    if is_per_stock_model:
        if len(conf.drop_tickers) > 0:
            df = df[~df['ticker'].isin(conf.drop_tickers)].reset_index(drop = True)
    
        listed_by_date_dfs = pd.read_csv('listed_by_date_df.csv')
        listed_by_date_dfs.rename(columns = {'Symbol': 'ticker', 'listed': 'listing_exchange'}, inplace = True)
        listed_by_date_dfs['date'] = pd.to_datetime(listed_by_date_dfs['date']).dt.date
        df = df.merge(listed_by_date_dfs, on = ['ticker', 'date'], how = 'left')
        
        if conf.use_exchange is not None:
            df = df[df['listing_exchange'] == conf.use_exchange].reset_index(drop = True)
        else:
            df = df[df['listing_exchange'].isin(['XNAS', 'XNYS'])].reset_index(drop = True)
        
        if conf.drop_nan_rolling_windows:
            ### Some features will be NaN due to rolling windows, drop them:
            print('Dropping %d / %d rows with NaN rolling window features in period [%s, %s]'%(df['no_trades'].isna().sum(), len(df),
                                                                                               df.loc[df['no_trades'].isna(), 'date'].min(),
                                                                                               df.loc[df['no_trades'].isna(), 'date'].max()))
            df = df[~df['no_trades'].isna()].reset_index(drop = True)
        
        if conf.empty_seconds_quantile > 0:
            empty_seconds_df = df[df['volume_sum'] == 0.0].groupby(['ticker', 'date'])['seconds_to_close'].nunique().reset_index().rename(columns = {'seconds_to_close': 'empty_seconds'})
            df = df.merge(empty_seconds_df, on = ['ticker', 'date'], how = 'left')
            quantile = df['empty_seconds'].quantile(conf.empty_seconds_quantile)
            drop_mask = (df['empty_seconds'] >= quantile)
            no_dropped_tickers = df.loc[drop_mask, 'ticker'].nunique()
            no_dropped_dates = df.loc[drop_mask, 'date'].nunique()
            print('Dropping %d (%.2f) rows (%d tickers, %d dates) with empty_seconds > %.5f (q %.3f)'%(drop_mask.sum(), drop_mask.sum() / len(df), no_dropped_tickers, no_dropped_dates, quantile, conf.empty_seconds_quantile))
            df = df[df['empty_seconds'] < quantile].reset_index(drop = True)
            del df['empty_seconds']
    
        if conf.volume_sum_quantile > 0:
            volume_sum_df = df.groupby(['date', 'ticker'])['volume_sum'].sum().reset_index().rename(columns = {'volume_sum': 'daily_volume_sum'})
            df = df.merge(volume_sum_df, on = ['ticker', 'date'], how = 'left')
            quantile = df['daily_volume_sum'].quantile(conf.volume_sum_quantile)
            drop_mask = (df['daily_volume_sum'] <= quantile)
            no_dropped_tickers = df.loc[drop_mask, 'ticker'].nunique()
            no_dropped_dates = df.loc[drop_mask, 'date'].nunique()
            print('Dropping %d (%.2f) rows (%d tickers, %d dates) with daily_volume_sum <= %.5f (q %.3f)'%(drop_mask.sum(), drop_mask.sum() / len(df), no_dropped_tickers, no_dropped_dates, quantile, conf.volume_sum_quantile))
            df = df[df['daily_volume_sum'] > quantile].reset_index(drop = True)
            del df['daily_volume_sum']
                
    ###    df['daily_close_target'] = df['daily_close_target'].fillna(df.groupby(['ticker', 'date'])['daily_close_target'].transform('first'))
    ###    df = df.dropna(subset = 'daily_close_target').reset_index(drop = True)
    
        ### Closing prices from Polygon "closing prints" are missing days. Merge in closing prices from daily aggregates and recompute targets
        if len([c for c in df.columns if 'target' in c]) > 0:
            to_drop = ['horizon_mean', 'horizon_std', 'ticker_horizon_mean', 'ticker_horizon_std', 'price_close_rmean_10m', 'price_close_rstd_10m']
            to_drop = [c for c in to_drop if c in df.columns]
            df.drop([c for c in df.columns if 'target' in c] + to_drop, axis = 1, inplace = True)
        daily_agg_df = pd.read_parquet('daily_closing_aggregates.pkt')
        daily_agg_df['date'] = pd.to_datetime(daily_agg_df['date']).dt.date
        df = df.merge(daily_agg_df[['ticker', 'date', 'close']].rename(columns={'close': 'daily_close_target'}), on = ['ticker', 'date'], how = 'left')
        ### print(df.loc[~df['daily_close_target'].isna(), ['ticker', 'date', 'second']].groupby(['ticker', 'date'])['second'].size().sort_values())
        
        if conf.target != 'daily_close_target':
            if conf.target in ['target_ret_current_zscore_horizon', 'target_ret_current_zscore_ticker_horizon']:
                df = compute_targets_global(df, target_types = [conf.target])
            else:
                df = compute_targets_local(df, target_types = [conf.target])
    else:
        unused_targets = [c for c in df.columns if c.startswith('target_spx') and c not in [conf.target, 'target_spx_daily_close']]
        df.drop(unused_targets, axis = 1, inplace = True)
        
    with pd.option_context('display.max_rows', None):
        print(df.isna().sum().sort_values())
        
    if df[conf.target].isna().sum() > 0:
        print('Warn: Dropping %d rows with NaN target %s!'%(df[conf.target].isna().sum(), conf.target))
        df = df.dropna(subset=[conf.target]).reset_index(drop = True)
        
    conf.huber_delta = stats.median_abs_deviation(df[conf.target], scale='normal')
    print('Set huber_delta to %.7f'%(conf.huber_delta))
    
    if not is_per_stock_model:
        df = df.sort_values('second').reset_index(drop=True)
        drop_market_feats = []
        if conf.target != 'target_spx_daily_close':
###            drop_market_feats = drop_market_feats + ['spx_close', 'spy_close', 'spy_vwap']
            conf.non_feats = conf.non_feats + ['spx_close', 'spy_close', 'spy_vwap', 'target_spx_daily_close']
            target_ref_prices = target_ref_prices + ['spx_close', 'target_spx_daily_close']
            if 'rmean_10m' in conf.target:
                target_ref_prices = target_ref_prices + ['spx_close_rmean_10m', 'spx_close_rstd_10m']
            ### Normalize 'arb_close':
            df['arb_close'] = df['arb_close'] / df['spx_close']
###        if conf.include_market_feats is not None:
###            drop_market_feats = [c for c in df.columns if (c.startswith('spx_') or c.startswith('spy_') or c.startswith('arb_')) and not c in (conf.include_market_feats + conf.non_feats + target_ref_prices)]
        drop_market_feats = [c for c in drop_market_feats if c in df.columns]
        if len(drop_market_feats) > 0:
            print('Dropping %d non-selected market feats for SnP model: '%(len(drop_market_feats)), drop_market_feats)
            df.drop(drop_market_feats, axis = 1, inplace = True)
        print(df.isna().mean().sort_values())
        print('Training index model with seconds_to_close in [%d, %d], %d days (%s, %s)..'%(df['seconds_to_close'].min(), df['seconds_to_close'].max(), df['date'].nunique(), df['date'].min(), df['date'].max()))        
    else:
        df = df.sort_values(['second', 'ticker']).reset_index(drop=True)
        market_cap_weight_col = 'market_cap_4' if conf.use_polygon_mcap else 'market_cap'
        keep_columns = ['ticker', 'date', 'weight_reg_slsqp', 'market_cap', 'market_cap_4', 'weighted_shares_outstanding']
        snpw_df = pd.read_parquet(conf.snp_weights_file).rename(columns={'Symbol': 'ticker'})
        snpw_df['date']  = pd.to_datetime(snpw_df['date']).dt.date
        snpw_df = snpw_df.sort_values(['date', 'ticker']).reset_index(drop = True)
        snpw_df[['market_cap', 'market_cap_4', 'weighted_shares_outstanding']] = snpw_df.groupby('ticker')[['market_cap', 'market_cap_4', 'weighted_shares_outstanding']].ffill()
        keep_columns = [c for c in keep_columns if c in snpw_df.columns]
        snpw_df = snpw_df[keep_columns]
        snpw_df['snp_market_cap'] = snpw_df['date'].map(snpw_df.groupby('date')[market_cap_weight_col].sum().to_dict())
        snpw_df['snp_weight'] = snpw_df[market_cap_weight_col] / snpw_df['snp_market_cap']
        snpw_df.drop(['market_cap', 'market_cap_4'], axis = 1, inplace = True)
        if snpw_df['snp_weight'].isna().sum() > 0:
    ###        assert False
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
        
        if conf.snp_weight_quantile > 0:
            quantile = df['snp_weight'].quantile(conf.snp_weight_quantile)
            drop_mask = (df['snp_weight'] <= quantile)
            no_dropped_tickers = df.loc[drop_mask, 'ticker'].nunique()
            no_dropped_dates = df.loc[drop_mask, 'date'].nunique()
            print('Dropping %d (%.2f) rows (%d tickers, %d dates) with snp_weight <= %.5f (q %.3f)'%(drop_mask.sum(), drop_mask.sum() / len(df), no_dropped_tickers, no_dropped_dates, quantile, conf.snp_weight_quantile))
            df = df[df['snp_weight'] > quantile].reset_index(drop = True)
                
        if conf.use_market_feats:
            if conf.market_feats_version == 1:
                mf_files = ['spx_1s_2025_market_feats.pkt', 'spy_1s_market_feats.pkt']
            elif conf.market_feats_version == 2:
                mf_files = ['spx_1s_market_feats_3.pkt', 'spy_1s_market_feats_3.pkt']
            elif conf.market_feats_version == 3:
                mf_files = ['spx_1s_market_feats_4.pkt', 'spy_1s_market_feats_4.pkt', 'all_1s_market_feats_4.pkt']
            elif conf.market_feats_version == 4:
                mf_files = ['spx_1s_market_feats_5.pkt', 'spy_1s_market_feats_5.pkt', 'all_1s_market_feats_5.pkt']
            elif conf.market_feats_version == 5:
                mf_files = ['spx_1s_market_feats_7.pkt', 'spy_1s_market_feats_7.pkt', 'all_1s_market_feats_7.pkt']
            else:
                mf_files = ['spx_1s_market_feats_%d.pkt'%(conf.market_feats_version), 'spy_1s_market_feats_%d.pkt'%(conf.market_feats_version), 'all_1s_market_feats_%d.pkt'%(conf.market_feats_version)]
            for market_df_file in mf_files:
                market_df = pd.read_parquet(market_df_file)
                keep_market_feats = [c for c in market_df.columns if c not in ['second']] ### [c for c in market_df.columns if c in conf.include_market_feats] + ['date', 'seconds_to_close']
                df = df.merge(market_df[keep_market_feats], on = ['date', 'seconds_to_close'], how = 'left')
            spx_cols = [c for c in df.columns if c.startswith('spx')]
            spy_cols = [c.replace('spx_', 'spy_') for c in spx_cols]
            print(df[spx_cols].isna().mean().sort_values())
            print(df[spy_cols].isna().mean().sort_values())
            if conf.normalize_by_market:
                no_normalized = 0
                for suffix in [c.replace('spx_close_', '') for c in spx_cols if c not in ['spx_ret_open']]:
                    for basic_col in [c for c in df.columns if c.endswith(suffix) and not c.startswith('spx_') and not c.startswith('spy_') and not c.startswith('arb_')]:
                        if conf.beta_adjust_by_market:
                            df[basic_col] = df[basic_col] - df['snp_weight'] * df['%s_close_%s'%(conf.normalize_by_market_index, suffix)]
                        else:
                            df[basic_col] = df[basic_col] - df['%s_close_%s'%(conf.normalize_by_market_index, suffix)]
                        no_normalized += 1
                print(df['%s_close_%s'%(conf.normalize_by_market_index, suffix)].isna().mean())
                print('no_normalized=%d'%(no_normalized))
            drop_market_feats = [c for c in df.columns if (c.startswith('spx_') or c.startswith('spy_') or c.startswith('arb_')) and not c in conf.include_market_feats]
            ### Always drop raw prices:
            drop_market_feats = list(set(drop_market_feats + [c for c in df.columns if c in ['spx_close', 'spy_close', 'spy_vwap']]))
            print('Dropping %d non-selected market feats for per stock model: '%(len(drop_market_feats)), drop_market_feats)
            df.drop(drop_market_feats, axis = 1, inplace = True)
            print(df[[c for c in df.columns if c.startswith('spx_') or c.startswith('spy_') or c.startswith('arb_')]].isna().mean().sort_values())          

        print('Training per-stock model with seconds_to_close in [%d, %d], %d days (%s, %s), %d tickers..'%(df['seconds_to_close'].min(), df['seconds_to_close'].max(), df['date'].nunique(), df['date'].min(), df['date'].max(), df['ticker'].nunique()))
    
    num_cols = list(df.dtypes[df.dtypes == 'float32'].index) + list(df.dtypes[df.dtypes == 'int32'].index) ### + list(df.dtypes[df.dtypes == 'float64'].index)
    targets = [conf.target]
    feature_cols = [c for c in num_cols if 'target' not in c and c not in conf.non_feats]
    cat_cols = []
    top_feats = feature_cols
    
    print('top_feats_before_dropping = ', top_feats)
    
    top_feats = [c for c in top_feats if c not in idx_cols + conf.non_feats]
    if conf.target not in ['daily_close_target', 'target_spx_daily_close']:
        top_feats = [c for c in top_feats if c not in raw_cols]
    if not conf.use_rets:
        top_feats = [c for c in top_feats if not '_ret_' in c]
    if not conf.use_varrets:
        top_feats = [c for c in top_feats if not '_varret_' in c]
    if not conf.use_leaks:
        top_feats = [c for c in top_feats if c not in conf.leaks]
        
    if len(conf.exclude_feat_particles) > 0:
        for part in conf.exclude_feat_particles:
            part_feats = [c for c in top_feats if part in c and not c in conf.include_market_feats]
            print('Excluding %d feats matching %s: '%(len(part_feats), part), part_feats)
            top_feats = [c for c in top_feats if c not in part_feats]

    if len(conf.exclude_feat_prefixes) > 0:
        for part in conf.exclude_feat_prefixes:
            if not is_per_stock_model and part == 'stock':
                part_feats = [c for c in df.columns if not 'target' in c and not c.startswith('spx_') and not c.startswith('spy_') and not c.startswith('arb_') and c not in (['second', 'date', 'seconds_to_close', 'use_for_training'] + conf.include_market_feats)]
            else:
                part_feats = [c for c in top_feats if c.startswith(part) and not c in conf.include_market_feats]
            print('Excluding %d feats matching prefix %s: '%(len(part_feats), part), part_feats)
            top_feats = [c for c in top_feats if c not in part_feats]

    if len(conf.exclude_feat_suffixes) > 0:
        for part in conf.exclude_feat_suffixes:
            part_feats = [c for c in top_feats if c.endswith(part) and not c in conf.include_market_feats]
            print('Excluding %d feats matching suffix %s: '%(len(part_feats), part), part_feats)
            top_feats = [c for c in top_feats if c not in part_feats]
            
    for unused_price in [c for c in conf.return_prices if c not in conf.return_prices_train]:
        remove_feats = [c for c in df.columns if c == unused_price or (unused_price in c and ('ret' in c or 'volatility' in c))]
        remove_feats = [c for c in remove_feats if c != 'price_close_volatility_600_1' and not c in conf.include_market_feats] ### we need this one for metric computations
        print('Excluding %d feats related to price %s: '%(len(remove_feats), unused_price), remove_feats)
        top_feats = [c for c in top_feats if c not in remove_feats]

    for unused in [c for c in conf.aggression_types if c not in conf.aggression_types_train]:
        if unused == 'sign':
            remove_feats = [c for c in df.columns if c.startswith('aggression_') and not 'magnitude' in c]
        elif unused == 'mag':
            remove_feats = [c for c in df.columns if c.startswith('aggression_') and 'magnitude' in c]
        elif unused == 'hard':
            remove_feats = [c for c in df.columns if c.startswith('hard_aggression_')]
        elif unused == 'sq':
            remove_feats = [c for c in df.columns if c.startswith('sq_aggression_')]
        elif unused == 'nl':
            remove_feats = [c for c in df.columns if c.startswith('nl_aggression_')]
        else:
            assert False
        print('Excluding %d feats related to aggression type %s: '%(len(remove_feats), unused), remove_feats)
        top_feats = [c for c in top_feats if c not in remove_feats]

    for unused in [c for c in conf.signed_vol_types if c not in conf.signed_vol_types_train]:
        remove_feats = [c for c in df.columns if c.startswith(unused)]
        print('Excluding %d feats related to signed vol type %s: '%(len(remove_feats), unused), remove_feats)
        top_feats = [c for c in top_feats if c not in remove_feats]
        
    for unused in [c for c in conf.signed_vol_norm_types if c not in conf.signed_vol_norm_types_train]:
        remove_feats = [c for c in df.columns if c.endswith(unused)]
        print('Excluding %d feats related to signed vol norm type %s: '%(len(remove_feats), unused), remove_feats)
        top_feats = [c for c in top_feats if c not in remove_feats]
        
    for unused in [c for c in conf.price_auc_imbalances if c not in conf.price_auc_imbalances_train]:
        remove_feats = [c for c in df.columns if c.startswith(unused)]
        print('Excluding %d feats related to price auc imbalances %s: '%(len(remove_feats), unused), remove_feats)
        top_feats = [c for c in top_feats if c not in remove_feats]
        
    for unused in [c for c in conf.vol_auc_imbalances if c not in conf.vol_auc_imbalances_train]:
        remove_feats = [c for c in df.columns if c.startswith(unused)]
        print('Excluding %d feats related to price auc imbalances %s: '%(len(remove_feats), unused), remove_feats)
        top_feats = [c for c in top_feats if c not in remove_feats]

    if not conf.use_weight_as_feature:
        print('Excluding snp_weight from features.')
        top_feats = [c for c in top_feats if c != 'snp_weight']

    dropped = [c for c in feature_cols if c not in top_feats]
    print('Dropped %d feats: '%(len(dropped)), dropped)

    print('feature_cols=', top_feats, len(top_feats))
    print('cat_cols=', cat_cols)
    print('target=', conf.target)
    
    df.drop([c for c in df.columns if not c in top_feats + idx_cols + target_ref_prices + market_cap_cols + ['date'] and 'target' not in c], axis = 1, inplace = True)
    
    split_indices = get_cv_indices(df, conf.cv_method, folds=conf.folds, folds_head=conf.folds_head,
                               cpcv_test_groups=conf.cpcv_test_groups, embargo_train_test=conf.embargo_train_test,
                               max_train_group_size=conf.max_train_group_size,
                               max_valid_group_size=conf.max_valid_group_size,
                               max_test_group_size=conf.max_test_group_size,
                               ensemble_nested_folds=conf.ensemble_nested_folds,
                               kfold_shuffle=conf.kfold_shuffle, seed=conf.seed,
                               time_column = 'date', do_plots=False) ### True
    
    for (i, indices) in enumerate(split_indices):
        if conf.cv_method in ['cpcv', 'pgts']:
            (train_idx, valid_idx, _) = indices
        elif conf.cv_method in ['cpcv_pgts_nested', 'pgts_nested']:
            (train_idx_inner, valid_idx_inner, embargo_idx_inner, test_idx_outer, embargo_idx_outer, outer_fold_idx) = indices
        else:
            (train_idx, valid_idx) = indices
        if conf.cv_method not in ['cpcv_pgts_nested', 'pgts_nested']:
            print('Fold %d has %d / %d rows in train / val, val = [%s, %s]'%(i, len(train_idx), len(valid_idx), df.loc[valid_idx, 'date'].min(), df.loc[valid_idx, 'date'].max()))
        else:
            print('Fold %d (%d) has %d / %d / %d rows in train / val / test, train = [%s, %s], val = [%s, %s], test = [%s, %s]'%(i, outer_fold_idx, len(train_idx_inner), len(valid_idx_inner), len(test_idx_outer),
                                                                                                          df.loc[train_idx_inner, 'date'].min(), df.loc[train_idx_inner, 'date'].max(),
                                                                                                          df.loc[valid_idx_inner, 'date'].min(), df.loc[valid_idx_inner, 'date'].max(),
                                                                                                          df.loc[test_idx_outer, 'date'].min(), df.loc[test_idx_outer, 'date'].max()))
    
    output_jsons = []
    all_models = []
    if conf.cv_method in ['cpcv_pgts_nested', 'pgts_nested']:
        outer_preds = {j:[] for j in range(conf.folds)}
        outer_gt_idxs = {}
    if conf.do_plot_shap_values:
        all_shap_values_val = []
    for (i, indices) in enumerate(split_indices):
        if conf.cv_method in ['cpcv', 'pgts']:
            (train_idx, valid_idx, _) = indices
        elif conf.cv_method in ['cpcv_pgts_nested', 'pgts_nested']:
            (train_idx_inner, valid_idx_inner, embargo_idx_inner, test_idx_outer, embargo_idx_outer, outer_fold_idx) = indices
            train_idx = train_idx_inner
            valid_idx = valid_idx_inner
            test_idx = test_idx_outer
            outer_gt_idxs[outer_fold_idx] = test_idx
        else:
            (train_idx, valid_idx) = indices

        print('Training fold %d: %d/%d rows:'%(i, len(df), len(train_idx)))
        
        tparams_ = tparams.copy()
        train_dataset = lgb.Dataset(df.loc[train_idx, top_feats],
                                    df.loc[train_idx, conf.target],
                                    categorical_feature = None)
        
        val_dataset = lgb.Dataset(df.loc[valid_idx, top_feats],
                                  df.loc[valid_idx, conf.target],
                                  categorical_feature = None)
        
        greater_is_better = False
        feval = None
        if 'metric' in tparams_:
            if tparams_['metric'] == 'custom_mae':
                feval = lgb_custom_mae_score
                greater_is_better = False
                tparams_['metric'] = 'custom'
                    
        all_callbacks = []
        if 'early_stopping_rounds' in tparams_:
            all_callbacks.append(SaveModelCallback(msave_path = msave_path, i = i,
                                                   early_stopping_rounds = tparams_['early_stopping_rounds'],
                                                   greater_is_better = greater_is_better))

        print('tparams = ', tparams_)
        model = lgb.train(params = tparams_, 
                          train_set = train_dataset, 
                          valid_sets = val_dataset, 
                          callbacks = all_callbacks,
                          feval = feval)
        ### Checkpoint and reload best model from disk:
    ###    best_iteration = model.best_iteration
    ###    model.save_model('%s_best_%d'%(msave_path, i), num_iteration=best_iteration)
    ###    model = lgb.Booster(model_file='%s_best_%d'%(msave_path, i))
    ###    model.best_iteration = best_iteration
        print('model.best_iteration=', model.best_iteration)
                
        if conf.do_plot_shap_values:
            all_shap_values_val.append(plot_shap_values(df, i, model, model.best_iteration,
                                                        valid_idx, top_feats, conf.target,
                                                        '%s_%d_%d_%s'%(conf.use_exchange,
                                                                    conf.fit_seconds_before_close_start,
                                                                    conf.fit_seconds_before_close_end,
                                                                    '_'.join(conf.return_prices_train) if conf.return_prices_train is not None else '')))
                
        valid_preds = model.predict(df.loc[valid_idx,top_feats], num_iteration=model.best_iteration)
        if conf.cv_method in ['cpcv_pgts_nested', 'pgts_nested']:
            test_preds = model.predict(df.loc[test_idx,top_feats], num_iteration=model.best_iteration)
            outer_preds[outer_fold_idx].append(test_preds)
        
        eval_fn = eval_per_stock_model if not 'target_spx' in conf.target else eval_index_model        
        output_json = eval_fn(valid_preds, df.loc[valid_idx,conf.target].values, {},
                                 df.loc[valid_idx, :],
                                 conf.target, i)
        print(f"fold {i}: {output_json}\n")
        output_jsons.append(output_json)

        all_models.append(model)
        
###        if conf.use_embeddings:
###            df.drop(emb_cols, axis = 1, inplace = True)
        
    output_json = aggregate_fold_results(output_jsons)
    print(f"mean stats: {output_json}\n")
    
    merge_eval_dfs(conf.folds, conf=conf, suffix='')
    
    if conf.do_plot_shap_values:
        aggregate_and_plot_fold_shap_values(all_shap_values_val, 'all_%s_%d_%d_%s'%(conf.use_exchange,
                                                                    conf.fit_seconds_before_close_start,
                                                                    conf.fit_seconds_before_close_end,
                                                                    '_'.join(conf.return_prices_train) if conf.return_prices_train is not None else ''))
        all_shap_values_val = [np.abs(all_shap_values_val[i].values).mean(axis=0) for i in range(len(all_shap_values_val))]
        aggregate_and_print_fold_shap_values(all_shap_values_val, top_feats, 'all_%s_%d_%d_%s'%(conf.use_exchange,
                                                                    conf.fit_seconds_before_close_start,
                                                                    conf.fit_seconds_before_close_end,
                                                                    '_'.join(conf.return_prices_train) if conf.return_prices_train is not None else ''))

    if conf.cv_method in ['cpcv_pgts_nested', 'pgts_nested']:
        outer_output_jsons = []
        for j in range(conf.folds):
            outer_preds_fold = np.mean(outer_preds[j], axis = 0)
            eval_fn = eval_per_stock_model if not 'target_spx' in conf.target else eval_index_model
            outer_output_json = eval_fn(outer_preds_fold, df.loc[outer_gt_idxs[j],conf.target].values, {},
                                     df.loc[outer_gt_idxs[j], :],
                                     conf.target, j)
            print(f"outer fold {j}: {outer_output_json}\n")
            outer_output_jsons.append(outer_output_json)
        outer_output_json = aggregate_fold_results(outer_output_jsons)
        print(f"OOF ensemble mean stats: {outer_output_json}\n")
        merge_eval_dfs(conf.folds, conf=conf, suffix='oof')



