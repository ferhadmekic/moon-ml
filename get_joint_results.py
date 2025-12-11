import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score
import itertools
import re
import argparse
import ast
import glob
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns

class conf:
    aggression_cutoff = 'mid_price' ### 'wap' 'vwap'
    aggression_margin = 0.0
    aggression_types_train_xnas = ['sign']
    aggression_types_train_xnys = ['sign']
    aggression_types_train_snp = "['sign', 'hard', 'nl']" ### ['sign', 'mag', 'hard', 'sq', 'nl']  ### ['sign']
    return_prices = ['mid_close', 'wap_close', 'vwa_mid', 'price_close', 'vwap', 'ref_price', 'cont_book_clr_price'] ### 'auct_interest_clr_price' ### Note: 'auct_interest_clr_price' sometimes has 0.0 values even when 'cont_book_clr_price' is OK; it is also much more static than auct_interest_clr_price, do not include
    return_prices_train_xnas = ['wap_close', 'price_close', 'cont_book_clr_price']
    return_prices_train_xnys = ['wap_close', 'price_close', 'ref_price', 'cont_book_clr_price']
    return_prices_train_snp = ['wap_close', 'price_close', 'ref_price', 'cont_book_clr_price'] ### ['mid_close', 'wap_close', 'vwa_mid', 'price_close', 'vwap', 'ref_price', 'cont_book_clr_price'] ### ['wap_close', 'price_close', 'cont_book_clr_price']
    signed_vol_types = ['signed_volume', 'signed_magnitude_volume', 'signed_ambiguous_volume'] ### ['signed_sq_magnitude_volume'] ### ['signed_volume', 'signed_magnitude_volume', 'signed_hard_magnitude_volume', 'signed_sq_magnitude_volume', 'signed_nl_magnitude_volume', 'signed_ambiguous_volume', 'hard_signed_volume']
    signed_vol_types_train_xnas = ['signed_ambiguous_volume'] ### ['signed_volume', 'signed_magnitude_volume', 'signed_ambiguous_volume']
    signed_vol_types_train_xnys = ['signed_volume', 'signed_magnitude_volume']
    signed_vol_types_train_snp = ['signed_ambiguous_volume']
    signed_vol_norm_types = ['rel_vol', 'rel_opposite_depth', 'rel_rmcv20']
    signed_vol_norm_types_train_xnas = ['rel_rmcv20']
    signed_vol_norm_types_train_xnys = ['rel_rmcv20'] ### ['rel_opposite_depth', 'rel_rmcv20']
    signed_vol_norm_types_train_snp = ['rel_rmcv20']
    ref_prices_raw = ['ref_price'] ### ['ref_price', 'price_close', 'mid_close', 'wap_close', 'vwap']
    auc_prices_raw = ['cont_book_clr_price'] ### ['cont_book_clr_price', 'auct_interest_clr_price']
    price_auc_imbalances = ['rel_imbalance_price_close_far', 'rel_imbalance_vwap_far'] ### ['rel_imbalance_ref_far', 'rel_imbalance_ref_close'] ### "['rel_imbalance_price_close_far', 'rel_imbalance_vwap_far']" ### ['rel_imbalance_ref_far', 'rel_imbalance_ref_close', 'rel_imbalance_price_close_far', 'rel_imbalance_price_mean_far', 'rel_imbalance_mid_close_far', 'rel_imbalance_wap_close_far', 'rel_imbalance_wap_mean_far', 'rel_imbalance_vwap_far', 'rel_imbalance_vwa_mid_far']
    vol_auc_imbalances = ['auc_imbalance_rel_rmcv20', 'auc_imbalance_paired'] ### ['auc_imbalance_paired', 'auc_imbalance_log_ratio']
    non_feats = ['daily_close_size']
    leaks = ['horizon_mean', 'horizon_std', 'ticker_horizon_mean', 'ticker_horizon_std']
    target_stock = 'target_ret_current' ### 'daily_close_target'
    target_snp = 'target_spx_ret_current'
    drop_tickers_stock = [] ### "['BF.B', 'BRK.B', 'CBOE']"
    drop_tickers_snp = [] ### "['BF.B', 'BRK.B', 'CBOE']"
    keep_seconds_before_close = -1 ### 1200 ### 1800
    keep_training_rows_only = True ### False
    train_minutes_before_close_start = 10
    train_minutes_before_close_end = 0
    fit_seconds_before_close_step = 5
    drop_irregular = True
    convert_to_f16 = False ### True
    date_prefix = '2025-02'
    start_date = None
    end_date = None
    day_tail_seconds = 3600
    ra_windows_seconds = [10, 30] ### , 60
    features_version_stock = 8
    features_version_snp = 9
    do_corrs = True
    do_train = False
    do_plot_shap_values = False ### True
    
    cv_method_stock = 'cpcv' ### 'group_kfold_time' ### 'kfold' ### 'group_kfold_time' ### 'purged_ts' 'purged_ts2' ### 'ts' 'stratified_kfold_time' 'stratified_kfold_time_span' ### "kfold" "group" "stratified" "time" "group_time" ### 'stratified' ### 'group' ## 'stratified_kfold'
    folds_stock = 5
    ensemble_nested_folds_stock = 5
    folds_head_stock = -1
    cpcv_test_groups_stock = 1
    max_train_group_size_stock = -1
    max_test_group_size_stock = -1
    embargo_train_test_stock = 0
    stratify_on_stock = None
    
    cv_method_snp = 'cpcv' ### 'group_kfold_time' ### 'kfold' ### 'group_kfold_time' ### 'purged_ts' 'purged_ts2' ### 'ts' 'stratified_kfold_time' 'stratified_kfold_time_span' ### "kfold" "group" "stratified" "time" "group_time" ### 'stratified' ### 'group' ## 'stratified_kfold'
    folds_snp = 5
    ensemble_nested_folds_snp = 5
    folds_head_snp = -1
    cpcv_test_groups_snp = 1
    max_train_group_size_snp = -1
    max_valid_group_size_snp = -1
    max_test_group_size_snp = -1
    embargo_train_test_snp = 0
    stratify_on_snp = None
    
    objective = 'Huber' ### 'mse'
    metric = 'mae' ### 'mse'
    max_depth = 11 ### 10
    num_leaves = 24 ### 14
    learning_rate = 0.05
    lambda_l1 = 0.0 ### 2.075804475607886e-10, ### 1.0169164622749952e-12 ### 0.19540840752259567 ### 0.003470896120248852
    lambda_l2 = 0.0 ### 7.217156937347726, ### 6.978370829803733e-07 ### 1.6828440897320154e-11 ### 0.5211823020583847
    feature_fraction = 1.0
    subsample = 1.0
    min_child_weight = 1e2
    n_estimators = 3000
    early_stopping_rounds = 400
    huber_delta = -1
    use_gpu = False
    gpuid = 0
    seed = 42
    
    use_rets = False
    use_varrets = True
    use_leaks = False
    exclude_feat_particles = []
    exclude_feat_prefixes = []
    exclude_feat_suffixes = []
    use_weight_as_feature = True
    use_exchange = None
    snp_weight_method = 'market_cap' ### 'slsqp'
###    TO DO: Add snp_weight_quantile
    
    ### For each exchange, one map for each 5 seconds time bucket, containing which model horizons to use / ensemble for predicting points within that time bucket:
    horizon_model_map_full = {
        'xnas': {
                0: [5, 10, 20, 30, 40, 60, 120],
                5: [5, 10, 20, 30, 40, 60, 120],
                10: [5, 10, 20, 30, 40, 60, 120],
                15: [5, 10, 20, 30, 40, 60, 120],
                20: [5, 10, 20, 30, 40, 60, 120],
                25: [5, 10, 20, 30, 40, 60, 120],
                30: [5, 10, 20, 30, 40, 60, 120],
                35: [5, 10, 20, 30, 40, 60, 120],
                40: [5, 10, 20, 30, 40, 60, 120],
                45: [5, 10, 20, 30, 40, 60, 120],
                50: [5, 10, 20, 30, 40, 60, 120],
                55: [5, 10, 20, 30, 40, 60, 120],
                60: [5, 10, 20, 30, 40, 60, 120],
                65: [5, 10, 20, 30, 40, 60, 120],
                70: [5, 10, 20, 30, 40, 60, 120],
                75: [5, 10, 20, 30, 40, 60, 120],
                80: [5, 10, 20, 30, 40, 60, 120],
                85: [5, 10, 20, 30, 40, 60, 120],
                90: [5, 10, 20, 30, 40, 60, 120],
                95: [5, 10, 20, 30, 40, 60, 120],
                100: [5, 10, 20, 30, 40, 60, 120],
                105: [5, 10, 20, 30, 40, 60, 120],
                110: [5, 10, 20, 30, 40, 60, 120],
                115: [5, 10, 20, 30, 40, 60, 120],
            },
        'xnys': {
                0: [5, 10, 20, 30, 40, 60, 120],
                5: [5, 10, 20, 30, 40, 60, 120],
                10: [5, 10, 20, 30, 40, 60, 120],
                15: [5, 10, 20, 30, 40, 60, 120],
                20: [5, 10, 20, 30, 40, 60, 120],
                25: [5, 10, 20, 30, 40, 60, 120],
                30: [5, 10, 20, 30, 40, 60, 120],
                35: [5, 10, 20, 30, 40, 60, 120],
                40: [5, 10, 20, 30, 40, 60, 120],
                45: [5, 10, 20, 30, 40, 60, 120],
                50: [5, 10, 20, 30, 40, 60, 120],
                55: [5, 10, 20, 30, 40, 60, 120],
                60: [5, 10, 20, 30, 40, 60, 120],
                65: [5, 10, 20, 30, 40, 60, 120],
                70: [5, 10, 20, 30, 40, 60, 120],
                75: [5, 10, 20, 30, 40, 60, 120],
                80: [5, 10, 20, 30, 40, 60, 120],
                85: [5, 10, 20, 30, 40, 60, 120],
                90: [5, 10, 20, 30, 40, 60, 120],
                95: [5, 10, 20, 30, 40, 60, 120],
                100: [5, 10, 20, 30, 40, 60, 120],
                105: [5, 10, 20, 30, 40, 60, 120],
                110: [5, 10, 20, 30, 40, 60, 120],
                115: [5, 10, 20, 30, 40, 60, 120],
            },
        'snp': {
                0: [5, 10, 20, 30, 40, 60, 120],
                5: [5, 10, 20, 30, 40, 60, 120],
                10: [5, 10, 20, 30, 40, 60, 120],
                15: [5, 10, 20, 30, 40, 60, 120],
                20: [5, 10, 20, 30, 40, 60, 120],
                25: [5, 10, 20, 30, 40, 60, 120],
                30: [5, 10, 20, 30, 40, 60, 120],
                35: [5, 10, 20, 30, 40, 60, 120],
                40: [5, 10, 20, 30, 40, 60, 120],
                45: [5, 10, 20, 30, 40, 60, 120],
                50: [5, 10, 20, 30, 40, 60, 120],
                55: [5, 10, 20, 30, 40, 60, 120],
                60: [5, 10, 20, 30, 40, 60, 120],
                65: [5, 10, 20, 30, 40, 60, 120],
                70: [5, 10, 20, 30, 40, 60, 120],
                75: [5, 10, 20, 30, 40, 60, 120],
                80: [5, 10, 20, 30, 40, 60, 120],
                85: [5, 10, 20, 30, 40, 60, 120],
                90: [5, 10, 20, 30, 40, 60, 120],
                95: [5, 10, 20, 30, 40, 60, 120],
                100: [5, 10, 20, 30, 40, 60, 120],
                105: [5, 10, 20, 30, 40, 60, 120],
                110: [5, 10, 20, 30, 40, 60, 120],
                115: [5, 10, 20, 30, 40, 60, 120],
            }
        }

    horizon_model_map_best = {
        'xnas': {
                0: [5, 10, 20],
                5: [5, 10, 20],
                10: [5, 10, 20],
                15: [5, 10, 20],
                20: [5, 10, 20],
                25: [5, 10, 20],
                30: [30, 5],
                35: [30, 5],
                40: [30, 5],
                45: [30, 5],
                50: [30, 5],
                55: [30, 5],
                60: [40],
                65: [40],
                70: [40],
                75: [40],
                80: [40],
                85: [40],
                90: [40],
                95: [40],
                100: [40],
                105: [40],
                110: [40],
                115: [40],
            },
        'xnys': {
                0: [5, 10, 20],
                5: [5, 10, 20],
                10: [5, 10, 20],
                15: [5, 10, 20],
                20: [5, 10, 20],
                25: [5, 10, 20],
                30: [30, 5],
                35: [30, 5],
                40: [30, 5],
                45: [30, 5],
                50: [30, 5],
                55: [30, 5],
                60: [40],
                65: [40],
                70: [40],
                75: [40],
                80: [40],
                85: [40],
                90: [40],
                95: [40],
                100: [40],
                105: [40],
                110: [40],
                115: [40],
            },
        'snp': {
                0: [5, 30],
                5: [5, 30],
                10: [5, 30],
                15: [5, 30],
                20: [5, 30],
                25: [20, 30],
                30: [20, 30],
                35: [20, 30],
                40: [20, 30],
                45: [20, 30],
                50: [20, 30],
                55: [20, 30],
                60: [20, 30],
                65: [20, 40],
                70: [20, 40],
                75: [20, 40],
                80: [20, 40],
                85: [20],
                90: [20],
                95: [20, 30],
                100: [20, 30],
                105: [20, 30],
                110: [60, 30],
                115: [60, 30],
            }
        }

    horizon_model_map_best2 = {
        'xnas': {
                0: [5, 10],
                5: [5, 10],
                10: [5, 10],
                15: [5, 10],
                20: [5, 10],
                25: [5, 10],
                30: [60, 30, 5],
                35: [60, 30, 5],
                40: [60, 30, 5],
                45: [60, 30, 5],
                50: [60, 30, 5],
                55: [60, 30, 5],
                60: [5, 40],
                65: [5, 40],
                70: [5, 40],
                75: [5, 40],
                80: [5, 40],
                85: [5, 40],
                90: [5, 40],
                95: [5, 40],
                100: [5, 40],
                105: [5, 40],
                110: [5, 40],
                115: [5, 40],
            },
        'xnys': {
                0: [5, 10],
                5: [5, 10],
                10: [5, 10],
                15: [5, 10],
                20: [5, 10],
                25: [5, 10],
                30: [60, 30, 5],
                35: [60, 30, 5],
                40: [60, 30, 5],
                45: [60, 30, 5],
                50: [60, 30, 5],
                55: [60, 30, 5],
                60: [5, 40],
                65: [5, 40],
                70: [5, 40],
                75: [5, 40],
                80: [5, 40],
                85: [5, 40],
                90: [5, 40],
                95: [5, 40],
                100: [5, 40],
                105: [5, 40],
                110: [5, 40],
                115: [5, 40],
            },
        'snp': {
                0: [5],
                5: [5],
                10: [5],
                15: [5],
                20: [5],
                25: [5],
                30: [20],
                35: [20],
                40: [20],
                45: [30],
                50: [30],
                55: [30],
                60: [30],
                65: [20],
                70: [20],
                75: [20],
                80: [20],
                85: [20],
                90: [20],
                95: [30],
                100: [20, 30],
                105: [20, 30],
                110: [30, 60],
                115: [30, 60],
            },
        }

    horizon_model_map = None
    
    snp_weights_file = 'snp_weights15/snp_const_weights_2023-03-01_2025-08-05_weight_market_cap_4__w1_s0_600.pkt' ### 'snp_weights3/snp_const_weights_2024-01-02_2025-06-23_weight_market_cap_4_ols_slsqp_l-bfgs-b_cvxopt_600.pkt' ### 'snp_weights_2024_2025_redo_all_shares5_slsqp_nonadj2/snp_const_weights_2024-01-02_2025-06-23_weight_market_cap_slsqp.pkt' ### 'snp_weights_2025_redo_all_shares4_nonadj/snp_const_weights_2024-11-15_2025-05-21_weight_market_cap_.pkt' ### 'snp_weights_2025_redo_all_shares3/snp_const_weights_2024-01-02_2025-06-23_weight_market_cap_.pkt' ### 'snp_weights/snp_const_weights_2025-01-02_2025-05-19_weight_market_cap_slsqp.pkt'
    snp_intercept_file = 'snp_weights15/snp_ols_intercepts_2023-03-01_2025-08-05_600.pkt' ### 'snp_weights3/snp_ols_intercepts_2024-01-02_2025-06-23_600.pkt' ### 'snp_weights_2024_2025_redo_all_shares5_slsqp_nonadj2/snp_const_weights_2024-01-02_2025-06-23_weight_market_cap_slsqp.pkt'
    spx_daily_folder = 'polygon_historical_data_spx_daily'
    
    ensemble_type = 'static' ### 'full' 'best' 'top'
    ensemble_top = 2
    
    plot_per_stock_models = True
    plot_simple_means = False
    plot_per_exchange = True
    plot_weighted_models = True
    plot_rw_weighted_models = True
    plot_reconstruction = True
    plot_index_model = True
    plot_oof_stock = False
    plot_oof_snp = False
    snp_reconstruction_method = 'back_regression' ### 'forward_regression' ### 'ground_truth' ### 'weights' ### 'shares'
    regression_method = 'ols' ### 'market_cap_4' 'market_cap' ### 'ols', 'ridge', 'lasso', 'elasticnet', 'slsqp', 'l-bfgs-b', 'cvxopt', 'qpsolvers.osqp', 'qpsolvers.cvxopt', 'qpsolvers.quadprog'
    mean_weight_method = 'market_cap_4' ### 'ols'
    regression_return_anchor_lag = 600 ### -1 ### 120 60 30 20 10 5 2 1
    mean_return_anchor_lag = 600
    correct_weighted_shares = False
    use_polygon_gt = True
    use_polygon_mcap = True
    stock_model_ensemble_weight = 0.5
    use_per_horizon_linreg = False
    output_suffix = ''
        
parser = argparse.ArgumentParser()
parser.add_argument("--aggression_cutoff", type=str, default=conf.aggression_cutoff, help="")
parser.add_argument("--aggression_margin", type=float, default=conf.aggression_margin, help="")
parser.add_argument("--aggression_types_train_xnas", type=ast.literal_eval, default=conf.aggression_types_train_xnas, help="")
parser.add_argument("--aggression_types_train_xnys", type=ast.literal_eval, default=conf.aggression_types_train_xnys, help="")
parser.add_argument("--aggression_types_train_snp", type=ast.literal_eval, default=conf.aggression_types_train_snp, help="")
parser.add_argument("--return_prices", type=ast.literal_eval, default=conf.return_prices, help="")
parser.add_argument("--return_prices_train_xnas", type=ast.literal_eval, default=conf.return_prices_train_xnas, help="")
parser.add_argument("--return_prices_train_xnys", type=ast.literal_eval, default=conf.return_prices_train_xnys, help="")
parser.add_argument("--return_prices_train_snp", type=ast.literal_eval, default=conf.return_prices_train_snp, help="")
parser.add_argument("--signed_vol_types", type=ast.literal_eval, default=conf.signed_vol_types, help="")
parser.add_argument("--signed_vol_types_train_xnas", type=ast.literal_eval, default=conf.signed_vol_types_train_xnas, help="")
parser.add_argument("--signed_vol_types_train_xnys", type=ast.literal_eval, default=conf.signed_vol_types_train_xnys, help="")
parser.add_argument("--signed_vol_types_train_snp", type=ast.literal_eval, default=conf.signed_vol_types_train_snp, help="")
parser.add_argument("--signed_vol_norm_types", type=ast.literal_eval, default=conf.signed_vol_norm_types, help="")
parser.add_argument("--signed_vol_norm_types_train_xnas", type=ast.literal_eval, default=conf.signed_vol_norm_types_train_xnas, help="")
parser.add_argument("--signed_vol_norm_types_train_xnys", type=ast.literal_eval, default=conf.signed_vol_norm_types_train_xnys, help="")
parser.add_argument("--ref_prices_raw", type=ast.literal_eval, default=conf.ref_prices_raw, help="")
parser.add_argument("--auc_prices_raw", type=ast.literal_eval, default=conf.auc_prices_raw, help="")
parser.add_argument("--non_feats", type=ast.literal_eval, default=conf.non_feats, help="")
parser.add_argument("--target_stock", type=str, default=conf.target_stock, help="")
parser.add_argument("--target_snp", type=str, default=conf.target_snp, help="")
parser.add_argument("--drop_tickers_snp", type=ast.literal_eval, default=conf.drop_tickers_snp, help="")
parser.add_argument("--drop_tickers_stock", type=ast.literal_eval, default=conf.drop_tickers_stock, help="")
parser.add_argument("--keep_seconds_before_close", type=int, default=conf.keep_seconds_before_close, help="")
parser.add_argument("--keep_training_rows_only", type=ast.literal_eval, default=conf.keep_training_rows_only, help="")
parser.add_argument("--train_minutes_before_close_start", type=int, default=conf.train_minutes_before_close_start, help="")
parser.add_argument("--train_minutes_before_close_end", type=int, default=conf.train_minutes_before_close_end, help="")
parser.add_argument("--fit_seconds_before_close_step", type=int, default=conf.fit_seconds_before_close_step, help="")
parser.add_argument("--drop_irregular", type=ast.literal_eval, default=conf.drop_irregular, help="")
parser.add_argument("--convert_to_f16", type=ast.literal_eval, default=conf.convert_to_f16, help="")
parser.add_argument("--date_prefix", type=str, default=conf.date_prefix, help="")
parser.add_argument("--start_date", type=str, default=conf.start_date, help="")
parser.add_argument("--end_date", type=str, default=conf.end_date, help="")
parser.add_argument("--day_tail_seconds", type=int, default=conf.day_tail_seconds, help="")
parser.add_argument("--ra_windows_seconds", type=ast.literal_eval, default=conf.ra_windows_seconds, help="")
parser.add_argument("--do_corrs", type=ast.literal_eval, default=conf.do_corrs, help="")
parser.add_argument("--do_train", type=ast.literal_eval, default=conf.do_train, help="")
parser.add_argument("--do_plot_shap_values", type=ast.literal_eval, default=conf.do_plot_shap_values, help="")

parser.add_argument("--cv_method_stock", type=str, default=conf.cv_method_stock, help="")
parser.add_argument("--folds_stock", type=int, default=conf.folds_stock, help="")
parser.add_argument("--ensemble_nested_folds_stock", type=int, default=conf.ensemble_nested_folds_stock, help="")
parser.add_argument("--folds_head_stock", type=int, default=conf.folds_head_stock, help="")
parser.add_argument("--cpcv_test_groups_stock", type=int, default=conf.cpcv_test_groups_stock, help="")
parser.add_argument("--max_train_group_size_stock", type=int, default=conf.max_train_group_size_stock, help="")
parser.add_argument("--max_test_group_size_stock", type=int, default=conf.max_test_group_size_stock, help="")
parser.add_argument("--embargo_train_test_stock", type=int, default=conf.embargo_train_test_stock, help="")
parser.add_argument("--stratify_on_stock", type=str, default=conf.stratify_on_stock, help="")
parser.add_argument("--cv_method_snp", type=str, default=conf.cv_method_snp, help="")
parser.add_argument("--folds_snp", type=int, default=conf.folds_snp, help="")
parser.add_argument("--ensemble_nested_folds_snp", type=int, default=conf.ensemble_nested_folds_snp, help="")
parser.add_argument("--folds_head_snp", type=int, default=conf.folds_head_snp, help="")
parser.add_argument("--cpcv_test_groups_snp", type=int, default=conf.cpcv_test_groups_snp, help="")
parser.add_argument("--max_train_group_size_snp", type=int, default=conf.max_train_group_size_snp, help="")
parser.add_argument("--max_valid_group_size_snp", type=int, default=conf.max_valid_group_size_snp, help="")
parser.add_argument("--max_test_group_size_snp", type=int, default=conf.max_test_group_size_snp, help="")
parser.add_argument("--embargo_train_test_snp", type=int, default=conf.embargo_train_test_snp, help="")
parser.add_argument("--stratify_on_snp", type=str, default=conf.stratify_on_snp, help="")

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

parser.add_argument("--use_rets", type=ast.literal_eval, default=conf.use_rets, help="")
parser.add_argument("--use_varrets", type=ast.literal_eval, default=conf.use_varrets, help="")
parser.add_argument("--use_leaks", type=ast.literal_eval, default=conf.use_leaks, help="")
parser.add_argument("--exclude_feat_particles", type=ast.literal_eval, default=conf.exclude_feat_particles, help="")
parser.add_argument("--exclude_feat_prefixes", type=ast.literal_eval, default=conf.exclude_feat_prefixes, help="")
parser.add_argument("--exclude_feat_suffixes", type=ast.literal_eval, default=conf.exclude_feat_suffixes, help="")
parser.add_argument("--use_exchange", type=str, default=conf.use_exchange)
parser.add_argument("--use_weight_as_feature", type=ast.literal_eval, default=conf.use_weight_as_feature, help="")
parser.add_argument("--snp_weight_method", type=str, default=conf.snp_weight_method)
parser.add_argument("--features_version_snp", type=int, default=conf.features_version_snp, help="")
parser.add_argument("--features_version_stock", type=int, default=conf.features_version_stock, help="")

parser.add_argument("--plot_per_stock_models", type=ast.literal_eval, default=conf.plot_per_stock_models, help="")
parser.add_argument("--plot_simple_means", type=ast.literal_eval, default=conf.plot_simple_means, help="")
parser.add_argument("--plot_per_exchange", type=ast.literal_eval, default=conf.plot_per_exchange, help="")
parser.add_argument("--plot_weighted_models", type=ast.literal_eval, default=conf.plot_weighted_models, help="")
parser.add_argument("--plot_rw_weighted_models", type=ast.literal_eval, default=conf.plot_rw_weighted_models, help="")
parser.add_argument("--plot_reconstruction", type=ast.literal_eval, default=conf.plot_reconstruction, help="")
parser.add_argument("--plot_index_model", type=ast.literal_eval, default=conf.plot_index_model, help="")
parser.add_argument("--ensemble_type", type=str, default=conf.ensemble_type)
parser.add_argument("--ensemble_top", type=int, default=conf.ensemble_top, help="")
parser.add_argument("--snp_weights_file", type=str, default=conf.snp_weights_file)
parser.add_argument("--snp_intercept_file", type=str, default=conf.snp_intercept_file)
parser.add_argument("--spx_daily_folder", type=str, default=conf.spx_daily_folder)
parser.add_argument("--snp_reconstruction_method", type=str, default=conf.snp_reconstruction_method)
parser.add_argument("--regression_method", type=str, default=conf.regression_method)
parser.add_argument("--mean_weight_method", type=str, default=conf.mean_weight_method)
parser.add_argument("--regression_return_anchor_lag", type=int, default=conf.regression_return_anchor_lag, help="")
parser.add_argument("--mean_return_anchor_lag", type=int, default=conf.mean_return_anchor_lag, help="")
parser.add_argument("--use_polygon_gt", type=ast.literal_eval, default=conf.use_polygon_gt, help="")
parser.add_argument("--use_polygon_mcap", type=ast.literal_eval, default=conf.use_polygon_mcap, help="")
parser.add_argument("--correct_weighted_shares", type=ast.literal_eval, default=conf.correct_weighted_shares, help="")
parser.add_argument("--stock_model_ensemble_weight", type=float, default=conf.stock_model_ensemble_weight, help="")
parser.add_argument("--use_per_horizon_linreg", type=ast.literal_eval, default=conf.use_per_horizon_linreg, help="")
parser.add_argument("--price_auc_imbalances", type=ast.literal_eval, default=conf.price_auc_imbalances, help="")
parser.add_argument("--output_suffix", type=str, default=conf.output_suffix)

args = parser.parse_args()

for key in [k for k in args.__dict__.keys() if '__' not in k]:
    args_val = getattr(args, key)
    setattr(conf, key, args_val if args_val != 'None' else None)

conf.plot_oof_stock = conf.cv_method_stock in ['cpcv_pgts_nested', 'pgts_nested']
conf.plot_oof_snp = conf.cv_method_snp in ['cpcv_pgts_nested', 'pgts_nested']

if conf.start_date is not None:
    assert conf.end_date is not None
    start_date_str = conf.start_date
    end_date_str = conf.end_date
    conf.start_date = datetime.strptime(conf.start_date, "%Y-%m-%d").date()
    conf.end_date = datetime.strptime(conf.end_date, "%Y-%m-%d").date()
    
def find_indices_str(lookup_list, main_list):
    main_arr = np.array(main_list)
    return ''.join([str(np.where(main_arr == item)[0][0]) for item in lookup_list])

short_cv_names = {'stratified_group': 'sg', 'group': 'g', 'stratified': 's', 'stratified_kfold': 's', 'cpcv': 'cpcv', 'purged_ts': 'pts', 'kfold':'kf', 'time': 'ts', 'group_time': 'gts', 'group_kfold_time': 'gkft', 'pgts': 'pgts', 'cpcv_pgts_nested': 'cpcvn', 'cpcv_pgts_nested': 'cpcvn', 'pgts_nested': 'pgtsn'}
mpath='%.2f_%d_%d_%.3f'%(conf.learning_rate, conf.max_depth, conf.num_leaves, conf.min_child_weight)
cv_str_snp = ''
if conf.cv_method_snp in ['pgts', 'cpcv_pgts_nested']:
    cv_str_snp = '_%d_%d'%(conf.max_train_group_size_snp, conf.max_test_group_size_snp)
elif conf.cv_method_snp == 'pgts_nested':
    cv_str_snp = '_%d_%d_%d'%(conf.max_train_group_size_snp, conf.max_valid_group_size_snp, conf.max_test_group_size_snp)
cvpath_snp ='%s_%d%s%s%s'%(short_cv_names[conf.cv_method_snp],
                          conf.folds_snp,
                        '_%d'%(conf.ensemble_nested_folds_snp) if conf.cv_method_snp == 'cpcv_pgts_nested' else '',
                        '_%d'%(conf.folds_head_snp) if conf.folds_head_snp > 0 else '',
                        cv_str_snp)

all_price_auc_imbalances = ['rel_imbalance_ref_far', 'rel_imbalance_ref_close', 'rel_imbalance_price_close_far', 'rel_imbalance_price_mean_far', 'rel_imbalance_mid_close_far', 'rel_imbalance_wap_close_far', 'rel_imbalance_wap_mean_far', 'rel_imbalance_vwap_far', 'rel_imbalance_vwa_mid_far']
    
if conf.ensemble_type == 'static':
    conf.horizon_model_map = {'xnas': {h:[conf.fit_seconds_before_close_step] for h in range(0, 120, 5)},
                              'xnys': {h:[conf.fit_seconds_before_close_step] for h in range(0, 120, 5)},
                              'snp': {h:[conf.fit_seconds_before_close_step] for h in range(0, 120, 5)},}
elif conf.ensemble_type == 'full':
    conf.horizon_model_map = conf.horizon_model_map_full
elif conf.ensemble_type == 'best':
    conf.horizon_model_map = conf.horizon_model_map_best
elif conf.ensemble_type == 'best2':
    conf.horizon_model_map = conf.horizon_model_map_best2
elif conf.ensemble_type == 'top':
    conf.horizon_model_map = {'xnas': {h:(v[:conf.ensemble_top] if h <= 20 else v[-conf.ensemble_top:]) for (h, v) in conf.horizon_model_map_full['xnas'].items()},
                              'xnys': {h:(v[:conf.ensemble_top] if h <= 20 else v[-conf.ensemble_top:]) for (h, v) in conf.horizon_model_map_full['xnys'].items()},
                              'snp': {h:(v[:conf.ensemble_top] if h <= 20 else v[-conf.ensemble_top:]) for (h, v) in conf.horizon_model_map_full['snp'].items()},}
else:
    assert False
    
    
def compute_metrics_snp(df, target_name, df_linreg):
    if df_linreg is not None:
        common_dates = np.intersect1d(df['date'].unique(), df_linreg['date'].unique())
        print('Keeping %d common dates'%(len(common_dates)))
        if conf.start_date is not None:
            assert conf.end_date is not None
            common_dates = [d for d in common_dates if d >= conf.start_date and d < conf.end_date]
            print('Restricting to %d dates'%(len(common_dates)))
        df = df[df['date'].isin(common_dates)].reset_index(drop = True)
    
    d = {}
    gt = df['target_spx_daily_close']
    preds = df['preds']
    raw_preds = df['raw_preds']
    raw_gt = df[target_name]
    
    d['mae_snp'] = mean_absolute_error(gt, preds)
    d['mape_snp'] = mean_absolute_percentage_error(gt, preds)
    mask = df['spread_mean_rmedian_20m'] > 0
    d['mae_snp_rel_spread'] = float(((gt - preds).abs() / df['spread_mean_rmedian_20m'])[mask].mean())
###    mask = df['spx_close_volatility_600_1'] > 0
###    d['mae_snp_ret_rel_vol'] = float((np.abs(raw_gt - raw_preds) / df['spx_close_volatility_600_1'])[mask].mean())
    mae_rw = mean_absolute_error(gt, df['spx_close'])
    mape_rw = mean_absolute_percentage_error(gt, df['spx_close'])
    d['mae_snp_rw_impr'] = mae_rw - d['mae_snp']
    d['mape_snp_rw_impr'] = mape_rw - d['mape_snp']
    d['mae_snp_rw'] = mae_rw
    d['mape_snp_rw'] = mape_rw
    d['mse_snp'] = mean_squared_error(gt, preds)
    d['r2_snp'] = r2_score(gt, preds)

    df['mape_snp'] = (df['target_spx_daily_close'] - df['preds']).abs() / df['target_spx_daily_close']
    df['mape_snp_rw'] = (df['target_spx_daily_close'] - df['spx_close']).abs() / df['target_spx_daily_close']
    
    mape_snp_by_second = df.groupby('seconds_to_close')['mape_snp'].mean().sort_index()
    mape_snp_rw_by_second = df.groupby('seconds_to_close')['mape_snp_rw'].mean().sort_index()
        
    concat_list = [mape_snp_by_second, mape_snp_rw_by_second]
    results_df = pd.concat(concat_list, axis = 1).reset_index()
    
    return (d, results_df)

def get_per_horizon_linreg_weights(df, seconds_col, weight_col_prefix, output_col):
    """
    Compute df[y_col] = df[A{n}], where n is the smallest suffix >= df[seconds_col]
    that exists as an 'weight_*' / 'intercept_*' column. If no such suffix exists, use np.nan.
    I.e., for a given number of seconds_to_close we use the regression model trained
    on the respective horizon if it exists in the input df, or otherwise the model trained on the closest horizon
    that is larger than seconds_to_close.

    Parameters:
        df (pd.DataFrame): Input DataFrame
        seconds_col (str): Name of the seconds_to_close column
        weight_col_prefix (str): Prefix for the weight / intercept columns
        output_col (str): Name of the output column to create

    Returns:
        pd.DataFrame: Modified DataFrame with new column `output_col`
    """
    
    weight_cols = {int(re.search(r'\d+', col).group()): col for col in df.columns if col.startswith(weight_col_prefix)}

    if not weight_cols:
        raise ValueError("No weight columns found in dataframe")

    available_regression_models = np.array(sorted(weight_cols.keys()))
    seconds = df[seconds_col].to_numpy()

    # Create mask to find first available column >= seconds_left
    mask = available_regression_models[np.newaxis, :] >= seconds[:, np.newaxis]
    valid_idx = mask.argmax(axis=1)
    no_match = ~mask.any(axis=1)
    valid_idx[no_match] = -1

    # Get selected regression weights:
    chosen_suffixes = np.where(valid_idx >= 0, available_regression_models[valid_idx], -1)
    chosen_columns = np.array([weight_cols.get(s, None) for s in chosen_suffixes])

    # Build array of weight column values and index lookup:
    weight_col_names = list(weight_cols.values())
    weight_values = df[weight_col_names].to_numpy()
    col_to_index = {col: i for i, col in enumerate(weight_col_names)}
    col_indices = np.array([col_to_index.get(col, -1) for col in chosen_columns])
    row_indices = np.arange(len(df))

    # Extract values:
    df[output_col] = np.where(col_indices >= 0,
                         weight_values[row_indices, col_indices],
                         np.nan)
    if 'ticker' in df.columns:
        print(df.loc[(df['date'] == df['date'].unique()[0]) & (df['ticker'] == 'AAPL'), ['seconds_to_close'] + sorted(np.unique(chosen_columns).tolist(), reverse = True) + [output_col]])
    else:
        print(df.loc[(df['date'] == df['date'].unique()[0]), ['seconds_to_close'] + sorted(np.unique(chosen_columns).tolist(), reverse = True) + [output_col]])
    return df


def compute_metrics(df, target_name, df_linreg, spx_daily_df, snpw_df, ols_intercepts, df_spx_lags, df_snp_lags, df_index_preds):
    if conf.mean_weight_method == 'spy':
        ### Restrict to dates where we have available ground truth:
        spy_gt_dates = snpw_df.loc[~snpw_df['weight_spy'].isna(), 'date'].unique()
        common_dates = np.intersect1d(df['date'].unique(), spy_gt_dates)
        print('Keeping %d common dates'%(len(common_dates)))
        df = df[df['date'].isin(common_dates)].reset_index(drop = True)
    
    if df_linreg is not None:
        common_dates = np.intersect1d(df['date'].unique(), df_linreg['date'].unique())
        print('Keeping %d common dates'%(len(common_dates)))
        if conf.start_date is not None:
            assert conf.end_date is not None
            common_dates = [d for d in common_dates if d >= conf.start_date and d < conf.end_date]
            print('Restricting to %d dates'%(len(common_dates)))
        df_linreg = df_linreg[df_linreg['date'].isin(common_dates)].reset_index(drop = True)
        df = df[df['date'].isin(common_dates)].reset_index(drop = True)
        df_linreg = df_linreg[(df_linreg['seconds_to_close'] >= df['seconds_to_close'].min()) & (df_linreg['seconds_to_close'] <= df['seconds_to_close'].max())].reset_index(drop = True)
    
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

    if conf.mean_weight_method not in ['market_cap', 'market_cap_4', 'spy']:
        mean_weight_col = 'weight_reg_%s_l%d'%(conf.mean_weight_method, conf.mean_return_anchor_lag)
    else:
        mean_weight_col = 'weight_%s'%(conf.mean_weight_method)
    
    if not conf.use_per_horizon_linreg or conf.snp_reconstruction_method != 'forward_regression' or conf.regression_return_anchor_lag <= 0:
        lag_suffix_regression = '_l%d'%(conf.regression_return_anchor_lag) if conf.regression_method not in ['market_cap', 'market_cap_4'] else ''
        reconstruction_weight_col = 'weight_reg_%s%s'%(conf.regression_method, lag_suffix_regression)
        reconstruction_intercept_col = '%s_intercept%s'%(conf.regression_method, lag_suffix_regression) if conf.regression_method in ['ols', 'ridge', 'lasso', 'elasticnet'] else None
        merge_cols = list(set([mean_weight_col, reconstruction_weight_col]))
        df = df.merge(snpw_df[['ticker', 'date'] + merge_cols], on = ['ticker', 'date'], how = 'left')
        if reconstruction_intercept_col is not None:
            df[reconstruction_intercept_col] = df['date'].map(ols_intercepts[['date', reconstruction_intercept_col]].set_index('date')[reconstruction_intercept_col].to_dict())
    else:
        assert conf.regression_return_anchor_lag > 0
        reconstruction_weight_cols = [c for c in snpw_df.columns if c.startswith('weight_reg_%s'%(conf.regression_method))]
        reconstruction_weight_col = 'weight_reg_%s_var'%(conf.regression_method)
        merge_cols = list(set([mean_weight_col] + reconstruction_weight_cols))
        df = df.merge(snpw_df[['ticker', 'date'] + merge_cols], on = ['ticker', 'date'], how = 'left')
        df = get_per_horizon_linreg_weights(df, seconds_col='seconds_to_close', weight_col_prefix = 'weight_reg_%s'%(conf.regression_method), output_col = reconstruction_weight_col)
        df.drop(reconstruction_weight_cols, axis = 1, inplace = True)
        reconstruction_intercept_cols = ([c for c in ols_intercepts.columns if c.startswith('%s_intercept'%(conf.regression_method))]) if conf.regression_method in ['ols', 'ridge', 'lasso', 'elasticnet'] else None
        reconstruction_intercept_col = '%s_intercept_var'%(conf.regression_method) if reconstruction_intercept_cols is not None else None
        merge_cols = [mean_weight_col, reconstruction_weight_col]
        if reconstruction_intercept_col is not None:
            df = df.merge(ols_intercepts[['date'] + reconstruction_intercept_cols], on = 'date', how = 'left')
            df = get_per_horizon_linreg_weights(df, seconds_col='seconds_to_close', weight_col_prefix = '%s_intercept'%(conf.regression_method), output_col = reconstruction_intercept_col)
            df.drop(reconstruction_intercept_cols, axis = 1, inplace = True)
            merge_cols = merge_cols + [reconstruction_intercept_col]

    df_nan = df[df.isna().any(axis = 1)].reset_index(drop = True)
    missing_tickers = df_nan.groupby('date')['ticker'].nunique().sort_values()
    drop_dates = list(missing_tickers[missing_tickers > 50].index)
    df = df[~df['date'].isin(drop_dates)].reset_index(drop = True)
    df[merge_cols] = df[merge_cols].fillna(0.0)
    
    df['weighted_gt'] = df['daily_close_target'] * df[mean_weight_col]
    df['weighted_preds'] = df['preds'] * df[mean_weight_col]
    df['weighted_rw_preds'] = df['price_close'] * df[mean_weight_col]
    df['mape_price'] = (gt - preds).abs() / gt
            
    if df_linreg is not None:
        ### df.to_parquet('tmp_df2.pkt', index = False)
        df_linreg = df_linreg[df_linreg['date'].isin(df['date'].unique())].reset_index(drop = True)
        df_linreg = df_linreg[(df_linreg['seconds_to_close'] >= df['seconds_to_close'].min()) & (df_linreg['seconds_to_close'] <= df['seconds_to_close'].max())].reset_index(drop = True)
    
    grouped = df.groupby(['date', 'seconds_to_close'])
    
    df_snp_mean_gt = grouped['daily_close_target'].mean()
    df_snp_mean_preds = grouped['preds'].mean()
    df_snp_rw_mean_preds = grouped['price_close'].mean()
    d['mae_snp_mean'] = float((df_snp_mean_gt - df_snp_mean_preds).abs().mean())
    d['mape_snp_mean'] = float(((df_snp_mean_gt - df_snp_mean_preds).abs() / df_snp_mean_gt).mean())
    d['mae_snp_mean_rw'] = float((df_snp_mean_gt - df_snp_rw_mean_preds).abs().mean())
    d['mape_snp_mean_rw'] = float(((df_snp_mean_gt - df_snp_rw_mean_preds).abs() / df_snp_mean_gt).mean())
    d['mae_snp_mean_rw_impr'] = d['mae_snp_mean_rw'] - d['mae_snp_mean']
    d['mape_snp_mean_rw_impr'] = d['mape_snp_mean_rw'] - d['mape_snp_mean']

    if df_linreg is not None:
        linreg_mape_col = 'linreg_mape' if conf.use_polygon_gt else 'linreg_mape_file'
        d['mape_snp_linreg'] = float(df_linreg[linreg_mape_col].mean())

    df_sums = grouped[[reconstruction_weight_col, 'weighted_gt', 'weighted_preds', 'weighted_rw_preds']].sum()
    d['mae_snp_weights'] = float((df_sums['weighted_gt'] - df_sums['weighted_preds']).abs().mean())
    d['mape_snp_weights'] = float(((df_sums['weighted_gt'] - df_sums['weighted_preds']).abs() / df_sums['weighted_gt']).mean())
    d['mae_snp_rw_weights'] = float((df_sums['weighted_gt'] - df_sums['weighted_rw_preds']).abs().mean())
    d['mape_snp_rw_weights'] = float(((df_sums['weighted_gt'] - df_sums['weighted_rw_preds']).abs() / df_sums['weighted_gt']).mean())
    d['mae_snp_rw_impr_weights'] = d['mae_snp_rw_weights'] - d['mae_snp_weights']
    d['mape_snp_rw_impr_weights'] = d['mape_snp_rw_weights'] - d['mape_snp_weights']
   
    if conf.snp_reconstruction_method == 'back_regression':
        ### Use daily fit regression coefficients to recompute SPX index value from stock return values as:
        ### stock pred close -> stock return from anchor point -> regression model -> SPX return from anchor point -> SPX pred close
        df = df.merge(df_snp_lags.loc[df_snp_lags['seconds_to_close'] == conf.regression_return_anchor_lag, ['date', 'ticker', 'close']].rename(columns = {'close': 'close_l%d'%(conf.regression_return_anchor_lag)}), on = ['date', 'ticker'], how = 'left')
        df['spx_close_l%d'%(conf.regression_return_anchor_lag)] = df['date'].map(df_spx_lags.loc[df_spx_lags['seconds_to_close'] == conf.regression_return_anchor_lag, ['date', 'spx_close']].set_index('date')['spx_close'].to_dict())
        df['preds_ret_%d'%(conf.regression_return_anchor_lag)] = (df['preds'] - df['close_l%d'%(conf.regression_return_anchor_lag)]) / df['close_l%d'%(conf.regression_return_anchor_lag)]
        df['weighted_preds_ret_%d'%(conf.regression_return_anchor_lag)] = df['preds_ret_%d'%(conf.regression_return_anchor_lag)] * df[reconstruction_weight_col]
        df['weighted_preds_ret_%d'%(conf.regression_return_anchor_lag)] = df['weighted_preds_ret_%d'%(conf.regression_return_anchor_lag)] + df[reconstruction_intercept_col]
        df['preds_rw_ret_%d'%(conf.regression_return_anchor_lag)] = (df['price_close'] - df['close_l%d'%(conf.regression_return_anchor_lag)]) / df['close_l%d'%(conf.regression_return_anchor_lag)]
        df['weighted_preds_rw_ret_%d'%(conf.regression_return_anchor_lag)] = df['preds_rw_ret_%d'%(conf.regression_return_anchor_lag)] * df[reconstruction_weight_col]
        df['weighted_preds_rw_ret_%d'%(conf.regression_return_anchor_lag)] = df['weighted_preds_rw_ret_%d'%(conf.regression_return_anchor_lag)] + df[reconstruction_intercept_col]
        df_eval = df.drop_duplicates(['date', 'seconds_to_close'])[['date', 'seconds_to_close', 'spx_close_l%d'%(conf.regression_return_anchor_lag)]]
        df_eval = df_eval.merge(df.groupby(['date', 'seconds_to_close'])[['weighted_preds_ret_%d'%(conf.regression_return_anchor_lag), 'weighted_preds_rw_ret_%d'%(conf.regression_return_anchor_lag)]].sum().reset_index().rename(columns = {'weighted_preds_ret_%d'%(conf.regression_return_anchor_lag): 'snp_pred_ret_%d'%(conf.regression_return_anchor_lag), 'weighted_preds_rw_ret_%d'%(conf.regression_return_anchor_lag): 'snp_pred_rw_ret_%d'%(conf.regression_return_anchor_lag)}),
                                on = ['date', 'seconds_to_close'],
                                how = 'left')
        df_eval['spx_close'] = df_eval['date'].map(spx_daily_df[['date', 'close']].set_index('date')['close'].to_dict())
        df_eval['snp_preds'] = (df_eval['snp_pred_ret_%d'%(conf.regression_return_anchor_lag)] + 1.0) * df_eval['spx_close_l%d'%(conf.regression_return_anchor_lag)]
        df_eval['snp_rw_preds'] = (df_eval['snp_pred_rw_ret_%d'%(conf.regression_return_anchor_lag)] + 1.0) * df_eval['spx_close_l%d'%(conf.regression_return_anchor_lag)]
        if df_index_preds is not None:
            df_eval = df_eval.merge(df_index_preds[['date', 'preds']].rename(columns = {'preds': 'snp_preds_index_model'}), on = ['date', 'preds'], how = 'left')
            df_eval['snp_preds_ensemble'] = conf.stock_model_ensemble_weight * df_eval['snp_preds'] + (1.0 - conf.stock_model_ensemble_weight) * snp_preds_index_model['snp_preds_index_model']
            df_eval['mape_snp_ensemble'] = (df_eval['snp_preds_ensemble'] - df_eval['spx_daily_close']).abs() / df_eval['spx_daily_close']

        
        df_eval['mape_snp'] = (df_eval['snp_preds'] - df_eval['spx_close']).abs() / df_eval['spx_close']
        df_eval['mape_snp_rw'] = (df_eval['snp_rw_preds'] - df_eval['spx_close']).abs() / df_eval['spx_close']
        
        d['mae_snp'] = float((df_eval['spx_close'] - df_eval['snp_preds']).abs().mean())
        d['mape_snp'] = float(((df_eval['spx_close'] - df_eval['snp_preds']).abs() / df_eval['spx_close']).mean())
        d['mae_snp_rw'] = float((df_eval['spx_close'] - df_eval['snp_rw_preds']).abs().mean())
        d['mape_snp_rw'] = float(((df_eval['spx_close'] - df_eval['snp_rw_preds']).abs() / df_eval['spx_close']).mean())
        d['mae_snp_rw_impr'] = d['mae_snp_rw'] - d['mae_snp']
        d['mape_snp_rw_impr'] = d['mape_snp_rw'] - d['mape_snp']
        
        mape_snp_by_second = df_eval.groupby('seconds_to_close')['mape_snp'].mean().sort_index()
        mape_snp_rw_by_second = df_eval.groupby('seconds_to_close')['mape_snp_rw'].mean().sort_index()
        mape_snp_ensemble_by_second = df_eval.groupby('seconds_to_close')['mape_snp_ensemble'].mean().sort_index()
        mape_snp_by_date = df_eval.groupby('date')['mape_snp'].mean().sort_index()
        mape_snp_rw_by_date = df_eval.groupby('date')['mape_snp_rw'].mean().sort_index()
        mape_snp_ensemble_by_date = df_eval.groupby('date')['mape_snp_ensemble'].mean().sort_index()
        df_eval.to_parquet('df_eval.pkt')
    elif conf.snp_reconstruction_method == 'forward_regression':
        ### Use daily fit regression coefficients to recompute SPX index value from stock return values as:
        ### stock pred return (variable horizon) -> regression model -> SPX pred return (variable horizon) -> SPX pred close
        if conf.regression_return_anchor_lag > 0:
            df['snp_preds_ret'] = df['raw_preds'] * df[reconstruction_weight_col]
            df_eval = df[['date', 'seconds_to_close', 'snp_preds_ret']].groupby(['date', 'seconds_to_close'])['snp_preds_ret'].sum().reset_index()
            df_eval = df_eval.merge(df_spx_lags[['date', 'seconds_to_close', 'spx_close']], on = ['date', 'seconds_to_close'], how = 'left')
            if reconstruction_intercept_col is not None:
                if not conf.use_per_horizon_linreg:
                    df_eval[reconstruction_intercept_col] = df_eval['date'].map(ols_intercepts[['date', reconstruction_intercept_col]].set_index('date')[reconstruction_intercept_col].to_dict())
                else:
                    df_eval[reconstruction_intercept_col] = df_eval['date'].map(df.drop_duplicates(subset = ['date', 'ticker'])[['date', reconstruction_intercept_col]].set_index('date')[reconstruction_intercept_col].to_dict())
                df_eval['snp_preds_ret'] = df_eval['snp_preds_ret'] + df_eval[reconstruction_intercept_col]
            df_eval['snp_preds'] = (df_eval['snp_preds_ret'] + 1.0) * df_eval['spx_close']
        elif conf.regression_return_anchor_lag == -1:
            df['snp_preds'] = df['preds'] * df[reconstruction_weight_col]
            df_eval = df[['date', 'seconds_to_close', 'snp_preds']].groupby(['date', 'seconds_to_close'])['snp_preds'].sum().reset_index()
            df_eval = df_eval.merge(df_spx_lags[['date', 'seconds_to_close', 'spx_close']], on = ['date', 'seconds_to_close'], how = 'left')
            if reconstruction_intercept_col is not None:
                df_eval[reconstruction_intercept_col] = df_eval['date'].map(ols_intercepts[['date', reconstruction_intercept_col]].set_index('date')[reconstruction_intercept_col].to_dict())
                df_eval['snp_preds'] = df_eval['snp_preds'] + df_eval[reconstruction_intercept_col]
        else:
            assert False
        df_eval['spx_daily_close'] = df_eval['date'].map(spx_daily_df[['date', 'close']].set_index('date')['close'].to_dict())
        df_eval['snp_rw_preds'] = df_eval['spx_close']
        if df_index_preds is not None:
            df_eval = df_eval.merge(df_index_preds[['date', 'seconds_to_close', 'preds']].rename(columns = {'preds': 'snp_preds_index_model'}), on = ['date', 'seconds_to_close'], how = 'left')
            df_eval['snp_preds_ensemble'] = conf.stock_model_ensemble_weight * df_eval['snp_preds'] + (1.0 - conf.stock_model_ensemble_weight) * df_eval['snp_preds_index_model']
            df_eval['mape_snp_ensemble'] = (df_eval['snp_preds_ensemble'] - df_eval['spx_daily_close']).abs() / df_eval['spx_daily_close']
        
        df_eval['mape_snp'] = (df_eval['snp_preds'] - df_eval['spx_daily_close']).abs() / df_eval['spx_daily_close']
        df_eval['mape_snp_rw'] = (df_eval['snp_rw_preds'] - df_eval['spx_daily_close']).abs() / df_eval['spx_daily_close']
        
        d['mae_snp'] = float((df_eval['spx_daily_close'] - df_eval['snp_preds']).abs().mean())
        d['mape_snp'] = float(((df_eval['spx_daily_close'] - df_eval['snp_preds']).abs() / df_eval['spx_daily_close']).mean())
        d['mae_snp_rw'] = float((df_eval['spx_daily_close'] - df_eval['snp_rw_preds']).abs().mean())
        d['mape_snp_rw'] = float(((df_eval['spx_daily_close'] - df_eval['snp_rw_preds']).abs() / df_eval['spx_daily_close']).mean())
        d['mae_snp_rw_impr'] = d['mae_snp_rw'] - d['mae_snp']
        d['mape_snp_rw_impr'] = d['mape_snp_rw'] - d['mape_snp']
        
        mape_snp_by_second = df_eval.groupby('seconds_to_close')['mape_snp'].mean().sort_index()
        mape_snp_rw_by_second = df_eval.groupby('seconds_to_close')['mape_snp_rw'].mean().sort_index()
        mape_snp_ensemble_by_second = df_eval.groupby('seconds_to_close')['mape_snp_ensemble'].mean().sort_index()
        mape_snp_by_date = df_eval.groupby('date')['mape_snp'].mean().sort_index()
        mape_snp_rw_by_date = df_eval.groupby('date')['mape_snp_rw'].mean().sort_index()
        mape_snp_ensemble_by_date = df_eval.groupby('date')['mape_snp_ensemble'].mean().sort_index()

        if df_linreg is not None:
            df_linreg2 = df_linreg.groupby(['date', 'seconds_to_close'])[linreg_mape_col].mean().rename('mape_snp_linreg').reset_index()
            df_eval2 = df_eval.merge(df_linreg2, on = ['date', 'seconds_to_close'], how = 'left')
            print(df_eval2[['seconds_to_close', 'snp_preds', 'spx_close', 'snp_rw_preds', 'mape_snp', 'mape_snp_ensemble', 'mape_snp_rw', 'mape_snp_linreg']])
            df_eval2.to_parquet('df_eval.pkt')
            print('mape_snp_by_date=', df_eval2.groupby('date')[['mape_snp', 'mape_snp_ensemble', 'mape_snp_rw', 'mape_snp_linreg']].mean().sort_values('mape_snp'))

    elif conf.snp_reconstruction_method == 'weights':
        ### Use daily SnP weights to reverse engineer SPX index divisor:
               
        df_sums = df_sums.reset_index()
        daily_gt_sum = df.drop_duplicates(subset=['date', 'ticker'], keep = 'first').groupby('date')[['weighted_gt', mean_weight_col]].sum().rename(columns={'weighted_gt': 'weighted_gt_sum', mean_weight_col: 'snp_weight_sum'}).reset_index()
        daily_gt_sum['spx_close'] = daily_gt_sum['date'].map(spx_daily_df[['date', 'close']].set_index('date')['close'].to_dict())
        daily_gt_sum['snp_divisor'] = daily_gt_sum['weighted_gt_sum'] / daily_gt_sum['snp_weight_sum'] / daily_gt_sum['spx_close']
        daily_gt_sum = daily_gt_sum.sort_values('date').reset_index(drop = True)
        daily_gt_sum['prev_snp_divisor'] = daily_gt_sum['snp_divisor'].shift(1) ### .bfill()
        
        df_sums['spx_close'] = df_sums['date'].map(spx_daily_df[['date', 'close']].set_index('date')['close'].to_dict())
        df_sums['snp_preds'] = df_sums['weighted_preds'] / df_sums[mean_weight_col] / df_sums.reset_index()['date'].map(daily_gt_sum[['date', 'prev_snp_divisor']].set_index('date')['prev_snp_divisor'].to_dict())
        df_sums['mape_snp'] = (df_sums['snp_preds'] - df_sums['spx_close']).abs() / df_sums['spx_close']
        df_sums['snp_rw_preds'] = df_sums['weighted_rw_preds'] / df_sums[mean_weight_col] / df_sums.reset_index()['date'].map(daily_gt_sum[['date', 'prev_snp_divisor']].set_index('date')['prev_snp_divisor'].to_dict())
        df_sums['mape_snp_rw'] = (df_sums['snp_rw_preds'] - df_sums['spx_close']).abs() / df_sums['spx_close']
        
        d['mae_snp'] = float((df_sums['spx_close'] - df_sums['snp_preds']).abs().mean())
        d['mape_snp'] = float(((df_sums['spx_close'] - df_sums['snp_preds']).abs() / df_sums['spx_close']).mean())
        d['mae_snp_rw'] = float((df_sums['spx_close'] - df_sums['snp_rw_preds']).abs().mean())
        d['mape_snp_rw'] = float(((df_sums['spx_close'] - df_sums['snp_rw_preds']).abs() / df_sums['spx_close']).mean())
        d['mae_snp_rw_impr'] = d['mae_snp_rw'] - d['mae_snp']
        d['mape_snp_rw_impr'] = d['mape_snp_rw'] - d['mape_snp']
        
        mape_snp_by_second = df_sums.groupby('seconds_to_close')['mape_snp'].mean().sort_index()
        mape_snp_rw_by_second = df_sums.groupby('seconds_to_close')['mape_snp_rw'].mean().sort_index()
        df_sums = df_sums.set_index(['date', 'seconds_to_close'])
    elif conf.snp_reconstruction_method == 'shares':
        ### Use daily shares outstanding * price to reverse engineer SPX index divisor:    
        df['weighted_shares_outstanding_corr'] = df['market_cap_4'] / df['daily_close_target']
        ddf = df.drop_duplicates(['date', 'ticker'], keep = 'first').reset_index(drop = True)
        ddf['weighted_shares_outstanding_corr_prev'] = ddf.groupby('ticker')['weighted_shares_outstanding_corr'].shift(1)
        df = df.merge(ddf[['date', 'ticker', 'weighted_shares_outstanding_corr_prev']], on = ['date', 'ticker'], how = 'left')
        weighted_shares_col = 'weighted_shares_outstanding_corr_prev' if conf.correct_weighted_shares else 'weighted_shares_outstanding'

        ### We don't have close date for these tickers:
###        tickers_missing_close = list(snpw_df[snpw_df['daily_close'].isna()]['ticker'].unique())
        
        df['preds_mcap'] = df['preds'] * df[weighted_shares_col]
        df['preds_rw_mcap'] = df['price_close'] * df[weighted_shares_col]
        df['gt_mcap'] = df['daily_close_target'] * df[weighted_shares_col]
                
        daily_gt_mcap = df.drop_duplicates(subset=['date', 'ticker'], keep = 'first').groupby('date')[['gt_mcap', mean_weight_col]].sum().rename(columns={'gt_mcap': 'gt_mcap_sum', mean_weight_col: 'snp_weight_sum'}).reset_index()
        daily_gt_mcap['spx_close'] = daily_gt_mcap['date'].map(spx_daily_df[['date', 'close']].set_index('date')['close'].to_dict())
        daily_gt_mcap['snp_divisor'] = daily_gt_mcap['gt_mcap_sum'] / daily_gt_mcap['snp_weight_sum'] / daily_gt_mcap['spx_close']
        daily_gt_mcap = daily_gt_mcap.sort_values('date').reset_index(drop = True)
        daily_gt_mcap['prev_snp_divisor'] = daily_gt_mcap['snp_divisor'].shift(1) ### .bfill()
        
        grouped = df.groupby(['date', 'seconds_to_close'])
        
        df_sums_mcap = grouped[[mean_weight_col, 'preds_mcap', 'preds_rw_mcap']].sum().reset_index()        
        df_sums_mcap['spx_close'] = df_sums_mcap['date'].map(spx_daily_df[['date', 'close']].set_index('date')['close'].to_dict())
        df_sums_mcap['snp_preds'] = df_sums_mcap['preds_mcap'] / df_sums_mcap[mean_weight_col] / df_sums_mcap.reset_index()['date'].map(daily_gt_mcap[['date', 'prev_snp_divisor']].set_index('date')['prev_snp_divisor'].to_dict())
        df_sums_mcap['mape_snp'] = (df_sums_mcap['snp_preds'] - df_sums_mcap['spx_close']).abs() / df_sums_mcap['spx_close']
        df_sums_mcap['snp_rw_preds'] = df_sums_mcap['preds_rw_mcap'] / df_sums_mcap[mean_weight_col] / df_sums_mcap.reset_index()['date'].map(daily_gt_mcap[['date', 'prev_snp_divisor']].set_index('date')['prev_snp_divisor'].to_dict())
        df_sums_mcap['mape_snp_rw'] = (df_sums_mcap['snp_rw_preds'] - df_sums_mcap['spx_close']).abs() / df_sums_mcap['spx_close']
        
        d['mae_snp'] = float((df_sums_mcap['spx_close'] - df_sums_mcap['snp_preds']).abs().mean())
        d['mape_snp'] = float(((df_sums_mcap['spx_close'] - df_sums_mcap['snp_preds']).abs() / df_sums_mcap['spx_close']).mean())
        d['mae_snp_rw'] = float((df_sums_mcap['spx_close'] - df_sums_mcap['snp_rw_preds']).abs().mean())
        d['mape_snp_rw'] = float(((df_sums_mcap['spx_close'] - df_sums_mcap['snp_rw_preds']).abs() / df_sums_mcap['spx_close']).mean())
        d['mae_snp_rw_impr'] = d['mae_snp_rw'] - d['mae_snp']
        d['mape_snp_rw_impr'] = d['mape_snp_rw'] - d['mape_snp']
        
        mape_snp_by_second = df_sums_mcap.groupby('seconds_to_close')['mape_snp'].mean().sort_index()
        mape_snp_rw_by_second = df_sums_mcap.groupby('seconds_to_close')['mape_snp_rw'].mean().sort_index()
    else:
        assert False
        
###    print('mape_snp_by_second=', df_eval.groupby('seconds_to_close')[['mape_snp', 'mape_snp_rw']].mean().sort_index())
###    print('mape_snp_by_date=', df_eval.groupby('date')[['mape_snp', 'mape_snp_rw']].mean().sort_values('mape_snp')) ### .sort_index()
        
    mape_price_by_second = df.groupby('seconds_to_close')['mape_price'].mean().sort_index()
    
    mape_snp_weights_by_second = ((df_sums['weighted_gt'] - df_sums['weighted_preds']).abs() / df_sums['weighted_gt']).reset_index().groupby('seconds_to_close')[0].mean().rename('mape_snp_weights').sort_index()
    mape_snp_rw_weights_by_second = ((df_sums['weighted_gt'] - df_sums['weighted_rw_preds']).abs() / df_sums['weighted_gt']).reset_index().groupby('seconds_to_close')[0].mean().rename('mape_snp_rw_weights').sort_index()
    
    concat_list = [mape_price_by_second, mape_snp_by_second, mape_snp_rw_by_second, mape_snp_weights_by_second, mape_snp_rw_weights_by_second, mape_snp_ensemble_by_second]
    if df_linreg is not None:
        mape_snp_linreg_by_second = df_linreg.groupby('seconds_to_close')[linreg_mape_col].mean().rename('mape_snp_linreg').sort_index()
        concat_list.append(mape_snp_linreg_by_second)
    results_df = pd.concat(concat_list, axis = 1).reset_index()
    
    return (d, results_df)

def average_dataframes(dfs, common_cols, ensemble_cols):
    assert len(dfs) > 0
    
    if len(dfs) == 1:
        return dfs[0]
    
    # Sanity-check that common_cols match in every dataframe:
    common_cols_ref = dfs[0][common_cols]
    for i, df in enumerate(dfs[1:], start=1):
        if not common_cols_ref.fillna(0.0).equals(df[common_cols].fillna(0.0)):
            assert False
            
    result = common_cols_ref.copy()
    for col in ensemble_cols:
        result[col] = pd.concat([df[col] for df in dfs], axis=1).mean(axis = 1) ### skipna=True

    return result

all_results, all_results_by_second = [], []
no_tickers_per_exchange = {}
df_cache = {}

df_linreg = pd.read_parquet('linreg_preds.pkt')

spx_daily_df = []
for f in sorted(glob.glob('%s/*'%(conf.spx_daily_folder))):
    spx_daily_df.append(pd.read_parquet(f))

spx_daily_df = pd.concat(spx_daily_df).rename(columns={'from_': 'date'}).sort_values('date').reset_index(drop = True)
spx_daily_df['date'] = pd.to_datetime(spx_daily_df['date']).dt.date

df_spx_lags = pd.read_parquet('spx_close_all_lags.pkt')
df_snp_lags = pd.read_parquet('snp_close_lags.pkt')

snpw_df = pd.read_parquet(conf.snp_weights_file).rename(columns={'Symbol': 'ticker'}) ### , columns = ['Symbol', 'date', 'market_cap', 'market_cap_4', 'weighted_shares_outstanding']
snpw_df['date']  = pd.to_datetime(snpw_df['date']).dt.date
snpw_df = snpw_df.sort_values(['date', 'ticker']).reset_index(drop = True)
if not conf.mean_weight_method == 'spy':
    del snpw_df['weight_spy']
df_nan = snpw_df[snpw_df.isna().any(axis = 1)].reset_index(drop = True)
print('Dropping NaN rows:', df_nan.groupby('date')['ticker'].nunique().sort_values())
snpw_df = snpw_df.dropna().reset_index(drop = True)

daily_agg_df = pd.read_parquet('daily_closing_aggregates.pkt', columns = ['ticker', 'date', 'close']).rename(columns = {'close': 'daily_close'})
daily_agg_df['date'] = pd.to_datetime(daily_agg_df['date']).dt.date
daily_agg_df = daily_agg_df.sort_values(['date', 'ticker']).reset_index(drop = True)
daily_agg_df['prev_daily_close'] = daily_agg_df.groupby('ticker')['daily_close'].shift(1)
snpw_df = snpw_df.merge(daily_agg_df, on = ['date', 'ticker'], how = 'left')

ols_intercepts = pd.read_parquet(conf.snp_intercept_file)
ols_intercepts['date'] = pd.to_datetime(ols_intercepts['date']).dt.date

short_target_name_stock = conf.target_stock.replace('target_', '').replace('_norm', 'n').replace('_arthm', 'a').replace('_geom', 'g').replace('_logret', 'lr').replace('_ret', 'r').replace('_spx', 's').replace('_current', 'c').replace('_auc_start', 'a').replace('_zscore', 'z')
short_target_name_snp = conf.target_snp.replace('target_', '').replace('_norm', 'n').replace('_arthm', 'a').replace('_geom', 'g').replace('_logret', 'lr').replace('_ret', 'r').replace('_spx', 's').replace('_current', 'c').replace('_auc_start', 'a').replace('_zscore', 'z')

for fit_seconds_before_close_end in range(0, 120, 5): ### conf.fit_seconds_before_close_step
    
    fit_seconds_before_close_start = fit_seconds_before_close_end + 5 ### conf.fit_seconds_before_close_step
    
    mid = (fit_seconds_before_close_start + fit_seconds_before_close_end) // 2
    
    model_horizons_xnas = conf.horizon_model_map['xnas'][fit_seconds_before_close_end]
    model_horizons_xnys = conf.horizon_model_map['xnys'][fit_seconds_before_close_end]
    model_horizons_snp = conf.horizon_model_map['snp'][fit_seconds_before_close_end]
    
    dfs = {'xnas': [], 'xnys': [], 'snp': []}
    for horizon in model_horizons_xnas:
        start_train = ((fit_seconds_before_close_start + horizon - 1) // horizon) * horizon
        end_train = start_train - horizon
        
        feat_str_xnas = '%s_v%d_%s_%.2f_%s_%s_%s_%s_%s_%s_%s_%d_%d_%d%s_%s_%s'%(conf.date_prefix, conf.features_version_stock, conf.aggression_cutoff.split('_')[0], conf.aggression_margin,
                                                '_'.join([p.split('_')[0] for p in conf.aggression_types_train_xnas]),
                                                '_'.join([p.split('_')[0] for p in conf.return_prices_train_xnas]),
                                                '_'.join([p.replace('signed_', 's').replace('volume', 'v').replace('magnitude', 'mag').replace('ambiguous', 'amb') for p in conf.signed_vol_types_train_xnas]),
                                                '_'.join([p.replace('opposite_depth', 'od') for p in conf.signed_vol_norm_types_train_xnas]),
                                                '_'.join([p.split('_')[0] for p in conf.ref_prices_raw]),
                                                '_'.join([p.split('_')[0] for p in conf.auc_prices_raw]),
                                                short_target_name_stock,
                                                start_train, end_train,
                                                int(conf.drop_irregular),
                                                '_d%d'%(len(conf.drop_tickers_stock)) if len(conf.drop_tickers_stock) > 0 else '',
                                                'XNAS',
                                                'f16' if conf.convert_to_f16 else 'f32')
        msave_path_xnas='preds_df_%s_%s_%d_%s_%d%s%s%s%s.pkt'%(feat_str_xnas, 'lgb', conf.early_stopping_rounds,
                                       short_cv_names[conf.cv_method_stock], conf.folds_stock, '_%d'%(conf.ensemble_nested_folds_stock) if conf.cv_method_stock == 'cpcv_pgts_nested' else '',
                                       '_%d'%(conf.folds_head_stock) if conf.folds_head_stock > 0 else '',
                                       '_%d_%d'%(conf.max_train_group_size_stock, conf.max_test_group_size_stock) if conf.cv_method_stock in ['pgts', 'cpcv_pgts_nested'] else '',
                                       'oof' if conf.plot_oof_stock else '')
        if msave_path_xnas in df_cache:
            df_xnas = df_cache[msave_path_xnas]
        else:
            print('Loading XNAS preds from %s'%(msave_path_xnas))
            df_xnas = pd.read_parquet(msave_path_xnas)
            df_cache[msave_path_xnas] = df_xnas
        dfs['xnas'].append(df_xnas[(df_xnas['seconds_to_close'] >= fit_seconds_before_close_end) & (df_xnas['seconds_to_close'] <= fit_seconds_before_close_start)].reset_index(drop = True))
    dfs['xnas'] = average_dataframes(dfs['xnas'],
                       common_cols = [c for c in dfs['xnas'][0].columns if c not in ['preds', 'raw_preds', 'weighted_preds']],
                       ensemble_cols = ['preds', 'raw_preds', 'weighted_preds'])
        
    for horizon in model_horizons_xnys:
        feat_str_xnys = '%s_v%d_%s_%.2f_%s_%s_%s_%s_%s_%s_%s_%d_%d_%d%s_%s_%s'%(conf.date_prefix, conf.features_version_stock, conf.aggression_cutoff.split('_')[0], conf.aggression_margin,
                                                '_'.join([p.split('_')[0] for p in conf.aggression_types_train_xnys]),
                                                '_'.join([p.split('_')[0] for p in conf.return_prices_train_xnys]),
                                                '_'.join([p.replace('signed_', 's').replace('volume', 'v').replace('magnitude', 'mag').replace('ambiguous', 'amb') for p in conf.signed_vol_types_train_xnys]),
                                                '_'.join([p.replace('opposite_depth', 'od') for p in conf.signed_vol_norm_types_train_xnys]),
                                                '_'.join([p.split('_')[0] for p in conf.ref_prices_raw]),
                                                '_'.join([p.split('_')[0] for p in conf.auc_prices_raw]),
                                                short_target_name_stock,
                                                start_train, end_train,
                                                int(conf.drop_irregular),
                                                '_d%d'%(len(conf.drop_tickers_stock)) if len(conf.drop_tickers_stock) > 0 else '',
                                                'XNYS',
                                                'f16' if conf.convert_to_f16 else 'f32')
        msave_path_xnys='preds_df_%s_%s_%d_%s_%d%s%s%s%s.pkt'%(feat_str_xnys, 'lgb', conf.early_stopping_rounds,
                                       short_cv_names[conf.cv_method_stock], conf.folds_stock, '_%d'%(conf.ensemble_nested_folds_stock) if conf.cv_method_stock == 'cpcv_pgts_nested' else '',
                                       '_%d'%(conf.folds_head_stock) if conf.folds_head_stock > 0 else '',
                                       '_%d_%d'%(conf.max_train_group_size_stock, conf.max_test_group_size_stock) if conf.cv_method_stock in ['pgts', 'cpcv_pgts_nested'] else '',
                                       'oof' if conf.plot_oof_stock else '')
        if msave_path_xnys in df_cache:
            df_xnys = df_cache[msave_path_xnys]
        else:
            print('Loading XNYS preds from %s'%(msave_path_xnys))
            df_xnys = pd.read_parquet(msave_path_xnys)
            df_cache[msave_path_xnys] = df_xnys
        dfs['xnys'].append(df_xnys[(df_xnys['seconds_to_close'] >= fit_seconds_before_close_end) & (df_xnys['seconds_to_close'] <= fit_seconds_before_close_start)].reset_index(drop = True))
    dfs['xnys'] = average_dataframes(dfs['xnys'],
                       common_cols = [c for c in dfs['xnys'][0].columns if c not in ['preds', 'raw_preds', 'weighted_preds']],
                       ensemble_cols = ['preds', 'raw_preds', 'weighted_preds'])

    dfs['all'] = pd.concat([dfs['xnas'], dfs['xnys']]).reset_index(drop = True)
    
    if conf.plot_index_model:
        for horizon in model_horizons_snp:
            start_train = ((fit_seconds_before_close_start + horizon - 1) // horizon) * horizon
            end_train = start_train - horizon
            feat_str_snp = '%s_v%d_%s_%.2f_%s_%s_%s_%s_%s_%s_%s_%s%s_%s%d_%d_%d_%d%s_%s_%s'%(conf.date_prefix, conf.features_version_snp, conf.aggression_cutoff.split('_')[0], conf.aggression_margin,
                                                    '_'.join([p.split('_')[0] for p in conf.aggression_types_train_snp]),
                                                    '_'.join([p.split('_')[0] for p in conf.return_prices_train_snp]),
                                                    '_'.join([p.replace('signed_', 's').replace('volume', 'v').replace('magnitude', 'mag').replace('ambiguous', 'amb') for p in conf.signed_vol_types_train_snp]),
                                                    '_'.join([p.replace('opposite_depth', 'od') for p in conf.signed_vol_norm_types_train_snp]),
                                                    '_'.join([p.split('_')[0] for p in conf.ref_prices_raw]),
                                                    '_'.join([p.split('_')[0] for p in conf.auc_prices_raw]),
                                                    find_indices_str(conf.price_auc_imbalances, all_price_auc_imbalances),
                                                    short_target_name_snp,
                                                    '_%s'%('_'.join(conf.exclude_feat_prefixes)) if len(conf.exclude_feat_prefixes) > 0 else '',
                                                    conf.snp_weight_method.replace('market_cap', 'mcap'), conf.use_polygon_mcap,
                                                    start_train, end_train,
                                                    int(conf.drop_irregular),
                                                    '_d%d'%(len(conf.drop_tickers_snp)) if len(conf.drop_tickers_snp) > 0 else '',
                                                    'None',
                                                    'f16' if conf.convert_to_f16 else 'f32')
            msave_path_snp='preds_snp_df_%s_%s_%s_%d_%s%s.pkt'%(feat_str_snp, 'lgb', mpath, conf.early_stopping_rounds,
                                           cvpath_snp,
                                           'oof' if conf.plot_oof_snp else '')
            if msave_path_snp in df_cache:
                df_snp = df_cache[msave_path_snp]
            else:
                print('Loading SnP preds from %s'%(msave_path_snp))
                df_snp = pd.read_parquet(msave_path_snp)
                df_cache[msave_path_snp] = df_snp
            dfs['snp'].append(df_snp[(df_snp['seconds_to_close'] >= fit_seconds_before_close_end) & (df_snp['seconds_to_close'] <= fit_seconds_before_close_start)].reset_index(drop = True))
        dfs['snp'] = average_dataframes(dfs['snp'],
                           common_cols = [c for c in dfs['snp'][0].columns if c not in ['preds', 'raw_preds']],
                           ensemble_cols = ['preds', 'raw_preds'])

    
    if fit_seconds_before_close_end == 0:
        no_tickers_per_exchange['XNAS'] = dfs['xnas']['ticker'].nunique()
        no_tickers_per_exchange['XNYS'] = dfs['xnys']['ticker'].nunique()
        no_tickers_per_exchange['ALL'] = dfs['all']['ticker'].nunique()
        no_tickers_per_exchange['SNP'] = no_tickers_per_exchange['ALL']
            
    exchanges = ['XNAS', 'XNYS', 'ALL']
    if conf.plot_index_model:
        exchanges = ['SNP'] + exchanges
            
    for type in [e.lower() for e in exchanges]:
        if type == 'snp':
            df_index_preds = dfs[type].copy()
            (results, results_by_second) = compute_metrics_snp(dfs[type], conf.target_snp, df_linreg)
        else:
            (results, results_by_second) = compute_metrics(dfs[type], conf.target_stock, df_linreg if type == 'all' else None, spx_daily_df, snpw_df, ols_intercepts, df_spx_lags, df_snp_lags, df_index_preds)     
        results['exchange'] = type.upper()
        results['seconds_to_close'] = fit_seconds_before_close_end
        results_by_second['exchange'] = type.upper()
        all_results.append(results)
        if type in ['all', 'snp']:
            results_by_second.to_parquet('results_by_second_%s_tmp2.pkt'%(type), index = False)
        all_results_by_second.append(results_by_second)
        
df_mean = pd.DataFrame(all_results)
df_mean['no_tickers'] = df_mean['exchange'].map(no_tickers_per_exchange)
df_mean.to_parquet('all_results2.pkt', index = False)

df = pd.concat(all_results_by_second).reset_index(drop = True)
print(df.loc[df['exchange'] == 'ALL', ['seconds_to_close', 'mape_price', 'mape_snp', 'mape_snp_rw', 'mape_snp_linreg']])
df['no_tickers'] = df['exchange'].map(no_tickers_per_exchange)
df.to_parquet('all_results_by_second2.pkt', index = False)

means_df = df.groupby('exchange')[[c for c in df.columns if 'mape' in c]].mean() ### .reset_index()
means_df['mape_snp_rw_impr'] = means_df['mape_snp_rw'] - means_df['mape_snp']
means_df['mape_snp_linreg_impr'] = means_df['mape_snp_linreg'] - means_df['mape_snp']
means_df['mape_snp_rw_impr_weights'] = means_df['mape_snp_rw_weights'] - means_df['mape_snp_weights']
means_df['mape_snp_linreg_impr_weights'] = means_df['mape_snp_linreg'] - means_df['mape_snp_weights']


df.sort_values('seconds_to_close', ascending=False, inplace = True)

markers = ['o', 's', '^', 'D', 'v', 'x', '+', '*', '.']
linestyles = ['-', ':'] ### '--', '-.'
style_combinations = itertools.cycle((m, ls) for ls in linestyles for m in markers)
### color_dict = {'XNAS': 'blue', 'XNYS': 'red', 'ALL': 'magenta'}
### cmap = plt.colormaps['tab10'] ### 'tab10' 'viridis' 'Set3'
colors = sns.color_palette('tab10', 4)
### colors = [cmap(i) for i in np.random.choice(range(cmap.N), 3, replace=False)]
color_dict = {exchanges[i]: colors[i] for i in range(len(exchanges))}

plt.figure(figsize=(20, 9)) ### (10, 6)
for exchange_name, group in df.groupby('exchange'):
    marker, linestyle = next(style_combinations)
    if conf.plot_per_stock_models:
        plt.plot(group['seconds_to_close'], group['mape_price'], label='%s_stock_model_%d'%(exchange_name, no_tickers_per_exchange[exchange_name]), marker=None, markersize=5, markevery=2, linestyle=linestyle, color = color_dict[exchange_name])
    if not conf.plot_per_exchange and exchange_name not in ['ALL', 'SNP']:
        continue
###    if conf.plot_simple_means:
###        plt.plot(group['seconds_to_close'], group['mape_snp_mean'], label='%s_snp_subset_mean_model_%d'%(exchange_name, no_tickers_per_exchange[exchange_name]), marker=None, markersize=5, markevery=2, linestyle='--', linewidth=1, color = color_dict[exchange_name])
    if conf.plot_reconstruction and exchange_name == 'ALL':
        plt.plot(group['seconds_to_close'], group['mape_snp'], label='%s_snp_recon_model_%d'%(exchange_name, no_tickers_per_exchange[exchange_name]), marker=None, markersize=5, markevery=2, linestyle='--', linewidth=4, color = 'black') ### , color = color_dict[exchange_name], linestyle
        plt.plot(group['seconds_to_close'], group['mape_snp_rw'], label='%s_snp_recon_rw_%d'%(exchange_name, no_tickers_per_exchange[exchange_name]), marker=None, markersize=5, markevery=2, linestyle='-.', linewidth=3, color = 'black') ### , color_dict[exchange_name]
        plt.plot(group['seconds_to_close'], group['mape_snp_ensemble'], label='%s_snp_recon_ensemble_%.2f_%d'%(exchange_name, conf.stock_model_ensemble_weight, no_tickers_per_exchange[exchange_name]), marker=None, markersize=5, markevery=2, linestyle='--', linewidth=4, color = 'lightgreen') ### 'darkorange' ### 'cyan' 'orange' ### , color = color_dict[exchange_name], linestyle
    if conf.plot_weighted_models:
        plt.plot(group['seconds_to_close'], group['mape_snp_weights'], label='%s_snp_weights_model_%d'%(exchange_name, no_tickers_per_exchange[exchange_name]), marker=None, markersize=5, markevery=3, linestyle=':', linewidth=4, color = color_dict[exchange_name])
    if conf.plot_rw_weighted_models:
        plt.plot(group['seconds_to_close'], group['mape_snp_rw_weights'], label='%s_snp_rw_weights_model_%d'%(exchange_name, no_tickers_per_exchange[exchange_name]), marker=None, markersize=5, markevery=3, linestyle=':', linewidth=3, color = color_dict[exchange_name])
    if exchange_name == 'ALL':
        plt.plot(group['seconds_to_close'], group['mape_snp_linreg'], label='%s_snp_linreg_%d'%(exchange_name, 500), marker='.', markersize=5, markevery=2, linestyle='--', linewidth=4, color = 'red') ### color_dict[exchange_name]
    if exchange_name == 'SNP':
        plt.plot(group['seconds_to_close'], group['mape_snp'], label='%s_snp_index_model_%d'%(exchange_name, 500), marker='.', markersize=5, markevery=2, linestyle='--', linewidth=4, color = 'magenta') ### color_dict[exchange_name]
plt.xlabel('Seconds to Market Close')
plt.ylabel('MAPE')
plt.title('MAPE vs Seconds to Close (per Exchange), model target = %s'%('return_current')) ### conf.target_stock
handles, labels = plt.gca().get_legend_handles_labels()
label_order = [l for l in labels if 'XNAS' in l] + [l for l in labels if 'XNYS' in l] + [l for l in labels if 'ALL' in l]+ [l for l in labels if 'SNP' in l]
sorted_handles = [handles[labels.index(label)] for label in label_order]
plt.legend(sorted_handles, label_order)
plt.xticks(np.arange(0, 125, 5)[::-1])
plt.xlim(0, 120)
plt.ylim(0.0, 0.0005)
### plt.ylim(0.0, 0.001)
### plt.ylim(0.0, 0.0012)
### plt.ylim(0.0, 0.0015)
plt.grid(True)
plt.locator_params(axis='x', nbins=24)
plt.locator_params(axis='y', nbins=12)
plt.gca().invert_xaxis()
plt.tight_layout()
png_name = 'perf_%s_%s_v%d%d_%s_%d_%s_%d_p%d_%s_%s_%s_I%s_%s_%s%s_%s%d_%s_%s%d_%s%d_%.2f_hlr%d%s%s_%s_%s_t%d%s_%s.png'%(
                                             conf.target_stock, conf.target_snp,
                                             conf.features_version_stock, conf.features_version_snp, conf.date_prefix,
                                             conf.fit_seconds_before_close_step,
                                             conf.ensemble_type,
                                             conf.ensemble_top,
                                             conf.use_polygon_gt,
                                             '_'.join([p.split('_')[0] for p in conf.aggression_types_train_snp]),
                                             '_'.join([p.replace('signed_', 's').replace('volume', 'v').replace('magnitude', 'mag').replace('ambiguous', 'amb') for p in conf.signed_vol_types_train_snp]),
                                             '_'.join([p.split('_')[0] for p in conf.return_prices_train_snp]),
                                             '_'.join([p.split('_')[0] for p in conf.ref_prices_raw]),
                                             '_'.join([p.split('_')[0] for p in conf.auc_prices_raw]),
                                             find_indices_str(conf.price_auc_imbalances, all_price_auc_imbalances),
                                             '_%s'%('_'.join(conf.exclude_feat_prefixes)) if len(conf.exclude_feat_prefixes) > 0 else '',
                                             conf.snp_weight_method.replace('market_cap', 'mcap'), conf.use_polygon_mcap,
                                             conf.snp_reconstruction_method.replace('_regression', 'r'),
                                             conf.regression_method, conf.regression_return_anchor_lag,
                                             conf.mean_weight_method, conf.mean_return_anchor_lag,
                                             conf.stock_model_ensemble_weight,
                                             conf.use_per_horizon_linreg,
                                             '_d%d'%(len(conf.drop_tickers_stock)) if len(conf.drop_tickers_stock) > 0 else '',
                                             '_D%d'%(len(conf.drop_tickers_snp)) if len(conf.drop_tickers_snp) > 0 else '',
                                             mpath,
                                             cvpath_snp,
                                             conf.max_train_group_size_snp,
                                             '' if conf.start_date is None else '_%s_%s'%(start_date_str, end_date_str),
                                             conf.output_suffix)

plt.gcf().savefig(png_name, format='png')
plt.close()

for exchange in ['XNAS', 'XNYS', 'ALL']:
    print('Mean results (%s): mape_price=%.6f, mape_snp=%.6f, mape_snp_ensemble=%.6f, mape_snp_rw=%.6f, mape_snp_weights=%.6f, mape_snp_rw_weights=%.6f, mape_snp_linreg=%.6f, mape_snp_rw_impr=%.6f, mape_snp_linreg_impr=%.6f, mape_snp_rw_impr_weights=%.6f, mape_snp_linreg_impr_weights=%.6f'%(
                                    exchange,
                                    means_df.loc[exchange, 'mape_price'],
                                    means_df.loc[exchange, 'mape_snp'],
                                    means_df.loc[exchange, 'mape_snp_ensemble'],
                                    means_df.loc[exchange, 'mape_snp_rw'],
                                    means_df.loc[exchange, 'mape_snp_weights'],
                                    means_df.loc[exchange, 'mape_snp_rw_weights'],
                                    means_df.loc[exchange, 'mape_snp_linreg'],
                                    means_df.loc[exchange, 'mape_snp_rw_impr'],
                                    means_df.loc[exchange, 'mape_snp_linreg_impr'],
                                    means_df.loc[exchange, 'mape_snp_rw_impr_weights'],
                                    means_df.loc[exchange, 'mape_snp_linreg_impr_weights']
                                    ))

print('Output in %s'%(png_name))


