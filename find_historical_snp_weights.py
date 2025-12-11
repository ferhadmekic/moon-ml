import pandas as pd
import numpy as np
from polygon import RESTClient
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler
import cvxpy as cp
import quadprog
from cvxopt import matrix, solvers
from qpsolvers import solve_qp
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error, mean_absolute_percentage_error
from datetime import datetime, timedelta, time
import pytz
import pandas_market_calendars as mcal
from itertools import combinations
import argparse
import ast
import os
from tqdm import tqdm
import glob

from spx_index_components import SPIndexComposition

class conf:
    get_listing_exchange = True
    start_date = '2023-03-01' ### '2025-05-16' ### '2025-04-10'
    end_date = '2025-08-05' ### '2023-12-31' ### '2025-05-16' ### '2025-04-10'
    snp_data_folder = 'polygon_historical_aggs_snp_1s_adj0' ### 'polygon_historical_aggs_snp' ### "../fcb_ml_data/polygon_historical_aggs_snp"
    spx_data_folder = 'polygon_historical_data_spx_1s' ### "../fcb_ml_data/polygon_historical_data_spx_1s"
    snp_daily_aggs_data_folder = "../fcb_ml_data/polygon_historical_daily_aggs_snp"
    snp_gt_excels = 'snp_excels'
    outfolder = 'snp_weights21'
    lag = 600 ### 1630 ### 2920 ### regress returns on so many seconds
    init_approx_col = 'weight_market_cap_4' ### 'weight_market_cap' ### 'weight_iShares' ### 'weight_market_cap' ### 'weight_reg_ols'
    use_methods = ['ols', 'ridge', 'lasso', 'elasticnet', 'slsqp', 'l-bfgs-b', 'quadprog', 'cvxopt', 'qpsolvers.osqp', 'qpsolvers.cvxopt', 'qpsolvers.quadprog', 'cvxpy.scs', 'cvxpy.osqp']
    get_live_spy_weights = False
    use_gt_spy_weights = True
    get_ishares_weights = False
    do_corrs = False
    api_key = None
    min_time = time(9, 30, 1)
    max_time = time(15, 49, 59)
    drop_incomplete_dates = False
    use_sum_to_one_constraint = True
    use_scaling_variable = False
    ridge_alpha = 1e-4 ### 1.0
    lasso_alpha = 1e-6 ### 1.0
    elasticnet_l1_ratio = 0.5 ### 0.0 for ridge / L2, 1.0 for lasso / L1
    mcap_cache = 'snp_weights5/snp_const_weights_cache_2024-01-02_2025-06-23.pkt'
    do_cv = False
    verbose = False
    
parser = argparse.ArgumentParser()
parser.add_argument("--get_listing_exchange", type=ast.literal_eval, default=conf.get_listing_exchange, help="")
parser.add_argument("--start_date", type=str, default=conf.start_date, help="")
parser.add_argument("--end_date", type=str, default=conf.end_date, help="")
parser.add_argument("--snp_data_folder", type=str, default=conf.snp_data_folder, help="")
parser.add_argument("--spx_data_folder", type=str, default=conf.spx_data_folder, help="")
parser.add_argument("--snp_daily_aggs_data_folder", type=str, default=conf.snp_daily_aggs_data_folder, help="")
parser.add_argument("--outfolder", type=str, default=conf.outfolder, help="")
parser.add_argument("--lag", type=int, default=conf.lag, help="")
parser.add_argument("--init_approx_col", type=str, default=conf.init_approx_col, help="")
parser.add_argument("--use_methods", type=ast.literal_eval, default=conf.use_methods, help="")
parser.add_argument("--get_live_spy_weights", type=ast.literal_eval, default=conf.get_live_spy_weights, help="")
parser.add_argument("--use_gt_spy_weights", type=ast.literal_eval, default=conf.use_gt_spy_weights, help="")
parser.add_argument("--get_ishares_weights", type=ast.literal_eval, default=conf.get_ishares_weights, help="")
parser.add_argument("--do_corrs", type=ast.literal_eval, default=conf.do_corrs, help="")
parser.add_argument("--api_key", type=str, default=conf.api_key, help="")
parser.add_argument("--use_sum_to_one_constraint", type=ast.literal_eval, default=conf.use_sum_to_one_constraint, help="")
parser.add_argument("--use_scaling_variable", type=ast.literal_eval, default=conf.use_scaling_variable, help="")
parser.add_argument("--ridge_alpha", type=float, default=conf.ridge_alpha, help="")
parser.add_argument("--lasso_alpha", type=float, default=conf.lasso_alpha, help="")
parser.add_argument("--elasticnet_l1_ratio", type=float, default=conf.elasticnet_l1_ratio, help="")
parser.add_argument("--mcap_cache", type=str, default=conf.mcap_cache, help="")
parser.add_argument("--do_cv", type=ast.literal_eval, default=conf.do_cv, help="")
parser.add_argument("--verbose", type=ast.literal_eval, default=conf.verbose, help="")
args = parser.parse_args()

for key in [k for k in args.__dict__.keys() if '__' not in k]:
    args_val = getattr(args, key)
    setattr(conf, key, args_val if args_val != 'None' else None)


def get_trading_days(exchange, start, end):
    calendar_name = 'NYSE' if ('XNYS' in exchange or 'ARCX' in exchange) else 'NASDAQ'
    schedule = mcal.get_calendar(calendar_name).schedule(start_date=start, end_date=end)
    return [d.strftime('%Y-%m-%d') for d in schedule.index]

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
###    print('fillna_cols = %s, ffill_cols = %s'%(fillna_cols, ffill_cols))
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


os.makedirs(conf.outfolder, exist_ok=True)

if os.path.exists('daily_closing_aggregates.pkt'):
    daily_agg_df = pd.read_parquet('daily_closing_aggregates.pkt', columns = ['ticker', 'date', 'close'])
    daily_agg_df['date'] = pd.to_datetime(daily_agg_df['date']).dt.date
elif os.path.exists('daily_closing_aggregates_%s_%s.pkt'%(conf.start_date, conf.end_date)):
    daily_agg_df = pd.read_parquet('daily_closing_aggregates_%s_%s.pkt'%(conf.start_date, conf.end_date), columns = ['ticker', 'date', 'close'])
    daily_agg_df['date'] = pd.to_datetime(daily_agg_df['date']).dt.date
else:
    if not os.path.exists(conf.snp_daily_aggs_data_folder):
        print('Warn: Neither daily_closing_aggregates.pkt or folder %s exist! This script would run much faster if you pre-fetch daily closing prices. Run get_daily_closing_aggregates.py or make sure %s containing daily Polygon aggregates exists to prefetch them.'%(conf.snp_daily_aggs_data_folder, conf.snp_daily_aggs_data_folder))
###        assert False        
    daily_agg_df = []
    for f in sorted(glob.glob('polygon_historical_daily_aggs_snp/*')):
        daily_agg_df.append(pd.read_parquet(f))
    daily_agg_df = pd.concat(daily_agg_df).rename(columns = {'from_': 'date'}).reset_index(drop = True)
    daily_agg_df['date'] = pd.to_datetime(daily_agg_df['date']).dt.date
    daily_agg_df.to_parquet('daily_closing_aggregates_%s_%s.pkt'%(conf.start_date, conf.end_date), index = False)

client = RESTClient(conf.api_key)
spx_components_builder = SPIndexComposition()

trading_days = get_trading_days('NASDAQ', '2019-12-10', conf.end_date)

trading_days = trading_days[trading_days.index(conf.start_date) - 1:]

print('We have %d trading days..'%(len(trading_days) - 1))

def get_gt_spy_weights(historical = True, date = None):
    print('Computing weights based on SPY (%s)..'%('current day' if not historical else 'historical'))
    if historical:
        assert date is not None
        spy_excel_urls = glob.glob('%s/*%s*'%(conf.snp_gt_excels, date))
        if len(spy_excel_urls) == 0:
            return None
        spy_excel_url = spy_excel_urls[0]
    else:
        spy_html_url = 'https://www.schwab.wallst.com/schwab/Prospect/research/etfs/schwabETF/index.asp?type=holdings&symbol=SPY'
        spy_weights_top = pd.read_html(spy_html_url)
        print('spy_date=%s'%(spy_weights_top[0].tail(1)['Last Price'].values[0]))
        spy_excel_url = 'https://www.ssga.com/us/en/individual/library-content/products/fund-data/etfs/us/holdings-daily-us-en-spy.xlsx'        
    try:
        df_spy = pd.read_excel(spy_excel_url, skiprows=4)
        df_spy = df_spy.iloc[:df_spy[df_spy['Ticker'].isna()].index[0]]
        ### This is how much SPY holds in USD:
        spy_dollar_weight = float(df_spy.loc[df_spy['Ticker'] == '-', 'Weight'].values[0])
        spy_dollar_amount = float(df_spy.loc[df_spy['Ticker'] == '-', 'Shares Held'].values[0])
        df_spy = df_spy[df_spy['Ticker'] != '-'].reset_index(drop = True)
        ### Reweight excluding dollars:
        df_spy['weight_spy'] = df_spy['Weight'] / df_spy['Weight'].sum()
        df_spy.rename(columns={'Ticker': 'Symbol'}, inplace = True)
        spy_weights_dict = df_spy[['Symbol', 'weight_spy']].set_index('Symbol')['weight_spy'].to_dict()
        return spy_weights_dict
    except:
        return None

if conf.get_live_spy_weights or conf.init_approx_col == 'weight_spy':
    spy_weights_dict = get_gt_spy_weights(historical = False, date = None)
    
if conf.get_ishares_weights or conf.init_approx_col == 'weight_iShares':
    print('Computing weights based on iShares (current day)..')
    
    ishares_csv_url = 'https://www.ishares.com/us/products/239726/ishares-core-sp-500-etf/1467271812596.ajax?fileType=csv&fileName=IVV_holdings&dataType=fund'
    df_ishares = pd.read_csv(ishares_csv_url, skiprows=9)
    ishares_date = pd.read_csv(ishares_csv_url, nrows=1, skiprows=1).columns[1]
    df_ishares = df_ishares[df_ishares['Asset Class'] == 'Equity'].reset_index(drop = True)
    df_ishares['weight_iShares'] = df_ishares['Weight (%)'] / df_ishares['Weight (%)'].sum()
    ishares_weights_dict = df_ishares[['Ticker', 'weight_iShares']].set_index('Ticker')['weight_iShares'].to_dict()
    print('iShares_date=%s'%(ishares_date))

snp_dfs = []
ols_intercepts = {m:[] for m in ['ols', 'ridge', 'lasso', 'elasticnet'] if m in conf.use_methods}
scaling_vars = []
all_dates = []
all_stats = {m:{s: [] for s in ['coeff_min', 'coeff_sum', 'mae', 'mape', 'mse', 'r2']} for m in conf.use_methods}

if conf.mcap_cache is not None:
    mcap_cache_df = pd.read_parquet(conf.mcap_cache)
    cached_cols = ['listed', 'market_cap_4', 'weighted_shares_outstanding',
                    'market_cap', 'close', 'weight_market_cap', 'weight_market_cap_4']
    cached_cols = [c for c in cached_cols if c in mcap_cache_df.columns]
    print('Available cached cols: ', cached_cols)
else:
    mcap_cache_df = None

for day_idx in range(1, len(trading_days)):
    date = trading_days[day_idx]
    all_dates.append(date)
    date_dt = datetime.strptime(date, '%Y-%m-%d')
    historical_snp_components_list = spx_components_builder.get_composition(date_dt.date())
    
    snp_df = pd.DataFrame(historical_snp_components_list, columns=["Symbol"])
    snp_tickers = snp_df['Symbol'].to_list()
    snp_df['date'] = date
    
    if mcap_cache_df is not None and date in mcap_cache_df['date'].unique():
        snp_df = snp_df.merge(mcap_cache_df[['date', 'Symbol'] + cached_cols],
                                            on = ['date', 'Symbol'], how = 'left')
        remove_symbols = list(snp_df.loc[snp_df['market_cap_4'].isna(), 'Symbol'].unique())
        if len(remove_symbols) > 0:
            print('Warn: Following symbols have no market cap available for %s:'%(date), remove_symbols)
    else:
        ticker_details = {}
        listing_map = {}
        for i, ticker in tqdm(enumerate(snp_tickers)): ### etfs
            try:
                ticker_details[ticker] = client.get_ticker_details(ticker, date=date)
                listing_map[ticker] = ticker_details[ticker].primary_exchange
            except Exception as e:
                print(f"⚠️ Error fetching {ticker}: {e}")
        
        snp_df['listed'] = snp_df['Symbol'].map(listing_map)
        print(snp_df['listed'].value_counts())
        
        print('Filling in Polygon market caps..')
        
        snp_df['market_cap_4'] = [ticker_details[t].market_cap if t in ticker_details else None for t in snp_tickers]
        
        snp_df['weighted_shares_outstanding'] = [ticker_details[t].weighted_shares_outstanding if t in ticker_details else None for t in snp_tickers]
        
        ### Polygon seems to use the closing price of 4 trading days ago, multiplied by weighted_shares_outstanding to compute today's market_cap
        ### (so basically market cap data is 4 trading days old).
        ### we compute market caps based on the last trading day, to use more recent data:
        
        print('Computing weights based on market caps computed as Polygon weighted_shares_outstanding * last trading day\'s closing price..')
        
        ### Use closing price from previous trading day:
        date_price_1 = trading_days[day_idx - 1]
        market_caps = []
        cached_prices = daily_agg_df.loc[daily_agg_df['date'] == datetime.strptime(date_price_1, "%Y-%m-%d").date(), ['ticker', 'close']].set_index('ticker')['close'].to_dict()
        all_prices = []
        remove_symbols = []
        for ticker in tqdm(snp_df['Symbol']):
            if ticker in cached_prices:
                yprice = cached_prices[ticker]
            else:
        ###            print('Price for ticker %s on date %s not cached, fetching it'%(ticker, date_price_1))
                try:
                    yprice = client.get_daily_open_close_agg(ticker, date=date_price_1).close
                except Exception as e:
                    print(f"⚠️ Error fetching {ticker}: {e}")
                    remove_symbols.append(ticker)
                    yprice = np.nan
            all_prices.append(yprice)
            details = ticker_details[ticker] if ticker in ticker_details else None ### client.get_ticker_details(ticker, date=date)
            market_caps.append((yprice * details.weighted_shares_outstanding) if (details is not None and details.weighted_shares_outstanding is not None and yprice != np.nan) else np.nan)
        if len(remove_symbols) > 0:
            print('Warn: Following symbols not available for %s:'%(date_price_1), remove_symbols)
        snp_df['market_cap'] = market_caps
        snp_df['close'] = all_prices
        snp_df['weight_market_cap'] = snp_df['market_cap'] / snp_df['market_cap'].fillna(0.0).sum()
        snp_df['weight_market_cap_4'] = snp_df['market_cap_4'] / snp_df['market_cap_4'].fillna(0.0).sum()
        
    if conf.use_gt_spy_weights:
        spy_weights_dict = get_gt_spy_weights(historical = True, date = date)
        
    if spy_weights_dict is not None:
        snp_df['weight_spy'] = snp_df['Symbol'].map(spy_weights_dict)
    
    if conf.get_ishares_weights or conf.init_approx_col == 'weight_iShares':
        snp_df['weight_iShares'] = snp_df['Symbol'].map(ishares_weights_dict)
    
    snp_file_path = os.path.join(conf.snp_data_folder, 'snp_aggs_%s*.pkt'%(date))
    spx_file_path = os.path.join(conf.spx_data_folder, 'I:SPX_aggs_%s*.pkt'%(date))
    print(f'Reading SNP data from {snp_file_path} and SPX data from {spx_file_path}')
    stock_files = glob.glob(snp_file_path)
    spx_files = glob.glob(spx_file_path)
    if len(stock_files) == 0 or len(spx_files) == 0:
        print('Skipping regressions for trading day %s because we have %d stock files and %d index files'%(date, len(stock_files), len(spx_files)))
        for weight_col in ['weight_reg_%s'%(m.replace('qpsolvers.', '').replace('cvxpy.', '')) for m in conf.use_methods]:
            if weight_col == 'weight_reg_slsqp':
                weight_col_str = '%s_w%d_s%d'%(weight_col, conf.use_sum_to_one_constraint, conf.use_scaling_variable)
            elif weight_col == 'weight_reg_l-bfgs-b':
                weight_col_str = '%s_s%d'%(weight_col, conf.use_scaling_variable)
            else:
                weight_col_str = weight_col
            snp_df[weight_col] = None
        snp_dfs.append(snp_df)
        continue
    df_snp = pd.read_parquet(stock_files[0], columns = ['timestamp', 'ticker', 'close'])
    df_spx = pd.read_parquet(spx_files[0], columns = ['timestamp', 'close'])
    df_snp['timestamp'] = pd.to_datetime(df_snp['timestamp'] * 1e6, utc = True)
    df_snp['timestamp'] = df_snp['timestamp'].dt.tz_convert('US/Eastern')
    df_snp['date'] = df_snp['timestamp'].dt.date
    df_snp = df_snp[df_snp['timestamp'].dt.time.between(conf.min_time, conf.max_time)].reset_index(drop = True)
        
    df_spx['timestamp'] = pd.to_datetime(df_spx['timestamp'] * 1e6, utc = True)
    df_spx['timestamp'] = df_spx['timestamp'].dt.tz_convert('US/Eastern')
    df_spx['date'] = df_spx['timestamp'].dt.date
    df_spx = df_spx[df_spx['timestamp'].dt.time.between(conf.min_time, conf.max_time)].reset_index(drop = True)
    
    if conf.drop_incomplete_dates:
        ### Some dates are incomplete. For instance, SPX reporting only started in Polygon on 2023-02-14, and on this date, we have data beginning at 13:22:33.
        ### Since this is not enough to accurately regress weights, we can ignore this date.
        start_dates = df_spx.groupby('date')['timestamp'].min().reset_index()
        drop_dates_start_late = list(start_dates.loc[(start_dates['timestamp'].dt.hour > 9), 'date'].values)
        end_dates = df_spx.groupby('date')['timestamp'].max().reset_index()
        drop_dates_end_early = list(end_dates.loc[end_dates['timestamp'].dt.hour < 16, 'date'].values)
        drop_dates = drop_dates_start_late + drop_dates_end_early
        df_spx = df_spx[~df_spx['date'].isin(drop_dates)].reset_index(drop = True)
    
    ### For many stocks, trades are missing for some (many) seconds: forward fill them and drop rows for which we do not have data:
    df_spx = fill_missing_seconds(df_spx, min_time = conf.min_time, max_time = conf.max_time, date_col = 'date', timestamp_col = 'timestamp', groupby_cols = [], ffill_cols = ['close'])
    df_snp = fill_missing_seconds(df_snp, min_time = conf.min_time, max_time = conf.max_time, date_col = 'date', timestamp_col = 'timestamp', groupby_cols = ['ticker'], ffill_cols = ['close'])
    
    df_snp_p = df_snp.pivot_table(index='timestamp', columns='ticker', values='close', aggfunc='first').dropna().reset_index() ### .fillna(0.0).reset_index()
    df_snp_p = df_snp_p.merge(df_spx[['timestamp', 'close']], on = 'timestamp', how = 'left').rename(columns={'close': 'SPX'})
    df_snp_p.dropna(subset=['SPX'], inplace = True)
    df_snp_p.set_index('timestamp', inplace = True)
    
    ### If we still have seconds with NaN data, assert:
    assert df_snp_p.isna().sum().max() == 0
###    print(df_snp_p.shape)
    
    snp_cols = [c for c in df_snp_p.columns if c != 'SPX']
    
    missing_cols = [c for c in snp_cols if c not in snp_df['Symbol'].to_list()]
    if len(missing_cols) > 0:
        print('Warn: Missing symbols in snp_df: ', missing_cols)
        snp_cols = [c for c in snp_cols if c not in missing_cols]
    
    if not conf.do_cv:
        X = df_snp_p[snp_cols]
        y = df_snp_p['SPX']
        
        y_raw = y.copy()        
    else:
        total_len = len(df_snp_p)
        train_len = int(0.8 * total_len)
        df_snp_p_tr = df_snp_p.head(train_len)
        df_snp_p_val = df_snp_p.tail(total_len - train_len)
        X = df_snp_p_tr[snp_cols]
        y = df_snp_p_tr['SPX']
        X_val = df_snp_p_val[snp_cols]
        y_val = df_snp_p_val['SPX']
        
        y_raw = y_val.copy()
    
    if conf.lag > 0:
        ### Regress returns rather than raw prices for better numerical stability
        X = X.pct_change(conf.lag).dropna()
        y = y.pct_change(conf.lag).dropna()
        price_gt = y_raw.tail(len(y_raw) - conf.lag) ### ((y + 1.0) * y_raw.shift(conf.lag)).dropna()
        if conf.do_cv:
            X_val = X_val.pct_change(conf.lag).dropna()
            y_val = y_val.pct_change(conf.lag).dropna()
    else:
        price_gt = y_raw    
    n_features = X.shape[1]
    
    ### OLS:
    if 'ols' in conf.use_methods or 'ridge' in conf.use_methods or 'lasso' in conf.use_methods or 'elasticnet' in conf.use_methods or conf.init_approx_col == 'weight_reg_ols':
        for method in [m for m in ['ols', 'ridge', 'lasso', 'elasticnet'] if m in conf.use_methods]:
            print('Doing %s...'%(method))
            if method == 'ols':
                model = LinearRegression()
            elif method == 'ridge':
                model = Ridge(alpha=conf.ridge_alpha, fit_intercept=True)
            elif method == 'lasso':
                model = Lasso(alpha=conf.lasso_alpha, fit_intercept=True, max_iter=10000)
            elif method == 'elasticnet':
                model = ElasticNet(alpha=conf.lasso_alpha, l1_ratio=conf.elasticnet_l1_ratio, fit_intercept=True, max_iter=10000)
            
            _ = model.fit(X, y)
            coefficients = pd.Series(model.coef_, index=snp_cols)
            if not conf.do_cv:
                y_pred = model.predict(X)
            else:
                y_pred = model.predict(X_val)
            if conf.lag > 0:
                price_pred = ((y_pred + 1.0) * y_raw.shift(conf.lag).dropna())
            else:
                price_pred = y_pred
            all_stats[method]['coeff_min'].append(coefficients.min())
            all_stats[method]['coeff_sum'].append(coefficients.sum())
            all_stats[method]['mae'].append(mean_absolute_error(price_gt, price_pred))
            all_stats[method]['mape'].append(mean_absolute_percentage_error(price_gt, price_pred))
            all_stats[method]['mse'].append(mean_squared_error(price_gt, price_pred))
            all_stats[method]['r2'].append(r2_score(y if not conf.do_cv else y_val, y_pred))
            print('solver=%s, coeff_min=%f, coeff_sum=%f, mae=%f, mape=%f, mse=%f, r2=%f, date=%s'%(
                                                                       method,
                                                                       all_stats[method]['coeff_min'][-1],
                                                                       all_stats[method]['coeff_sum'][-1],
                                                                       all_stats[method]['mae'][-1],
                                                                       all_stats[method]['mape'][-1],
                                                                       all_stats[method]['mse'][-1],
                                                                       all_stats[method]['r2'][-1],
                                                                       date))
            
            ### coefficients = coefficients.clip(lower = 0.0)
            ### coefficients = coefficients / coefficients.sum()
            if conf.verbose:
                print(coefficients.sort_values(ascending = False))
            
            top200_reg = list(coefficients.sort_values(ascending = False).head(200).index)
            
            snp_df = snp_df.merge(coefficients.reset_index().rename(columns={'index': 'Symbol', 0: 'weight_reg_%s'%(method)}), on='Symbol', how='left')
            ols_intercepts[method].append(model.intercept_)
            
    ### OLS initial guess + SLSQP / trust-constr / L-BFGS-B:
    # Initial guess:
    ### x0 = np.ones(n_features) / n_features
    x0 = np.array([float(snp_df.loc[snp_df['Symbol'] == t, conf.init_approx_col].values[0]) for t in snp_cols])
    
    if 'slsqp' in conf.use_methods or 'l-bfgs-b' in conf.use_methods:
        def objective(w):
            return np.sum((X @ w - y) ** 2)

        def objective_scaling(params):
            c = params[0]
            w = params[1:]
            return np.sum((c * (X @ w) - y) ** 2)
        
        def hess(w):
            return np.zeros((len(w), len(w)))

        if not conf.use_scaling_variable:
            constraints = {'type': 'eq', 'fun': lambda w: np.sum(w) - 1} if conf.use_sum_to_one_constraint else None
            bounds = [(0, None) for _ in range(n_features)]
            params0 = x0
        else:
            constraints = {'type': 'eq', 'fun': lambda params: np.sum(params[1:]) - 1} if conf.use_sum_to_one_constraint else None
            bounds = [(None, None)] + [(0, None) for _ in range(n_features)]
            params0 = np.concatenate(([1.0], x0))
            
        for method in [m for m in ['slsqp', 'l-bfgs-b'] if m in conf.use_methods]: ### 'trust-constr'
            print('Doing %s...'%(method))
            if method != 'trust-constr':
                result = minimize(objective if not conf.use_scaling_variable else objective_scaling,
                                  params0, method=method, bounds=bounds, constraints=(constraints if method == 'slsqp' else None))
            else:
                result = minimize(objective if not conf.use_scaling_variable else objective_scaling,
                                  params0, method=method, bounds=bounds, constraints=constraints, hess=hess)
            print(method, result)
            if not conf.use_scaling_variable:
                res_x = result.x
                c_hat = None
            else:
                res_x = result.x[1:]
                c_hat = result.x[0]
                scaling_vars.append(c_hat)
            coefficients = pd.Series(res_x, index=snp_cols)
            if conf.verbose:
                print(coefficients.sort_values(ascending = False))
            if not conf.do_cv:
                y_pred = X @ res_x
            else:
                y_pred = X_val @ res_x
            if conf.use_scaling_variable:
                y_pred = c_hat * y_pred
            if conf.lag > 0:
                price_pred = ((y_pred + 1.0) * y_raw.shift(conf.lag).dropna())
            else:
                price_pred = y_pred
            try:
                mae_err = mean_absolute_error(price_gt, price_pred)
                mape_err = mean_absolute_percentage_error(price_gt, price_pred)
                mse_err = mean_squared_error(price_gt, price_pred)
                r2 = r2_score(y if not conf.do_cv else y_val, y_pred)
            except Exception as e:
                mae_err = -1
                mape_err = -1
                mse_err = -1
                r2 = -1
            all_stats[method]['coeff_min'].append(coefficients.min())
            all_stats[method]['coeff_sum'].append(coefficients.sum())
            all_stats[method]['mae'].append(mae_err)
            all_stats[method]['mape'].append(mape_err)
            all_stats[method]['mse'].append(mse_err)
            all_stats[method]['r2'].append(r2)
            print('solver=%s (use_scaling_variable=%d, use_sum_to_one_constraint=%d), coeff_min=%f, coeff_sum=%f, mae=%f, mape=%f, mse=%f, r2=%f, c_hat=%s, date=%s'%(
                                                                    method,
                                                                    conf.use_scaling_variable, conf.use_sum_to_one_constraint,
                                                                    coefficients.min(),
                                                                    coefficients.sum(),
                                                                    mae_err,
                                                                    mape_err,
                                                                    mse_err,
                                                                    r2,
                                                                    '%f'%(c_hat) if c_hat is not None else 'NA' ,
                                                                    date))
            if method == 'slsqp':
                method_str = '%s_w%d_s%d'%(method, conf.use_sum_to_one_constraint, conf.use_scaling_variable)
            elif method == 'l-bfgs-b':
                method_str = '%s_s%d'%(method, conf.use_scaling_variable)
            else:
                assert False
            snp_df = snp_df.merge(coefficients.reset_index().rename(columns={'index': 'Symbol', 0: 'weight_reg_%s'%(method_str)}), on='Symbol', how='left')
    
    Q = 2 * X.values.T @ X.values
    c = 2 * X.values.T @ y.values
    
    ### Constraint w >=0 (identity matrix):
    G = np.eye(n_features)
    h = np.zeros(n_features)
    
    # Constraint sum(w) = 1
    Aeq = np.ones((1, n_features))
    beq = np.array([1.0])
    
    # Stack constraints:
    C = np.hstack([G.T, Aeq.T])     # shape: (n, n + 1), columns = constraints
    b = np.hstack([h, beq])
    
    if 'quadprog' in conf.use_methods:
        print('Doing quadprog...')
        try:
            # Solve
            res = quadprog.solve_qp(Q, -c, C, b, meq = 1)
            coefficients = pd.Series(res[0], index=snp_cols)
            if conf.verbose:
                print(coefficients.sort_values(ascending = False))
            if not conf.do_cv:
                y_pred = X @ res[0]
            else:
                y_pred = X_val @ res[0]
            if conf.lag > 0:
                price_pred = ((y_pred + 1.0) * y_raw.shift(conf.lag).dropna())
            else:
                price_pred = y_pred
            method = 'quadprog'
            all_stats[method]['coeff_min'].append(coefficients.min())
            all_stats[method]['coeff_sum'].append(coefficients.sum())
            all_stats[method]['mae'].append(mean_absolute_error(price_gt, price_pred))
            all_stats[method]['mape'].append(mean_absolute_percentage_error(price_gt, price_pred))
            all_stats[method]['mse'].append(mean_squared_error(price_gt, price_pred))
            all_stats[method]['r2'].append(r2_score(y if not conf.do_cv else y_val, y_pred))
            print('solver=%s, coeff_min=%f, coeff_sum=%f, mae=%f, mape=%f, mse=%f, r2=%f, date=%s'%(
                                                                       method,
                                                                       all_stats[method]['coeff_min'][-1],
                                                                       all_stats[method]['coeff_sum'][-1],
                                                                       all_stats[method]['mae'][-1],
                                                                       all_stats[method]['mape'][-1],
                                                                       all_stats[method]['mse'][-1],
                                                                       all_stats[method]['r2'][-1],
                                                                       date))
            snp_df = snp_df.merge(coefficients.reset_index().rename(columns={'index': 'Symbol', 0: 'weight_reg_quadprog'}), on='Symbol', how='left')
        except:
            print('Solving failed')
    
    if 'cvxopt' in conf.use_methods:
        print('Doing cvxopt...')
        sol = solvers.qp(matrix(Q), matrix(-c), matrix(-G), matrix(h), matrix(Aeq), matrix([1.0]))
        print(sol)
        weights = np.array(sol['x']).ravel()
        coefficients = pd.Series(weights, index=snp_cols)
        if conf.verbose:
            print(coefficients.sort_values(ascending = False))
        if not conf.do_cv:
            y_pred = X @ weights
        else:
            y_pred = X_val @ weights
        if conf.lag > 0:
            price_pred = ((y_pred + 1.0) * y_raw.shift(conf.lag).dropna())
        else:
            price_pred = y_pred
        method = 'cvxopt'
        all_stats[method]['coeff_min'].append(coefficients.min())
        all_stats[method]['coeff_sum'].append(coefficients.sum())
        all_stats[method]['mae'].append(mean_absolute_error(price_gt, price_pred))
        all_stats[method]['mape'].append(mean_absolute_percentage_error(price_gt, price_pred))
        all_stats[method]['mse'].append(mean_squared_error(price_gt, price_pred))
        all_stats[method]['r2'].append(r2_score(y if not conf.do_cv else y_val, y_pred))
        print('solver=%s, coeff_min=%f, coeff_sum=%f, mae=%f, mape=%f, mse=%f, r2=%f, date=%s'%(
                                                                    method,
                                                                    all_stats[method]['coeff_min'][-1],
                                                                    all_stats[method]['coeff_sum'][-1],
                                                                    all_stats[method]['mae'][-1],
                                                                    all_stats[method]['mape'][-1],
                                                                    all_stats[method]['mse'][-1],
                                                                    all_stats[method]['r2'][-1],
                                                                    date))

        snp_df = snp_df.merge(coefficients.reset_index().rename(columns={'index': 'Symbol', 0: 'weight_reg_cvxopt'}), on='Symbol', how='left')
    
    qpsolvers_methods = [c.replace('qpsolvers.', '') for c in conf.use_methods if c.startswith('qpsolvers')]
    if len(qpsolvers_methods) > 0:
        print('Doing qpsolvers...')
        
        # qpsolvers uses same QP form: min 1/2 x^T Q x + c^T x
        # Constraints: Gx <= h and Ax = b
        
        for solver in qpsolvers_methods: ### ['osqp', 'cvxopt', 'quadprog']: ### 'qpOASES'
            weights = solve_qp(Q, c, -G, h, Aeq, beq, solver=solver)  # or "cvxopt", "quadprog", "qpOASES"
            coefficients = pd.Series(weights, index=snp_cols)
            if conf.verbose:
                print(coefficients.sort_values(ascending = False))
            if not conf.do_cv:
                y_pred = X @ weights
            else:
                y_pred = X_val @ weights
            if conf.lag > 0:
                price_pred = ((y_pred + 1.0) * y_raw.shift(conf.lag).dropna())
            else:
                price_pred = y_pred
            method = 'qpsolvers.%s'%(solver)
            all_stats[method]['coeff_min'].append(coefficients.min())
            all_stats[method]['coeff_sum'].append(coefficients.sum())
            all_stats[method]['mae'].append(mean_absolute_error(price_gt, price_pred))
            all_stats[method]['mape'].append(mean_absolute_percentage_error(price_gt, price_pred))
            all_stats[method]['mse'].append(mean_squared_error(price_gt, price_pred))
            all_stats[method]['r2'].append(r2_score(y if not conf.do_cv else y_val, y_pred))
            print('solver=%s, coeff_min=%f, coeff_sum=%f, mae=%f, mape=%f, mse=%f, r2=%f, date=%s'%(
                                                                        method,
                                                                        all_stats[method]['coeff_min'][-1],
                                                                        all_stats[method]['coeff_sum'][-1],
                                                                        all_stats[method]['mae'][-1],
                                                                        all_stats[method]['mape'][-1],
                                                                        all_stats[method]['mse'][-1],
                                                                        all_stats[method]['r2'][-1],
                                                                        date))
            
            snp_df = snp_df.merge(coefficients.reset_index().rename(columns={'index': 'Symbol', 0: 'weight_reg_qpsolvers_%s'%(solver)}), on='Symbol', how='left')
    
    ### cvxpy:
    cvxpy_methods = [c.replace('cvxpy.', '') for c in conf.use_methods if c.startswith('cvxpy')]
    if len(cvxpy_methods) > 0:
        print('Doing cvxpy...')
        w = cp.Variable(X.shape[1])
        objective = cp.Minimize(cp.sum_squares(X.values @ w - y.values))
        constraints = [w >= 0, cp.sum(w) == 1]
        problem = cp.Problem(objective, constraints)
        solvers = {'scs': cp.SCS, 'osqp': cp.OSQP}
        solvers = {k:v for (k, v) in solvers.items() if k in cvxpy_methods}
        for solver in solvers:
            problem.solve(solver = solvers[solver])
            coefficients = pd.Series(w.value, index=snp_cols)
            if conf.verbose:
                print(coefficients.sort_values(ascending = False))
            if not conf.do_cv:
                y_pred = X @ w.value
            else:
                y_pred = X_val @ w.value
            if conf.lag > 0:
                price_pred = ((y_pred + 1.0) * y_raw.shift(conf.lag).dropna())
            else:
                price_pred = y_pred
            method = 'cvxpy.%s'%(solver)
            all_stats[method]['coeff_min'].append(coefficients.min())
            all_stats[method]['coeff_sum'].append(coefficients.sum())
            all_stats[method]['mae'].append(mean_absolute_error(price_gt, price_pred))
            all_stats[method]['mape'].append(mean_absolute_percentage_error(price_gt, price_pred))
            all_stats[method]['mse'].append(mean_squared_error(price_gt, price_pred))
            all_stats[method]['r2'].append(r2_score(y if not conf.do_cv else y_val, y_pred))
            print('solver=%s, coeff_min=%f, coeff_sum=%f, mae=%f, mape=%f, mse=%f, r2=%f, date=%s'%(
                                                                        method,
                                                                        all_stats[method]['coeff_min'][-1],
                                                                        all_stats[method]['coeff_sum'][-1],
                                                                        all_stats[method]['mae'][-1],
                                                                        all_stats[method]['mape'][-1],
                                                                        all_stats[method]['mse'][-1],
                                                                        all_stats[method]['r2'][-1],
                                                                        date))

            snp_df = snp_df.merge(coefficients.reset_index().rename(columns={'index': 'Symbol', 0: 'weight_reg_cvxpy_%s'%(solver)}), on='Symbol', how='left')

    snp_dfs.append(snp_df)

snp_dfs = pd.concat(snp_dfs).reset_index(drop = True)

### snp_dfs['lag'] = conf.lag
weight_cols = [c for c in snp_dfs.columns if 'weight_' in c and c not in ['weight_market_cap', 'weight_market_cap_4', 'weight_spy', 'weight_iShares']]
snp_dfs.rename(columns = {c:'%s_l%d'%(c, conf.lag) for c in weight_cols}, inplace = True)
    
outfile = '%s/snp_const_weights_%s_%s_%s_%s_w%d_s%d_%d.pkt'%(conf.outfolder, conf.start_date, conf.end_date, conf.init_approx_col,
                                                             '_'.join(conf.use_methods), conf.use_sum_to_one_constraint, conf.use_scaling_variable,
                                                             conf.lag)
snp_dfs.to_parquet(outfile, index = False)
print('Output in %s'%(outfile))

for method in [m for m in ['ols', 'ridge', 'lasso', 'elasticnet'] if m in conf.use_methods]:
    intercept_outfile = '%s/snp_%s_intercepts_%s_%s_%d.pkt'%(conf.outfolder, method, conf.start_date, conf.end_date, conf.lag)
    intercept_df = pd.DataFrame([all_dates, ols_intercepts[method]]).T
    intercept_df.columns = ['date', '%s_intercept_l%d'%(method, conf.lag)]
    intercept_df.to_parquet(intercept_outfile, index = False)

if ('slsqp' in conf.use_methods or 'l-bfgs-b' in conf.use_methods) and conf.use_scaling_variable:
    scaling_vars_outfile = '%s/snp_scaling_vars_%s_%s_%d.pkt'%(conf.outfolder, conf.start_date, conf.end_date, conf.lag)
    scaling_vars_df = pd.DataFrame([all_dates, scaling_vars]).T
    scaling_vars_df.columns = ['date', 'scaling_var_l%d'%(conf.lag)]
    scaling_vars_df.to_parquet(scaling_vars_outfile, index = False)

for method in all_stats.keys():
    if method == 'slsqp':
        method_str = '%s_w%d_s%d'%(method, conf.use_sum_to_one_constraint, conf.use_scaling_variable)
    elif method == 'l-bfgs-b':
        method_str = '%s_s%d'%(method, conf.use_scaling_variable)
    else:
        method_str = method
    stats_str = ''
    for metric in all_stats[method].keys():
        stats_str = stats_str + '%s=%f, '%(metric, np.mean(all_stats[method][metric]))
    print('mean stats: solver=%s, %sdate=%s'%(method_str, stats_str, date))

if conf.do_corrs:  
    weight_cols = [c for c in snp_dfs.columns if 'weight_' in c]

    if conf.verbose:
        print(snp_dfs.sort_values('market_cap', ascending = False)[['Symbol'] + weight_cols])
        print(snp_dfs.sort_values('market_cap', ascending = False))
    
    pred_weight_cols = [c for c in weight_cols if c != 'weight_spy']    
    if 'weight_spy' in weight_cols:
        combos = [('weight_spy', c) for c in pred_weight_cols]
    else:
        combos = list(combinations(weight_cols, 2))
        
    for weight_combo in combos:
        print('%s - %s = (mean=%f, std=%f, median=%f, max=%f)'%(weight_combo[0], weight_combo[1],
                                                (snp_dfs[weight_combo[0]] - snp_dfs[weight_combo[1]]).abs().mean(),
                                                (snp_dfs[weight_combo[0]] - snp_dfs[weight_combo[1]]).abs().std(),
                                                (snp_dfs[weight_combo[0]] - snp_dfs[weight_combo[1]]).abs().median(),
                                                (snp_dfs[weight_combo[0]] - snp_dfs[weight_combo[1]]).abs().max(),
                                                ))
        
    snp_dfs[weight_cols] = snp_dfs[weight_cols].fillna(0.0)
    if conf.verbose:
        for weight_col in weight_cols:
            print('weight_col=%s, coeff_min=%f, coeff_sum=%f'%(
                                                                        weight_col,
                                                                        snp_dfs.groupby('date')[weight_col].min().mean(),
                                                                        snp_dfs.groupby('date')[weight_col].sum().mean()))
        
    corr_df = snp_dfs[weight_cols].corr()
    print(corr_df)
    if 'weight_spy' in weight_cols:
        print(corr_df.loc['weight_spy', :].sort_values(ascending = False))
    corr_df.to_csv('%s/snp_const_weights_%s_%s_%s_%s_corr.csv'%(conf.outfolder, conf.start_date, conf.end_date, conf.init_approx_col, '_'.join(conf.use_methods)))
