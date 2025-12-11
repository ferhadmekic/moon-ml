import pandas as pd
import numpy as np
from polygon import RESTClient
### from databento import Reference
from sklearn.linear_model import LinearRegression
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler
import cvxpy as cp
import quadprog
from cvxopt import matrix, solvers
from qpsolvers import solve_qp
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from datetime import datetime, timedelta, timezone
import pandas_market_calendars as mcal
from itertools import combinations
import argparse
import ast
import os
from tqdm import tqdm
import glob

class conf:
    get_listing_exchange = True
    date = '2025-05-19'
    outfolder = 'snp_weights'
    lag = 600 ### 1630 ### 2920 ### regress returns on so many seconds
    init_approx_col = 'weight_spy' ### 'weight_iShares' ### 'weight_market_cap' ### 'weight_reg_ols'
    api_key = None
    
parser = argparse.ArgumentParser()
parser.add_argument("--get_listing_exchange", type=ast.literal_eval, default=conf.get_listing_exchange, help="")
parser.add_argument("--date", type=str, default=conf.date, help="")
parser.add_argument("--outfolder", type=str, default=conf.outfolder, help="")
parser.add_argument("--lag", type=int, default=conf.lag, help="")
parser.add_argument("--init_approx_col", type=str, default=conf.init_approx_col, help="")
parser.add_argument("--api_key", type=str, default=conf.api_key, help="")
args = parser.parse_args()

for key in [k for k in args.__dict__.keys() if '__' not in k]:
    args_val = getattr(args, key)
    setattr(conf, key, args_val if args_val != 'None' else None)


def get_trading_days(exchange, start, end):
    calendar_name = 'NYSE' if ('XNYS' in exchange or 'ARCX' in exchange) else 'NASDAQ'
    schedule = mcal.get_calendar(calendar_name).schedule(start_date=start, end_date=end)
    return [d.strftime('%Y-%m-%d') for d in schedule.index]

os.makedirs(conf.outfolder, exist_ok=True)

client = RESTClient(conf.api_key)

date = conf.date

### snp_df = pd.read_csv('snp_constituents.csv')
snp_df = pd.read_html("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies")[0]
snp_df['Date added'] = pd.to_datetime(snp_df['Date added'])
snp_tickers = snp_df['Symbol'].to_list() ### .sort_values('Date added')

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

snp_df['market_cap_4'] = [ticker_details[ticker].market_cap for t in snp_tickers]

### Polygon seems to use the closing price of 4 trading days ago, multiplied by weighted_shares_outstanding to compute today's market_cap
### (so basically market cap data is 4 trading days old).
### we compute market caps based on the last trading day, to use more recent data:

print('Computing weights based on market caps computed as Polygon weighted_shares_outstanding * last trading day\'s closing price..')

trading_days = get_trading_days('NASDAQ', '2019-12-10', date)
### Use closing price from previous trading day:
date_price_1 = trading_days[trading_days.index(date) - 1]
market_caps = []
for ticker in tqdm(snp_df['Symbol']):
    yprice = client.get_daily_open_close_agg(ticker, date=date_price_1)
    details = ticker_details[ticker] ### client.get_ticker_details(ticker, date=date)
    market_caps.append(yprice.close * details.weighted_shares_outstanding)
snp_df['market_cap'] = market_caps
snp_df['weight_market_cap'] = snp_df['market_cap'] / snp_df['market_cap'].sum()

print('Computing weights based on SPY (current day)..')

spy_html_url = 'https://www.schwab.wallst.com/schwab/Prospect/research/etfs/schwabETF/index.asp?type=holdings&symbol=SPY'
spy_weights_top = pd.read_html(spy_html_url)
print('date=%s, spy_date=%s'%(date, spy_weights_top[0].tail(1)['Last Price'].values[0]))
### spy_date_top =  pd.to_datetime(spy_weights_top[0].tail(1)['Last Price'].values[0].replace('As of close\xa0', ''))
spy_weights_top = spy_weights_top[1]

spy_excel_url = 'https://www.ssga.com/us/en/individual/library-content/products/fund-data/etfs/us/holdings-daily-us-en-spy.xlsx'
spy_weights_all = pd.read_excel(spy_excel_url, skiprows=4)
spy_weights_all = spy_weights_all.iloc[:spy_weights_all[spy_weights_all['Ticker'].isna()].index[0]]
### This is how much SPY holds in USD:
spy_dollar_weight = float(spy_weights_all.loc[spy_weights_all['Ticker'] == '-', 'Weight'].values[0])
spy_dollar_amount = float(spy_weights_all.loc[spy_weights_all['Ticker'] == '-', 'Shares Held'].values[0])
spy_weights_all = spy_weights_all[spy_weights_all['Ticker'] != '-'].reset_index(drop = True)
spy_weights_all['weight_spy'] = spy_weights_all['Weight'] / spy_weights_all['Weight'].sum()
### Reweight excluding dollars:
spy_weights_dict = spy_weights_all[['Ticker', 'Weight']].set_index('Ticker').to_dict()
spy_date_all = pd.read_excel(spy_excel_url, nrows=2)
spy_date_all = pd.to_datetime(spy_date_all.loc[1, spy_date_all.columns[1]].replace('As of ', ''))
snp_df = snp_df.merge(spy_weights_all[['Ticker', 'weight_spy']].rename(columns={'Ticker': 'Symbol'}), on='Symbol', how='left')

print('Computing weights based on iShares (current day)..')

ishares_csv_url = 'https://www.ishares.com/us/products/239726/ishares-core-sp-500-etf/1467271812596.ajax?fileType=csv&fileName=IVV_holdings&dataType=fund'
df_ishares = pd.read_csv(ishares_csv_url, skiprows=9)
ishares_date = pd.read_csv(ishares_csv_url, nrows=1, skiprows=1).columns[1]
df_ishares = df_ishares[df_ishares['Asset Class'] == 'Equity'].reset_index(drop = True)
df_ishares['weight_iShares'] = df_ishares['Weight (%)'] / df_ishares['Weight (%)'].sum()
ishares_weights_dict = df_ishares[['Ticker', 'weight_iShares']].set_index('Ticker').to_dict()
snp_df = snp_df.merge(df_ishares[['Ticker', 'weight_iShares']].rename(columns={'Ticker': 'Symbol'}), on='Symbol', how='left')
print('date=%s, iShares_date=%s'%(date, ishares_date))

top200_mcap = snp_df.sort_values('weight_market_cap', ascending = False).head(200)['Symbol'].to_list()
top200_spy = snp_df.sort_values('weight_spy', ascending = False).head(200)['Symbol'].to_list()

weights_dict = snp_df[['Symbol', 'weight_market_cap']].set_index('Symbol').to_dict()

print('Computing weights based on regression of SPX prices on component stock prices..')

df_snp = pd.read_parquet(glob.glob('snp_aggs_%s*'%(date))[0])
df_spx = pd.read_parquet(glob.glob('I:SPX_aggs_%s*'%(date))[0])
df_snp['timestamp'] = pd.to_datetime(df_snp['timestamp'] * 1000000, utc = True)
df_spx['timestamp'] = pd.to_datetime(df_spx['timestamp'] * 1000000, utc = True)

df_snp = df_snp[(df_snp['timestamp'] >= df_spx['timestamp'].min()) & (df_snp['timestamp'] <= pd.to_datetime('%s 19:50:00+00:00'%(date)))]
df_spx = df_spx[df_spx['timestamp'] <= pd.to_datetime('%s 19:50:00+00:00'%(date))]
df_snp_p = df_snp.pivot_table(index='timestamp', columns='ticker', values='close', aggfunc='first').fillna(0.0).reset_index()
df_snp_p = df_snp_p.merge(df_spx[['timestamp', 'close']], on = 'timestamp', how = 'left').rename(columns={'close': 'SPX'})
df_snp_p.dropna(subset=['SPX'], inplace = True)
df_snp_p.set_index('timestamp', inplace = True)
### For many stocks, trades are missing for some (many) seconds: forward fill them and drop rows for which we do not have data
df_snp_p = df_snp_p.replace(0.0, np.nan).ffill().dropna()

### OLS:
print('Doing OLS...')

snp_cols = [c for c in df_snp_p.columns if c != 'SPX']

missing_cols = [c for c in snp_cols if c not in snp_df['Symbol'].to_list()]
if len(missing_cols) > 0:
    print('Warn: Missing symbols in snp_df: ', missing_cols)
    snp_cols = [c for c in snp_cols if c not in missing_cols]

X = df_snp_p[snp_cols]
y = df_snp_p['SPX']

### Regress returns rather than raw prices for better numerical stability
X = X.pct_change(conf.lag).dropna()
y = y.pct_change(conf.lag).dropna()

model = LinearRegression()
_ = model.fit(X, y)
coefficients = pd.Series(model.coef_, index=snp_cols)
y_pred = model.predict(X)
print('solver=OLS, coeff_min=%f, coeff_sum=%f, mae=%f, mse=%f, r2=%f'%(coefficients.min(),
                                                           coefficients.sum(),
                                                           mean_absolute_error(y, y_pred),
                                                           mean_squared_error(y, y_pred),
                                                           r2_score(y, y_pred)))
### coefficients = coefficients.clip(lower = 0.0)
### coefficients = coefficients / coefficients.sum()
print(coefficients.sort_values(ascending = False))

top200_reg = list(coefficients.sort_values(ascending = False).head(200).index)

snp_df = snp_df.merge(coefficients.reset_index().rename(columns={'index': 'Symbol', 0: 'weight_reg_ols'}), on='Symbol', how='left')

### OLS initial guess + SLSQP / trust-constr / L-BFGS-B:
n_features = X.shape[1]
# Initial guess:
### x0 = np.ones(n_features) / n_features
x0 = np.array([float(snp_df.loc[snp_df['Symbol'] == t, conf.init_approx_col].values[0]) for t in snp_cols])

def objective(w):
    return np.sum((X @ w - y) ** 2)

def hess(w):
    return np.zeros((len(w), len(w)))

constraints = {'type': 'eq', 'fun': lambda w: np.sum(w) - 1}
bounds = [(0, None) for _ in range(n_features)]
for method in ['slsqp', 'l-bfgs-b']: ### 'trust-constr'
    print('Doing %s...'%(method))
    if method != 'trust-constr':
        result = minimize(objective, x0, method=method, bounds=bounds, constraints=constraints)
    else:
        result = minimize(objective, x0, method=method, bounds=bounds, constraints=constraints, hess=hess)
    print(method, result)
    coefficients = pd.Series(result.x, index=snp_cols)
###    coefficients = coefficients / coefficients.sum()
    print(coefficients.sort_values(ascending = False))
    y_pred = X @ result.x
    print('solver=%s, coeff_min=%f, coeff_sum=%f, mae=%f, mse=%f, r2=%f'%(
                                                            method,
                                                            coefficients.min(),
                                                           coefficients.sum(),
                                                           mean_absolute_error(y, y_pred),
                                                           mean_squared_error(y, y_pred),
                                                           r2_score(y, y_pred)))
    snp_df = snp_df.merge(coefficients.reset_index().rename(columns={'index': 'Symbol', 0: 'weight_reg_%s'%(method)}), on='Symbol', how='left')


print('Doing quadprog...')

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

# Solve
res = quadprog.solve_qp(Q, -c, C, b, meq = 1)
coefficients = pd.Series(res[0], index=snp_cols)
print(coefficients.sort_values(ascending = False))
y_pred = X @ res[0]
print('solver=quadprog, coeff_min=%f, coeff_sum=%f, mae=%f, mse=%f, r2=%f'%(
                                                            coefficients.min(),
                                                           coefficients.sum(),
                                                           mean_absolute_error(y, y_pred),
                                                           mean_squared_error(y, y_pred),
                                                           r2_score(y, y_pred)))
snp_df = snp_df.merge(coefficients.reset_index().rename(columns={'index': 'Symbol', 0: 'weight_reg_quadprog'}), on='Symbol', how='left')

print('Doing cvxopt...')
sol = solvers.qp(matrix(Q), matrix(-c), matrix(-G), matrix(h), matrix(Aeq), matrix([1.0]))
print(sol)
weights = np.array(sol['x']).ravel()
coefficients = pd.Series(weights, index=snp_cols)
print(coefficients.sort_values(ascending = False))
y_pred = X @ weights
print('solver=cvxopt, coeff_min=%f, coeff_sum=%f, mae=%f, mse=%f, r2=%f'%(
                                                            coefficients.min(),
                                                           coefficients.sum(),
                                                           mean_absolute_error(y, y_pred),
                                                           mean_squared_error(y, y_pred),
                                                           r2_score(y, y_pred)))
snp_df = snp_df.merge(coefficients.reset_index().rename(columns={'index': 'Symbol', 0: 'weight_reg_cvxopt'}), on='Symbol', how='left')

print('Doing qpsolvers...')

# qpsolvers uses same QP form: min 1/2 x^T Q x + c^T x
# Constraints: Gx <= h and Ax = b

for solver in ['osqp', 'cvxopt', 'quadprog']: ### 'qpOASES'
    weights = solve_qp(Q, c, -G, h, Aeq, beq, solver=solver)  # or "cvxopt", "quadprog", "qpOASES"
    coefficients = pd.Series(weights, index=snp_cols)
    print(coefficients.sort_values(ascending = False))
    y_pred = X @ weights
    print('solver=%s, coeff_min=%f, coeff_sum=%f, mae=%f, mse=%f, r2=%f'%(
                                                            solver,
                                                            coefficients.min(),
                                                           coefficients.sum(),
                                                           mean_absolute_error(y, y_pred),
                                                           mean_squared_error(y, y_pred),
                                                           r2_score(y, y_pred)))
    snp_df = snp_df.merge(coefficients.reset_index().rename(columns={'index': 'Symbol', 0: 'weight_reg_qpsolvers_%s'%(solver)}), on='Symbol', how='left')

### cvxpy:
print('Doing cvxpy...')
w = cp.Variable(X.shape[1])
objective = cp.Minimize(cp.sum_squares(X.values @ w - y.values))
constraints = [w >= 0, cp.sum(w) == 1]
problem = cp.Problem(objective, constraints)
solvers = {'scs': cp.SCS, 'osqp': cp.OSQP}
for solver in solvers:
    problem.solve(solver = solvers[solver])
    coefficients = pd.Series(w.value, index=snp_cols)
    print(coefficients.sort_values(ascending = False))
    y_pred = X @ w.value
    print('solver=%s, coeff_min=%f, coeff_sum=%f, mae=%f, mse=%f, r2=%f'%(
                                                            solver,
                                                            coefficients.min(),
                                                           coefficients.sum(),
                                                           mean_absolute_error(y, y_pred),
                                                           mean_squared_error(y, y_pred),
                                                           r2_score(y, y_pred)))
###    coefficients = coefficients / coefficients.sum()
    snp_df = snp_df.merge(coefficients.reset_index().rename(columns={'index': 'Symbol', 0: 'weight_reg_cvxpy_%s'%(solver)}), on='Symbol', how='left')

outfile = '%s/snp_const_weights_%s_%s.csv'%(conf.outfolder, date, conf.init_approx_col)
snp_df.to_csv(outfile, index = False)
print('Output in %s'%(outfile))

weight_cols = [c for c in snp_df.columns if 'weight' in c]

for weight_combo in list(combinations(weight_cols, 2)):
    print('%s - %s = (mean=%f, std=%f, median=%f, max=%f)'%(weight_combo[0], weight_combo[1],
                                        (snp_df[weight_combo[0]] - snp_df[weight_combo[1]]).abs().mean(),
                                        (snp_df[weight_combo[0]] - snp_df[weight_combo[1]]).abs().std(),
                                        (snp_df[weight_combo[0]] - snp_df[weight_combo[1]]).abs().median(),
                                        (snp_df[weight_combo[0]] - snp_df[weight_combo[1]]).abs().max(),
                                        ))

assert X.columns.to_list() == snp_cols
### snp_df.dropna(subset=weight_cols, inplace = True)
### snp_cols = [c for c in snp_cols if c in snp_df['Symbol'].to_list()]
snp_df[weight_cols] = snp_df[weight_cols].fillna(0.0)
for weight_col in weight_cols:
    coefficients = snp_df.set_index('Symbol').loc[snp_cols, weight_col]
    y_pred = X.values @ coefficients.values
    print('weight_col=%s, coeff_min=%f, coeff_sum=%f, mae=%f, mse=%f, r2=%f'%(
                                                            weight_col,
                                                            coefficients.min(),
                                                            coefficients.sum(),
                                                            mean_absolute_error(y, y_pred),
                                                            mean_squared_error(y, y_pred),
                                                            r2_score(y, y_pred)))

corr_df = snp_df[weight_cols].corr()
print(corr_df)
print(corr_df.loc['weight_spy', :].sort_values(ascending = False))
corr_df.to_csv('%s/snp_const_weights_%s_%s_corr.csv'%(conf.outfolder, date, conf.init_approx_col))
print(snp_df.sort_values('market_cap', ascending = False)[['Symbol'] + weight_cols])
print(snp_df.sort_values('market_cap', ascending = False))
