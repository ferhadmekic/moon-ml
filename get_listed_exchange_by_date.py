import pandas as pd
from spx_index_components import SPIndexComposition
from polygon import RESTClient
import pandas_market_calendars as mcal
from tqdm import tqdm
import argparse
import ast

class conf:
    api_key = None
    tickers = None
    start_date = '2023-03-01' ### '2023-01-02' ### '2025-06-21' ### '2024-01-02'
    end_date = '2023-12-31' ### '2025-08-05' ### '2025-06-23'
    etfs = ['SPY', 'QQQ', 'IWM', 'TLT', 'VTV', 'IWF', 'IWO', 'IWN', 'DIA', 'XLF', 'XLE', 'XLU', 'XLV', 'HYG', 'LQD', 'VIXY', 'UUP', 'GLD', 'DBC', 'EEM', 'FXI']
    
parser = argparse.ArgumentParser()
parser.add_argument("--api_key", type=str, default=conf.api_key, help="")
parser.add_argument("--tickers", type=ast.literal_eval, default=conf.tickers, help="")
parser.add_argument("--start_date", type=str, default=conf.start_date, help="")
parser.add_argument("--end_date", type=str, default=conf.end_date, help="")
parser.add_argument("--etfs", type=ast.literal_eval, default=conf.etfs, help="")
args = parser.parse_args()

for key in [k for k in args.__dict__.keys() if '__' not in k]:
    args_val = getattr(args, key)
    setattr(conf, key, args_val if args_val != 'None' else None)

def get_trading_days(exchange, start, end):
    calendar_name = 'NYSE' if ('XNYS' in exchange or 'ARCX' in exchange) else 'NASDAQ'
    schedule = mcal.get_calendar(calendar_name).schedule(start_date=start, end_date=end)
    return [d.strftime('%Y-%m-%d') for d in schedule.index]

def get_snp_listing_exchange(spx_components_builder, client, date):
    snp_tickers = []
    non_etf_tickers = []
    if conf.tickers is not None:
        non_etf_tickers = [c for c in conf.tickers if c not in conf.etfs]
    if conf.tickers is  None or len(non_etf_tickers) > 0:
        snp_tickers = spx_components_builder.get_composition(pd.to_datetime(date).date())
    snp_tickers.append('SPY')
    listing_exchanges = []
    for ticker in tqdm(snp_tickers): ### etfs
        try:
            ticker_details = client.get_ticker_details(ticker, date=date)
            listing_exchanges.append(ticker_details.primary_exchange)
        except Exception as e:
            print(f"Error fetching {ticker}: {e}")
            listing_exchanges.append('Unknown')
    snp_df = pd.DataFrame({'Symbol': snp_tickers, 'listed': listing_exchanges})
    return snp_df

spx_components_builder = SPIndexComposition()
client = RESTClient(conf.api_key)

date_range = get_trading_days('NASDAQ', conf.start_date, conf.end_date)

listed_by_date_dfs = []
for date in date_range:
    print('Doing %s...'%(date))
    listed_by_date_df = get_snp_listing_exchange(spx_components_builder, client, date)
    listed_by_date_df['date'] = pd.to_datetime(date)
    listed_by_date_dfs.append(listed_by_date_df)
listed_by_date_dfs = pd.concat(listed_by_date_dfs).reset_index(drop = True)

listed_by_date_dfs.to_csv('listed_by_date_df.csv', index = False)
