from polygon import RESTClient
from polygon.exceptions import BadResponse
import pandas_market_calendars as mcal
import pandas as pd
import time
import os
from datetime import datetime, timedelta, timezone
import pytz
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
import ast
import time
from tqdm import tqdm
import os
import json

from spx_index_components import SPIndexComposition


class conf:
    api_key = None
    tickers = ['snp'] ### ["AAPL", "MSFT"]
    start_date = "2024-01-31"
    end_date = "2024-01-31"
    data_types = ['aggs'] ### ['quotes', 'trades']
    output_folder = '.'
    max_retries = 5
    base_delay = 1.0
    max_threads = 4
    do_pivot_trade_conditions = False
    etfs = ['SPY']
    day_tail_seconds = None ### 3600 ### Restrict downloads to only this many seconds at the end of the trading day (e.g. 1 hour)
    chunk_size_hours = 0.25
    merge_only = False
    adjusted = False
    use_snp_superset = True

fields = {
    'trades' : ['conditions', 'correction', 'exchange', 'id', 'participant_timestamp', 'price', 'sequence_number', 'sip_timestamp', 'size', 'tape', 'trf_id', 'trf_timestamp'],
    'quotes' : ['ask_exchange', 'ask_price', 'ask_size', 'bid_exchange', 'bid_price', 'bid_size', 'conditions', 'indicators', 'participant_timestamp', 'sequence_number', 'sip_timestamp', 'tape', 'trf_timestamp'],
    'aggs' : ['close', 'high', 'low', 'open', 'otc', 'timestamp', 'transactions', 'volume', 'vwap'],
    'daily_aggs': ['after_hours', 'close', 'from_', 'high', 'low', 'open', 'pre_market', 'status', 'symbol', 'volume', 'otc']
}
   
etf_listing_map = {'SPY': 'ARCX', 'QQQ': 'XNAS', 'IWM': 'ARCX', 'TLT': 'XNAS', 'VTV': 'ARCX', 'IWF': 'ARCX', 'IWO': 'ARCX', 'IWN': 'ARCX', 'DIA': 'ARCX', 'XLF': 'ARCX', 'XLE': 'ARCX', 'XLU': 'ARCX', 'XLV': 'ARCX', 'HYG': 'ARCX', 'LQD': 'ARCX', 'VIXY': 'BATS', 'UUP': 'ARCX', 'GLD': 'ARCX', 'DBC': 'ARCX', 'EEM': 'ARCX', 'FXI': 'ARCX'}
   
parser = argparse.ArgumentParser()
parser.add_argument("--api_key", type=str, default=conf.api_key, help="")
parser.add_argument("--tickers", type=ast.literal_eval, default=conf.tickers, help="")
parser.add_argument("--start_date", type=str, default=conf.start_date, help="")
parser.add_argument("--end_date", type=str, default=conf.end_date, help="")
parser.add_argument("--data_types", type=ast.literal_eval, default=conf.data_types, help="")
parser.add_argument("--output_folder", type=str, default=conf.output_folder, help="")
parser.add_argument("--max_retries", type=int, default=conf.max_retries, help="")
parser.add_argument("--base_delay", type=float, default=conf.base_delay, help="")
parser.add_argument("--max_threads", type=int, default=conf.max_threads, help="")
parser.add_argument("--do_pivot_trade_conditions", type=ast.literal_eval, default=conf.do_pivot_trade_conditions, help="")
parser.add_argument("--etfs", type=ast.literal_eval, default=conf.etfs, help="")
parser.add_argument("--day_tail_seconds", type=ast.literal_eval, default=conf.day_tail_seconds, help="")
parser.add_argument("--chunk_size_hours", type=float, default=conf.chunk_size_hours, help="")
parser.add_argument("--merge_only", type=ast.literal_eval, default=conf.merge_only, help="")
parser.add_argument("--adjusted", type=ast.literal_eval, default=conf.adjusted, help="")
parser.add_argument("--use_snp_superset", type=ast.literal_eval, default=conf.use_snp_superset, help="")
args = parser.parse_args()

for key in [k for k in args.__dict__.keys() if '__' not in k]:
    args_val = getattr(args, key)
    setattr(conf, key, args_val if args_val != 'None' else None)

### Suffix output files with number of minutes we download before close (if we don't download everything):
day_tail_seconds_str = '' if conf.day_tail_seconds is None else '_%.2f'%(conf.day_tail_seconds / 60)

def get_date_range(start, end):
    return [
        (start + timedelta(days=i)).strftime("%Y-%m-%d")
        for i in range((end - start).days + 1)
    ]
    
def get_trading_days(exchange, start, end):
    calendar_name = 'NYSE' if ('XNYS' in exchange or 'ARCX' in exchange) else 'NASDAQ'
    schedule = mcal.get_calendar(calendar_name).schedule(start_date=start, end_date=end)
    return [d.strftime('%Y-%m-%d') for d in schedule.index]

def safe_api_call(api_func, type, *args, retries=conf.max_retries, **kwargs):
    attempt = 0
    while attempt <= retries:
        try:
            ### fields = [attr for attr in dir(row) if not callable(getattr(row, attr)) and not attr.startswith("__")]
            if type == 'daily_aggs':
                reply = api_func(*args, **kwargs)
                rows = [{f: getattr(reply, f) for f in fields[type]}]
            else:
                rows = [{f: getattr(row, f) for f in fields[type]} for row in api_func(*args, **kwargs)]
            return pd.DataFrame(rows)
        except Exception as e:
            if isinstance(e, BadResponse):
                error_data = json.loads(str(e))
                if error_data['status'] == 'NOT_FOUND':
                    ### Some Polygon functions throw a polygon.exceptions.BadResponse with status='NOT_FOUND', others simply return empty objects if there is no data
                    return pd.DataFrame()
            wait_time = conf.base_delay * (2 ** attempt)
###            print('%s (%s, %s)'%(type, pd.to_datetime(start_ts, utc = True), pd.to_datetime(start_ts + step, utc = True)))
            print(f"[Retrying Error: {e}. Waiting {wait_time:.1f}s...")
            print(f"[Retrying Error: {kwargs} {e}. Waiting {wait_time:.1f}s...")
            if type in ['quotes', 'trades']:
                ticker = kwargs['ticker']
                start_ts = pd.to_datetime(kwargs['timestamp_gte'], utc = True)
                end_ts = pd.to_datetime(kwargs['timestamp_lt'], utc = True)
                print(f"[Retrying {type} ({ticker}, {start_ts}, {end_ts})] Error: {e}. Waiting {wait_time:.1f}s...")
            time.sleep(wait_time)
            attempt += 1
    raise Exception(f"Failed after {retries} retries.")

def expand_tickers(tickers_list, etf_list, dt: datetime, spx_components_builder: SPIndexComposition):
    expanded_tickers = []
    for ticker in tickers_list:
        if ticker == 'snp':
            expanded_tickers.extend(spx_components_builder.get_composition(dt.date()))
        elif ticker == 'etfs':
            expanded_tickers.extend(etf_list)
        else:
            expanded_tickers.append(ticker)
    return list(set(expanded_tickers))  # Remove duplicates

def download_day(symbol, type, date):
    print('Downloading %s %s %s..'%(date, type, symbol))
    all_dfs = []
    eastern = pytz.timezone("US/Eastern")
    start_date = eastern.localize(datetime.strptime(date, "%Y-%m-%d")) ### .replace(tzinfo=timezone.utc)
    if conf.day_tail_seconds is None: ### Download the whole day
        end_date = (start_date + timedelta(days=1)) ### .strftime("%Y-%m-%d")
    else: ### Download the last conf.day_tail_seconds seconds before close
        end_date = (start_date + timedelta(hours=16) + timedelta(minutes=5) ) ### end of trading day + a bit extra
        start_date = (end_date - timedelta(seconds=(conf.day_tail_seconds + 300)))
    
    start_date = start_date.astimezone(pytz.utc)
    end_date = end_date.astimezone(pytz.utc)
        
    start_ts = int(start_date.timestamp()) * 1000000000
    end_ts = int(end_date.timestamp()) * 1000000000
    fctn = None
    if type == 'trades':
        fctn = client.list_trades
    elif type == 'quotes':
        fctn = client.list_quotes
    elif type == 'aggs':
        fctn = client.list_aggs
    elif type == 'daily_aggs':
        fctn = client.get_daily_open_close_agg
        
    if type in ['trades', 'quotes']:
        step = int(conf.chunk_size_hours * 3600 * 1000000000) ### 0.25 hours in nanoseconds
        while start_ts < end_ts:
###            print('%s (%s, %s)'%(type, pd.to_datetime(start_ts, utc = True), pd.to_datetime(start_ts + step, utc = True)))
            upper_range_ts = min(start_ts + step, end_ts)
            crt_df = safe_api_call(fctn, type=type, ticker=symbol, timestamp_gte=start_ts, timestamp_lt=upper_range_ts, limit=50000, sort = 'asc', order = 'asc')
            print('%s (%s, %s) returned %d rows'%(type, pd.to_datetime(start_ts, utc = True), pd.to_datetime(upper_range_ts, utc = True), len(crt_df)))
            time.sleep(0.1)
            if len(crt_df) > 0:
                all_dfs.append(crt_df)
            start_ts += step
    elif type == 'aggs':
        crt_df = safe_api_call(fctn, type=type, ticker=symbol, multiplier=1, timespan='second', adjusted=conf.adjusted, from_=date, to=date, limit=50000, sort = 'asc')
        if len(crt_df) > 0:
            all_dfs.append(crt_df)
    elif type == 'daily_aggs':
        crt_df = safe_api_call(fctn, type=type, ticker=symbol, date=date, adjusted=conf.adjusted)
        if len(crt_df) > 0:
            all_dfs.append(crt_df)        
    else:
        assert False
    filename = '%s/%s_%s_%s%s.pkt'%(conf.output_folder, symbol, date, type, day_tail_seconds_str)
    if len(all_dfs) > 0:
###        print('Writing %s..'%(filename))
        pd.concat(all_dfs).sort_values('sip_timestamp' if type in ['trades', 'quotes'] else ('from_' if type == 'daily_aggs' else 'timestamp'), ascending = True).reset_index(drop=True).to_parquet(filename, index = False)
    else:
###        print('No %s data found for %s on %s..'%(type, symbol, date))
        pass
        
    return '%s %s %s'%(date, type, symbol)

start_time = time.time()

os.makedirs(conf.output_folder, exist_ok=True)
spx_components_builder = SPIndexComposition()
ticker_str = '_'.join(conf.tickers)

date_range = get_trading_days('NASDAQ', conf.start_date, conf.end_date)
if conf.use_snp_superset:
    all_stocks = []
    for date in date_range:
        all_stocks = all_stocks + spx_components_builder.get_composition(datetime.strptime(date, "%Y-%m-%d").date())
    all_stocks = list(set(all_stocks))

if not conf.merge_only:
    client = RESTClient(conf.api_key)
    done_tasks = [(symbol, type, date) for date in date_range
                  for symbol in (all_stocks if conf.use_snp_superset else expand_tickers(conf.tickers, conf.etfs, datetime.strptime(date, "%Y-%m-%d"), spx_components_builder))
                  for type in conf.data_types
                  if os.path.exists('%s/%s_%s_%s%s.pkt'%(conf.output_folder, symbol, date, type, day_tail_seconds_str))]
    print('Skipping %d done tasks'%(len(done_tasks)))
    tasks = [(symbol, type, date) for date in date_range
             for symbol in (all_stocks if conf.use_snp_superset else expand_tickers(conf.tickers, conf.etfs, datetime.strptime(date, "%Y-%m-%d"), spx_components_builder))
             for type in conf.data_types
             if not os.path.exists('%s/%s_%s_%s%s.pkt' % (conf.output_folder, symbol, date, type, day_tail_seconds_str))]

    with ThreadPoolExecutor(max_workers=conf.max_threads) as executor:
        futures = [executor.submit(download_day, symbol, type, date) for symbol, type, date in tasks]
        for future in as_completed(futures):
            print(f"✔️ Finished: {future.result()}")

for type in conf.data_types:
    for date in date_range:
        dfs = []
        for symbol in (all_stocks if conf.use_snp_superset else expand_tickers(conf.tickers, conf.etfs, datetime.strptime(date, "%Y-%m-%d"), spx_components_builder)):
            fname = '%s/%s_%s_%s%s.pkt'%(conf.output_folder, symbol, date, type, day_tail_seconds_str)
            if os.path.exists(fname):
                df = pd.read_parquet(fname)
                df['ticker'] = symbol
                dfs.append(df)
            else:
                print('Warn: No %s data for %s on %s'%(type, symbol, date))
        filename = '%s/%s_%s_%s%s.pkt'%(conf.output_folder, ticker_str, type, date, day_tail_seconds_str)
        if len(dfs) > 0:
            dfs = pd.concat(dfs).reset_index(drop = True)
            dfs.sort_values('sip_timestamp' if type in ['trades', 'quotes'] else ('from_' if type == 'daily_aggs' else 'timestamp'), ascending = True, inplace = True)
            ### Add 'trade conditions' column:
            if conf.do_pivot_trade_conditions and type in ['trades', 'quotes']:
                ### unique_conditions = list(range(0, 61))
                unique_conditions = sorted(set(int(num) for sublist in dfs['conditions'].dropna() for num in sublist))
                for num in unique_conditions:
                    col_name = '%s_condition_%d'%('trade' if type == 'trades' else 'quote', num)
                    dfs[col_name] = dfs['conditions'].apply(lambda x: num in x if isinstance(x, list) else False)
            if conf.do_pivot_trade_conditions and type == 'quotes':
                unique_indicators = sorted(set(int(num) for sublist in dfs['indicators'].dropna() for num in sublist))
                for num in unique_indicators:
                    col_name = 'quote_indicator_%d'%(num)
                    dfs[col_name] = dfs['indicators'].apply(lambda x: num in x if isinstance(x, list) else False)
            print('Writing %s..'%(filename))
            ts_field = 'sip_timestamp' if type in ['trades', 'quotes'] else ('from_' if type == 'daily_aggs' else 'timestamp')
            dfs[[ts_field, 'ticker'] + [c for c in dfs.columns if c not in [ts_field, 'ticker']]].to_parquet(filename, index = False)
        else:
            print('Warn: No %s data on %s'%(type, date))
            
        ### Cleanup:
        for symbol in (all_stocks if conf.use_snp_superset else expand_tickers(conf.tickers, conf.etfs, datetime.strptime(date, "%Y-%m-%d"), spx_components_builder)):
            fname = '%s/%s_%s_%s%s.pkt'%(conf.output_folder, symbol, date, type, day_tail_seconds_str)
            if os.path.exists(fname):
                os.remove(fname)
            
print('Execution took %.2f minutes'%((time.time() - start_time) / 60))
            


