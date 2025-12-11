import operator
import pathlib
import time
import databento as db
import pandas as pd
import pandas_market_calendars as mcal
from datetime import datetime, timedelta, timezone
from spx_index_components import SPIndexComposition
import os
import pytz
import argparse
import ast

class conf:
    start_date = '2025-06-24' ### '2023-02-14' ### '2023-06-01' ### '2025-04-10'
    end_date = '2025-08-05' ### '2023-08-31' ### '2025-04-10'
    schema = 'imbalance'
    outdir = 'bak_imbalances5' ### 'imbalance_diffs2'
    download_diff = False ### True
    static_tickers = None
    exchanges = ['XNAS.ITCH', 'XNYS.PILLAR']

def get_trading_days(exchange, start, end):
    calendar_name = 'NYSE' if ('XNYS' in exchange or 'ARCX' in exchange) else 'NASDAQ'
    schedule = mcal.get_calendar(calendar_name).schedule(start_date=start, end_date=end)
    return [d.strftime('%Y-%m-%d') for d in schedule.index]

parser = argparse.ArgumentParser()
parser.add_argument("--start_date", type=str, default=conf.start_date, help="")
parser.add_argument("--end_date", type=str, default=conf.end_date, help="")
parser.add_argument("--schema", type=str, default=conf.schema, help="")
parser.add_argument("--outdir", type=str, default=conf.outdir, help="")
parser.add_argument("--download_diff", type=ast.literal_eval, default=conf.download_diff, help="")
parser.add_argument("--static_tickers", type=ast.literal_eval, default=conf.static_tickers, help="")
parser.add_argument("--exchanges", type=ast.literal_eval, default=conf.exchanges, help="")
args = parser.parse_args()

for key in [k for k in args.__dict__.keys() if '__' not in k]:
    args_val = getattr(args, key)
    setattr(conf, key, args_val if args_val != 'None' else None)

datasets_imbalance = conf.exchanges ### ['XNAS.ITCH', 'XNYS.PILLAR'] ### ['XNAS.ITCH', 'XNYS.PILLAR', 'ARCX.PILLAR']

spx_components_builder = SPIndexComposition()

if conf.download_diff:
    snp_df = pd.read_csv('snp_constituents.csv')
    snp_df['Date added'] = pd.to_datetime(snp_df['Date added'])
    snp_tickers = snp_df.sort_values('Date added')['Symbol'].to_list()

client = db.Historical("db-WGYMCUmpPPvR9KseFybv6CUafyncp")

eastern = pytz.timezone("US/Eastern")

trading_days = get_trading_days(datasets_imbalance[0], conf.start_date, conf.end_date)
for i in range(1, len(datasets_imbalance)):
    trading_days_ = get_trading_days(datasets_imbalance[i], conf.start_date, conf.end_date)
    assert trading_days == trading_days_

print('We have %d trading days.'%(len(trading_days)))

os.makedirs(conf.outdir, exist_ok=True)

for day in trading_days:
    start_time = eastern.localize(datetime.strptime(day, "%Y-%m-%d"))
    
    end_time = (start_time + timedelta(hours=16) + timedelta(minutes=10) ) ### end of trading day + a bit extra
    start_time = (start_time + timedelta(hours=15) + timedelta(minutes=45) )
    
    start_time = start_time.astimezone(pytz.utc)
    end_time = end_time.astimezone(pytz.utc)
    
    if conf.static_tickers is not None:
        assert len(conf.static_tickers) > 0
        snp_tickers_to_download = conf.static_tickers
    else:
        if conf.download_diff:
            snp_comp = spx_components_builder.get_composition(pd.to_datetime(day).date())
            snp_tickers_to_download = [c for c in snp_comp if c not in snp_tickers]
        else:
            snp_tickers_to_download = spx_components_builder.get_composition(pd.to_datetime(day).date())
        
    if len(snp_tickers_to_download) == 0:
        print('We have %d tickers to download on %s, skipping'%((len(snp_tickers_to_download), day)))
        continue

###    start_time='%sT19:45:00'%(day) ### "2020-01-01T00:00:00+00:00"
###    end_time='%sT20:10:00'%(day) ### "2025-04-22T12:10:00"
    
    job_ids = {}
  
    for d in datasets_imbalance:
        try:
            new_job = client.batch.submit_job(
                dataset=d,
                start=start_time,
                end=end_time,
                symbols=snp_tickers_to_download,
                schema=conf.schema,
                encoding='dbn',
                split_duration='none', ### "day",
        ###        stype_in="parent",
            )
            job_ids[new_job["id"]] = d
        except Exception as e:
###            pass
            print(d, e)   
            
    print('We have %d tickers to download on %s (%d jobs)..'%((len(snp_tickers_to_download), day, len(job_ids))))
    
    time.sleep(3.0)
    
    while True:
        try:
            done_jobs = client.batch.list_jobs(states=["done"])
        except Exception as e:
            time.sleep(1.0)
            continue
        done_jobs = [j for j in done_jobs if j['id'] in job_ids]
        if len(done_jobs) == len(job_ids):
            break  # Exit the loop to continue
        print('Waiting for jobs..')
        time.sleep(1.0)
    
    for job in done_jobs:
        attempt = 0
        while attempt < 10:
            try:
                downloaded_files = client.batch.download(
                    job_id=job['id'],
                    output_dir=pathlib.Path.cwd(),
                )
                
                for file in sorted(downloaded_files):
                    if file.name.endswith(".dbn.zst"):
                        data = db.DBNStore.from_file(file)
                        df = data.to_df()
                        filename=('%s/%s_snp_%s_%s_%s%s.pkt'%(conf.outdir, conf.schema, job['dataset'],
                                                              job['start'].replace('.000000000Z', '+00:00'),
                                                              job['end'].replace('.000000000Z', '+00:00'),
                                                              '' if not conf.download_diff else '_diff')).replace(' ', 'T')
                        print(f"{file.name} / {filename} contains {len(df):,d} records")
                        df.to_parquet(filename, index = False)
                break
            except Exception as e:
                attempt += 1
                print(f"[Retrying Error: {e}. Waiting {(2.0 ** attempt):.1f}s...")
                time.sleep(2.0 ** attempt)

        
