import pandas as pd
import numpy as np
import databento as db
import pickle
import pandas_market_calendars as mcal
from datetime import datetime, timedelta, timezone
from spx_index_components import SPIndexComposition
import pytz
import argparse
import ast
from tqdm import tqdm

class conf:
    start_date = '2025-04-10'
    end_date = '2025-04-10'

parser = argparse.ArgumentParser()
parser.add_argument("--start_date", type=str, default=conf.start_date, help="")
parser.add_argument("--end_date", type=str, default=conf.end_date, help="")
args = parser.parse_args()

for key in [k for k in args.__dict__.keys() if '__' not in k]:
    args_val = getattr(args, key)
    setattr(conf, key, args_val if args_val != 'None' else None)
    
def get_trading_days(exchange, start, end):
    calendar_name = 'NYSE' if ('XNYS' in exchange or 'ARCX' in exchange) else 'NASDAQ'
    schedule = mcal.get_calendar(calendar_name).schedule(start_date=start, end_date=end)
    return [d.strftime('%Y-%m-%d') for d in schedule.index]

client = db.Historical('db-WGYMCUmpPPvR9KseFybv6CUafyncp')

datasets = ['GLBX.MDP3', 'XNAS.ITCH', 'XBOS.ITCH', 'XPSX.ITCH', 'BATS.PITCH', 'BATY.PITCH', 'EDGA.PITCH', 'EDGX.PITCH', 'XNYS.PILLAR', 'XCIS.PILLAR', 'XASE.PILLAR', 'XCHI.PILLAR', 'XCIS.BBO', 'XCIS.TRADES', 'MEMX.MEMOIR', 'EPRL.DOM', 'FINN.NLS', 'FINY.TRADES', 'OPRA.PILLAR', 'DBEQ.BASIC', 'ARCX.PILLAR', 'IEXG.TOPS', 'EQUS.PLUS', 'XNYS.BBO', 'XNYS.TRADES', 'XNAS.QBBO', 'XNAS.NLS', 'IFEU.IMPACT', 'NDEX.IMPACT', 'EQUS.ALL', 'XNAS.BASIC', 'EQUS.SUMMARY', 'XCIS.TRADESBBO', 'XNYS.TRADESBBO', 'EQUS.MINI', 'IFUS.IMPACT', 'IFLL.IMPACT', 'XEUR.EOBI', 'XEER.EOBI']

spx_components_builder = SPIndexComposition()

snp_tickers_to_download = spx_components_builder.get_composition(pd.to_datetime(conf.end_date).date())

start_date='%sT19:45:00'%(conf.start_date) ### "2020-01-01T00:00:00+00:00"
end_date='%sT20:10:00'%(conf.end_date) ### "2025-04-22T12:10:00"

### datasets_imbalance = []
### for d in datasets:
###    schemas = client.metadata.list_schemas(dataset=d)
###    if 'imbalance' in schemas:
###        datasets_imbalance.append(d)

datasets_imbalance = ['XNAS.ITCH', 'XNYS.PILLAR'] ### ['XNAS.ITCH', 'XNYS.PILLAR', 'ARCX.PILLAR']


eastern = pytz.timezone("US/Eastern")
start_date = eastern.localize(datetime.strptime(conf.start_date, "%Y-%m-%d")) ### .replace(tzinfo=timezone.utc)
end_date = eastern.localize(datetime.strptime(conf.end_date, "%Y-%m-%d"))

start_date = start_date.astimezone(pytz.utc)
end_date = end_date.astimezone(pytz.utc)

for d in datasets_imbalance:
    costs = {}
    try:
        cost = client.metadata.get_cost(d, symbols=snp_tickers_to_download, schema="imbalance", start=start_date, end=end_date, mode='live')
        print(d, cost)
        if cost > 0:
            costs[d] = cost
    except Exception as e:
        pass
    ###        print(d, e)
    
print('Total cost: start_date=%s, end_date=%s, datasets=%s, no_datasets=%d'%(str(start_date), str(end_date), str(costs), len(costs)))

trading_days = get_trading_days(datasets_imbalance[0], conf.start_date, conf.end_date)
for i in range(1, len(datasets_imbalance)):
    trading_days_ = get_trading_days(datasets_imbalance[i], conf.start_date, conf.end_date)
    assert trading_days == trading_days_

for crt_date in trading_days:
    start_date = eastern.localize(datetime.strptime(crt_date, "%Y-%m-%d")) ### .replace(tzinfo=timezone.utc)
    end_date = (start_date + timedelta(hours=16) + timedelta(minutes=5) ) ### end of trading day + a bit extra
    start_date = (end_date - timedelta(seconds=(3600 + 300)))
    
    start_date = start_date.astimezone(pytz.utc)
    end_date = end_date.astimezone(pytz.utc)
    
    snp_tickers_to_download = spx_components_builder.get_composition(pd.to_datetime(crt_date).date())

    costs = {}
    for d in datasets_imbalance:
        try:
            cost = client.metadata.get_cost(d, symbols=snp_tickers_to_download, schema="imbalance", start=start_date, end=end_date, mode='live')
            if cost > 0:
    ###            print(d, cost)
                costs[d] = cost
        except Exception as e:
            pass
    ###        print(d, e)
    
    print('date=%s, datasets=%s, no_datasets=%d'%(str(crt_date), str(costs), len(costs)))

