import pandas as pd
import numpy as np
import glob

dfs = []
for f in sorted(glob.glob('polygon_historical_daily_aggs_snp_adj0/*')):
    dfs.append(pd.read_parquet(f))
dfs = pd.concat(dfs).rename(columns = {'from_': 'date'}).reset_index(drop = True)
dfs['date'] = pd.to_datetime(dfs['date']).dt.date
dfs.to_parquet('daily_closing_aggregates.pkt', index = False)