import pandas as pd
import numpy as np
import glob
from tqdm import tqdm

all_files = sorted(glob.glob('polygon_historical_data_snp_1hr_f2_1s_agf_5/*')) ### polygon_historical_data_snp_1hr_f_1s_4

dfs = []

for (idx, f) in tqdm(enumerate(all_files)):
    df = pd.read_parquet(f, columns = ['ticker', 'second', 'daily_close_size'])
    df['date'] = df['second'].dt.date
    df.drop(['second'], axis = 1, inplace = True)
    dfs.append(df.dropna(subset='daily_close_size').drop_duplicates(subset='ticker').reset_index(drop = True))
    
dfs = pd.concat(dfs).sort_values(['ticker', 'date']).reset_index(drop = True)
dfs = dfs.merge(dfs.set_index('date').groupby('ticker')['daily_close_size'].apply(lambda x: x.shift(1).rolling(window=20, min_periods=10).median()).rename('daily_close_size_rmedian20').reset_index(), on = ['ticker', 'date'], how = 'left')
dfs.to_parquet('daily_closing_volumes.pkt', index = False)

print(dfs.isna().sum())