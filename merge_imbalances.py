import pandas as pd
import glob
import re
import gc

dates = sorted([re.sub(r"T.*", "", re.sub(r"imbalance_snp_XNAS.ITCH_", "", f)) for f in glob.glob("imbalance_snp_XNAS*19:45:00*")])
exchanges = ['XNAS.ITCH', 'XNYS.PILLAR', 'ARCX.PILLAR']
name_map = {'XNAS.ITCH': 'NASDAQ', 'XNYS.PILLAR': 'NYSE', 'ARCX.PILLAR': 'ARCA'}

print('dates=', dates)

files = {}
dfs = {}
for exchange in exchanges:
    files[exchange] = sorted(glob.glob('imbalance_snp_%s_*19:45:00*'%(exchange)))
    print('Exchange %s: %d files'%(exchange, len(files[exchange])))
    dfs[exchange] = pd.concat([pd.read_parquet(f) for f in files[exchange]]).reset_index(drop = True)
    dfs[exchange]['exchange'] = name_map[exchange]
dfs_all = pd.concat(list(dfs.values())).reset_index(drop=True)
del dfs
gc.collect()

snp_df = pd.read_csv('snp_constituents.csv')
snp_df['Date added'] = pd.to_datetime(snp_df['Date added'])
snp_tickers = snp_df.sort_values('Date added')['Symbol'].to_list()

dfs_all['listed_exchange'] = dfs_all['symbol'].map(snp_df[['Symbol', 'listed']].set_index('Symbol')['listed'].to_dict())
dfs_all['listed_exchange'] = dfs_all['listed_exchange'].map({'XNAS': 'NASDAQ', 'XNYS': 'NYSE', 'BATS': 'BATS'})

dfs_all['date'] = pd.to_datetime(pd.to_datetime(dfs_all['ts_event']).dt.date)

top_exchanges = dfs_all.loc[dfs_all.groupby(['symbol', 'date'])['paired_qty'].idxmax()]
top_exchanges.rename(columns={'exchange': 'top_exchange'}, inplace = True)
dfs_all = dfs_all.merge(top_exchanges[['symbol', 'date', 'top_exchange']], on=['symbol', 'date'], how='left')

max_per_exchange = dfs_all.groupby(['symbol', 'date', 'exchange'])['paired_qty'].max().reset_index(name='max_paired_qty')
total_per_symbol_date = max_per_exchange.groupby(['symbol', 'date'])['max_paired_qty'].transform('sum')
max_per_exchange['pct_of_total'] = (max_per_exchange['max_paired_qty'] / total_per_symbol_date)
max_per_exchange.to_parquet('all_max_per_exchange.pkt', index = False)

dfs_all = dfs_all.merge(max_per_exchange[['symbol', 'date', 'exchange', 'pct_of_total']], on=['symbol', 'date', 'exchange'], how='left')
dfs_all.to_parquet('all_imbalances.pkt', index = False)

top_exchanges1 = top_exchanges[['symbol', 'date', 'top_exchange', 'listed_exchange']].merge(dfs_all.drop_duplicates(['symbol', 'date', 'exchange'])[['symbol', 'date', 'exchange', 'pct_of_total']], left_on=['symbol', 'date', 'top_exchange'], right_on = ['symbol', 'date', 'exchange'], how = 'left')
top_exchanges1.rename(columns={'pct_of_total': 'pct_of_total_top'}, inplace = True)
top_exchanges2 = top_exchanges1.merge(dfs_all.drop_duplicates(['symbol', 'date', 'exchange'])[['symbol', 'date', 'exchange', 'pct_of_total']], left_on=['symbol', 'date', 'listed_exchange'], right_on = ['symbol', 'date', 'exchange'], how = 'left')
top_exchanges2.rename(columns={'pct_of_total': 'pct_of_total_listed'}, inplace = True)
top_exchanges2.drop(['exchange_x', 'exchange_y'], axis = 1, inplace = True)
top_exchanges2.to_parquet('all_top_exchanges.pkt', index = False)

print('Symbols that have most liquidity on ARCA: ', list(dfs_all.loc[(dfs_all['exchange'] == 'ARCA') & (dfs_all['pct_of_total'] > 0.5), 'symbol'].unique()))

odd_symbols = list(top_exchanges2.loc[top_exchanges2['top_exchange'] != top_exchanges2['listed_exchange'], 'symbol'].unique())

print('Symbols for which exchange with most auction liquidity according to DataBento != primary listing exchange: ', odd_symbols)

for odd_symbol in odd_symbols:
    dfb = dfs_all[(dfs_all['symbol'] == odd_symbol)]
    print('Symbol: %s, listed_exchange=%s, top_exchange=%s, max_paired_qty=%d, '%(odd_symbol, str(dfb['listed_exchange'].unique()), str(dfb['top_exchange'].unique()), int(dfb['paired_qty'].max())))
    print(dfb['exchange'].value_counts())



