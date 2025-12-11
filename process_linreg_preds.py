import pandas as pd

### To get linreg_preds.csv, slightly preprocess 'data_cube_12_215959.csv' like so:
### grep -E Headers\|SPX_Close data_cube_12_215959.csv > linreg_preds.csv

df = pd.read_csv('linreg_preds.csv')
spx_daily_folder = 'polygon_historical_data_spx_daily'

df['Headers'] = df['Headers'].str.replace('SPX_Close_', '')

df.rename(columns = {'Headers': 'time_of_day'}, inplace = True)

df = df.melt(id_vars='time_of_day', var_name='date', value_name='linreg_pred')

df['second'] = pd.to_datetime(df['date'] + df['time_of_day'], format='%Y%m%d%H%M%S') ### , utc = True

df['date'] = df['second'].dt.date

if False:
    df['second'] = df['second'].dt.tz_localize('Europe/Amsterdam')
    
    df['second_est'] = df['second'].dt.tz_convert('US/Eastern')
    
    df['seconds_to_close'] = 16 * 3600 - (df['second_est'].dt.hour * 3600 + df['second_est'].dt.minute * 60 + df['second_est'].dt.second)

df['seconds_to_close'] = 22 * 3600 - (df['second'].dt.hour * 3600 + df['second'].dt.minute * 60 + df['second'].dt.second)

df = df.sort_values('second').reset_index(drop=True)[['date', 'second', 'seconds_to_close', 'linreg_pred']]

dates = list(df['date'].unique())
gts = [5868.61,5942.52,5975.44,5909.04,5827.01,5836.25,5842.89,5949.83,5937.31,6049.3,6086.31,6118.72,6101.22,6012.33,6067.72,6039.29,6071.17,6040.46,5994.67,6037.83,6061.48,6083.52,6026.01,6066.47,6068.54,6051.94,6115.07,6114.55,6129.62,6144.09,6117.63,6013.22,5983.47,5955.35,5956.17,5861.7,5954.38,5849.86,5778.19,5842.51,5738.49,5769.51,5614.67,5572.01,5599.2,5521.51,5638.85,5675.14,5614.73,5675.37,5662.92,5767.48,5776.62,5712.03,5693.23,5611.93,5633.06,5669.96,5396.54,5074.1,5062.23,4982.73,5456.67,5267.91,5363.26,5406.03,5396.56,5275.71,5282.64,5158.15,5287.72,5375.73,5484.73,5525.25,5528.67,5560.74,5568.91,5604.09,5686.61,5650.59,5606.84,5631.14,5664.16,5659.88,5844.18,5886.55,5892.58,5917.03,5958.35,5963.53,5940.45,5844.52,5842.04,5802.83,5921.65,5888.61,5912.23,5911.37,5936.07,5970.41,5970.82,5939.33,6000.32,6005.88,6038.84,6022.34,6045.23,5976.94,6033.1,5982.71,5980.86]
df['snp_gt_file'] = df['date'].map({dates[i]: gts[i] for i in range(len(dates))})
df['linreg_mape_file'] = (df['snp_gt_file'] - df['linreg_pred']).abs() / df['snp_gt_file']

spx_daily_df = []
for f in sorted(glob.glob('%s/*'%(conf.spx_daily_folder))):
    spx_daily_df.append(pd.read_parquet(f))
spx_daily_df['date'] = pd.to_datetime(spx_daily_df['date']).dt.date
df = df.merge(spx_daily_df[['date', 'close']].rename(columns={'close': 'snp_gt'}), on = 'date', how = 'left')
df['linreg_mape'] = (df['snp_gt'] - df['linreg_pred']).abs() / df['snp_gt']

df.to_parquet('linreg_preds.pkt', index = False)

