import pandas as pd
import numpy as np
import argparse
import ast
import matplotlib.pyplot as plt
import seaborn as sns

class conf:
    filename = 'preds_df_202_v8_mid_0.00_wap_price_cont_samb_v_rel_rmcv20_ref_cont_120_0_1_XNAS_f32_lgb_400_cpcv_5.pkt'
    train_filename = 'train_202_v8_mid_0.00_mid_wap_vwa_price_vwap_ref_cont_a_sv_smag_v_samb_v_rel_vol_rel_od_rel_rmcv20_ref_cont_a_a_-1_2_0_11_f32.pkt'
    suffix = None
    
parser = argparse.ArgumentParser()
parser.add_argument("--filename", type=str, default=conf.filename, help="")
parser.add_argument("--train_filename", type=str, default=conf.train_filename, help="")
parser.add_argument("--suffix", type=str, default=conf.suffix, help="")
args = parser.parse_args()

for key in [k for k in args.__dict__.keys() if '__' not in k]:
    args_val = getattr(args, key)
    setattr(conf, key, args_val if args_val != 'None' else None)
    
df = pd.read_parquet(conf.filename)
exchange = 'XNAS' if 'XNAS' in conf.filename else ('XNYS' if 'XNYS' in conf.filename else 'ALL')

def draw_hist_basic(df, cols, inf_lim = None, sup_lim = None, bins = 5000, suffix = ''):
    col_map = {} ### {'aggression_magnitude_mid_price_0.1': 'blue', 'aggression_magnitude_wap_0.1': 'red'}
    filename=('hist_%s_%s_%s.png'%(suffix, '_'.join(cols), '%s_%s'%(str(inf_lim), str(sup_lim)))).replace(' ', '_')
    if len(df) == 0:
        print('No data to plot for %s'%(filename))
    mask_lim = None
    if inf_lim is not None:
        assert sup_lim is not None
        for col in cols:
            if mask_lim is None:
                mask_lim = (df[col] >= inf_lim) & (df[col] <= sup_lim)
            else:
                mask_lim = mask_lim & ((df[col] >= inf_lim) & (df[col] <= sup_lim))
    for col in cols:
        df_ = df[mask_lim].reset_index(drop = True) if mask_lim is not None else df
        sns.histplot(df_, x=col, bins=bins, kde=True, color=(col_map[col] if col in col_map else None), label=col)
    plt.legend(fontsize='small', loc='best')
    print('Writing %s..'%(filename))
    plt.savefig(filename, dpi=300)
    plt.close()
    
def draw_scatterplot(df, x_col, y_col, suffix = ''):
    plt.figure(figsize=(20, 9))
    plt.scatter(df[x_col], df[y_col])
    if x_col == 'seconds_to_close':
        plt.xticks(np.arange(0, 125, 5)[::-1])
        plt.gca().invert_xaxis()
    plt.axhline(y=0.0, color='red', linestyle='--')
    plt.tight_layout()
    plt.xlabel(x_col)
    plt.ylabel(y_col)
    plt.title('%s = f(%s)'%(y_col, x_col))
###    plt.grid(True)
    filename = 'scatter_%s_%s_%s.png'%(x_col, y_col, suffix)
    print('Writing %s..'%(filename))
    plt.savefig(filename, dpi=300)
    plt.close()
    
def draw_scatterplots(df, x_col, y_cols, suffix = '', y_label = '', separate_subplots = True):
    markers = ['o', '.', 's', '^', 'D', 'v', 'x', '+', '*']
    colors = sns.color_palette('viridis', len(y_cols)) ### 'tab10'
    if separate_subplots:
        fig, axs = plt.subplots(1, len(y_cols), figsize=(20, 9))
        for (idx, y_col) in enumerate(y_cols):
            axs[idx].scatter(df[x_col], df[y_col], label = y_col) ### color = colors[idx]
###            axs[idx].axhline(y=0.0, color='red', linestyle='--')
            axs[idx].set_xlabel(x_col)
            axs[idx].set_ylabel(y_label)
            axs[idx].legend()
    else:
        plt.figure(figsize=(20, 9))
        for (idx, y_col) in enumerate(y_cols):
            plt.scatter(df[x_col], df[y_col], label = y_col, marker = markers[idx % len(markers)], color = colors[idx], edgecolors='black', linewidths=0.5, alpha=0.5, s=20)
        plt.xlabel(x_col)
        plt.ylabel(y_label)
        plt.legend()
    if x_col == 'seconds_to_close':
        plt.xticks(np.arange(0, 125, 5)[::-1])
        plt.gca().invert_xaxis()
    plt.tight_layout()
###    plt.title('%s = f(%s)'%(y_col, x_col))
###    plt.grid(True)
    filename = 'scatter_%s_%s_%s.png'%(x_col, '_'.join(y_cols), suffix)
    print('Writing %s..'%(filename))
    plt.savefig(filename, dpi=300)
    plt.close()

    
def draw_plot(df, x_col, y_col, suffix = ''):
    plt.figure(figsize=(20, 9))
    plt.plot(df[x_col], df[y_col])
    if x_col == 'seconds_to_close':
        plt.xticks(np.arange(0, 125, 5)[::-1])
        plt.gca().invert_xaxis()
    plt.tight_layout()
    plt.xlabel(x_col)
    plt.ylabel(y_col)
    plt.title('%s = f(%s)'%(y_col, x_col))
    plt.grid(True)
    filename = 'plot_%s_%s_%s.png'%(x_col, y_col, suffix)
    print('Writing %s..'%(filename))
    plt.savefig(filename, dpi=300)
    plt.close()
    
df['mape_price'] = ((df['preds'] - df['daily_close_target']).abs() / df['daily_close_target'])
df['mape_price_rw'] = ((df['price_close'] - df['daily_close_target']).abs() / df['daily_close_target'])
df['mape_price_impr'] = df['mape_price_rw'] - df['mape_price']

print(df[['seconds_to_close', 'mape_price']].corr())
print(df[['seconds_to_close', 'mape_price_rw']].corr())
print(df[['seconds_to_close', 'mape_price_impr']].corr())

conf_str = '%s%s'%(exchange, '' if conf.suffix is None else '_%s'%(conf.suffix))

draw_hist_basic(df, ['mape_price', 'mape_price_rw'], inf_lim = 0.0, sup_lim = 0.005, bins = 1000, suffix = conf_str)
draw_hist_basic(df, ['mape_price_impr'], inf_lim = None, sup_lim = None, bins = 1000, suffix = conf_str)

df_impr = df.groupby('seconds_to_close')['mape_price_impr'].mean().reset_index()
### draw_scatterplot(df_impr, 'seconds_to_close', 'mape_price_impr', suffix = 'mean_seconds_to_close_%s'%(conf_str))
draw_plot(df_impr, 'seconds_to_close', 'mape_price_impr', suffix = 'mean_seconds_to_close_%s'%(conf_str))

draw_scatterplots(df, 'snp_weight', ['mape_price', 'mape_price_rw'], suffix = 'snp_weight_%s'%(conf_str), y_label = 'MAPE')
draw_scatterplot(df, 'snp_weight', 'mape_price_impr', suffix = 'snp_weight_impr_%s'%(conf_str))


train_df = pd.read_parquet(conf.train_filename, columns = ['ticker', 'date', 'seconds_to_close', 'volume_sum'])

empty_seconds_df = train_df[train_df['volume_sum'] == 0.0].groupby(['ticker', 'date'])['seconds_to_close'].nunique().reset_index().rename(columns = {'seconds_to_close': 'empty_seconds'})
df = df.merge(empty_seconds_df, on = ['ticker', 'date'], how = 'left')
draw_scatterplots(df, 'empty_seconds', ['mape_price', 'mape_price_rw'], suffix = 'empty_seconds_%s'%(conf_str), y_label = 'MAPE')
draw_scatterplot(df, 'empty_seconds', 'mape_price_impr', suffix = 'empty_seconds_impr_%s'%(conf_str))

volume_sum_df = train_df.groupby(['date', 'ticker'])['volume_sum'].sum().reset_index().rename(columns = {'volume_sum': 'daily_volume_sum'})
df = df.merge(volume_sum_df, on = ['ticker', 'date'], how = 'left')
draw_scatterplots(df, 'daily_volume_sum', ['mape_price', 'mape_price_rw'], suffix = 'daily_volume_sum_%s'%(conf_str), y_label = 'MAPE')
draw_scatterplot(df, 'daily_volume_sum', 'mape_price_impr', suffix = 'daily_volume_sum_impr_%s'%(conf_str))

quantiles = {q: np.quantile(df['snp_weight'].unique(), q) for q in [0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]} ### [0.97, 0.95, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]
series, series_vert_model, series_vert_rw, series_vert_impr = [], [], [], []
for (q, quantile) in quantiles.items():
    df_ = df[df['snp_weight'] >= quantile].reset_index(drop = True)
    df_sums = df_.groupby(['date', 'seconds_to_close'])[['snp_weight', 'weighted_gt', 'weighted_preds', 'weighted_rw_preds']].sum()
    df_mape = ((df_sums['weighted_gt'] - df_sums['weighted_preds']).abs() / df_sums['weighted_gt']).rename('mape_snp_model_%.2f'%(q))
    df_mape_rw = ((df_sums['weighted_gt'] - df_sums['weighted_rw_preds']).abs() / df_sums['weighted_gt']).rename('mape_snp_rw_%.2f'%(q))
    df_mape = pd.concat([df_mape, df_mape_rw], axis = 1)
    df_mape['mape_snp_impr_%.2f'%(q)] = df_mape['mape_snp_rw_%.2f'%(q)] - df_mape['mape_snp_model_%.2f'%(q)]
    if True: ### q <= 0.5:
        series.append(df_mape)
    df_mape_model = df_mape['mape_snp_model_%.2f'%(q)].rename('mape_snp_model').reset_index()
    df_mape_model['snp_weight'] = quantile
    series_vert_model.append(df_mape_model)
    df_mape_rw = df_mape['mape_snp_rw_%.2f'%(q)].rename('mape_snp_rw').reset_index()
    df_mape_rw['snp_weight'] = quantile
    series_vert_rw.append(df_mape_rw)
    df_mape_impr = df_mape['mape_snp_impr_%.2f'%(q)].rename('mape_snp_impr').reset_index()
    df_mape_impr['snp_weight'] = quantile
    series_vert_impr.append(df_mape_impr)

series = pd.concat(series, axis = 1)
draw_hist_basic(series, [c for c in series.columns if c.startswith('mape_snp_model')], suffix = 'quantiles_model_%s'%(conf_str))
draw_hist_basic(series, [c for c in series.columns if c.startswith('mape_snp_rw')], suffix = 'quantiles_rw_%s'%(conf_str))
draw_hist_basic(series, [c for c in series.columns if c.startswith('mape_snp_impr')], suffix = 'quantiles_impr_%s'%(conf_str))
series_vert_model = pd.concat(series_vert_model, axis = 0).reset_index(drop = True)
draw_scatterplot(series_vert_model, 'snp_weight', 'mape_snp_model', suffix = 'quantiles_model_%s'%(conf_str))
series_vert_rw = pd.concat(series_vert_rw, axis = 0).reset_index(drop = True)
draw_scatterplot(series_vert_rw, 'snp_weight', 'mape_snp_rw', suffix = 'quantiles_rw_%s'%(conf_str))
series_vert_impr = pd.concat(series_vert_impr, axis = 0).reset_index(drop = True)
draw_scatterplot(series_vert_impr, 'snp_weight', 'mape_snp_impr', suffix = 'quantiles_impr_%s'%(conf_str))
    



