import pandas as pd
import numpy as np
### from scipy.stats import kurtosis, skew
import glob
from tqdm import tqdm
import time
import argparse
import ast
import seaborn as sns
import matplotlib.pyplot as plt
from datetime import datetime, timedelta, timezone
import pandas_market_calendars as mcal
from spx_index_components import SPIndexComposition
from polygon import RESTClient
import pytz
### from numba import njit
import gc
import os

class conf:
    infolder = 'polygon_historical_data_snp_1hr_f2'
    outfolder = 'polygon_historical_data_snp_1hr_f2_1s_agf_5'
    imbalances_folder = 'bak_imbalances3'
    data_type = 'snp' ### 'etfs'
    start_date = '2023-03-01'
    end_date = '2025-08-05'
    tickers = None ### ['TSLA', 'NVDA'] ### ['SPY', 'TLT']
    etfs = ['SPY', 'QQQ', 'IWM', 'TLT', 'VTV', 'IWF', 'IWO', 'IWN', 'DIA', 'XLF', 'XLE', 'XLU', 'XLV', 'HYG', 'LQD', 'VIXY', 'UUP', 'GLD', 'DBC', 'EEM', 'FXI']
    do_pivot_trade_conditions = True
    out_prefix = 'all'
    aggression_margin = 0.0 ### 0.1
    vol_rolling_window_seconds = 10
    exclude_odd_lot_trades = False
    exclude_trf_trades = False
    exclude_trade_conditions_from_volume = False
    exclude_late_reported_trades = True
    reporting_delay_threshold_seconds = 0.5
    top_k_stocks = -1
    merge_imbalance_in_raw_data = False
    compute_raw_10s_imbalance = False
    save_raw_dataframes = False
    cleanup_source = False
    do_plots = False
    api_key = None
    aggression_cutoffs = ['mid_price'] ### ['mid_price', 'wap', 'vwap']
###    aggression_types = ['sign', 'mag', 'hard', 'sq', 'nl']
###    signed_vol_types = ['signed_volume', 'signed_magnitude_volume', 'signed_ambiguous_volume']
###    signed_vol_norm_types = ['rel_vol', 'rel_opposite_depth']
    ### Which other reference prices (in addition to 'ref_price') to compute imbalance features for:
    ref_prices_agg = ['price_close', 'price_mean', 'mid_close', 'wap_close', 'wap_mean', 'vwap', 'vwa_mid'] ### []
    compute_irregular_feats = False
    set_nan_clr_prices = True
    
parser = argparse.ArgumentParser()
parser.add_argument("--infolder", type=str, default=conf.infolder, help="")
parser.add_argument("--outfolder", type=str, default=conf.outfolder, help="")
parser.add_argument("--imbalances_folder", type=str, default=conf.imbalances_folder, help="")
parser.add_argument("--data_type", type=str, default=conf.data_type, help="")
parser.add_argument("--start_date", type=str, default=conf.start_date, help="")
parser.add_argument("--end_date", type=str, default=conf.end_date, help="")
parser.add_argument("--do_pivot_trade_conditions", type=ast.literal_eval, default=conf.do_pivot_trade_conditions, help="")
parser.add_argument("--out_prefix", type=str, default=conf.out_prefix, help="")
parser.add_argument("--tickers", type=ast.literal_eval, default=conf.tickers, help="")
parser.add_argument("--aggression_margin", type=float, default=conf.aggression_margin, help="")
parser.add_argument("--vol_rolling_window_seconds", type=int, default=conf.vol_rolling_window_seconds, help="")
parser.add_argument("--exclude_odd_lot_trades", type=ast.literal_eval, default=conf.exclude_odd_lot_trades, help="")
parser.add_argument("--exclude_trf_trades", type=ast.literal_eval, default=conf.exclude_trf_trades, help="")
parser.add_argument("--exclude_trade_conditions_from_volume", type=ast.literal_eval, default=conf.exclude_trade_conditions_from_volume, help="")
parser.add_argument("--exclude_late_reported_trades", type=ast.literal_eval, default=conf.exclude_late_reported_trades, help="")
parser.add_argument("--reporting_delay_threshold_seconds", type=float, default=conf.reporting_delay_threshold_seconds, help="")
parser.add_argument("--do_plots", type=ast.literal_eval, default=conf.do_plots, help="")
parser.add_argument("--top_k_stocks", type=int, default=conf.top_k_stocks, help="")
parser.add_argument("--api_key", type=str, default=conf.api_key, help="")
parser.add_argument("--aggression_cutoffs", type=ast.literal_eval, default=conf.aggression_cutoffs, help="")
parser.add_argument("--compute_irregular_feats", type=ast.literal_eval, default=conf.compute_irregular_feats, help="")
parser.add_argument("--set_nan_clr_prices", type=ast.literal_eval, default=conf.set_nan_clr_prices, help="")
args = parser.parse_args()

for key in [k for k in args.__dict__.keys() if '__' not in k]:
    args_val = getattr(args, key)
    setattr(conf, key, args_val if args_val != 'None' else None)
    
    
exchange_ids = {
    1: 'NYSE American, LLC', ###
    2: 'Nasdaq OMX BX, Inc.',
    3: 'NYSE National, Inc.',
    4: 'FINRA Alternative Display Facility', ###
    5: 'Unlisted Trading Privileges',
    6: 'International Securities Exchange, LLC - Stocks',
    7: 'Cboe EDGA',
    8: 'Cboe EDGX',
    9: 'NYSE Chicago, Inc.',
    10: 'New York Stock Exchange', ###
    11: 'NYSE Arca, Inc.', ###
    12: 'Nasdaq', ###
    13: 'Consolidated Tape Association',
    14: 'Long-Term Stock Exchange',
    15: 'Investors Exchange',
    16: 'Cboe Stock Exchange',
    17: 'Nasdaq Philadelphia Exchange LLC',
    18: 'Cboe BYX',
    19: 'Cboe BZX',
    20: 'MIAX Pearl',
    21: 'Members Exchange',
    62: 'OTC Equity Security',
    201: 'FINRA NYSE TRF',
    202: 'FINRA Nasdaq TRF Carteret',
    203: 'FINRA Nasdaq TRF Chicago'
}

trade_conditions_names = {1: 'Acquisition',
                    2: 'Average Price Trade',
                    3: 'Automatic Execution',
                    4: 'Bunched Trade',
                    5: 'Bunched Sold Trade',
                    6: 'CAP Election',
                    7: 'Cash Sale',
                    8: 'Closing Prints',
                    9: 'Cross Trade',
                    10: 'Derivatively Priced',
                    11: 'Distribution',
                    12: 'Form T/Extended Hours',
                    13: 'Extended Hours (Sold Out Of Sequence)',
                    14: 'Intermarket Sweep',
                    15: 'Market Center Official Close',
                    16: 'Market Center Official Open',
                    17: 'Market Center Opening Trade',
                    18: 'Market Center Reopening Trade',
                    19: 'Market Center Closing Trade',
                    20: 'Next Day',
                    21: 'Price Variation Trade',
                    22: 'Prior Reference Price',
                    23: 'Rule 155 Trade (AMEX)',
                    24: 'Rule 127 (NYSE Only)',
                    25: 'Opening Prints',
                    27: 'Stopped Stock (Regular Trade)',
                    28: 'Re-Opening Prints',
                    29: 'Seller',
                    30: 'Sold Last',
                    31: 'Sold Last and Stopped Stock',
                    32: 'Sold (Out Of Sequence)',
                    33: 'Sold (Out of Sequence) and Stopped Stock',
                    34: 'Split Trade',
                    35: 'Stock Option',
                    36: 'Yellow Flag Regular Trade',
                    37: 'Odd Lot Trade',
                    38: 'Corrected Consolidated Close (per listing market)',
                    41: 'Trade Thru Exempt',
                    52: 'Contingent Trade',
                    53: 'Qualified Contingent Trade',
                    55: 'Opening Reopening Trade Detail',
                    57: 'Short Sale Restriction Activated',
                    58: 'Short Sale Restriction Continued',
                    59: 'Short Sale Restriction Deactivated',
                    60: 'Short Sale Restriction In Effect',
                    62: 'Financial Status - Bankrupt',
                    63: 'Financial Status - Deficient',
                    64: 'Financial Status - Delinquent',
                    65: 'Financial Status - Bankrupt and Deficient',
                    66: 'Financial Status - Bankrupt and Delinquent',
                    67: 'Financial Status - Deficient and Delinquent',
                    68: 'Financial Status - Deficient, Delinquent, and Bankrupt',
                    69: 'Financial Status - Liquidation',
                    70: 'Financial Status - Creations Suspended',
                    71: 'Financial Status - Redemptions Suspended',
                    -1: 'TRF Reported',
                    -2: 'Late reported'}

### Policies mapping which trade conditions to ignore for price/volume calculations
### Based on https://polygon.io/glossary/conditions-indicators

trade_conditions_ignore_for_price = [
                                        2, ### Average Price Trade
                                        5, ### Bunched Sold Trade
                                        6, ### CAP Election
                                        7, ### Cash Sale
                                        10, ### Derivatively Priced
                                        12, ### Form T
                                        13, ### Extended Trading Hours (Sold Out of Sequence)
                                        20, ### Next Day
                                        21, ### Price Variation Trade
                                        22, ### Prior Reference Price
                                        24, ### Rule 127 NYSE
                                        26, ### Opened
                                        29, ### Seller
                                        32, ### Sold Out
                                        33, ### Sold (Out of Sequence)
                                        35, ### Stock Option
                                        52, ### Contingent Trade
                                        53, ### Qualified Contingent Trade                                     
                                     ]

trade_conditions_ignore_for_volume = [
                                        15, ### Market Center Official Close
                                        16, ### Market Center Official Open 3
                                        38, ### Corrected Consolidated Close (per listing market)
                                    ]

trade_conditions_unknown_reserved = [
                                        39, ### Unknown
                                        40, ### Held
                                        42, ### NonEligible
                                        43, ### NonEligible Extended
                                        44, ### Cancelled
                                        45, ### Recovery
                                        46, ### Correction
                                        47, ### As of
                                        48, ### As of Correction
                                        49, ### As of Cancel
                                        50, ### OOB
                                        51, ### Summary
                                        54, ### Errored
                                        55, ### OPENING_REOPENING_TRADE_DETAIL
                                        56, ### Placeholder
                                        57, ### Placeholder for 611 exempt
                                    ]

trade_conditions_specials = [
                                14, ### Intermarket Sweep
                                37, ### Odd Lot Trade => ignore for volume?
                                41, ### Trade Thru Exempt (~ Intermarket Sweep)
                                -1, ### reported by a TRF                            
                            ]

trade_conditions_prints = [
                            8, ### Closing Prints
                            15, ### Market Center Official Close
                            16, ### Market Center Official Open 3
                            17, ### Market Center Opening Trade 3
                            18, ### Market Center Reopening Trade 3
                            19, ### Market Center Closing Trade 3
                        ]


trade_conditions_to_remove_price = set(trade_conditions_ignore_for_price + \
                                    trade_conditions_unknown_reserved + \
                                    trade_conditions_ignore_for_volume + \
                                    trade_conditions_prints + \
                                    ([37] if conf.exclude_odd_lot_trades else []) + \
                                    ([-1] if conf.exclude_trf_trades else []) + \
                                    ([-2] if conf.exclude_late_reported_trades else []))

if conf.exclude_trade_conditions_from_volume:
    trade_conditions_to_remove_volume = trade_conditions_to_remove_price
else:
    trade_conditions_to_remove_volume = set(trade_conditions_unknown_reserved + \
                                        trade_conditions_ignore_for_volume + \
                                        trade_conditions_prints + \
                                        ([37] if conf.exclude_odd_lot_trades else []) + \
                                        ([-1] if conf.exclude_trf_trades else []) + \
                                        ([-2] if conf.exclude_late_reported_trades else []))

quote_conditions_names_bbo = {1: 'Regular Two-Sided Open', 3: 'Slow Ask', 4: 'Slow Bid', 5: 'Slow Bid and Ask', 6: 'Slow Due LRP Bid', 7: 'Slow Due LRP Ask', 9: 'Slow Due Set Slow List Bid Ask', 10: 'Manual Ask Automated Bid', 11: 'Manual Bid Automated Ask', 12: 'Manual Bid and Ask', 13: 'Opening', 14: 'Closing', 15: 'Closed', 16: 'Resume', 17: 'Fast Trading', 18: 'Trading Range Indication', 19: 'Market Maker Quotes Closed', 20: 'Non-Firm', 21: 'News Dissemination', 22: 'Order Influx', 23: 'Order Imbalance', 26: 'Additional Information', 27: 'News Pending', 28: 'Additional Information Due To Related Security', 29: 'Due To Related Security', 30: 'Equipment Changeover', 32: 'No Open No Resume', 40: 'On Demand Auction', 41: 'Cash Only Settlement', 42: 'Next Day Settlement', 43: 'LULD Trading Pause', 71: 'Slow Due LRP Bid and Ask', 81: 'Corrected Price Indication', 82: 'SIP Generated', 84: 'Crossed Market', 85: 'Locked Market', 94: 'CQS Generated'}
quote_conditions_names_nbbo = {1: 'Regular Two-Sided Open', 2: 'Regular One-Sided Open', 3: 'Slow Ask', 4: 'Slow Bid', 5: 'Slow Bid and Ask', 6: 'Slow Due LRP Bid', 7: 'Slow Due LRP Ask', 9: 'Slow Due Set Slow List Bid Ask', 10: 'Manual Ask Automated Bid', 11: 'Manual Bid Automated Ask', 12: 'Manual Bid and Ask', 13: 'Opening', 15: 'Closed', 16: 'Resume', 18: 'Trading Range Indication', 21: 'News Dissemination', 26: 'Additional Information', 27: 'News Pending', 28: 'Additional Information Due To Related Security', 29: 'Due To Related Security', 30: 'Equipment Changeover', 41: 'Cash Only Settlement', 42: 'Next Day Settlement', 43: 'LULD Trading Pause', 81: 'Corrected Price Indication', 82: 'SIP Generated', 84: 'Crossed Market', 85: 'Locked Market', 94: 'CQS Generated'}

def get_trading_days(exchange, start, end):
    calendar_name = 'NYSE' if ('XNYS' in exchange or 'ARCX' in exchange) else 'NASDAQ'
    schedule = mcal.get_calendar(calendar_name).schedule(start_date=start, end_date=end)
    return [d.strftime('%Y-%m-%d') for d in schedule.index]

def aggregate_nbbo(group):
    locked = ((group['bid_price'] == group['ask_price']).sum()) / len(group)
    crossed = ((group['bid_price'] > group['ask_price']).sum()) / len(group)
    same_exchange = ((group['ask_exchange'] == group['bid_exchange']).sum()) / len(group)
    return pd.Series({
        'bid_size_at_close': group.iloc[-1]['bid_size'],
        'ask_size_at_close': group.iloc[-1]['ask_size'],
        'locked_pct': locked,
        'crossed_pct': crossed,
        'same_exchange_pct': same_exchange
        })
    
def classify_trade(price, bid, ask, margin=0.0, cutoff = None):
    if pd.isna(bid) or pd.isna(ask):
        return None
    spread = ask - bid
    if price >= ask - margin * spread:
        if spread <= 0:
            return 0
        else:
            return 2 if cutoff is not None else 1 ### "certain" buy
    elif price <= bid + margin * spread:
        if spread <= 0:
            return 0
        else:
            return -2 if cutoff is not None else -1 ### "certain" sell
    elif cutoff is not None:
        return 1 if price > cutoff else -1 ### "ambiguous" buy or sell
    else:
        return 0 ### ambiguous
    
def classify_trade_vectorized(df, margin=0.0, cutoff_col=None):
    result = pd.Series(np.nan, index=df.index)
    valid_mask = df['bid_price'].notna() & df['ask_price'].notna()
    cutoff = None
    if cutoff_col is not None:
        valid_mask = valid_mask & df[cutoff_col].notna()
        cutoff = df.loc[valid_mask, cutoff_col]

    price = df.loc[valid_mask, 'price']
    bid = df.loc[valid_mask, 'bid_price']
    ask = df.loc[valid_mask, 'ask_price']
    sp = df.loc[valid_mask, 'spread']

    ask_threshold = ask - margin * sp
    bid_threshold = bid + margin * sp
    
    zero_spread_mask = sp <= 0
    
    res = pd.Series(0, index=price.index)

    if cutoff is not None:
        res.loc[zero_spread_mask] = np.where(price.loc[zero_spread_mask] > cutoff.loc[zero_spread_mask], 1, -1) # 0 spread => ambiguous
        res.loc[(~zero_spread_mask) & (price <= bid_threshold)] = -2  # certain sell
        res.loc[(~zero_spread_mask) & (price >= ask_threshold)] = 2  # certain buy
        non_zero_spread_inbounds_mask = (~zero_spread_mask) & (price < ask_threshold) & (price > bid_threshold)
        res.loc[non_zero_spread_inbounds_mask] = np.where(price.loc[non_zero_spread_inbounds_mask] > cutoff.loc[non_zero_spread_inbounds_mask], 1, -1)  # ambiguous buy/sell
    else:
        res.loc[zero_spread_mask] = 0 # 0 spread => ambiguous
        res.loc[(~zero_spread_mask) & (price <= bid_threshold)] = -1  # certain sell
        res.loc[(~zero_spread_mask) & (price >= ask_threshold)] = 1  # certain buy
        res.loc[(price < ask_threshold) & (price > bid_threshold)] = 0  # ambiguous

    result.loc[valid_mask] = res

    return result


def compute_nonlinear_aggression(price, bid, ask, cutoff,
                               lower_margin=0.0, ### extra lower margin: what ratio of spread above bid / below ask to use to consider a trade through
                               upper_margin=2.0,  ### upper margin: what ratio of spread below bid / above ask (so "into the book") we use to cap the nonlinear portion of the aggression indicator to a max value
                               trade_through_exponent=2.0, ### exponent to raise aggression value to for trade throughs
                               trade_through_coeff=1.0 ### coefficient to multiply aggression value by for trade throughs
                               ):
    if pd.isna(bid) or pd.isna(ask):
        return None
    
    spread = ask - bid
    
    if spread <= 0:
        return None
    
    linear_distance = (price - cutoff) / spread
    sign = (linear_distance > 0) - (linear_distance < 0)
    
    if (price >= ask - lower_margin * spread) or (price <= bid + lower_margin * spread): ### nonlinear portion: trade through (buy or sell)
        return sign * trade_through_coeff * (min(0.5 + abs(linear_distance), upper_margin) ** trade_through_exponent)
    else: ### linear portion: trade within the bid-ask spread
        return linear_distance

def compute_nonlinear_aggression_vectorized(df, cutoff_col,
                                            lower_margin=0.0, ### extra lower margin: what ratio of spread above bid / below ask to use to consider a trade through
                                            upper_margin=2.0, ### upper margin: what ratio of spread below bid / above ask (so "into the book") we use to cap the nonlinear portion of the aggression indicator to a max value
                                            trade_through_exponent=2.0, ### exponent to raise aggression value to for trade throughs
                                            trade_through_coeff=1.0 ### coefficient to multiply aggression value by for trade throughs
                                        ):
    price = df['price']
    bid = df['bid_price']
    ask = df['ask_price']
    cutoff = df[cutoff_col]
    spread = df['spread']

    valid_mask = spread > 0

    linear_distance = (price - cutoff) / spread
    sign = np.sign(linear_distance)

    trade_through_mask = (
        (price >= ask - lower_margin * spread) |
        (price <= bid + lower_margin * spread)
    ) & valid_mask

    linear_mask = valid_mask & ~trade_through_mask

    nonlinear_distance = (
        sign * trade_through_coeff *
        (np.minimum(0.5 + np.abs(linear_distance), upper_margin) ** trade_through_exponent)
    )

    result = pd.Series(np.nan, index=df.index)
    result.loc[trade_through_mask] = nonlinear_distance[trade_through_mask]
    result.loc[linear_mask] = linear_distance[linear_mask]

    return result


### @njit
def rolling_vwap_1s(timestamps, prices, volumes):
    vwap = np.full(len(timestamps), np.nan)

    for i in range(len(timestamps)):
        cutoff = timestamps[i] - 1_000_000_000  # 1 second in ns
        total_pv = 0.0
        total_v = 0.0

        # Walk backward until we're out of the 1s window
        j = i - 1
        while j >= 0 and timestamps[j] >= cutoff:
            total_pv += prices[j] * volumes[j]
            total_v += volumes[j]
            j -= 1

        if total_v > 0:
            vwap[i] = total_pv / total_v

    return vwap
    
def draw_hist(df, cols, inf_lim = None, sup_lim = None, bins = 5000, suffix = '', condition = None, total_len = None, total_cropped_len = None):
    col_map = {'aggression_magnitude_mid_price_0.1': 'blue', 'aggression_magnitude_wap_0.1': 'red'}
    cond_len = len(df)
    filename=('%s_%s_%s.png'%(suffix, '_'.join(cols), '%s_%s'%(str(inf_lim), str(sup_lim)))).replace(' ', '_')
    if cond_len == 0:
        print('No data to plot for %s'%(filename))
    if total_len is None: total_len = cond_len
    for col in cols:
        if inf_lim is not None:
            assert sup_lim is not None
            df_ = df[(df[col] >= inf_lim) & (df[col] <= sup_lim)].reset_index(drop = True)
        else:
            df_ = df
        cond_cropped_len = len(df_)
        if total_cropped_len is None: total_cropped_len = cond_cropped_len
        sns.histplot(df_, x=col, bins=bins, kde=True, color=(col_map[col] if col in col_map else None), label='%s (%d (%d%% of total), %d (%d%% in [-1, 1])'%(condition if condition is not None else col,
                                                                                                                                           cond_len, cond_len / total_len * 100,
                                                                                                                                           cond_cropped_len, cond_cropped_len / cond_len * 100))
    plt.legend(fontsize='small', loc='best')
    print('Writing %s..'%(filename))
    plt.savefig(filename, dpi=300)
    plt.close()

def draw_hist_cond(df, col, condition_cols, inf_lim = None, sup_lim = None, bins = 5000, suffix = ''):
    colors = sns.color_palette("husl", len(condition_cols) + 1)
    col_map = {'No condition': 'blue'}
    col_map.update({k:v for k,v in zip(condition_cols, colors)})
    total_len = len(df)
    if inf_lim is not None:
        assert sup_lim is not None
        df_ = df[(df[col] >= inf_lim) & (df[col] <= sup_lim)].reset_index(drop = True)
    else:
        df_ = df
    total_cropped_len = len(df_)
    df_cond_ = df_[~df_[condition_cols].any(axis=1)]
    cond_len = (~df[condition_cols].any(axis=1)).sum()
    cond_cropped_len = (~df_[condition_cols].any(axis=1)).sum()
    sns.histplot(df_cond_, x=col, bins=bins, kde=True, color=(col_map['No condition']),
                 label='No condition (%d (%d%% of total), %d (%d%% in [-1, 1])'%(
                                    cond_len, cond_len / total_len * 100,
                                    cond_cropped_len, cond_cropped_len / cond_len * 100))
    for cond_col in condition_cols:
        df_cond_ = df_[df_[cond_col]]
        cond_no = int(cond_col.replace('trade_condition_', ''))
        cond_len =  df[cond_col].sum()
        cond_cropped_len = df_[cond_col].sum()
        sns.histplot(df_cond_, x=col, bins=bins, kde=True, color=(col_map[cond_col]), label='%s (%d (%d%% of total), %d (%d%% in [-1, 1])'%(trade_conditions_names[cond_no],
                                                                                                            cond_len, cond_len / total_len * 100,
                                                                                                            cond_cropped_len, (cond_cropped_len / cond_len * 100) if cond_len > 0 else 0))
###    plt.legend(fontsize=6, ncol = 1, loc='upper left', bbox_to_anchor=(1.05, 1)) ### fontsize='small', loc='best'
    plt.legend(fontsize=6, ncol=2, loc='lower left', bbox_to_anchor=(0., 1.02, 1.1, .102), mode="expand", borderaxespad=0.)
    plt.tight_layout()
    filename=('%s_%s_%s.png'%(suffix, col, '%s_%s'%(str(inf_lim), str(sup_lim)))).replace(' ', '_')
    print('Writing %s..'%(filename))
    plt.savefig(filename, dpi=300)
    plt.close()


    
def draw_cdf(df, col, inf_lim = None, sup_lim = None):
    df[col].plot(kind='hist', bins=100, density=True, cumulative=True)
###    plt.xlim(inf_lim, sup_lim)
    plt.title('CDF %s'%(col))
    plt.xlabel('Value')
    plt.ylabel('Density')
    plt.legend()
    plt.savefig('%s_cdf.png'%(col), dpi=300)
    plt.close()
    
def get_snp_membership(date):
    snp_df = pd.read_html("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies")[0]
    snp_df['Date added'] = pd.to_datetime(snp_df['Date added'])
    snp_tickers = snp_df['Symbol'].to_list() ### .sort_values('Date added')
    listing_map = {}
    for i, ticker in tqdm(enumerate(snp_tickers)): ### etfs
        try:
            ticker_details = client.get_ticker_details(ticker, date=date)
            listing_map[ticker] = ticker_details.primary_exchange
        except Exception as e:
            print(f"Error fetching {ticker}: {e}")
    
    snp_df['listed'] = snp_df['Symbol'].map(listing_map)
    return snp_df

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


start_time_all = time.time()

spx_components_builder = SPIndexComposition()
client = RESTClient(conf.api_key)

ticker_str = '_'.join(conf.tickers) if conf.tickers is not None else 'all%s'%('_t%d'%(conf.top_k_stocks) if conf.top_k_stocks > 0 else '')

conf_str = '%s_%d'%('_'.join(conf.aggression_cutoffs), conf.compute_irregular_feats)

date_range = get_trading_days('NASDAQ', conf.start_date, conf.end_date)

print('We have %d trading days..'%(len(date_range)))

for date in date_range:
    print('Doing %s...'%(date))
    
    start_time = time.time()
    
    snp_df = get_snp_listing_exchange(spx_components_builder, client, date)
    
    outfile_raw = '%s/merged_df_%s_%s_%s_%s.pkt'%(conf.outfolder, conf.data_type, date, ticker_str, conf_str)
    outfile_agg = '%s/%s_%s_%s_%s_1s.pkt'%(conf.outfolder, conf.data_type, date, ticker_str, conf_str)
    
    if os.path.exists(outfile_raw):
        assert os.path.exists(outfile_agg)
        merged_df = pd.read_parquet(outfile_raw)
        agg_df_merged = pd.read_parquet(outfile_agg)
    else:
        df = pd.read_parquet('%s/%s_quotes_%s_60.00.pkt'%(conf.infolder, conf.data_type, date))
        df_t = pd.read_parquet('%s/%s_trades_%s_60.00.pkt'%(conf.infolder, conf.data_type, date))
        if conf.tickers is None and conf.top_k_stocks > 0:
            conf.tickers = list(df_t.groupby('ticker')['size'].size().sort_values(ascending = False).head(conf.top_k_stocks).index)
        if conf.tickers is not None:
            df = df[df['ticker'].isin(conf.tickers)].reset_index(drop = True)
            df_t = df_t[df_t['ticker'].isin(conf.tickers)].reset_index(drop = True)
            
        ### Trade types:
        unique_trade_conditions = sorted(set(int(num) for sublist in df_t['conditions'].dropna() for num in sublist))
        for num in unique_trade_conditions:
            df_t['trade_condition_%d'%(num)] = df_t['conditions'].apply(lambda x: num in x.tolist() if isinstance(x, np.ndarray) else False)
    
        ### Add dark pools:
        df_t['trade_condition_-1'] = np.where(~df_t['trf_id'].isna(), True, False)
        unique_trade_conditions = unique_trade_conditions + [-1]
        
        ### Quote types and indicators:
        unique_quote_conditions = sorted(set(int(num) for sublist in df['conditions'].dropna() for num in sublist))
        for num in unique_quote_conditions:
            df['quote_condition_%d'%(num)] = df['conditions'].apply(lambda x: num in x.tolist() if isinstance(x, np.ndarray) else False)
        
        unique_indicators = sorted(set(int(num) for sublist in df['indicators'].dropna() for num in sublist))
        for num in unique_indicators:
            df['quote_indicator_%d'%(num)] = df['indicators'].apply(lambda x: num in x.tolist() if isinstance(x, np.ndarray) else False)
        
        df['sip_timestamp'] = pd.to_datetime(df['sip_timestamp'], utc = True)
        df['participant_timestamp'] = pd.to_datetime(df['participant_timestamp'], utc = True)
        df['trf_timestamp'] = pd.to_datetime(df['trf_timestamp'], utc = True)
        df_t['sip_timestamp'] = pd.to_datetime(df_t['sip_timestamp'], utc = True)
        df_t['participant_timestamp'] = pd.to_datetime(df_t['participant_timestamp'], utc = True)
        df_t['trf_timestamp'] = pd.to_datetime(df_t['trf_timestamp'], utc = True)
        
        ### This is our target (trade condition 8 == 'Closing Prints'):
        try:
            df_t['daily_close_target'] = df_t['ticker'].map(df_t.loc[df_t['trade_condition_8'], ['ticker', 'price']].set_index('ticker')['price'].to_dict())
            df_t['daily_close_size'] = df_t['ticker'].map(df_t.loc[df_t['trade_condition_8'], ['ticker', 'size']].set_index('ticker')['size'].to_dict())
        except Exception as e:
            print('Error fetching closing prints on %s'%(date))
            df_t['daily_close_target'] = None
            df_t['daily_close_size'] = None

        ### Now we can drop times after 16:00:
        
        eastern = pytz.timezone("US/Eastern")
        auction_end_time_utc = eastern.localize(pd.to_datetime('%sT16:00:00'%(date))).astimezone(pytz.utc)
        df = df[df['participant_timestamp'] <= auction_end_time_utc].reset_index(drop = True)
        df_t = df_t[df_t['participant_timestamp'] <= auction_end_time_utc].reset_index(drop = True)
        
        ### Save some memory:
        assert (~df['trf_timestamp'].isna()).sum() == 0
        del df['trf_timestamp']
        df['tape'] = df['tape'].astype('int8')
        df_t['tape'] = df_t['tape'].astype('int8')
        df['bid_exchange'] = df['bid_exchange'].astype('int8')
        df['ask_exchange'] = df['ask_exchange'].astype('int8')
        df_t['exchange'] = df_t['exchange'].astype('int8')
        
        df_t['reporting_delay'] = df_t['sip_timestamp'] - df_t['participant_timestamp']
        if conf.exclude_late_reported_trades:
            df_t['trade_condition_-2'] = np.where(df_t['reporting_delay'] > timedelta(seconds = conf.reporting_delay_threshold_seconds), True, False)
            unique_trade_conditions = unique_trade_conditions + [-2]
        
        ### Features:
        df['mid_price'] = (df['bid_price'] + df['ask_price']) / 2
        df['spread'] = df['ask_price'] - df['bid_price']
        df['top_volume_'] = df['ask_size'] + df['bid_size']
        df['norm_spread'] = df['spread'] / df['mid_price'] ### small
        df['bid_weighted_'] = df['bid_price'] * df['bid_size']
        df['ask_weighted_'] = df['ask_price'] * df['ask_size']
        df['mid_weighted_'] = df['mid_price'] * df['top_volume_']
        df['wap'] = (df['bid_price'] * df['ask_size'] + df['ask_price'] * df['bid_size']) / (df['bid_size'] + df['ask_size'])
        df['ob_imbalance'] = (df['ask_size'] - df['bid_size']) / (df['ask_size'] + df['bid_size'])
        df['spread_times_imbalance'] = df['norm_spread'] * df['ob_imbalance']
            
        print((df['ask_exchange'] == df['bid_exchange']).value_counts())
        
        all_trade_conditions = set([int(c.replace('trade_condition_', '')) for c in df_t.columns if c.startswith('trade_condition_')])
        trade_conditions_to_remove_price = trade_conditions_to_remove_price.intersection(all_trade_conditions)
        trade_conditions_to_remove_volume = trade_conditions_to_remove_volume.intersection(all_trade_conditions)
        trade_conditions_to_drop = trade_conditions_to_remove_price.intersection(trade_conditions_to_remove_volume).difference(trade_conditions_specials) ### Keep specials (TRF, odd lots etc) 
        trade_conditions_to_drop_cols = ['trade_condition_%d'%(t) for t in trade_conditions_to_drop]
        trade_conditions_to_remove_price_cols = ['trade_condition_%d'%(t) for t in trade_conditions_to_remove_price]
        trade_conditions_to_remove_volume_cols = ['trade_condition_%d'%(t) for t in trade_conditions_to_remove_volume]
        print('Dropping %d trades with conditions %s (%s)'%(df_t[trade_conditions_to_drop_cols].any(axis=1).sum(),
                                                           str(trade_conditions_to_drop),
                                                           str([trade_conditions_names[tc] for tc in trade_conditions_to_drop])))
        
        df_t = df_t[~df_t[trade_conditions_to_drop_cols].any(axis=1)].reset_index(drop = True)
        
        df_t['include_for_price'] = ~(df_t[trade_conditions_to_remove_price_cols].any(axis=1))
        df_t['include_for_volume'] = ~(df_t[trade_conditions_to_remove_volume_cols].any(axis=1))
        
        print('Ignoring for price calculations %d trades with conditions %s (%s)'%((~df_t['include_for_price']).sum(),
                                                            str(trade_conditions_to_remove_price),
                                                            str([trade_conditions_names[tc] for tc in trade_conditions_to_remove_price])))
        print('Ignoring for volume calculations %d trades with conditions %s (%s)'%((~df_t['include_for_volume']).sum(),
                                                            str(trade_conditions_to_remove_volume),
                                                            str([trade_conditions_names[tc] for tc in trade_conditions_to_remove_volume])))    
        
        df['second'] = df['participant_timestamp'].dt.ceil('s') ### Exchange's local timestamp
        df = df.sort_values(by=['ticker', 'participant_timestamp', 'sip_timestamp']).reset_index(drop = True) ### 'second'

        grouped = df.groupby(['ticker', 'second'])
        start_time_aggr_ = time.time()
        bid_ohlc = grouped['bid_price'].ohlc()[['high', 'low', 'close']].add_prefix('bid_')
        print('Aggregate bid_price_ohlc took %.2f minutes'%((time.time() - start_time_aggr_) / 60))
        start_time_aggr_ = time.time()
        ask_ohlc = grouped['ask_price'].ohlc()[['high', 'low', 'close']].add_prefix('ask_')
        print('Aggregate ask_price_ohlc took %.2f minutes'%((time.time() - start_time_aggr_) / 60))
        start_time_aggr_ = time.time()
        wap_ohlc = grouped['wap'].ohlc()[['high', 'low', 'close']].add_prefix('wap_')
        print('Aggregate wap_ohlc took %.2f minutes'%((time.time() - start_time_aggr_) / 60))
        start_time_aggr_ = time.time()
        mid_ohlc = grouped['mid_price'].ohlc()[['close']].add_prefix('mid_')
        print('Aggregate mid_price_ohlc took %.2f minutes'%((time.time() - start_time_aggr_) / 60))
        start_time_aggr_ = time.time()
        vwa = grouped.agg({
                            'bid_weighted_': 'sum',
                            'bid_size': 'sum',
                            'ask_weighted_': 'sum',
                            'ask_size': 'sum',
                            'mid_weighted_': 'sum',
                            'top_volume_': 'sum',
                            'wap': 'mean'
                        })
        print('Aggregate vwa took %.2f minutes'%((time.time() - start_time_aggr_) / 60))
        start_time_aggr_ = time.time()
        vwa['vwa_bid'] = vwa['bid_weighted_'] / vwa['bid_size']
        vwa['vwa_ask'] = vwa['ask_weighted_'] / vwa['ask_size']
        vwa['vwa_mid'] = vwa['mid_weighted_'] / vwa['top_volume_']
        vwa['no_updates'] = grouped['wap'].apply(len)
        vwa.rename(columns={'wap': 'wap_mean'}, inplace = True)
        vwa.drop(['bid_weighted_', 'ask_weighted_', 'top_volume_', 'mid_weighted_', 'bid_size', 'ask_size'], axis = 1, inplace = True)
        
        moments_df = grouped.agg(
                                bid_size_mean=('bid_size', 'mean'), bid_size_std=('bid_size', 'std'), bid_size_skew=('bid_size', 'skew'), ### bid_size_kurt=('bid_size', lambda x: kurtosis(x, bias=False)),
                                ask_size_mean=('ask_size', 'mean'), ask_size_std=('ask_size', 'std'), ask_size_skew=('ask_size', 'skew'), ### ask_size_kurt=('ask_size', lambda x: kurtosis(x, bias=False)),
                                wap_std=('wap', 'std'), wap_skew=('wap', 'skew'), ### wap_kurt=('wap', lambda x: kurtosis(x, bias=False)),
                                spread_mean=('spread', 'mean'), spread_std=('spread', 'std'), spread_skew=('spread', 'skew'),
                                norm_spread_mean=('norm_spread', 'mean'), norm_spread_std=('norm_spread', 'std'), norm_spread_skew=('norm_spread', 'skew'),
                                ob_imbalance_mean=('ob_imbalance', 'mean'), ob_imbalance_std=('ob_imbalance', 'std'), ob_imbalance_skew=('ob_imbalance', 'skew'),
                                spread_times_imbalance_mean=('spread_times_imbalance', 'mean'), spread_times_imbalance_std=('spread_times_imbalance', 'std'), spread_times_imbalance_skew=('spread_times_imbalance', 'skew'),
                            )
        print('Aggregate moments took %.2f minutes'%((time.time() - start_time_aggr_) / 60))
        start_time_aggr_ = time.time()
        
        agg_df = pd.concat([bid_ohlc, ask_ohlc, mid_ohlc, wap_ohlc, vwa, moments_df], axis=1) ### .reset_index()
        
        df_t['second'] = df_t['participant_timestamp'].dt.ceil('s') ### Exchange's local timestamp
        df_t['weighted_price_'] = df_t['price'] * df_t['size']
        df_t = df_t.sort_values(by=['ticker', 'second', 'participant_timestamp']).reset_index(drop = True)
        grouped_t_price = df_t[df_t['include_for_price']].groupby(['ticker', 'second'])
        
        agg_df_t_price = grouped_t_price.agg(
                                no_trades=('price', 'count'),
                                volume_sum=('size', 'sum'),
                                volume_mean=('size', 'mean'),
                                volume_std=('size', 'std'),
                                volume_skew=('size', 'skew'),
                                volume_max=('size', 'max'),
    ###                            volume_kurt=('size', lambda x: kurtosis(x, bias=False)),
                                price_low=('price', 'min'),
                                price_high=('price', 'max'),
                                price_open=('price', 'first'),
                                price_close=('price', 'last'),
                                price_mean=('price', 'mean'),
                                price_std=('price', 'std'),
                                price_skew=('price', 'skew'),
                                weighted_price_sum_=('weighted_price_', 'sum'),
    ###                            price_kurt=('price', lambda x: kurtosis(x, bias=False)),
    #####                            vwap=('price', lambda x: (x * df_t.loc[x.index, 'size']).sum() / df_t.loc[x.index, 'size'].sum()),
                                reporting_delay_mean=('reporting_delay', 'mean'),
                                daily_close_target=('daily_close_target', 'last'),
                                daily_close_size=('daily_close_size', 'last')
                            )   

        agg_df_t_price['avg_trade_size'] = agg_df_t_price['volume_sum'] / agg_df_t_price['no_trades']
        agg_df_t_price['vwap'] = agg_df_t_price['weighted_price_sum_'] / agg_df_t_price['volume_sum']
        agg_df_t_price.drop(['weighted_price_sum_'], axis = 1, inplace = True)

        print('Aggregate agg_df_t_price took %.2f minutes'%((time.time() - start_time_aggr_) / 60))
        start_time_aggr_ = time.time()

        if conf.compute_irregular_feats:
            grouped_t_volume = df_t[df_t['include_for_volume']].groupby(['ticker', 'second'])
            agg_df_t_volume = grouped_t_volume.agg(
                                    no_trades=('price', 'count'),
                                    volume_sum=('size', 'sum'),
                                    volume_mean=('size', 'mean'),
                                    volume_std=('size', 'std'),
                                    volume_skew=('size', 'skew'),
                                    volume_max=('size', 'max'),
        ###                            volume_kurt=('size', lambda x: kurtosis(x, bias=False)),
                                    price_low=('price', 'min'),
                                    price_high=('price', 'max'),
                                    price_open=('price', 'first'),
                                    price_close=('price', 'last'),
                                    price_mean=('price', 'mean'),
                                    price_std=('price', 'std'),
                                    price_skew=('price', 'skew'),
                                    weighted_price_sum_=('weighted_price_', 'sum'),
        ###                            price_kurt=('price', lambda x: kurtosis(x, bias=False)),
        #####                            vwap=('price', lambda x: (x * df_t.loc[x.index, 'size']).sum() / df_t.loc[x.index, 'size'].sum()),
                                )
            agg_df_t_volume['avg_trade_size'] = agg_df_t_volume['volume_sum'] / agg_df_t_volume['no_trades']
            agg_df_t_volume['vwap'] = agg_df_t_volume['weighted_price_sum_'] / agg_df_t_volume['volume_sum']
            agg_df_t_volume.drop(['weighted_price_sum_'], axis = 1, inplace = True)

            print('Aggregate agg_df_t_volume took %.2f minutes'%((time.time() - start_time_aggr_) / 60))
            start_time_aggr_ = time.time()
            
        df_t.drop(['weighted_price_'], axis = 1, inplace = True)
        
        ### Reindex everything in case we have seconds with missing trades for some symbols:
        
        tickers = sorted(set(agg_df.index.get_level_values('ticker')) | set(agg_df_t_price.index.get_level_values('ticker')))
        seconds = pd.date_range(
            start=min(agg_df.index.get_level_values('second').min(), agg_df_t_price.index.get_level_values('second').min()),
            end=max(agg_df.index.get_level_values('second').max(), agg_df_t_price.index.get_level_values('second').max()),
            freq='1s'
        )
        
        full_index = pd.MultiIndex.from_product([tickers, seconds], names=['ticker', 'second'])
    
        agg_df = agg_df.reindex(full_index) ### .groupby(level=0).ffill()

        agg_df_t_price = agg_df_t_price.reindex(full_index)
        if conf.compute_irregular_feats:
            agg_df_t_volume = agg_df_t_volume.reindex(full_index)
        
        if conf.compute_irregular_feats:
            ### We compute what ratio of {no_trades, volume, price, vwap, std etc} comes from "irregular" trades
            ### (trades with indicators not used for price calculation, e.g. 'derivatively priced', 'average price trade' etcs)
            common_cols = [c for c in agg_df_t_price.columns if c in agg_df_t_volume.columns]
            agg_df_t_irregular = (1.0 - agg_df_t_price[common_cols] / agg_df_t_volume[common_cols]).add_prefix('ratio_irregular_')
            ### We only compute features from "regular" trades after this:
            del agg_df_t_volume
                
        agg_df_merged = agg_df.merge(agg_df_t_price, how='left', left_index=True, right_index=True)

        if conf.compute_irregular_feats:
            agg_df_merged = agg_df_merged.merge(agg_df_t_irregular, how='left', left_index=True, right_index=True)
        
        df = df.sort_values(['participant_timestamp', 'ticker']).reset_index(drop=True)
        df_t = df_t.sort_values(['participant_timestamp', 'ticker']).reset_index(drop=True)
            
        trade_cols = ['ticker', 'participant_timestamp', 'sip_timestamp', 'trf_timestamp',
                      'price', 'size', 'include_for_price', 'include_for_volume',
                      'daily_close_target', 'daily_close_size', 'reporting_delay'] + \
                      ['trade_condition_%d'%(num) for num in unique_trade_conditions]
        quote_cols = ['ticker', 'participant_timestamp', 'bid_price', 'ask_price', 'bid_size', 'ask_size',
                      'mid_price', 'wap', 'spread', 'norm_spread', 'ob_imbalance', 'spread_times_imbalance'] + \
                        ['quote_condition_%d'%(num) for num in unique_quote_conditions] + \
                        ['quote_indicator_%d'%(num) for num in unique_indicators]
        
        merged_df = pd.merge_asof(df_t[trade_cols],
                      df[quote_cols],
                      on='participant_timestamp', by='ticker', direction='backward', allow_exact_matches=True)
        
        merged_df['second'] = merged_df['participant_timestamp'].dt.ceil('s')
        
        ### Merge vwap:
        ### TO DO: Do this more accurately, including all trades that happened in the second preceding each tick timestamp, excluding the current trade
        merged_df = merged_df.merge(agg_df_t_price.reset_index()[['ticker', 'second', 'vwap']], on = ['ticker', 'second'], how = 'left')

        print('Merging took %.2f minutes'%((time.time() - start_time_aggr_) / 60))
        
        start_time_aggr = time.time()
        print('Aggregates took %.2f minutes'%((start_time_aggr - start_time) / 60))
        
        include_for_price_mask = merged_df['include_for_price']
                    
        for idx, aggression_cutoff in enumerate(conf.aggression_cutoffs):
            print('Doing aggression / signed volume features based on %s...'%(aggression_cutoff))
            agression_suffix = '%s_%.1f'%(aggression_cutoff, conf.aggression_margin)
            aggression_col = 'aggression_%s'%(agression_suffix)
            aggression_magnitude_col = 'aggression_magnitude_%s'%(agression_suffix)
            squared_aggression_magnitude_col = 'sq_aggression_magnitude_%s'%(agression_suffix)
            nonlin_aggression_magnitude_col = 'nl_aggression_magnitude_%s'%(agression_suffix)
            hard_aggression_magnitude_col = 'hard_aggression_magnitude_%s'%(agression_suffix)    
            start_time_aggr_ = time.time()
            merged_df[aggression_col] = classify_trade_vectorized(merged_df, margin=conf.aggression_margin, cutoff_col=aggression_cutoff)
            print('Aggregate aggression_col took %.2f minutes'%((time.time() - start_time_aggr_) / 60))
            start_time_aggr_ = time.time()
            merged_df[aggression_magnitude_col] = np.where(merged_df['spread'] > 0, (merged_df['price'] - merged_df[aggression_cutoff]) / merged_df['spread'], 0)
            print('Aggregate aggression_magnitude_col took %.2f minutes'%((time.time() - start_time_aggr_) / 60))
            start_time_aggr_ = time.time()
            merged_df[hard_aggression_magnitude_col] = np.where(merged_df[aggression_col].abs() == 2, merged_df[aggression_magnitude_col], 0)
            print('Aggregate hard_aggression_magnitude_col took %.2f minutes'%((time.time() - start_time_aggr_) / 60))
            start_time_aggr_ = time.time()
            merged_df[squared_aggression_magnitude_col] = compute_nonlinear_aggression_vectorized(merged_df, aggression_cutoff,
                                                lower_margin=0.0,
                                                upper_margin=2.0,
                                                trade_through_exponent=2.0,
                                                trade_through_coeff=1.0)
            print('Aggregate squared_aggression_magnitude_col took %.2f minutes'%((time.time() - start_time_aggr_) / 60))
            start_time_aggr_ = time.time()
            merged_df[nonlin_aggression_magnitude_col] = compute_nonlinear_aggression_vectorized(merged_df, aggression_cutoff,
                                                lower_margin=0.0,
                                                upper_margin=2.0,
                                                trade_through_exponent=1.0,
                                                trade_through_coeff=2.0)
            print('Aggregate nonlin_aggression_magnitude_col took %.2f minutes'%((time.time() - start_time_aggr_) / 60))
            merged_df['signed_volume_%s'%(agression_suffix)] = merged_df[aggression_col] * merged_df['size'] / 2
            merged_df['signed_magnitude_volume_%s'%(agression_suffix)] = merged_df[aggression_magnitude_col] * merged_df['size']
            merged_df['signed_hard_magnitude_volume_%s'%(agression_suffix)] = merged_df[hard_aggression_magnitude_col] * merged_df['size']
            merged_df['signed_sq_magnitude_volume_%s'%(agression_suffix)] = merged_df[squared_aggression_magnitude_col] * merged_df['size']
            merged_df['signed_nl_magnitude_volume_%s'%(agression_suffix)] = merged_df[nonlin_aggression_magnitude_col] * merged_df['size']
            
            if idx == 0:
                merged_df['hard_signed_volume'] = np.where(merged_df[aggression_col].abs() == 2, merged_df['signed_volume_%s'%(agression_suffix)], 0)
            ### Normalize by opposite side depth:
            signed_vol_cols = ['signed_volume_%s'%(agression_suffix),
                               'signed_magnitude_volume_%s'%(agression_suffix),
                               'signed_hard_magnitude_volume_%s'%(agression_suffix),
                               'signed_sq_magnitude_volume_%s'%(agression_suffix),
                               'signed_nl_magnitude_volume_%s'%(agression_suffix)
                               ] + (['hard_signed_volume'] if idx == 0 else [])
            for signed_vol_col in signed_vol_cols:
                merged_df['%s_rel_opposite_depth'%(signed_vol_col)] = merged_df[signed_vol_col] / (np.where(merged_df[signed_vol_col] > 0, merged_df['ask_size'], merged_df['bid_size']))
                merged_df.loc[merged_df[signed_vol_col] == 0, '%s_rel_opposite_depth'%(signed_vol_col)] = 0
            
            merged_df['is_buy'] = (merged_df[aggression_col] == 2).astype(int)
            merged_df['is_sell'] = (merged_df[aggression_col] == -2).astype(int)
            merged_df['is_ambiguous_buy'] = (merged_df[aggression_col] == 1).astype(int)
            merged_df['is_ambiguous_sell'] = (merged_df[aggression_col] == -1).astype(int)
            merged_df['is_ambiguous'] = (merged_df[aggression_col].abs() < 2).astype(int)
            
            ### For aggregated aggression features, we only consider "regular" trades (include_for_price == True):
            start_time_aggr_ = time.time()
            merged_df['buy_size_'] = np.where(merged_df['is_buy'] == 1, merged_df['size'], 0)
            merged_df['sell_size_'] = np.where(merged_df['is_sell'] == 1, merged_df['size'], 0)
            merged_df['ambiguous_buy_size_'] = np.where(merged_df['is_ambiguous_buy'] == 1, merged_df['size'], 0)
            merged_df['ambiguous_sell_size_'] = np.where(merged_df['is_ambiguous_sell'] == 1, merged_df['size'], 0)
            agg_aggr_m = merged_df[include_for_price_mask].groupby(['ticker', 'second']).agg(
                n_trades=('price', 'count'),
                n_buy=('is_buy', 'sum'),
                n_sell=('is_sell', 'sum'),
                n_ambiguous_buy=('is_ambiguous_buy', 'sum'),
                n_ambiguous_sell=('is_ambiguous_sell', 'sum'),
                n_ambiguous=('is_ambiguous', 'sum'),
                total_volume = ('size', 'sum'),
                buy_volume=('buy_size_', 'sum'), ### ('size', lambda x: x[merged_df.loc[x.index, 'is_buy'] == 1].sum()),
                sell_volume=('sell_size_', 'sum'), ### ('size', lambda x: x[merged_df.loc[x.index, 'is_sell'] == 1].sum()),
                ambiguous_buy_volume=('ambiguous_buy_size_', 'sum'), ### ('size', lambda x: x[merged_df.loc[x.index, 'is_ambiguous_buy'] == 1].sum()),
                ambiguous_sell_volume=('ambiguous_sell_size_', 'sum'), ### ('size', lambda x: x[merged_df.loc[x.index, 'is_ambiguous_sell'] == 1].sum()),
                aggression_mean=(aggression_col, 'mean'),
                aggression_std=(aggression_col, 'std'),
                aggression_magnitude_mean=(aggression_magnitude_col, 'mean'),
                aggression_magnitude_std=(aggression_magnitude_col, 'std'),
                hard_aggression_magnitude_mean=(hard_aggression_magnitude_col, 'mean'),
                hard_aggression_magnitude_std=(hard_aggression_magnitude_col, 'std'),
                squared_aggression_magnitude_mean=(squared_aggression_magnitude_col, 'mean'),
                squared_aggression_magnitude_std=(squared_aggression_magnitude_col, 'std'),
                nonlin_aggression_magnitude_mean=(squared_aggression_magnitude_col, 'mean'),
                nonlin_aggression_magnitude_std=(squared_aggression_magnitude_col, 'std'),
                signed_volume=('signed_volume_%s'%(agression_suffix), 'sum'),
                signed_volume_std=('signed_volume_%s'%(agression_suffix), 'std'),
                signed_magnitude_volume=('signed_magnitude_volume_%s'%(agression_suffix), 'sum'),
                signed_magnitude_volume_std=('signed_magnitude_volume_%s'%(agression_suffix), 'std'),
                signed_hard_magnitude_volume=('signed_hard_magnitude_volume_%s'%(agression_suffix), 'sum'),
                signed_hard_magnitude_volume_std=('signed_hard_magnitude_volume_%s'%(agression_suffix), 'std'),
                signed_sq_magnitude_volume=('signed_sq_magnitude_volume_%s'%(agression_suffix), 'sum'),
                signed_sq_magnitude_volume_std=('signed_sq_magnitude_volume_%s'%(agression_suffix), 'std'),
                signed_nl_magnitude_volume=('signed_nl_magnitude_volume_%s'%(agression_suffix), 'sum'),
                signed_nl_magnitude_volume_std=('signed_nl_magnitude_volume_%s'%(agression_suffix), 'std'),
                signed_volume_rel_opposite_depth=('signed_volume_%s_rel_opposite_depth'%(agression_suffix), 'sum'),
                signed_volume_rel_opposite_depth_std=('signed_volume_%s_rel_opposite_depth'%(agression_suffix), 'std'),
                signed_magnitude_volume_rel_opposite_depth=('signed_magnitude_volume_%s_rel_opposite_depth'%(agression_suffix), 'sum'),
                signed_magnitude_volume_rel_opposite_depth_std=('signed_magnitude_volume_%s_rel_opposite_depth'%(agression_suffix), 'std'),
                signed_hard_magnitude_volume_rel_opposite_depth=('signed_hard_magnitude_volume_%s_rel_opposite_depth'%(agression_suffix), 'sum'),
                signed_hard_magnitude_volume_rel_opposite_depth_std=('signed_hard_magnitude_volume_%s_rel_opposite_depth'%(agression_suffix), 'std'),
                signed_sq_magnitude_volume_rel_opposite_depth=('signed_sq_magnitude_volume_%s_rel_opposite_depth'%(agression_suffix), 'sum'),
                signed_sq_magnitude_volume_rel_opposite_depth_std=('signed_sq_magnitude_volume_%s_rel_opposite_depth'%(agression_suffix), 'std'),
                signed_nl_magnitude_volume_rel_opposite_depth=('signed_nl_magnitude_volume_%s_rel_opposite_depth'%(agression_suffix), 'sum'),
                signed_nl_magnitude_volume_rel_opposite_depth_std=('signed_nl_magnitude_volume_%s_rel_opposite_depth'%(agression_suffix), 'std')
            )
            merged_df.drop(['buy_size_', 'sell_size_', 'ambiguous_buy_size_', 'ambiguous_sell_size_'], axis = 1, inplace = True)
            agg_aggr_m.rename(columns={c:c.replace('_volume', '_volume_%s'%(agression_suffix)).replace('aggression_', 'aggression_%s_'%(agression_suffix)) for c in agg_aggr_m.columns if c.startswith('signed_') or c.startswith('aggression_') or c.startswith('hard_aggression_')}, inplace = True)
            print('Aggregate agg_aggr_m took %.2f minutes'%((time.time() - start_time_aggr_) / 60))
    
            start_time_aggr_ = time.time()
            if idx == 0:
                agg_aggr_m['pct_buy_trades'] = agg_aggr_m['n_buy'] / agg_aggr_m['n_trades']
                agg_aggr_m['pct_sell_trades'] = agg_aggr_m['n_sell'] / agg_aggr_m['n_trades']
                agg_aggr_m['pct_ambiguous_trades'] = agg_aggr_m['n_ambiguous'] / agg_aggr_m['n_trades']
                agg_aggr_m['pct_aggression_diff_trades'] = (agg_aggr_m['n_buy'] - agg_aggr_m['n_sell']) / agg_aggr_m['n_trades']
                ### Compute percentages of "special" trade types (intermarket sweeps, odd lots, TRF trades etc)
                agg_aggr_m_extra = merged_df[include_for_price_mask].groupby(['ticker', 'second']).agg(
                            hard_signed_volume=('hard_signed_volume', 'sum'),
                            hard_signed_volume_std=('hard_signed_volume', 'std'),
                            ratio_odd_lots=('trade_condition_37', 'mean'),
                            ratio_intermarket_sweeps=('trade_condition_14', 'mean'),
                            ratio_trade_through_exempts=('trade_condition_41', 'mean'),
                            ratio_trf_trades=('trade_condition_-1', 'mean'),
                            )            
                agg_aggr_m = agg_aggr_m.merge(agg_aggr_m_extra, how='left', left_index=True, right_index=True)
                all_tconditions = [c for c in merged_df.columns if c.startswith('trade_condition_')]
                agg_aggr_m['ratio_no_conditions'] = (merged_df[(include_for_price_mask) & (~merged_df[all_tconditions].any(axis=1))].groupby(['ticker', 'second'])['price'].size().reindex(agg_aggr_m.index) / agg_aggr_m['n_trades']).fillna(0.0)
                agg_aggr_m['ratio_volume_no_conditions'] = (merged_df[(include_for_price_mask) & (~merged_df[all_tconditions].any(axis=1))].groupby(['ticker', 'second'])['size'].sum().reindex(agg_aggr_m.index) / agg_aggr_m['total_volume']).fillna(0.0)
                agg_aggr_m['ratio_volume_odd_lots'] = (merged_df[(include_for_price_mask) & (merged_df['trade_condition_37'])].groupby(['ticker', 'second'])['size'].sum().reindex(agg_aggr_m.index) / agg_aggr_m['total_volume']).fillna(0.0)
                agg_aggr_m['ratio_volume_intermarket_sweeps'] = (merged_df[(include_for_price_mask) & (merged_df['trade_condition_14'])].groupby(['ticker', 'second'])['size'].sum().reindex(agg_aggr_m.index) / agg_aggr_m['total_volume']).fillna(0.0)
                agg_aggr_m['ratio_volume_trade_through_exempts'] = (merged_df[(include_for_price_mask) & (merged_df['trade_condition_41'])].groupby(['ticker', 'second'])['size'].sum().reindex(agg_aggr_m.index) / agg_aggr_m['total_volume']).fillna(0.0)
                agg_aggr_m['ratio_volume_trf_trades'] = (merged_df[(include_for_price_mask) & (merged_df['trade_condition_-1'])].groupby(['ticker', 'second'])['size'].sum().reindex(agg_aggr_m.index) / agg_aggr_m['total_volume']).fillna(0.0)
            print('Aggregate agg_aggr_m_extra took %.2f minutes'%((time.time() - start_time_aggr_) / 60))
            start_time_aggr_ = time.time()
                
            agg_aggr_m['pct_ambiguous_buy_trades_%s'%(agression_suffix)] = agg_aggr_m['n_ambiguous_buy'] / agg_aggr_m['n_trades']
            agg_aggr_m['pct_ambiguous_sell_trades_%s'%(agression_suffix)] = agg_aggr_m['n_ambiguous_sell'] / agg_aggr_m['n_trades']
            agg_aggr_m['pct_aggression_diff_trades_%s'%(agression_suffix)] = agg_aggr_m['pct_ambiguous_buy_trades_%s'%(agression_suffix)] - agg_aggr_m['pct_ambiguous_sell_trades_%s'%(agression_suffix)]
            agg_aggr_m['signed_ambiguous_volume_%s'%(agression_suffix)] = agg_aggr_m['ambiguous_buy_volume'] - agg_aggr_m['ambiguous_sell_volume']
            
            ### Normalization:
            
            signed_vol_cols = ['signed_volume_%s'%(agression_suffix),
                               'signed_magnitude_volume_%s'%(agression_suffix),
                               'signed_hard_magnitude_volume_%s'%(agression_suffix),
                               'signed_sq_magnitude_volume_%s'%(agression_suffix),
                               'signed_nl_magnitude_volume_%s'%(agression_suffix),
                               'signed_ambiguous_volume_%s'%(agression_suffix)]
            if idx == 0:
                signed_vol_cols = signed_vol_cols + ['hard_signed_volume']
            
            ### Normalize by total candle volume:
            for signed_vol_col in signed_vol_cols:
                agg_aggr_m['%s_rel_vol'%(signed_vol_col)] = agg_aggr_m[signed_vol_col] / agg_aggr_m['total_volume']
            
            ### Normalize by longer term rolling average trade size (e.g. 10 seconds?)
            start_time_aggr_ = time.time()
            rolling_avg = agg_aggr_m.groupby('ticker')['total_volume'].rolling(window=conf.vol_rolling_window_seconds, min_periods=1).mean().reset_index(level=0, drop=True) ### .rename('rolling_avg_vol')
            for signed_vol_col in signed_vol_cols:
                agg_aggr_m['%s_rel_rvol'%(signed_vol_col)] = agg_aggr_m[signed_vol_col] / rolling_avg
            print('Aggregate rolling_avg took %.2f minutes'%((time.time() - start_time_aggr_) / 60))
            
            agg_aggr_m.drop(['n_trades', 'n_buy', 'n_sell', 'n_ambiguous_buy', 'n_ambiguous_sell', 'n_ambiguous', 'total_volume', 'buy_volume', 'sell_volume', 'ambiguous_buy_volume', 'ambiguous_sell_volume'], axis = 1, inplace = True)
            
            agg_aggr_m = agg_aggr_m.reindex(full_index) ### .groupby(level=0).ffill()
            
            agg_df_merged = agg_df_merged.merge(agg_aggr_m, how='left', left_index=True, right_index=True)
            
            end_time_aggr = time.time()
            print('... took %.2f minutes'%((end_time_aggr - start_time_aggr) / 60))
            start_time_aggr = end_time_aggr
    
        ### Merge in imbalance data:
        
        tickers = list(merged_df['ticker'].unique())
        
        exchanges = ['XNAS.ITCH', 'XNYS.PILLAR', 'ARCX.PILLAR']
        name_map = {'XNAS.ITCH': 'NASDAQ', 'XNYS.PILLAR': 'NYSE', 'ARCX.PILLAR': 'ARCA'}
        
        dfs = {}
        for exchange in exchanges:
            files = sorted(glob.glob('%s/imbalance_snp_%s_%s*.pkt'%(conf.imbalances_folder, exchange, date)))
            print('Exchange %s: %d files'%(exchange, len(files)))
            if len(files) == 0:
                continue
            dfs[exchange] = pd.concat([pd.read_parquet(f) for f in files]).reset_index(drop = True)
            dfs[exchange]['exchange'] = name_map[exchange]
        if len(dfs) == 0:
            print('Err: No imbalance data for date %s!'%(date))
            continue
        imb_df = pd.concat(list(dfs.values())).reset_index(drop=True)
        del dfs
        gc.collect()
        
        imb_df['listed_exchange'] = imb_df['symbol'].map(snp_df[['Symbol', 'listed']].set_index('Symbol')['listed'].to_dict())
        imb_df['listed_exchange'] = imb_df['listed_exchange'].map({'XNAS': 'NASDAQ', 'XNYS': 'NYSE', 'BATS': 'BATS', 'ARCX': 'ARCA'})
        imb_df['date'] = pd.to_datetime(pd.to_datetime(imb_df['ts_event']).dt.date)
        top_exchanges = imb_df.loc[imb_df.groupby(['symbol', 'date'])['paired_qty'].idxmax()]
        top_exchanges.rename(columns={'exchange': 'top_exchange'}, inplace = True)
        imb_df = imb_df.merge(top_exchanges[['symbol', 'date', 'top_exchange']], on=['symbol', 'date'], how='left')
        
        odd_symbols = imb_df.loc[(imb_df['top_exchange'] != imb_df['listed_exchange']), 'symbol'].unique()
        print('Excluding symbols for which exchange with most auction liquidity according to DataBento != primary listing exchange: ', odd_symbols)
        print(imb_df.loc[imb_df['symbol'].isin(odd_symbols), :].groupby('symbol')[['listed_exchange', 'top_exchange', 'paired_qty']].max())
        tickers = [t for t in tickers if t not in odd_symbols]
        ### TO DO: Use secondary auctions as well (imb_df['exchange'] != imb_df['listed_exchange']))?
        imb_df = imb_df[(imb_df['date'] == date) &
                        (imb_df['symbol'].isin(tickers)) &
                        (imb_df['auction_type'] == 'C') &
                        (imb_df['exchange'] == imb_df['listed_exchange'])].reset_index(drop = True)
        ### Optionally set cont_book_clr_price / auct_interest_clr_price == 0.0 to np.nan:
        if conf.set_nan_clr_prices:
            imb_df.loc[imb_df['auct_interest_clr_price'] == 0.0, 'auct_interest_clr_price'] = np.nan
            imb_df.loc[imb_df['cont_book_clr_price'] == 0.0, 'cont_book_clr_price'] = np.nan

        imb_df['rel_imbalance_ref_far'] = (imb_df['ref_price'] - imb_df['cont_book_clr_price']) / imb_df['ref_price']
        imb_df['rel_imbalance_ref_close'] = (imb_df['ref_price'] - imb_df['auct_interest_clr_price']) / imb_df['ref_price']
        imb_df['side'] = imb_df['side'].map({'B': 1.0, 'A': -1.0, 'N': 0.0})
        imb_df['total_imbalance_qty'] = imb_df['side'] * imb_df['total_imbalance_qty']
        ### Auction book imbalance features (normalized):
        ### imbalance_qty / paired_qty:
        imb_df['auc_imbalance_paired'] = imb_df['total_imbalance_qty'] / imb_df['paired_qty']
        ### log(sell_vol / buy_vol) [/ paired_qty]:
        imb_df['buy_qty'] = (imb_df['paired_qty'] + imb_df['total_imbalance_qty']) / 2
        imb_df['sell_qty'] = (imb_df['paired_qty'] - imb_df['total_imbalance_qty']) / 2
        imb_df['auc_imbalance_log_ratio'] = np.log(imb_df['buy_qty'] / imb_df['sell_qty'])
        ### TO DO: After multi-day aggregation, normalize imbalances by Mean(closing volume past N days) rather than paired_qty, e.g.:
        ### - total_imbalance_qty / Mean(closing volume past N days):
        ### imb_df['auc_imbalance_log_mean_vol'] = imb_df['total_imbalance_qty'] / Mean(closing volume past N days)
        ### - imbalance_sign * log(total_imbalance_qty / Mean(closing volume past N days)):
        ### imb_df['auc_imbalance_log_mean_vol'] = imb_df['side'] * np.log(imb_df['total_imbalance_qty'].abs() / Mean(closing volume past N days))
        ### 
        ### Bad ideas:
        ### log(sell_vol / buy_vol) / Mean(closing volume past N days) => bad numerically
        ### - imbalance_sign * log(imbalance_qty) / paired_qty:
        ### imb_df['auc_imbalance_log_paired'] = imb_df['side'] * np.log(imb_df['total_imbalance_qty'].abs()) / imb_df['paired_qty']  => bad numerically    
        
        ### Columns to use from imbalance data.
        ### Note: DataBento provides a 'significant_imbalance' column, which is venue specific. For Nasdaq, it is a character code 
        ### classifying the "Price Variation Indicator". After EDA, I noticed this is simply the following imbalance: |ref_price - cont_book_clr_price| / ref_price
        ### 'significant_imbalance' is 'L' if this imbalance is < 0.01, '1' between [0.1, 0.2], 2 between [0.2, 0.3], '~' if it cannot be computed (no ref price available) etc
        ### Therefore, this indicator is redundant (we just calculate the imbalance ourselves as a feature)
        imb_df = imb_df.sort_values(['ts_event', 'symbol']).reset_index(drop=True)
        imb_cols = ['ref_price', 'cont_book_clr_price', 'auct_interest_clr_price', 'paired_qty', 'total_imbalance_qty', 'rel_imbalance_ref_far', 'rel_imbalance_ref_close', 'auc_imbalance_paired', 'auc_imbalance_log_ratio'] ### 'ts_event'
        if conf.merge_imbalance_in_raw_data:
            merged_df = pd.merge_asof(merged_df, imb_df[imb_cols], left_on='participant_timestamp', right_on='ts_event', left_by='ticker', right_by='symbol', direction='backward', allow_exact_matches=True)
        agg_df_merged = agg_df_merged.reset_index().sort_values(['second', 'ticker']).reset_index(drop=True)
        
        imb_df['second'] = imb_df['ts_event'].dt.floor('s')
        agg_df_merged = agg_df_merged.merge(imb_df[['symbol', 'second'] + imb_cols], left_on=['ticker', 'second'], right_on=['symbol', 'second'], how = 'left')

        ffill_cols = [c for c in set(imb_cols + conf.ref_prices_agg) if c in agg_df_merged.columns]
        agg_df_merged[ffill_cols] = agg_df_merged.groupby('ticker')[ffill_cols].ffill()
        
        ### 'ref_price' is not always available and > 0.0 during the auction. Calculate a few more imbalances based on other prices:
        if conf.merge_imbalance_in_raw_data:
            ref_prices_raw = ['price', 'mid_price', 'wap', 'vwap']
            for ref_price in ref_prices_raw:
                merged_df['rel_imbalance_%s_far'%(ref_price)] = (merged_df[ref_price] - merged_df['cont_book_clr_price']) / merged_df[ref_price]
         
        for ref_price in conf.ref_prices_agg:
            agg_df_merged['rel_imbalance_%s_far'%(ref_price)] = (agg_df_merged[ref_price] - agg_df_merged['cont_book_clr_price']) / agg_df_merged[ref_price]
    
        ### Compute some relative price and imbalance changes over past 10 seconds, for both the raw and the 1 second aggregated dataframes:
        
        imb_cols = ['rel_imbalance_ref_far', 'rel_imbalance_ref_close', 'auc_imbalance_paired', 'auc_imbalance_log_ratio']
        
        ### This pd.merge_asof is really memory hungry, so optionally skip:
        if conf.compute_raw_10s_imbalance:
            raw_imb_cols = imb_cols + ['rel_imbalance_%s_far'%(ref_price) for ref_price in ref_prices_raw]    
            merged_df_shift = merged_df[['ticker', 'participant_timestamp'] + raw_imb_cols].copy()
            merged_df_shift['participant_timestamp'] = merged_df_shift['participant_timestamp'] + pd.Timedelta(seconds=10)
            merged_df_shift.rename(columns={col:'%s_l10'%(col) for col in raw_imb_cols}, inplace=True)
            merged_df = pd.merge_asof(merged_df, merged_df_shift, on='participant_timestamp', by='ticker', direction='backward')
            for imb_col in raw_imb_cols:
                merged_df['%s_diff10'%(imb_col)] = merged_df[imb_col] - merged_df['%s_l10'%(imb_col)]
            merged_df.drop(['%s_l10'%(col) for col in raw_imb_cols], axis = 1, inplace = True)
            
        os.makedirs(conf.outfolder, exist_ok=True)
        if conf.save_raw_dataframes:
            merged_df.to_parquet(outfile_raw, index = False)
        agg_df_merged.to_parquet(outfile_agg, index = False)
        
        end_time_aggr = time.time()
        print('Imbalance feature calculation took %.2f minutes'%((end_time_aggr - start_time_aggr) / 60))
        
        if conf.cleanup_source:
            for fname in ['%s/%s_quotes_%s_60.00.pkt'%(conf.infolder, conf.data_type, date), '%s/%s_trades_%s_60.00.pkt'%(conf.infolder, conf.data_type, date)]:
                if os.path.exists(fname):
                    os.remove(fname)
    
    print(merged_df)
    print(list(merged_df.columns))
    print(agg_df_merged)
    print(list(agg_df_merged.columns))
    
    if conf.do_plots:
        trade_conditions = list(merged_df[[c for c in merged_df.columns if 'trade_condition_' in c]].sum().sort_values(ascending = False).index)
        quote_conditions = list(merged_df[[c for c in merged_df.columns if 'quote_condition_' in c]].sum().sort_values(ascending = False).index)
        quote_indicators = list(merged_df[[c for c in merged_df.columns if 'quote_indicator_' in c]].sum().sort_values(ascending = False).index)
        
        for cond in trade_conditions: ### trade_conditions + quote_conditions + quote_indicators:
            is_trade_cond = 'trade_condition_' in cond
            is_quote_cond = 'quote_condition_' in cond
            cond_no = int(cond.replace('trade_condition_', '').replace('quote_condition_', '').replace('quote_indicator_', ''))
            cond_str = trade_conditions_names[cond_no] if is_trade_cond else (quote_conditions_names_nbbo [cond_no] if is_quote_cond else cond)
            cond_str = cond_str.replace('/', '_')
            print('We have %d %s with cond = %s'%(merged_df[cond].sum(), 'trades' if is_trade_cond else 'quotes', cond_str))
            if merged_df[cond].sum() > 0:
                for idx, col in enumerate(['aggression_magnitude_mid_price_0.1', 'aggression_magnitude_wap_0.1', 'aggression_magnitude_vwap_0.1']):
                    draw_hist(merged_df[merged_df[cond]], [col], inf_lim = -1.0, sup_lim = 1.0, bins = 100,
                              suffix = '%s_%s_%s_cdetail_%s'%(conf.data_type, date, ticker_str, cond_str),
                              condition = cond_str, total_len = len(merged_df), total_cropped_len = ((merged_df[col] >= -1.0) & (merged_df[col] <= 1.0)))
        
        for idx, col in enumerate(['aggression_magnitude_mid_price_0.1', 'aggression_magnitude_wap_0.1', 'aggression_magnitude_vwap_0.1']):
            draw_hist(merged_df, [col], inf_lim = -1.0, sup_lim = 1.0, bins = 100, suffix = '%s_%s_%s'%(conf.data_type, date, ticker_str))
            draw_hist_cond(merged_df, col, condition_cols = trade_conditions, inf_lim = -1.0, sup_lim = 1.0, bins = 100,
                           suffix = '%s_%s_%s_cond'%(conf.data_type, date, ticker_str))
            cond_str="No_Conditions"
            draw_hist(merged_df[~merged_df[trade_conditions].any(axis=1)], [col], inf_lim = -1.0, sup_lim = 1.0, bins = 100,
                          suffix = '%s_%s_%s_cdetail_%s'%(conf.data_type, date, ticker_str, cond_str),
                          condition = cond_str, total_len = len(merged_df), total_cropped_len = ((merged_df[col] >= -1.0) & (merged_df[col] <= 1.0)))
    
    print('Doing %s took %.2f minutes'%(date, (time.time() - start_time) / 60))
        
print('Execution took %.2f minutes'%((time.time() - start_time_all) / 60))

