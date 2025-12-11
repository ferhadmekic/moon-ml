import polars as pl
import pandas as pd
import numpy as np
from datetime import datetime, timedelta, timezone
import pandas_market_calendars as mcal
from spx_index_components import SPIndexComposition
from polygon import RESTClient
from zoneinfo import ZoneInfo
from typing import Callable, Dict, Tuple, Iterable, Set
from tqdm import tqdm
import pytz
import argparse
import ast
import glob
import os
import gc
import time
import warnings
warnings.filterwarnings(
    "ignore",
    message="Sortedness of columns cannot be checked when 'by' groups provided"
)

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
    ### Which other reference prices (in addition to 'ref_price') to compute imbalance features for:
    ref_prices_agg = ['price_close', 'price_mean', 'mid_close', 'wap_close', 'wap_mean', 'vwap', 'vwa_mid'] ### []
    aggression_types = ['basic', 'magnitude', 'hard', 'squared', 'nonlin']
    compute_irregular_feats = False
    set_nan_clr_prices = True
    save_output = True
    bulk_process = True
    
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
parser.add_argument("--save_output", type=ast.literal_eval, default=conf.save_output, help="")
parser.add_argument("--bulk_process", type=ast.literal_eval, default=conf.bulk_process, help="")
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
    
trade_conditions_interesting = [37, 14, 41, -1] ### odd lots, intermarket sweeps, trade through exempts, trf trades
trade_conditions_extra_bulk = [8, -2] ### daily prints, late reported

quote_conditions_names_bbo = {1: 'Regular Two-Sided Open', 3: 'Slow Ask', 4: 'Slow Bid', 5: 'Slow Bid and Ask', 6: 'Slow Due LRP Bid', 7: 'Slow Due LRP Ask', 9: 'Slow Due Set Slow List Bid Ask', 10: 'Manual Ask Automated Bid', 11: 'Manual Bid Automated Ask', 12: 'Manual Bid and Ask', 13: 'Opening', 14: 'Closing', 15: 'Closed', 16: 'Resume', 17: 'Fast Trading', 18: 'Trading Range Indication', 19: 'Market Maker Quotes Closed', 20: 'Non-Firm', 21: 'News Dissemination', 22: 'Order Influx', 23: 'Order Imbalance', 26: 'Additional Information', 27: 'News Pending', 28: 'Additional Information Due To Related Security', 29: 'Due To Related Security', 30: 'Equipment Changeover', 32: 'No Open No Resume', 40: 'On Demand Auction', 41: 'Cash Only Settlement', 42: 'Next Day Settlement', 43: 'LULD Trading Pause', 71: 'Slow Due LRP Bid and Ask', 81: 'Corrected Price Indication', 82: 'SIP Generated', 84: 'Crossed Market', 85: 'Locked Market', 94: 'CQS Generated'}
quote_conditions_names_nbbo = {1: 'Regular Two-Sided Open', 2: 'Regular One-Sided Open', 3: 'Slow Ask', 4: 'Slow Bid', 5: 'Slow Bid and Ask', 6: 'Slow Due LRP Bid', 7: 'Slow Due LRP Ask', 9: 'Slow Due Set Slow List Bid Ask', 10: 'Manual Ask Automated Bid', 11: 'Manual Bid Automated Ask', 12: 'Manual Bid and Ask', 13: 'Opening', 15: 'Closed', 16: 'Resume', 18: 'Trading Range Indication', 21: 'News Dissemination', 26: 'Additional Information', 27: 'News Pending', 28: 'Additional Information Due To Related Security', 29: 'Due To Related Security', 30: 'Equipment Changeover', 41: 'Cash Only Settlement', 42: 'Next Day Settlement', 43: 'LULD Trading Pause', 81: 'Corrected Price Indication', 82: 'SIP Generated', 84: 'Crossed Market', 85: 'Locked Market', 94: 'CQS Generated'}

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

def get_trading_days(exchange, start, end):
    calendar_name = 'NYSE' if ('XNYS' in exchange or 'ARCX' in exchange) else 'NASDAQ'
    schedule = mcal.get_calendar(calendar_name).schedule(start_date=start, end_date=end)
    return [d.strftime('%Y-%m-%d') for d in schedule.index]

def classify_trade_polars(
    df: pl.DataFrame,
    margin: float = 0.0,
    cutoff_col: str | None = None,
    out_col: str = "trade_class"
) -> pl.DataFrame:
    price = pl.col("price")
    bid = pl.col("bid_price")
    ask = pl.col("ask_price")
    sp = pl.col("spread")

    ask_threshold = ask - pl.lit(margin) * sp
    bid_threshold = bid + pl.lit(margin) * sp

    zero_spread = sp <= 0
    valid = bid.is_not_null() & ask.is_not_null()

    if cutoff_col is not None:
        cutoff = pl.col(cutoff_col)
        valid = valid & cutoff.is_not_null()

        ### Cutoff logic:
        base_expr = (
            pl.when(zero_spread)
              .then(pl.when(price > cutoff).then(pl.lit(1)).otherwise(pl.lit(-1)))  # zero spread => ambiguous, choose by cutoff
            .when((~zero_spread) & (price <= bid_threshold))
              .then(pl.lit(-2))  # certain sell
            .when((~zero_spread) & (price >= ask_threshold))
              .then(pl.lit(2))   # certain buy
            .when((~zero_spread) & (price < ask_threshold) & (price > bid_threshold))
              .then(pl.when(price > cutoff).then(pl.lit(1)).otherwise(pl.lit(-1)))  # ambiguous in-spread, choose by cutoff
            .otherwise(pl.lit(None, pl.Int8))  # shouldn't hit, but keep type stable
        )
    else:
        ### No-cutoff logic:
        base_expr = (
            pl.when(zero_spread)
              .then(pl.lit(0))  # zero spread => ambiguous
            .when((~zero_spread) & (price <= bid_threshold))
              .then(pl.lit(-1))  # certain sell
            .when((~zero_spread) & (price >= ask_threshold))
              .then(pl.lit(1))   # certain buy
            .when((price < ask_threshold) & (price > bid_threshold))
              .then(pl.lit(0))   # ambiguous in-spread
            .otherwise(pl.lit(None, pl.Int8))
        )

    out_expr = (
        pl.when(valid)
          .then(base_expr)
          .otherwise(pl.lit(None, pl.Int8))
          .alias(out_col)
    )

    return df.with_columns(out_expr)

def compute_nonlinear_aggression_polars(
    df: pl.DataFrame,
    cutoff_col: str,
    lower_margin: float = 0.0,        # ratio of spread above bid / below ask to count as trade-through
    upper_margin: float = 2.0,        # cap for the nonlinear portion (in spread units)
    trade_through_exponent: float = 2.0,
    trade_through_coeff: float = 1.0,
    out_col: str = "nonlinear_aggression",
) -> pl.DataFrame:
    price = pl.col("price")
    bid = pl.col("bid_price")
    ask = pl.col("ask_price")
    cutoff = pl.col(cutoff_col)
    spread = pl.col("spread")

    valid = (spread > 0)

    linear_distance = (price - cutoff) / spread

    ### Sign(linear_distance) with NaN preserved (np.sign(np.nan) -> np.nan):
    sign = (
        pl.when(linear_distance.is_not_null())
          .then(
              pl.when(linear_distance > 0).then(pl.lit(1.0))
               .when(linear_distance < 0).then(pl.lit(-1.0))
               .otherwise(pl.lit(0.0))
          )
          .otherwise(pl.lit(None, pl.Float32))
    )

    # Trade-through mask:
    # (price >= ask - lower_margin*spread) OR (price <= bid + lower_margin*spread) AND valid:
    ttm = (
        ((price >= (ask - pl.lit(lower_margin) * spread)) |
         (price <= (bid + pl.lit(lower_margin) * spread)))
        .fill_null(False)
        & valid
    )
    linear_mask = (valid & ~ttm)

    ### Nonlinear distance for trade-throughs:
    #### sign * coeff * min(0.5 + |linear_distance|, upper_margin) ** exponent
    abs_ld = linear_distance.abs()
    capped = pl.min_horizontal([pl.lit(0.5) + abs_ld, pl.lit(upper_margin)])
    nonlinear_distance = sign * pl.lit(trade_through_coeff) * capped.pow(trade_through_exponent)

    out_expr = (
        pl.when(ttm)
          .then(nonlinear_distance)
          .when(linear_mask)
          .then(linear_distance)
          .otherwise(pl.lit(None, pl.Float32))
          .alias(out_col)
    )

    return df.with_columns(out_expr)

### Explode conditions/indicators into boolean flags:
def _add_flag_columns(frame: pl.DataFrame,
                      list_col: str,
                      prefix: str,
                      static_set: list[int] = None) -> tuple[pl.DataFrame, list[int]]:
    # Gather unique integers present in conditions:
    if list_col not in frame.columns:
        return frame, []
    if static_set is not None:
        uniq = static_set
    else:
        # Explode to find unique conditions, ignoring nulls:
        uniq = (
                frame.select(pl.col(list_col))
                    .explode(list_col)
                    .drop_nulls()
                    .select(pl.col(list_col).cast(pl.Int64).alias("val"))
                    .unique()
                    .sort("val")
                    .get_column("val")
                    .to_list()
        )
    # Add boolean indicator per unique value:
    for num in uniq:
        frame = frame.with_columns(
                pl.col(list_col).list.contains(pl.lit(num)).fill_null(False).alias(f"{prefix}{num}")
        )
    return frame, uniq


def _get_last_updates_per_ticker(df_chunk: pl.DataFrame) -> pl.DataFrame:
    """Get the last update for each ticker present within the chunk.
        Assumes the chunk is pre-sorted by timestamp."""
    if df_chunk.is_empty():
        return df_chunk
    return df_chunk.group_by('ticker').tail(1)

def _update_last_quotes_state(df_chunk: pl.DataFrame,
                  crt_quote_state: dict,
                  quote_cols: list[str],
                  ts_col: str) -> None:
    if df_chunk.is_empty():
        return
    last = _get_last_updates_per_ticker(df_chunk)
###    cols = quote_cols or df_chunk.columns
    for rec in last.iter_rows(named=True):
        ### Enforce that the cached state row will be before any other row (in case there are late reported trades etc):
        if not rec['ticker'] in crt_quote_state or crt_quote_state[rec['ticker']][ts_col] < rec[ts_col]:
            crt_quote_state[rec['ticker']] = {c: rec.get(c) for c in quote_cols}
        
def _build_seed_rows(crt_quote_state: dict,
                     df_template: pl.DataFrame,
                     cols: list[str],
                     ts_col: str,
                     seed_timestamp: int) -> pl.DataFrame:
    """Build a seed right table from cached state, to use for ffill-ing missing quote data upon a join_asof. """
    if not crt_quote_state:
        return pl.DataFrame(schema=df_template.schema)
###    seed_ts = seed_timestamp * NS - 1
    rows = []
###    cols = quote_cols or df_template.columns
    for _tk, row in crt_quote_state.items():
        r = {c: row.get(c) for c in cols}
        if seed_timestamp > 0:
            ### If seed_timestamp is given, enforce that the cached state row will be before any other row (in case there are late reported trades etc):
            r[ts_col] = seed_timestamp
        rows.append(r)
    if not rows:
        return pl.DataFrame(schema=df_template.schema)
    return pl.DataFrame(rows, schema=df_template.schema)

def _any_cols(cols):
    return pl.any_horizontal([pl.col(c) for c in cols]) if cols else pl.lit(False)

def aggregate_aggression(
    merged_df: pl.DataFrame,
    *,
    suffix: str,
    basic_agression_col: str,
    magnitude_agression_col: str,
    hard_agression_col: str,
    squared_agression_col: str,
    nonlin_agression_col: str,
    aggression_types: list[str],
    include_first_cutoff_extras: bool = False,
    vol_rolling_window_seconds: int = 30,
    grid: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """
    `aggression_types` controls which subset of aggression metrics to aggregate.
      a subset of: ['basic','magnitude','hard','squared','nonlin']
    Requires merged_df already has:
      - flags: is_buy, is_sell, is_ambiguous_buy, is_ambiguous_sell, is_ambiguous
      - signed_* columns corresponding to enabled aggression metrics:
          signed_volume_{suffix}                -> requires 'basic'
          signed_magnitude_volume_{suffix}      -> requires 'magnitude'
          signed_hard_magnitude_volume_{suffix} -> requires 'hard'
          signed_sq_magnitude_volume_{suffix}   -> requires 'squared'
          signed_nl_magnitude_volume_{suffix}   -> requires 'nonlin'
      - *_rel_opposite_depth variants
      - include_for_price boolean
    """
    ### md = merged_df.filter(pl.col("include_for_price"))

    # Map metric key -> column names used in agg
    metric_cols = {
        "basic":  basic_agression_col,
        'magnitude':  magnitude_agression_col,
        'hard': hard_agression_col,
        'squared':   squared_agression_col,
        'nonlin':   nonlin_agression_col,
    }

    # Helper: add mean/std for an aggression metric if enabled
    def metric_stats_exprs(key: str) -> list[pl.Expr]:
        if key not in aggression_types:
            return []
        col = metric_cols[key]
        has_magnitude = (key != 'basic')
        base = col.replace('_%s'%(suffix), '').replace('_magnitude', '') if suffix in col else col
        print('col=%s, suffix=%s, base=%s'%(col, suffix, base))
        return [
            pl.col(col).mean().alias('%s_%s%s_mean'%(base, suffix, '_magnitude' if has_magnitude else '')), ### .alias(f"{base}mean_{suffix}"),
            pl.col(col).std().alias('%s_%s%s_std'%(base, suffix, '_magnitude' if has_magnitude else '')), ### .alias(f"{base}std_{suffix}"),
        ]

    # Helper: signed-volume column names per metric (only if enabled)
    def sv_name(key: str) -> str:
        return {
            'basic':  f"signed_volume_{suffix}",
            'magnitude':  f"signed_magnitude_volume_{suffix}",
            'hard': f"signed_hard_magnitude_volume_{suffix}",
            'squared':   f"signed_sq_magnitude_volume_{suffix}",
            'nonlin':   f"signed_nl_magnitude_volume_{suffix}",
        }[key]

    # Build all agg expressions in one shot
    agg_exprs: list[pl.Expr] = [
        # counts & volumes
        pl.len().alias("n_trades"),
        pl.col("is_buy").sum().alias("n_buy"),
        pl.col("is_sell").sum().alias("n_sell"),
        pl.col("is_ambiguous_buy").sum().alias("n_ambiguous_buy"),
        pl.col("is_ambiguous_sell").sum().alias("n_ambiguous_sell"),
        pl.col("is_ambiguous").sum().alias("n_ambiguous"),
        pl.col("size").sum().alias("total_volume"),
        pl.when(pl.col("is_buy")==1).then(pl.col("size")).otherwise(0).sum().alias("buy_volume"),
        pl.when(pl.col("is_sell")==1).then(pl.col("size")).otherwise(0).sum().alias("sell_volume"),
        pl.when(pl.col("is_ambiguous_buy")==1).then(pl.col("size")).otherwise(0).sum().alias("ambiguous_buy_volume"),
        pl.when(pl.col("is_ambiguous_sell")==1).then(pl.col("size")).otherwise(0).sum().alias("ambiguous_sell_volume"),
    ]

    # Aggression metric stats (conditional)
    for key in ('basic', 'magnitude', 'hard', 'squared', 'nonlin'):
        agg_exprs += metric_stats_exprs(key)

    # Signed volumes & stds (conditional)
    for key in ('basic', 'magnitude', 'hard', 'squared', 'nonlin'):
        if key in aggression_types:
            sv = sv_name(key)
            agg_exprs += [
                pl.col(sv).sum().alias(sv),
                pl.col(sv).std().alias(f"{sv}_std"),
            ]
            # rel_opposite_depth aggregates (if present)
            rop = f"{sv}_rel_opposite_depth"
            if rop in merged_df.columns:
                agg_exprs += [
                    pl.col(rop).sum().alias(rop),
                    pl.col(rop).std().alias(f"{rop}_std"),
                ]

    # First-cutoff extras
    if include_first_cutoff_extras:
        assert "hard_signed_volume" in merged_df.columns
        agg_exprs += [
            pl.col("hard_signed_volume").sum().alias("hard_signed_volume"),
            pl.col("hard_signed_volume").std().alias("hard_signed_volume_std"),
        ]
        # Optionally include special condition ratios if present
        for tc, out in [
            ("trade_condition_37", "ratio_odd_lots"),
            ("trade_condition_14", "ratio_intermarket_sweeps"),
            ("trade_condition_41", "ratio_trade_through_exempts"),
            ("trade_condition_-1", "ratio_trf_trades"),
        ]:
            assert tc in merged_df.columns
            agg_exprs.append(pl.col(tc).mean().alias(out))  
                
        #### Trade condition volumes:
        tcond_cols = [c for c in merged_df.columns if c.startswith("trade_condition_")]
        has_any = (
            pl.any_horizontal(*[pl.col(c).fill_null(False) for c in tcond_cols])
            if tcond_cols else pl.lit(False)
        )
        odd   = pl.col("trade_condition_37").fill_null(False) if "trade_condition_37" in merged_df.columns else pl.lit(False)
        sweep = pl.col("trade_condition_14").fill_null(False) if "trade_condition_14" in merged_df.columns else pl.lit(False)
        exmp  = pl.col("trade_condition_41").fill_null(False) if "trade_condition_41" in merged_df.columns else pl.lit(False)
        trf   = pl.col("trade_condition_-1").fill_null(False) if "trade_condition_-1" in merged_df.columns else pl.lit(False)

        agg_exprs += [
            # counts
            (~has_any).cast(pl.Int32).sum().alias("n_no_conditions"),
            # volumes
            pl.when(~has_any).then(pl.col("size")).otherwise(0).sum().alias("vol_no_conditions"),
            pl.when(odd).then(pl.col("size")).otherwise(0).sum().alias("vol_odd"),
            pl.when(sweep).then(pl.col("size")).otherwise(0).sum().alias("vol_sweep"),
            pl.when(exmp).then(pl.col("size")).otherwise(0).sum().alias("vol_exempt"),
            pl.when(trf).then(pl.col("size")).otherwise(0).sum().alias("vol_trf"),
        ]

    agg = merged_df.group_by(["ticker","second"]).agg(agg_exprs)

    ### Post-agg derived columns:
    if include_first_cutoff_extras:
        agg = agg.with_columns(
            pct_buy_trades = pl.col("n_buy")/pl.col("n_trades"),
            pct_sell_trades = pl.col("n_sell")/pl.col("n_trades"),
            pct_ambiguous_trades = pl.col("n_ambiguous")/pl.col("n_trades"),
            pct_aggression_diff_trades = (pl.col("n_buy") - pl.col("n_sell"))/pl.col("n_trades"),
        )

    agg = agg.with_columns(
        **{
            f"pct_ambiguous_buy_trades_{suffix}": pl.col("n_ambiguous_buy")/pl.col("n_trades"),
            f"pct_ambiguous_sell_trades_{suffix}": pl.col("n_ambiguous_sell")/pl.col("n_trades"),
            f"pct_aggression_diff_trades_{suffix}":
                (pl.col("n_ambiguous_buy")/pl.col("n_trades")) - (pl.col("n_ambiguous_sell")/pl.col("n_trades")),
            f"signed_ambiguous_volume_{suffix}":
                pl.col("ambiguous_buy_volume") - pl.col("ambiguous_sell_volume"),
        }
    )
    
    ### Volume/condition ratios:
    if include_first_cutoff_extras:
        agg = agg.with_columns(
            ratio_no_conditions = (pl.col("n_no_conditions") / pl.col("n_trades")).fill_null(0.0).cast(pl.Float32),
            ratio_volume_no_conditions =
                pl.when(pl.col("total_volume") > 0).then(pl.col("vol_no_conditions") / pl.col("total_volume")).otherwise(0.0).cast(pl.Float32),
            ratio_volume_odd_lots =
                pl.when(pl.col("total_volume") > 0).then(pl.col("vol_odd") / pl.col("total_volume")).otherwise(0.0).cast(pl.Float32)
                if "vol_odd" in agg.columns else pl.lit(0.0, pl.Float32),
            ratio_volume_intermarket_sweeps =
                pl.when(pl.col("total_volume") > 0).then(pl.col("vol_sweep") / pl.col("total_volume")).otherwise(0.0).cast(pl.Float32)
                if "vol_sweep" in agg.columns else pl.lit(0.0, pl.Float32),
            ratio_volume_trade_through_exempts =
                pl.when(pl.col("total_volume") > 0).then(pl.col("vol_exempt") / pl.col("total_volume")).otherwise(0.0).cast(pl.Float32)
                if "vol_exempt" in agg.columns else pl.lit(0.0, pl.Float32),
            ratio_volume_trf_trades =
                pl.when(pl.col("total_volume") > 0).then(pl.col("vol_trf") / pl.col("total_volume")).otherwise(0.0).cast(pl.Float32)
                if "vol_trf" in agg.columns else pl.lit(0.0, pl.Float32),
        )

    # Normalize by total candle volume — only for enabled signed-volume columns
    rel_cols = [sv_name(k) for k in aggression_types] + ['signed_ambiguous_volume_%s'%(suffix)]
    if include_first_cutoff_extras:
        assert "hard_signed_volume" in agg.columns
        rel_cols = rel_cols + ["hard_signed_volume"]

    agg = agg.with_columns([(pl.col(c) / pl.col("total_volume")).alias(f"{c}_rel_vol") for c in rel_cols])

    # Rolling avg (per-ticker) and rel_rvol for enabled metrics
    rbase = (
        agg.sort(["ticker","second"])
           .group_by_dynamic(index_column="second", group_by="ticker",
                             every="1s", period=f"{vol_rolling_window_seconds}s", closed="left")
           .agg(rolling_avg=pl.col("total_volume").mean())
    )
    agg = agg.join(rbase, on=["ticker","second"], how="left")
    agg = agg.with_columns([(pl.col(c) / pl.col("rolling_avg")).alias(f"{c}_rel_rvol") for c in rel_cols])

    ### Cleanup:
    drop_cols = ["rolling_avg","n_trades","n_buy","n_sell","n_ambiguous_buy","n_ambiguous_sell",
                 "n_ambiguous","total_volume","buy_volume","sell_volume",
                 "ambiguous_buy_volume","ambiguous_sell_volume",
                 "n_no_conditions","vol_no_conditions","vol_odd","vol_sweep","vol_exempt","vol_trf"]
    agg = agg.drop([c for c in drop_cols if c in agg.columns])

    ### Reindex:
    if grid is not None:
        agg = grid.join(agg, on=["ticker","second"], how="left")

    return agg

def _get_full_grid(
    agg_df_quotes: pl.DataFrame, ### quotes, second-level aggregated dataframe
    agg_df_trades: pl.DataFrame, ### trades, second-level aggregated dataframe
    min_second_of_interest: int, ### inclusive
    max_second_of_interest: int, ### inclusive
    by_ticker_ranges: bool,
    is_bulk_processor: bool,
) -> pl.DataFrame:
    if not is_bulk_processor:
        assert min_second_of_interest is not None and max_second_of_interest is not None
        tickers = pl.concat([agg_df_quotes.select("ticker").unique(), agg_df_trades.select("ticker").unique()]).unique()
        if min_second_of_interest == max_second_of_interest:
            grid = tickers.with_columns(pl.lit(min_second_of_interest).cast(pl.Datetime("ns", "UTC")).alias("second"))
        else:
            seconds = pl.Series("second", pl.select(pl.datetime_range(min_second_of_interest, max_second_of_interest, interval="1s", closed="both", time_unit="ns", time_zone="UTC"))).to_frame()
            grid = tickers.join(seconds, how="cross")
    else:
        if by_ticker_ranges:
            s_bounds = (
                pl.concat([
                    agg_df_quotes.select("ticker","second"),
                    agg_df_trades.select("ticker","second"),
                ],  how="vertical_relaxed")
                .group_by("ticker").agg(
                    smin=pl.col("second").min(),
                    smax=pl.col("second").max()
                )
                .with_columns(
                    pl.col("smin").dt.cast_time_unit("ns"),
                    pl.col("smax").dt.cast_time_unit("ns"))
            )
            
            grid = (
                s_bounds.with_columns(
                    seconds=pl.datetime_ranges(pl.col("smin"), pl.col("smax"), interval="1s", closed="both")
                )
                .explode("seconds")
                .rename({"seconds":"second"})
                .select("ticker","second")
            )
        else:
            global_bounds = pl.concat([
                agg_df_quotes.select("second"),
                agg_df_trades.select("second"),
            ]).select(
                smin=pl.col("second").min(),
                smax=pl.col("second").max(),
            ).row(0)
            smin, smax = global_bounds
            tickers = pl.concat([agg_df_quotes.select("ticker").unique(), agg_df_trades.select("ticker").unique()]).unique()
    
            if smin is None or smax is None:
                print(smin, smax)
                df.write_parquet('df.pkt')
                df_t.write_parquet('df_t.pkt')
                imb_df.write_parquet('imb_df.pkt')
                assert False
    ###            return None
            seconds = pl.Series("second", pl.select(pl.datetime_range(smin, smax, interval="1s", closed="both", time_unit="ns", time_zone="UTC"))).to_frame()
    
            grid = tickers.join(seconds, how="cross")
    return grid


def build_agg_df_merged_polars(
    df: pl.DataFrame, ### tick level quotes dataframe
    df_t: pl.DataFrame, ### tick level trades dataframe
    date: str,  ### "YYYY-MM-DD"
    imb_df: pl.DataFrame, ### imbalance dataframe
    crt_quote_state: dict, ### cache of last bid/ask quote state, per ticker
    crt_imb_state: dict, ### cache of last imbalance state, per ticker
    min_second_of_interest: int, ### inclusive
    max_second_of_interest: int, ### inclusive
    by_ticker_ranges: bool,
    is_bulk_processor: bool,
    keep_backward_compatible: bool
) -> pl.DataFrame:
    if conf.tickers is None and conf.top_k_stocks > 0:
        top = (
            df_t.group_by("ticker")
                .agg(pl.len().alias("n"))
                .sort("n", descending=True)
                .head(conf.top_k_stocks)
                .get_column("ticker")
                .to_list()
        )
        conf.tickers = top
    if conf.tickers is not None:
        df = df.filter(pl.col("ticker").is_in(conf.tickers))
        df_t = df_t.filter(pl.col("ticker").is_in(conf.tickers))


    df_t, unique_trade_conditions = _add_flag_columns(df_t, "conditions", "trade_condition_", static_set = trade_conditions_interesting)
    # add dark pool flag (-1)
    df_t = df_t.with_columns(pl.col("trf_id").is_not_null().alias("trade_condition_-1"))
    unique_trade_conditions = sorted(set(unique_trade_conditions + [-1]))

    if keep_backward_compatible:
        df, unique_quote_conditions = _add_flag_columns(df, "conditions", "quote_condition_")
        df, unique_indicators = _add_flag_columns(df, "indicators", "quote_indicator_")
    
    if (len(df) == 0 and len(df_t) == 0): ###  or len(c) > 0
        assert False
###        return None

    #### Timestamp casts (UTC):
    for col in ["sip_timestamp", "participant_timestamp", "trf_timestamp"]:
        if col in df.columns:
            df = df.with_columns(pl.col(col).cast(pl.Datetime('ns')).dt.replace_time_zone('UTC'))
        if col in df_t.columns:
            df_t = df_t.with_columns(pl.col(col).cast(pl.Datetime('ns')).dt.replace_time_zone('UTC'))

    if is_bulk_processor:
        #### Closing prints target (trade_condition_8) per ticker:
        if "trade_condition_8" in df_t.columns:
            closers = (
                df_t.filter(pl.col("trade_condition_8"))
                    .select("ticker", price=pl.col("price"), size=pl.col("size"))
                    .unique(subset=["ticker"], keep="last")
            )
            df_t = df_t.join(closers, on="ticker", how="left", suffix="_close")
            df_t = df_t.rename({"price_close": "daily_close_target", "size_close": "daily_close_size"})
        else:
            df_t = df_t.with_columns(
                pl.lit(None, pl.Float32).alias("daily_close_target"),
                pl.lit(None, pl.Float32).alias("daily_close_size"),
            )
        
        ### Cut after 16:00 Eastern if in bulk mode:
        auction_end_time_utc = (datetime.fromisoformat(date).replace(hour=16, minute=0, second=0, microsecond=0, tzinfo=ZoneInfo("America/New_York")).astimezone(ZoneInfo("UTC")))
        cutoff_ts = pl.lit(auction_end_time_utc).dt.replace_time_zone("UTC").dt.cast_time_unit("ns")
        df = df.filter(pl.col("participant_timestamp") <= cutoff_ts)
        df_t = df_t.filter(pl.col("participant_timestamp") <= cutoff_ts)

    if "trf_timestamp" in df.columns:
###        assert df.select(pl.col("trf_timestamp").is_not_null().sum()).item() == 0
        df = df.drop("trf_timestamp")

    small_int = pl.Int8
    for c in ["tape", "bid_exchange", "ask_exchange"]:
        if c in df.columns:
            df = df.with_columns(pl.col(c).cast(small_int))
    for c in ["tape", "exchange"]:
        if c in df_t.columns:
            df_t = df_t.with_columns(pl.col(c).cast(small_int))

    if is_bulk_processor:
        ### Calculate reporting delay and mark late reported trades (-2):
        df_t = df_t.with_columns((pl.col("sip_timestamp") - pl.col("participant_timestamp")).alias("reporting_delay"))
        if conf.exclude_late_reported_trades:
            thr = conf.reporting_delay_threshold_seconds
            df_t = df_t.with_columns(
                (pl.col("reporting_delay") > pl.duration(seconds=thr)).alias("trade_condition_-2")
            )
            unique_trade_conditions = sorted(set(unique_trade_conditions + [-2]))
        
    mid_expr = (pl.col("bid_price") + pl.col("ask_price")) / 2
    spread_expr = pl.col("ask_price") - pl.col("bid_price")
    norm_spread_expr = spread_expr / mid_expr
    ob_imb_expr = (pl.col("ask_size") - pl.col("bid_size")) / (pl.col("ask_size") + pl.col("bid_size"))
    wap_expr = (pl.col("bid_price") * pl.col("ask_size") + pl.col("ask_price") * pl.col("bid_size")) / (pl.col("bid_size") + pl.col("ask_size"))

    df = df.with_columns(
        mid_price=mid_expr,
        spread=spread_expr,
        top_volume_=(pl.col("ask_size") + pl.col("bid_size")),
        norm_spread=norm_spread_expr,
        bid_weighted_=(pl.col("bid_price") * pl.col("bid_size")),
        ask_weighted_=(pl.col("ask_price") * pl.col("ask_size")),
        mid_weighted_=(mid_expr * (pl.col("ask_size") + pl.col("bid_size"))),
        wap=wap_expr,
        ob_imbalance=ob_imb_expr,
        spread_times_imbalance=(norm_spread_expr * ob_imb_expr))

    df = df.with_columns(pl.col("participant_timestamp").dt.truncate("1s").alias("second"))
    df = df.sort(["ticker", "participant_timestamp"]) ### "second"
    gb_quotes = df.group_by(["ticker", "second"])

    agg_df_quotes = (
        gb_quotes.agg(
            ### OHLC:
            pl.col("bid_price").max().alias("bid_high"),
            pl.col("bid_price").min().alias("bid_low"),
            pl.col("bid_price").last().alias("bid_close"),
    
            pl.col("ask_price").max().alias("ask_high"),
            pl.col("ask_price").min().alias("ask_low"),
            pl.col("ask_price").last().alias("ask_close"),
    
            pl.col("wap").max().alias("wap_high"),
            pl.col("wap").min().alias("wap_low"),
            pl.col("wap").last().alias("wap_close"),
    
            pl.col("mid_price").last().alias("mid_close"),
    
            ### Tmp sums for VWA:
            pl.col("bid_weighted_").sum().alias("bid_weighted_sum"),
            pl.col("bid_size").sum().alias("bid_size_sum"),
            pl.col("ask_weighted_").sum().alias("ask_weighted_sum"),
            pl.col("ask_size").sum().alias("ask_size_sum"),
            pl.col("mid_weighted_").sum().alias("mid_weighted_sum"),
            pl.col("top_volume_").sum().alias("top_volume_sum"),
            pl.col("wap").mean().alias("wap_mean"),
            pl.len().alias("no_updates"),
    
            ### Moments:
            pl.col("bid_size").mean().alias("bid_size_mean"),
            pl.col("bid_size").std().alias("bid_size_std"),
            pl.col("bid_size").skew().alias("bid_size_skew"),
    
            pl.col("ask_size").mean().alias("ask_size_mean"),
            pl.col("ask_size").std().alias("ask_size_std"),
            pl.col("ask_size").skew().alias("ask_size_skew"),
    
            pl.col("wap").std().alias("wap_std"),
            pl.col("wap").skew().alias("wap_skew"),
    
            pl.col("spread").mean().alias("spread_mean"),
            pl.col("spread").std().alias("spread_std"),
            pl.col("spread").skew().alias("spread_skew"),
    
            pl.col("norm_spread").mean().alias("norm_spread_mean"),
            pl.col("norm_spread").std().alias("norm_spread_std"),
            pl.col("norm_spread").skew().alias("norm_spread_skew"),
    
            pl.col("ob_imbalance").mean().alias("ob_imbalance_mean"),
            pl.col("ob_imbalance").std().alias("ob_imbalance_std"),
            pl.col("ob_imbalance").skew().alias("ob_imbalance_skew"),
    
            pl.col("spread_times_imbalance").mean().alias("spread_times_imbalance_mean"),
            pl.col("spread_times_imbalance").std().alias("spread_times_imbalance_std"),
            pl.col("spread_times_imbalance").skew().alias("spread_times_imbalance_skew"),
        )
        ### VWA:
        .with_columns(
            vwa_bid = pl.when(pl.col("bid_size_sum") > 0)
                        .then(pl.col("bid_weighted_sum") / pl.col("bid_size_sum"))
                        .otherwise(None),
            vwa_ask = pl.when(pl.col("ask_size_sum") > 0)
                        .then(pl.col("ask_weighted_sum") / pl.col("ask_size_sum"))
                        .otherwise(None),
            vwa_mid = pl.when(pl.col("top_volume_sum") > 0)
                        .then(pl.col("mid_weighted_sum") / pl.col("top_volume_sum"))
                        .otherwise(None),
        )
        .drop([
            "bid_weighted_sum","bid_size_sum",
            "ask_weighted_sum","ask_size_sum",
            "mid_weighted_sum","top_volume_sum",
        ])
    )

    all_tconds = [int(c.replace("trade_condition_", "")) for c in df_t.columns if c.startswith("trade_condition_")]
    t_remove_price = set(trade_conditions_to_remove_price) & set(all_tconds)
    t_remove_vol = set(trade_conditions_to_remove_volume) & set(all_tconds)
    t_specials = set(trade_conditions_specials)
    t_to_drop = (t_remove_price & t_remove_vol) - t_specials

    drop_cols = [f"trade_condition_{t}" for t in t_to_drop if f"trade_condition_{t}" in df_t.columns]
    if drop_cols:
        df_t = df_t.filter(~pl.any_horizontal([pl.col(c) for c in drop_cols]))

    price_cols = [f"trade_condition_{t}" for t in t_remove_price if f"trade_condition_{t}" in df_t.columns]
###    vol_cols   = [f"trade_condition_{t}" for t in t_remove_vol   if f"trade_condition_{t}" in df_t.columns]

    df_t = df_t.with_columns(
        include_for_price=(~_any_cols(price_cols)).alias("include_for_price"),
###        include_for_volume=(~_any_cols(vol_cols)).alias("include_for_volume"),
    )

    df_t = df_t.with_columns(
        second=pl.col("participant_timestamp").dt.truncate("1s"),
        weighted_price_=pl.col("price") * pl.col("size"),
    ).sort(["ticker","participant_timestamp"]) ### ,"second"

    trade_aggs = [
        pl.len().alias("no_trades"),
        pl.col("size").sum().alias("volume_sum"),
        pl.col("size").mean().alias("volume_mean"),
        pl.col("size").std().alias("volume_std"),
        pl.col("size").skew().alias("volume_skew"),
        pl.col("size").max().alias("volume_max"),
        pl.col("price").min().alias("price_low"),
        pl.col("price").max().alias("price_high"),
        pl.col("price").first().alias("price_open"),
        pl.col("price").last().alias("price_close"),
        pl.col("price").mean().alias("price_mean"),
        pl.col("price").std().alias("price_std"),
        pl.col("price").skew().alias("price_skew"),
        pl.col("weighted_price_").sum().alias("weighted_price_sum_"),
    ]
    
    if is_bulk_processor:
        trade_aggs.extend([
            pl.col("reporting_delay").mean().alias("reporting_delay_mean"),
            pl.col("daily_close_target").last().alias("daily_close_target"),
            pl.col("daily_close_size").last().alias("daily_close_size"),
        ])
    
    agg_df_trades = (
        df_t.filter(pl.col("include_for_price"))
            .group_by(["ticker", "second"])
            .agg(trade_aggs)
    ).with_columns(
        avg_trade_size=pl.col("volume_sum") / pl.col("no_trades"),
        vwap=pl.col("weighted_price_sum_") / pl.col("volume_sum"),
    ).drop(["weighted_price_sum_"])
    
    if (len(agg_df_quotes) == 0 and len(agg_df_trades) == 0): ###  or len(c) > 0
        assert False
###        return None

    # Span seconds across both quotes & trades
    
    grid = _get_full_grid(agg_df_quotes, agg_df_trades, min_second_of_interest, max_second_of_interest, by_ticker_ranges, is_bulk_processor)

    if min_second_of_interest is not None and min_second_of_interest == max_second_of_interest:
        ### This is faster:
        agg_df_merged = agg_df_quotes.drop("second").join(agg_df_trades.drop("second"), on=["ticker"], how="full")
        agg_df_merged = agg_df_merged.with_columns(pl.lit(min_second_of_interest).cast(pl.Datetime("ns", "UTC")).alias("second"))
    else:
        # Left-join aggregates to the full grid:
        agg_df_quotes_full = grid.join(agg_df_quotes, on=["ticker", "second"], how="left")
        agg_df_trades_full = grid.join(agg_df_trades, on=["ticker", "second"], how="left")
        
        ### Build agg_df_merged (quotes + trade aggregates per second):
        agg_df_merged = agg_df_quotes_full.join(agg_df_trades_full, on=["ticker","second"], how="left")
    
    float64_cols = [name for name, dtype in agg_df_merged.schema.items() if dtype == pl.Float64]
    agg_df_merged = agg_df_merged.with_columns([pl.col(c).cast(pl.Float32) for c in float64_cols])


    trade_cols = (["ticker","participant_timestamp","sip_timestamp","trf_timestamp","price","size", "include_for_price"] ### ,"include_for_volume"
                  + (["daily_close_target","daily_close_size","reporting_delay"] if is_bulk_processor else [])
                  + [f"trade_condition_{num}" for num in unique_trade_conditions if f"trade_condition_{num}" in df_t.columns])

    quote_cols = (["ticker","participant_timestamp","bid_price","ask_price","bid_size","ask_size",
                   "mid_price","wap","spread","norm_spread","ob_imbalance","spread_times_imbalance"]
                  + ([f"quote_condition_{num}" for num in unique_quote_conditions if f"quote_condition_{num}" in df.columns] if keep_backward_compatible else [])
                  + ([f"quote_indicator_{num}" for num in unique_indicators if f"quote_indicator_{num}" in df.columns] if keep_backward_compatible else []))
    
    df_t = df_t.select(trade_cols) ### .sort(["ticker","participant_timestamp"])
    df = df.select(quote_cols) ### .sort(["ticker","participant_timestamp"])
    
    if not is_bulk_processor and crt_quote_state is not None:
        seed_df = _build_seed_rows(crt_quote_state,
                         df_template = df,
                         cols = quote_cols,
                         ts_col = 'participant_timestamp',
                         seed_timestamp = -1)
        quotes_df = pl.concat([seed_df, df], how="vertical_relaxed")
    else:
        quotes_df = df
    
    merged_df = df_t.join_asof(
            quotes_df,
            on="participant_timestamp",
            by="ticker",
            strategy="backward",
            allow_exact_matches=True,
        )
    
    ### Update cache for last bid/ask quote state per ticker (to be used for ffill-ing quote data in the join_asof operations for the next call of this function):
    if not is_bulk_processor and crt_quote_state is not None:
        _update_last_quotes_state(df, crt_quote_state, quote_cols, ts_col = 'participant_timestamp')
    
    merged_df = merged_df.with_columns(pl.col("participant_timestamp").dt.truncate("1s").alias("second"))
    
    float64_cols = [name for name, dtype in merged_df.schema.items() if dtype == pl.Float64]
    merged_df = merged_df.with_columns([pl.col(c).cast(pl.Float32) for c in float64_cols])
    
    include_for_price_mask = merged_df["include_for_price"]

    for idx, aggression_cutoff in enumerate(conf.aggression_cutoffs):
        suffix = f"{aggression_cutoff}_{conf.aggression_margin:.1f}"
        basic_agression_col  = f"aggression_{suffix}"
        magnitude_agression_col  = f"aggression_magnitude_{suffix}"
        hard_agression_col = f"hard_aggression_magnitude_{suffix}"
        squared_agression_col   = f"sq_aggression_magnitude_{suffix}"
        nonlin_agression_col   = f"nl_aggression_magnitude_{suffix}"

        # classify
        merged_df = classify_trade_polars(merged_df, margin=conf.aggression_margin, cutoff_col=aggression_cutoff, out_col=basic_agression_col)
        # magnitudes
        merged_df = merged_df.with_columns(
            pl.when(pl.col("spread") > 0)
              .then((pl.col("price") - pl.col(aggression_cutoff)) / pl.col("spread"))
              .otherwise(0.0).cast(pl.Float32).alias(magnitude_agression_col)
        )
        merged_df = merged_df.with_columns(
            pl.when(pl.col(basic_agression_col).abs() == 2).then(pl.col(magnitude_agression_col)).otherwise(0.0).cast(pl.Float32).alias(hard_agression_col)
        )
        merged_df = compute_nonlinear_aggression_polars(
            merged_df, aggression_cutoff,
            lower_margin=0.0, upper_margin=2.0,
            trade_through_exponent=2.0, trade_through_coeff=1.0,
            out_col=squared_agression_col
        )
        merged_df = compute_nonlinear_aggression_polars(
            merged_df, aggression_cutoff,
            lower_margin=0.0, upper_margin=2.0,
            trade_through_exponent=1.0, trade_through_coeff=2.0,
            out_col=nonlin_agression_col
        )
        
        ### Signed volumes:
        merged_df = merged_df.with_columns(
                **{
                    f"signed_volume_{suffix}": (pl.col(basic_agression_col) * pl.col("size") / 2).cast(pl.Float32),
                    f"signed_magnitude_volume_{suffix}": (pl.col(magnitude_agression_col) * pl.col("size")).cast(pl.Float32),
                    f"signed_hard_magnitude_volume_{suffix}": (pl.col(hard_agression_col) * pl.col("size")).cast(pl.Float32),
                    f"signed_sq_magnitude_volume_{suffix}": (pl.col(squared_agression_col) * pl.col("size")).cast(pl.Float32),
                    f"signed_nl_magnitude_volume_{suffix}": (pl.col(nonlin_agression_col) * pl.col("size")).cast(pl.Float32),
                }
            )
        if idx == 0:
            merged_df = merged_df.with_columns(
                    pl.when(pl.col(basic_agression_col).abs() == 2)
                      .then(pl.col(f"signed_volume_{suffix}"))
                      .otherwise(0.0).cast(pl.Float32).alias("hard_signed_volume")
                )
    
        ### Normalize by opposite side depth:
        for sv in [f"signed_volume_{suffix}",
                       f"signed_magnitude_volume_{suffix}",
                       f"signed_hard_magnitude_volume_{suffix}",
                       f"signed_sq_magnitude_volume_{suffix}",
                       f"signed_nl_magnitude_volume_{suffix}"] + (["hard_signed_volume"] if idx == 0 else []):
            merged_df = merged_df.with_columns(
                    pl.when(pl.col(sv) > 0)
                      .then(pl.col(sv) / pl.col("ask_size"))
                      .otherwise(pl.when(pl.col(sv) < 0).then(pl.col(sv) / pl.col("bid_size")).otherwise(0.0))
                      .cast(pl.Float32).alias(f"{sv}_rel_opposite_depth")
                )
    
        ### Buy/sell flags:
        merged_df = merged_df.with_columns(
                is_buy=(pl.col(basic_agression_col) ==  2).cast(pl.Int32),
                is_sell=(pl.col(basic_agression_col) == -2).cast(pl.Int32),
                is_ambiguous_buy=(pl.col(basic_agression_col) == 1).cast(pl.Int32),
                is_ambiguous_sell=(pl.col(basic_agression_col) == -1).cast(pl.Int32),
                is_ambiguous=(pl.col(basic_agression_col).abs() < 2).cast(pl.Int32),
            )
    
        ### Aggregated aggression stats per (ticker, second), only include_for_price:
        merged_df = merged_df.filter(pl.col("include_for_price"))
        
        agg_aggr = aggregate_aggression(merged_df,
                    suffix = suffix,
                    basic_agression_col = basic_agression_col,
                    magnitude_agression_col = magnitude_agression_col,
                    hard_agression_col = hard_agression_col,
                    squared_agression_col = squared_agression_col,
                    nonlin_agression_col = nonlin_agression_col,
                    aggression_types = conf.aggression_types,
                    include_first_cutoff_extras = (idx == 0),
                    vol_rolling_window_seconds = conf.vol_rolling_window_seconds,
                    grid = grid
                )
        agg_df_merged = agg_df_merged.join(agg_aggr, on=["ticker","second"], how="left") 
      
    ### Merge imbalance data:
        
    assert imb_df is not None and len(imb_df.columns) > 0
    
    imb_df = imb_df.with_columns(
                pl.col("ts_event").cast(pl.Datetime('ns')).dt.replace_time_zone('UTC')
            )
    
    imb_cols = [c for c in [
            "symbol","ts_event","ref_price","cont_book_clr_price","auct_interest_clr_price",
            "paired_qty","total_imbalance_qty","rel_imbalance_ref_far","rel_imbalance_ref_close",
            "auc_imbalance_paired","auc_imbalance_log_ratio"
        ] if c in imb_df.columns]


    imb_df = imb_df.select(imb_cols).sort(["symbol", "ts_event"])

    if not is_bulk_processor and crt_imb_state is not None:
        imb_seed_df = _build_seed_rows(crt_imb_state,
                         df_template = imb_df,
                         cols = imb_cols,
                         ts_col = 'ts_event',
                         seed_timestamp = -1)
        imb_df_ffill = pl.concat([imb_seed_df, imb_df], how="vertical_relaxed")
    else:
        imb_df_ffill = imb_df
        
    imb_df_ffill = imb_df_ffill.with_columns(pl.col("ts_event").dt.truncate("1s").alias("second")).drop("ts_event")
    imb_cols = [c for c in imb_cols if c not in ['symbol', 'ts_event']]
    agg_df_merged = agg_df_merged.join(imb_df_ffill, left_on=['ticker', 'second'], right_on=['symbol', 'second'], how='left')

    # Forward-fill reference prices and auction columns by ticker:
    ffill_cols = [c for c in set(imb_cols + conf.ref_prices_agg) if c in agg_df_merged.columns]
    agg_df_merged = agg_df_merged.with_columns([pl.col(c).forward_fill().over("ticker").alias(c) for c in ffill_cols])

    # Aggregated relative imbalances for each configured ref price
    if "cont_book_clr_price" in agg_df_merged.columns:
        for ref_price in conf.ref_prices_agg:
            if ref_price in agg_df_merged.columns:
                agg_df_merged = agg_df_merged.with_columns(
                    ((pl.col(ref_price) - pl.col("cont_book_clr_price")) / pl.col(ref_price)).alias(
                            f"rel_imbalance_{ref_price}_far"
                    )
                )
                
    float64_cols = [name for name, dtype in agg_df_merged.schema.items() if dtype == pl.Float64]
    
    agg_df_merged = agg_df_merged.with_columns([pl.col(c).cast(pl.Float32) for c in float64_cols])
                
    return agg_df_merged

def get_imbalance_dataframe(date, snp_df):
    exchanges = ['XNAS.ITCH', 'XNYS.PILLAR'] ### , 'ARCX.PILLAR']
    name_map = {'XNAS.ITCH': 'NASDAQ', 'XNYS.PILLAR': 'NYSE'} ### , 'ARCX.PILLAR': 'ARCA'
    tickers = list(snp_df['Symbol'].unique())
        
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
    imb_df = imb_df.sort_values(['ts_event', 'symbol']).reset_index(drop=True)
    
    return imb_df

def get_imbalance_dataframe_polars(
    date: str,
    snp_df: pd.DataFrame
) -> pl.DataFrame:
    exchanges = ["XNAS.ITCH", "XNYS.PILLAR"]  # (ARCX.PILLAR was commented)
    name_map = {"XNAS.ITCH": "NASDAQ", "XNYS.PILLAR": "NYSE"}
    tickers = list(snp_df['Symbol'].unique())

    parts: list[pl.DataFrame] = []
    for ex in exchanges:
        pattern = f"{conf.imbalances_folder}/imbalance_snp_{ex}_{date}*.pkt"
        files = sorted(glob.glob(pattern))
        print(f"Exchange {ex}: {len(files)} files")
        if not files:
            continue
        df_ex = pl.concat([pl.read_parquet(f) for f in files], how="vertical_relaxed").with_columns(
            pl.lit(name_map[ex]).alias("exchange")
        )
        parts.append(df_ex)

    if not parts:
        print(f"Err: No imbalance data for date {date}!")
        return pl.DataFrame()  # empty

    imb_df = pl.concat(parts, how="vertical_relaxed")

###    listed_map = imb_df.select(["snp_df", "listed"]).to_dict(as_series=False)
###    listed_dict = dict(zip(listed_map["Symbol"], listed_map["listed"]))
    listed_dict = snp_df[['Symbol', 'listed']].set_index('Symbol')['listed'].to_dict()

    imb_df = imb_df.with_columns(
        pl.col("symbol").replace(listed_dict).alias("listed_exchange")
    ).with_columns(
        pl.col("listed_exchange").replace({"XNAS": "NASDAQ", "XNYS": "NYSE", "BATS": "BATS", "ARCX": "ARCA"})
    )

    if imb_df.schema.get("ts_event") != pl.Datetime:
        imb_df = imb_df.with_columns(pl.col("ts_event").str.strptime(pl.Datetime, strict=False, exact=False, utc=True))
    imb_df = imb_df.with_columns(pl.col("ts_event").dt.date().alias("date"))

    top_exchanges = (
        imb_df.sort(["symbol", "date", "paired_qty"], descending=[False, False, True])
              .group_by(["symbol", "date"])
              .agg(pl.col("exchange").first().alias("top_exchange"))
    )
    imb_df = imb_df.join(top_exchanges, on=["symbol", "date"], how="left")

    odd_symbols = (
        imb_df.filter(pl.col("top_exchange") != pl.col("listed_exchange"))
              .select("symbol").unique().get_column("symbol").to_list()
    )
    print("Excluding symbols for which exchange with most auction liquidity "
          "according to DataBento != primary listing exchange: ", odd_symbols)

    if odd_symbols:
        overview = (
            imb_df.filter(pl.col("symbol").is_in(odd_symbols))
                  .group_by("symbol")
                  .agg(
                      listed_exchange=pl.col("listed_exchange").last(),
                      top_exchange=pl.col("top_exchange").last(),
                      paired_qty=pl.col("paired_qty").max(),
                  )
        )
        print(overview)

    tickers = [t for t in tickers if t not in odd_symbols]

    date_as_date = pl.Series([date]).str.strptime(pl.Date, strict=False, exact=False).item()
    imb_df = imb_df.filter(
        (pl.col("date") == date_as_date) &
        (pl.col("symbol").is_in(tickers)) &
        (pl.col("auction_type") == "C") &
        (pl.col("exchange") == pl.col("listed_exchange"))
    )
    if conf.set_nan_clr_prices:
        for c in ["auct_interest_clr_price", "cont_book_clr_price"]:
            if c in imb_df.columns:
                imb_df = imb_df.with_columns(
                    pl.when(pl.col(c) == 0.0).then(None).otherwise(pl.col(c)).alias(c)
                )

    # relative imbalances
    if {"ref_price", "cont_book_clr_price"} <= set(imb_df.columns):
        imb_df = imb_df.with_columns(
            ((pl.col("ref_price") - pl.col("cont_book_clr_price")) / pl.col("ref_price"))
            .alias("rel_imbalance_ref_far")
        )
    if {"ref_price", "auct_interest_clr_price"} <= set(imb_df.columns):
        imb_df = imb_df.with_columns(
            ((pl.col("ref_price") - pl.col("auct_interest_clr_price")) / pl.col("ref_price"))
            .alias("rel_imbalance_ref_close")
        )

    # side mapping and signed imbalance qty
    if "side" in imb_df.columns:
        imb_df = imb_df.with_columns(
            pl.col("side").replace({"B": 1.0, "A": -1.0, "N": 0.0}).cast(pl.Float32).alias("side")
        )
    if {"side", "total_imbalance_qty"} <= set(imb_df.columns):
        imb_df = imb_df.with_columns((pl.col("side") * pl.col("total_imbalance_qty")).alias("total_imbalance_qty"))

    # normalized imbalance measures
    imb_df = imb_df.with_columns(
        (pl.col("total_imbalance_qty") / pl.col("paired_qty")).alias("auc_imbalance_paired")
    )
    imb_df = imb_df.with_columns(
        buy_qty=(pl.col("paired_qty") + pl.col("total_imbalance_qty")) / 2,
        sell_qty=(pl.col("paired_qty") - pl.col("total_imbalance_qty")) / 2,
    ).with_columns(
        (pl.col("buy_qty") / pl.col("sell_qty")).log().alias("auc_imbalance_log_ratio")
    )

    imb_df = imb_df.sort(["ts_event", "symbol"])

    return imb_df

### imb_df.with_columns(second = pl.col("ts_event").dt.truncate("1s"),ms_past = ((pl.col("ts_event") - pl.col("ts_event").dt.truncate("1s")).dt.total_nanoseconds() // 1_000_000).cast(pl.Int64)).group_by("second").agg(max_ms_past = pl.col("ms_past").max()).sort("max_ms_past", descending=True)
### sorted: [477, 209, 139, 132, 131, ..., 26, 26, 26, 26, 26]

NS_PER_SEC = 1_000_000_000

def split_by_second_ns(df: pl.DataFrame,
                       ts_col: str,
                       use_right_bound: bool) -> Dict[int, pl.DataFrame]:
    df_sec = df.with_columns(sec=(pl.col(ts_col) // NS_PER_SEC + (1 if use_right_bound else 0)))
    return df_sec.partition_by("sec", as_dict=True, maintain_order=True)

def empty_like(df: pl.DataFrame) -> pl.DataFrame:
    return pl.DataFrame({name: pl.Series([], dtype=dt) for name, dt in df.schema.items()})

def iterate_per_second(df: pl.DataFrame,
                       df_t: pl.DataFrame,
                       imb_df: pl.DataFrame) -> None:
    ### Use right bound for trades / quotes (since participant_timestamp is the timestamp on the exchange):
    parts_a = split_by_second_ns(df, 'participant_timestamp', use_right_bound = True)
    parts_b = split_by_second_ns(df_t, 'participant_timestamp', use_right_bound = True)
    imb_df = imb_df.with_columns(pl.col("ts_event").cast(pl.Int64).alias("participant_timestamp"))
    ### Use *left* bound for imbalance updates (since timestamp is the time update is received from IB, and this will refer to market state at the previous second bound):
    parts_c = split_by_second_ns(imb_df, 'participant_timestamp', use_right_bound = False)
    imb_df = imb_df.drop("participant_timestamp")
    
    all_secs = sorted(set(parts_a.keys()) | set(parts_b.keys()) | set(parts_c.keys()))
    
    print('We have %d seconds in total'%(len(all_secs)))

    # prepare empties to reuse (avoid allocating per second)
    empty_a = empty_like(df)
    empty_b = empty_like(df_t)
    empty_c = empty_like(imb_df)

    all_dfs = []
    for sec in all_secs:
        a = parts_a.get(sec, empty_a)
        b = parts_b.get(sec, empty_b)
        c = parts_c.get(sec, empty_c)
        ### if (len(a) > 0 or len(b) > 0): ###  or len(c) > 0
        all_dfs.append((sec[0], a, b, c))
    return all_dfs

start_time_all = time.time()

spx_components_builder = SPIndexComposition()
client = RESTClient(conf.api_key)

ticker_str = '_'.join(conf.tickers) if conf.tickers is not None else 'all%s'%('_t%d'%(conf.top_k_stocks) if conf.top_k_stocks > 0 else '')

conf_str = '%s_%d'%('_'.join(conf.aggression_cutoffs), conf.compute_irregular_feats)

date_range = get_trading_days('NASDAQ', conf.start_date, conf.end_date)

print('We have %d trading days..'%(len(date_range)))

for date in date_range:
    print('Doing %s...'%(date))

    snp_df = get_snp_listing_exchange(spx_components_builder, client, date)
    imb_df = get_imbalance_dataframe_polars(date, snp_df)
          
    outfile_agg = '%s/%s_%s_%s_%s_1s_pl%d.pkt'%(conf.outfolder, conf.data_type, date, ticker_str, conf_str, conf.bulk_process)
    
###    if os.path.exists(outfile_agg):
###        agg_df_merged = pd.read_parquet(outfile_agg)
###    else:
    if True:
        df = pl.read_parquet('%s/%s_quotes_%s_60.00.pkt'%(conf.infolder, conf.data_type, date))
        df_t = pl.read_parquet('%s/%s_trades_%s_60.00.pkt'%(conf.infolder, conf.data_type, date))
        if conf.bulk_process:
            start_time = time.time()
            agg_df_merged = build_agg_df_merged_polars(df, df_t, date, imb_df,
                                                       crt_quote_state = None, crt_imb_state = None,
                                                       min_second_of_interest = None, max_second_of_interest = None,
                                                       by_ticker_ranges = False, is_bulk_processor = True, keep_backward_compatible = False)
            end_time = time.time() - start_time
            print('Doing %s (bulk) took %.2f seconds'%(date, end_time))
        else:
            seconds_list = iterate_per_second(df, df_t, imb_df)
            all_times = []
            all_dfs = []
            crt_quote_state = {}
            crt_imb_state = {}
            for (second, df_s, df_t_s, imb_df_s) in tqdm(seconds_list):
                start_time = time.time()
                agg_df_merged = build_agg_df_merged_polars(df_s, df_t_s, date, imb_df_s,
                                                           crt_quote_state = crt_quote_state, crt_imb_state = crt_imb_state,
                                                           min_second_of_interest = second, max_second_of_interest = second,
                                                           by_ticker_ranges = False, is_bulk_processor = False, keep_backward_compatible = False)
                all_times.append(time.time() - start_time)
                if conf.save_output:
                    all_dfs.append(agg_df_merged)
            print('Doing %s (streaming) took (mean=%.3f, std=%.3f, median=%.3f, min=%.3f, max=%.3f) seconds'%(date,
                                                                                                 np.mean(all_times),
                                                                                                 np.std(all_times),
                                                                                                 np.median(all_times),
                                                                                                 np.min(all_times),
                                                                                                 np.max(all_times)))
        if conf.save_output:
            if not conf.bulk_process:
                agg_df_merged = pl.concat(all_dfs, how="vertical", rechunk=True)
            agg_df_merged.write_parquet(outfile_agg)
        
print('Execution took %.2f minutes'%((time.time() - start_time_all) / 60))

