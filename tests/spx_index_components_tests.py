import pytest
from datetime import date

from spx_index_components import SPIndexComposition

def test_composition_dec_15_18_2023():
    index = SPIndexComposition()
    target_date = date(2023, 12, 15)
    composition1 = index.get_composition(target_date)

    target_date = date(2023, 12, 18)
    composition2 = index.get_composition(target_date)

    # Expected tickers that should be in the index by 2023-12-15
    expected_in = [
        "ACGL", "TRGP", "PCG", "EQT", "CSGP", "INVH", "KDP", "ON", "VICI",
        "WBD", "CPT", "MOH", "NDSN", "CEG", "STLD", "FSLR", "AXON", "FICO",
        "BG", "PODD", "PANW"
    ]

    # Expected tickers that should NOT be in the index by 2023-12-15
    expected_out = [
        "ABMD", "FBHS", "TWTR", "NLSN", "CTXS", "DRE", "PVH", "PENN",
        "UAA", "UA", "IPGP", "CERN", "DISCA", "DISCK", "PBCT", "INFO",
        "XLNX", "GPS", "SBNY", "SIVB", "LUMN", "FRC"
    ]

    expected_not_yet_in = [
        "COIN", "DASH", "TKO", "WSM", "EXE", "APO", "WDAY", "LII", "TPL",
        "AMTM", "PLTR", "DELL", "ERIE", "KKR", "CRWD", "GDDY", "BLDR"
    ]

    expected_not_yet_out = [
        "DFS", "BWA", "TFX", "CE", "FMC", "QRVO", "CTLT", "MRO", "AAL",
        "ETSY", "BIO", "RHI", "CMA", "ILMN", "SEDG"
    ]

    blue_chips = [
        "AAPL", "MSFT", "GOOGL", "AMZN", "META", "BRK.B", "TSLA", "NVDA",
        "JPM", "V", "UNH", "PG", "HD", "MA", "DIS"
    ]

    for ticker in expected_in:
        assert ticker in composition1, f"{ticker} should be in the index on 2023-12-15"
    for ticker in expected_out:
        assert ticker not in composition1, f"{ticker} should NOT be in the index on 2023-12-15"
    for ticker in expected_not_yet_in:
        assert ticker not in composition1, f"{ticker} should NOT be in the index on 2023-12-15 (not yet added)"
    for ticker in expected_not_yet_out:
        assert ticker in composition1, f"{ticker} should be in the index on 2023-12-15 (not yet removed)"
    for ticker in blue_chips:
        assert ticker in composition2, f"{ticker} should be a blue chip in the index on 2023-12-15"

    # composition should be same on second date
    for ticker in expected_in:
        assert ticker in composition2, f"{ticker} should be in the index on 2023-12-18"
    for ticker in expected_out:
        assert ticker not in composition2, f"{ticker} should NOT be in the index on 2023-12-18"
    for ticker in expected_not_yet_in:
        assert ticker not in composition1, f"{ticker} should NOT be in the index on 2023-12-18 (not yet added)"
    for ticker in expected_not_yet_out:
        assert ticker in composition1, f"{ticker} should be in the index on 2023-12-18 (not yet removed)"
    for ticker in blue_chips:
        assert ticker in composition1, f"{ticker} should be a blue chip in the index on 2023-12-18"

def test_composition_dec_18_19_2025():
    index = SPIndexComposition()
    print(f"Len: {len(index.ref_composition)}")
    target_date = date(2025, 5, 18)
    composition1 = index.get_composition(target_date)

    target_date = date(2025, 5, 19)
    composition2 = index.get_composition(target_date)
    print(f"Len1: {len(composition1)}")

    expected_in = [
        "ACGL", "TRGP", "PCG", "EQT", "CSGP", "INVH", "KDP", "ON", "VICI",
        "WBD", "CPT", "MOH", "NDSN", "CEG", "STLD", "FSLR", "AXON", "FICO",
        "BG", "PODD", "PANW", "DASH", "TKO", "WSM", "EXE", "APO", "WDAY", "LII", "TPL",
        "PLTR", "DELL", "ERIE", "KKR", "CRWD", "GDDY", "BLDR"
    ]

    expected_out = [
        "ABMD", "FBHS", "TWTR", "NLSN", "CTXS", "DRE", "PVH", "PENN",
        "UAA", "UA", "IPGP", "CERN", "DISCA", "DISCK", "PBCT", "INFO",
        "XLNX", "GPS", "SBNY", "SIVB", "LUMN", "FRC", "BWA", "TFX", "CE", "FMC", "QRVO", "CTLT", "MRO", "AAL",
        "ETSY", "BIO", "RHI", "CMA", "ILMN", "SEDG"
    ]

    expected_not_yet_in = [
        "COIN"
    ]

    expected_not_yet_out = [
        "DFS"
    ]

    blue_chips = [
        "AAPL", "MSFT", "GOOGL", "AMZN", "META", "BRK.B", "TSLA", "NVDA",
        "JPM", "V", "UNH", "PG", "HD", "MA", "DIS"
    ]

    for ticker in expected_in:
        assert ticker in composition1, f"{ticker} should be in the index on d1"
    for ticker in expected_out:
        assert ticker not in composition1, f"{ticker} should NOT be in the index on d1"
    for ticker in expected_not_yet_in:
        assert ticker not in composition1, f"{ticker} should NOT be in the index on d1 (not yet added)"
    for ticker in expected_not_yet_out:
        assert ticker in composition1, f"{ticker} should be in the index on d1 (not yet removed)"
    for ticker in blue_chips:
        assert ticker in composition2, f"{ticker} should be a blue chip in the index on d1"

    # composition should be same on second date
    for ticker in expected_in:
        assert ticker in composition2, f"{ticker} should be in the index on d2"
    for ticker in expected_out:
        assert ticker not in composition2, f"{ticker} should NOT be in the index on d2"
    for ticker in expected_not_yet_in:
        assert ticker not in composition1, f"{ticker} should NOT be in the index on d2 (not yet added)"
    for ticker in expected_not_yet_out:
        assert ticker in composition1, f"{ticker} should be in the index on d2 (not yet removed)"
    for ticker in blue_chips:
        assert ticker in composition1, f"{ticker} should be a blue chip in the index on d2"
