from datetime import date

class SPIndexComposition:
    def __init__(self):
        self._additions = {
            date(2025, 7, 23): ["XYZ"],
            date(2025, 7, 18): ["TTD"],
            date(2025, 7, 9): ["DDOG"],
            date(2025, 5, 19): ["COIN"],
            date(2025, 3, 24): ["DASH", "TKO", "WSM", "EXE"],
            date(2024, 12, 23): ["APO", "WDAY", "LII"],
            date(2024, 11, 26): ["TPL"],
            date(2024, 10, 1): ["AMTM"],
            date(2024, 9, 23): ["PLTR", "DELL", "ERIE"],
            date(2024, 6, 24): ["KKR", "CRWD", "GDDY"],
            date(2023, 12, 18): ["BLDR"],
            date(2023, 10, 18): ["HUBB", "LULU"],
            date(2023, 9, 18): ["BX", "ABNB"],
            date(2023, 6, 20): ["PANW"],
            date(2023, 5, 4): ["AXON"],
            date(2023, 3, 20): ["FICO"],
            date(2023, 3, 15): ["BG", "PODD"],
            date(2022, 12, 22): ["STLD"],
            date(2022, 12, 19): ["FSLR"],
            date(2022, 11, 1): ["ACGL"],
            date(2022, 10, 12): ["TRGP"],
            date(2022, 10, 3): ["PCG", "EQT"],
            date(2022, 9, 19): ["CSGP", "INVH"],
            date(2022, 6, 21): ["KDP", "ON"],
            date(2022, 6, 8): ["VICI"],
            date(2022, 4, 11): ["WBD"],
            date(2022, 4, 4): ["CPT"],
            date(2022, 3, 2): ["MOH"],
            date(2022, 2, 15): ["NDSN"],
            date(2022, 2, 2): ["CEG"],
        }

        self._removals = {
            date(2025, 7, 23): ["HES"],
            date(2025, 7, 18): ["ANSS"],
            date(2025, 7, 9): ["JNPR"],
            date(2025, 5, 19): ["DFS"],
            date(2025, 3, 24): ["BWA", "TFX", "CE", "FMC"],
            date(2024, 12, 23): ["QRVO", "AMTM", "CTLT"],
            date(2024, 11, 26): ["MRO"],
            date(2024, 9, 23): ["AAL", "ETSY", "BIO"],
            date(2024, 6, 24): ["RHI", "CMA", "ILMN"],
            date(2023, 12, 18): ["SEDG"],
            date(2023, 10, 18): ["OGN", "ATVI"],
            date(2023, 9, 18): ["LNC", "NWL"],
            date(2023, 6, 20): ["DISH"],
            date(2023, 5, 4): ["FRC"],
            date(2023, 3, 20): ["LUMN"],
            date(2023, 3, 15): ["SBNY", "SIVB"],
            date(2022, 12, 22): ["ABMD"],
            date(2022, 12, 19): ["FBHS"],
            date(2022, 11, 1): ["TWTR"],
            date(2022, 10, 12): ["NLSN"],
            date(2022, 10, 3): ["CTXS", "DRE"],
            date(2022, 9, 19): ["PVH", "PENN"],
            date(2022, 6, 21): ["UAA", "UA", "IPGP"],
            date(2022, 6, 8): ["CERN"],
            date(2022, 4, 11): ["DISCA", "DISCK"],
            date(2022, 4, 4): ["PBCT"],
            date(2022, 3, 2): ["INFO"],
            date(2022, 2, 15): ["XLNX"],
            date(2022, 2, 3): ["GPS"],
        }

        self._ref_date = date(2025, 5, 3)
        self.ref_composition = [
                "MMM", "AOS", "ABT", "ABBV", "ACN", "ADBE", "AMD", "AES", "AFL", "A",
                "APD", "ABNB", "AKAM", "ALB", "ARE", "ALGN", "ALLE", "LNT", "ALL", "GOOGL",
                "GOOG", "MO", "AMZN", "AMCR", "AEE", "AEP", "AXP", "AIG", "AMT", "AWK",
                "AMP", "AME", "AMGN", "APH", "ADI", "ANSS", "AON", "APA", "APO", "AAPL",
                "AMAT", "APTV", "ACGL", "ADM", "ANET", "AJG", "AIZ", "T", "ATO", "ADSK",
                "ADP", "AZO", "AVB", "AVY", "AXON", "BKR", "BALL", "BAC", "BAX", "BDX",
                "BRK.B", "BBY", "TECH", "BIIB", "BLK", "BX", "BK", "BA", "BKNG", "BSX",
                "BMY", "AVGO", "BR", "BRO", "BF.B", "BLDR", "BG", "BXP", "CHRW", "CDNS",
                "CZR", "CPT", "CPB", "COF", "CAH", "KMX", "CCL", "CARR", "CAT", "CBOE",
                "CBRE", "CDW", "COR", "CNC", "CNP", "CF", "CRL", "SCHW", "CHTR", "CVX",
                "CMG", "CB", "CHD", "CI", "CINF", "CTAS", "CSCO", "C", "CFG", "CLX",
                "CME", "CMS", "KO", "CTSH", "DFS", "CL", "CMCSA", "CAG", "COP", "ED",
                "STZ", "CEG", "COO", "CPRT", "GLW", "CPAY", "CTVA", "CSGP", "COST", "CTRA",
                "CRWD", "CCI", "CSX", "CMI", "CVS", "DHR", "DRI", "DVA", "DAY", "DECK",
                "DE", "DELL", "DAL", "DVN", "DXCM", "FANG", "DLR", "DG", "DLTR", "D",
                "DPZ", "DASH", "DOV", "DOW", "DHI", "DTE", "DUK", "DD", "EMN", "ETN",
                "EBAY", "ECL", "EIX", "EW", "EA", "ELV", "EMR", "ENPH", "ETR", "EOG",
                "EPAM", "EQT", "EFX", "EQIX", "EQR", "ERIE", "ESS", "EL", "EG", "EVRG",
                "ES", "EXC", "EXE", "EXPE", "EXPD", "EXR", "XOM", "FFIV", "FDS", "FICO",
                "FAST", "FRT", "FDX", "FIS", "FITB", "FSLR", "FE", "FI", "F", "FTNT",
                "FTV", "FOXA", "FOX", "BEN", "FCX", "GRMN", "IT", "GE", "GEHC", "GEV",
                "GEN", "GNRC", "GD", "GIS", "GM", "GPC", "GILD", "GPN", "GL", "GDDY",
                "GS", "HAL", "HIG", "HAS", "HCA", "DOC", "HSIC", "HSY", "HES", "HPE",
                "HLT", "HOLX", "HD", "HON", "HRL", "HST", "HWM", "HPQ", "HUBB", "HUM",
                "HBAN", "HII", "IBM", "IEX", "IDXX", "ITW", "INCY", "IR", "PODD", "INTC",
                "ICE", "IFF", "IP", "IPG", "INTU", "ISRG", "IVZ", "INVH", "IQV", "IRM",
                "JBHT", "JBL", "JKHY", "J", "JNJ", "JCI", "JPM", "JNPR", "K", "KVUE",
                "KDP", "KEY", "KEYS", "KMB", "KIM", "KMI", "KKR", "KLAC", "KHC", "KR",
                "LHX", "LH", "LRCX", "LW", "LVS", "LDOS", "LEN", "LII", "LLY", "LIN",
                "LYV", "LKQ", "LMT", "L", "LOW", "LULU", "LYB", "MTB", "MPC", "MKTX",
                "MAR", "MMC", "MLM", "MAS", "MA", "MTCH", "MKC", "MCD", "MCK", "MDT",
                "MRK", "META", "MET", "MTD", "MGM", "MCHP", "MU", "MSFT", "MAA", "MRNA",
                "MHK", "MOH", "TAP", "MDLZ", "MPWR", "MNST", "MCO", "MS", "MOS", "MSI",
                "MSCI", "NDAQ", "NTAP", "NFLX", "NEM", "NWSA", "NWS", "NEE", "NKE", "NI",
                "NDSN", "NSC", "NTRS", "NOC", "NCLH", "NRG", "NUE", "NVDA", "NVR", "NXPI",
                "ORLY", "OXY", "ODFL", "OMC", "ON", "OKE", "ORCL", "OTIS", "PCAR", "PKG",
                "PLTR", "PANW", "PARA", "PH", "PAYX", "PAYC", "PYPL", "PNR", "PEP", "PFE",
                "PCG", "PM", "PSX", "PNW", "PNC", "POOL", "PPG", "PPL", "PFG", "PG",
                "PGR", "PLD", "PRU", "PEG", "PTC", "PSA", "PHM", "PWR", "QCOM", "DGX",
                "RL", "RJF", "RTX", "O", "REG", "REGN", "RF", "RSG", "RMD", "RVTY",
                "ROK", "ROL", "ROP", "ROST", "RCL", "SPGI", "CRM", "SBAC", "SLB", "STX",
                "SRE", "NOW", "SHW", "SPG", "SWKS", "SJM", "SW", "SNA", "SOLV", "SO",
                "LUV", "SWK", "SBUX", "STT", "STLD", "STE", "SYK", "SMCI", "SYF", "SNPS",
                "SYY", "TMUS", "TROW", "TTWO", "TPR", "TRGP", "TGT", "TEL", "TDY", "TER",
                "TSLA", "TXN", "TPL", "TXT", "TMO", "TJX", "TKO", "TSCO", "TT", "TDG",
                "TRV", "TRMB", "TFC", "TYL", "TSN", "USB", "UBER", "UDR", "ULTA", "UNP",
                "UAL", "UPS", "URI", "UNH", "UHS", "VLO", "VTR", "VLTO", "VRSN", "VRSK",
                "VZ", "VRTX", "VTRS", "VICI", "V", "VST", "VMC", "WRB", "GWW", "WAB",
                "WBA", "WMT", "DIS", "WBD", "WM", "WAT", "WEC", "WFC", "WELL", "WST",
                "WDC", "WY", "WSM", "WMB", "WTW", "WDAY", "WYNN", "XEL", "XYL", "YUM",
                "ZBRA", "ZBH", "ZTS",
            ]

    def get_composition(self, target_date: date):
        current_set = set(self.ref_composition)
        if target_date == self._ref_date:
            return sorted(current_set)

        date_range = sorted(set(self._additions) | set(self._removals))
        if target_date > self._ref_date:
            for d in date_range:
                if self._ref_date < d <= target_date:
                    current_set.update(self._additions.get(d, []))
                    current_set.difference_update(self._removals.get(d, []))
        else:
            for d in reversed(date_range):
                if target_date < d <= self._ref_date:
                    current_set.difference_update(self._additions.get(d, []))
                    print(f"Removing additions for {d}: {self._additions.get(d, [])}")
                    current_set.update(self._removals.get(d, []))
                    print(f"Adding removals for {d}: {self._removals.get(d, [])}")
        return sorted(current_set)

