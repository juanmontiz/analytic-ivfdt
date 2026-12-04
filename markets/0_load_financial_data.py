#!/usr/bin/env python3
"""
0_load_financial_data.py — NYSE Stock Price Data Loader
=========================================================

Downloads and prepares NYSE stock daily closing price time series
for IV-FDT analysis, computing log-returns suitable for stationarity
testing and OU parameter estimation.

This module provides data-loading functions only.  For the full IV-FDT
pipeline, see the Jupyter notebook:
  - IVFDT_Standard_OU_pipeline_windows_overlapping.ipynb

Data source
-----------
**yfinance** (requires ``pip install yfinance``):
   Downloads up-to-date adjusted closing prices directly from Yahoo Finance.
   Cached locally to ``data/financial_data.csv`` after the first download.

Public API
----------
load_financial_series(tickers, date_start, date_end, source, use_returns, log_returns, cache_path)
    Download all requested stock series and combine into a single
    DataFrame with aligned trading-day timestamps.  Returns log-returns
    (``use_returns=True``, recommended) or raw adjusted prices.

TICKERS_1985_2_GICS : list[str]
    Pre-Black-Monday selection — 22 tickers (2 per GICS sector), all with yfinance data back to ≥1985.
TICKERS_1985_1_GICS : list[str]
    Pre-Black-Monday selection — 11 tickers (1 per GICS sector), market-cap leader from each pair.
TICKERS_1995_2_GICS : list[str]
    22 tickers relevant for mid-1990s analysis, all with data by Jan 1995.
TICKERS_1995_1_GICS : list[str]
    11 tickers relevant for mid-1990s analysis, market-cap leader from each pair.
TICKERS_2005_2_GICS : list[str]
    22 tickers relevant for early-2000s analysis, all with data by Jan 2005.
TICKERS_2005_1_GICS : list[str]
    11 tickers relevant for early-2000s analysis, market-cap leader from each pair.
TICKERS_2015_2_GICS : list[str]
    22 tickers relevant for mid-2010s analysis, all with data by Jan 2015.
TICKERS_2015_1_GICS : list[str]
    11 tickers relevant for mid-2010s analysis, market-cap leader from each pair.
DEFAULT_TICKERS : list[str]
    Alias for TICKERS_1985_2_GICS (oldest set with most history).

ALL_TICKERS : list[str]
    503 S&P 500 constituents from the current index membership.

SECTOR_MAP : dict
    Ticker → sector name.

Usage Example
-------------
    from load_financial_data import load_financial_series, TICKERS_2005_2_GICS, SECTOR_MAP

    # Download updated data for the 2002–2007 period
    df = load_financial_series(tickers=TICKERS_2005_2_GICS)

    # Use the oldest set with most history (default)
    df = load_financial_series()

    # Restrict date range
    df = load_financial_series(tickers=TICKERS_1985_2_GICS, date_start='1985-01-01', date_end='1990-12')

    # Get sector information
    sectors = SECTOR_MAP
"""

import os
import warnings
import numpy as np
import pandas as pd

# =============================================================================
# Sector Map — ticker → GICS Sector for 503 S&P 500 constituents
# =============================================================================

SECTOR_MAP: dict = {
    # Communication Services
    'CHTR': 'Communication Services',
    'CMCSA': 'Communication Services',
    'DIS': 'Communication Services',
    'EA': 'Communication Services',
    'FOX': 'Communication Services',
    'FOXA': 'Communication Services',
    'GOOG': 'Communication Services',
    'GOOGL': 'Communication Services',
    'LYV': 'Communication Services',
    'META': 'Communication Services',
    'NFLX': 'Communication Services',
    'NWS': 'Communication Services',
    'NWSA': 'Communication Services',
    'OMC': 'Communication Services',
    'PSKY': 'Communication Services',
    'SATS': 'Communication Services',
    'T': 'Communication Services',
    'TKO': 'Communication Services',
    'TMUS': 'Communication Services',
    'TTD': 'Communication Services',
    'TTWO': 'Communication Services',
    'VZ': 'Communication Services',
    'WBD': 'Communication Services',
    # Consumer Discretionary
    'ABNB': 'Consumer Discretionary',
    'AMZN': 'Consumer Discretionary',
    'APTV': 'Consumer Discretionary',
    'AZO': 'Consumer Discretionary',
    'BBY': 'Consumer Discretionary',
    'BKNG': 'Consumer Discretionary',
    'CCL': 'Consumer Discretionary',
    'CMG': 'Consumer Discretionary',
    'CVNA': 'Consumer Discretionary',
    'DASH': 'Consumer Discretionary',
    'DECK': 'Consumer Discretionary',
    'DHI': 'Consumer Discretionary',
    'DPZ': 'Consumer Discretionary',
    'DRI': 'Consumer Discretionary',
    'EBAY': 'Consumer Discretionary',
    'EXPE': 'Consumer Discretionary',
    'F': 'Consumer Discretionary',
    'GM': 'Consumer Discretionary',
    'GPC': 'Consumer Discretionary',
    'GRMN': 'Consumer Discretionary',
    'HAS': 'Consumer Discretionary',
    'HD': 'Consumer Discretionary',
    'HLT': 'Consumer Discretionary',
    'LEN': 'Consumer Discretionary',
    'LOW': 'Consumer Discretionary',
    'LULU': 'Consumer Discretionary',
    'LVS': 'Consumer Discretionary',
    'MAR': 'Consumer Discretionary',
    'MCD': 'Consumer Discretionary',
    'MGM': 'Consumer Discretionary',
    'NCLH': 'Consumer Discretionary',
    'NKE': 'Consumer Discretionary',
    'NVR': 'Consumer Discretionary',
    'ORLY': 'Consumer Discretionary',
    'PHM': 'Consumer Discretionary',
    'POOL': 'Consumer Discretionary',
    'RCL': 'Consumer Discretionary',
    'RL': 'Consumer Discretionary',
    'ROST': 'Consumer Discretionary',
    'SBUX': 'Consumer Discretionary',
    'TJX': 'Consumer Discretionary',
    'TPR': 'Consumer Discretionary',
    'TSCO': 'Consumer Discretionary',
    'TSLA': 'Consumer Discretionary',
    'ULTA': 'Consumer Discretionary',
    'WSM': 'Consumer Discretionary',
    'WYNN': 'Consumer Discretionary',
    'YUM': 'Consumer Discretionary',
    # Consumer Staples
    'ADM': 'Consumer Staples',
    'BF.B': 'Consumer Staples',
    'BG': 'Consumer Staples',
    'CAG': 'Consumer Staples',
    'CASY': 'Consumer Staples',
    'CHD': 'Consumer Staples',
    'CL': 'Consumer Staples',
    'CLX': 'Consumer Staples',
    'COST': 'Consumer Staples',
    'CPB': 'Consumer Staples',
    'DG': 'Consumer Staples',
    'DLTR': 'Consumer Staples',
    'EL': 'Consumer Staples',
    'GIS': 'Consumer Staples',
    'HRL': 'Consumer Staples',
    'HSY': 'Consumer Staples',
    'KDP': 'Consumer Staples',
    'KHC': 'Consumer Staples',
    'KMB': 'Consumer Staples',
    'KO': 'Consumer Staples',
    'KR': 'Consumer Staples',
    'KVUE': 'Consumer Staples',
    'MDLZ': 'Consumer Staples',
    'MKC': 'Consumer Staples',
    'MNST': 'Consumer Staples',
    'MO': 'Consumer Staples',
    'PEP': 'Consumer Staples',
    'PG': 'Consumer Staples',
    'PM': 'Consumer Staples',
    'SJM': 'Consumer Staples',
    'STZ': 'Consumer Staples',
    'SYY': 'Consumer Staples',
    'TAP': 'Consumer Staples',
    'TGT': 'Consumer Staples',
    'TSN': 'Consumer Staples',
    'WMT': 'Consumer Staples',
    # Energy
    'APA': 'Energy',
    'BKR': 'Energy',
    'COP': 'Energy',
    'CVX': 'Energy',
    'DVN': 'Energy',
    'EOG': 'Energy',
    'EQT': 'Energy',
    'EXE': 'Energy',
    'FANG': 'Energy',
    'HAL': 'Energy',
    'KMI': 'Energy',
    'MPC': 'Energy',
    'OKE': 'Energy',
    'OXY': 'Energy',
    'PSX': 'Energy',
    'SLB': 'Energy',
    'TPL': 'Energy',
    'TRGP': 'Energy',
    'VLO': 'Energy',
    'WMB': 'Energy',
    'XOM': 'Energy',
    # Financials
    'ACGL': 'Financials',
    'AFL': 'Financials',
    'AIG': 'Financials',
    'AIZ': 'Financials',
    'AJG': 'Financials',
    'ALL': 'Financials',
    'AMP': 'Financials',
    'AON': 'Financials',
    'APO': 'Financials',
    'ARES': 'Financials',
    'AXP': 'Financials',
    'BAC': 'Financials',
    'BEN': 'Financials',
    'BLK': 'Financials',
    'BNY': 'Financials',
    'BRK.B': 'Financials',
    'BRO': 'Financials',
    'BX': 'Financials',
    'C': 'Financials',
    'CB': 'Financials',
    'CBOE': 'Financials',
    'CFG': 'Financials',
    'CINF': 'Financials',
    'CME': 'Financials',
    'COF': 'Financials',
    'COIN': 'Financials',
    'CPAY': 'Financials',
    'EG': 'Financials',
    'ERIE': 'Financials',
    'FDS': 'Financials',
    'FIS': 'Financials',
    'FISV': 'Financials',
    'FITB': 'Financials',
    'GL': 'Financials',
    'GPN': 'Financials',
    'GS': 'Financials',
    'HBAN': 'Financials',
    'HIG': 'Financials',
    'HOOD': 'Financials',
    'IBKR': 'Financials',
    'ICE': 'Financials',
    'IVZ': 'Financials',
    'JKHY': 'Financials',
    'JPM': 'Financials',
    'KEY': 'Financials',
    'KKR': 'Financials',
    'L': 'Financials',
    'MA': 'Financials',
    'MCO': 'Financials',
    'MET': 'Financials',
    'MRSH': 'Financials',
    'MS': 'Financials',
    'MSCI': 'Financials',
    'MTB': 'Financials',
    'NDAQ': 'Financials',
    'NTRS': 'Financials',
    'PFG': 'Financials',
    'PGR': 'Financials',
    'PNC': 'Financials',
    'PRU': 'Financials',
    'PYPL': 'Financials',
    'RF': 'Financials',
    'RJF': 'Financials',
    'SCHW': 'Financials',
    'SPGI': 'Financials',
    'STT': 'Financials',
    'SYF': 'Financials',
    'TFC': 'Financials',
    'TROW': 'Financials',
    'TRV': 'Financials',
    'USB': 'Financials',
    'V': 'Financials',
    'WFC': 'Financials',
    'WRB': 'Financials',
    'WTW': 'Financials',
    'XYZ': 'Financials',
    # Health Care
    'A': 'Health Care',
    'ABBV': 'Health Care',
    'ABT': 'Health Care',
    'ALGN': 'Health Care',
    'AMGN': 'Health Care',
    'BAX': 'Health Care',
    'BDX': 'Health Care',
    'BIIB': 'Health Care',
    'BMY': 'Health Care',
    'BSX': 'Health Care',
    'CAH': 'Health Care',
    'CI': 'Health Care',
    'CNC': 'Health Care',
    'COO': 'Health Care',
    'COR': 'Health Care',
    'CRL': 'Health Care',
    'CVS': 'Health Care',
    'DGX': 'Health Care',
    'DHR': 'Health Care',
    'DVA': 'Health Care',
    'DXCM': 'Health Care',
    'ELV': 'Health Care',
    'EW': 'Health Care',
    'GEHC': 'Health Care',
    'GILD': 'Health Care',
    'HCA': 'Health Care',
    'HSIC': 'Health Care',
    'HUM': 'Health Care',
    'IDXX': 'Health Care',
    'INCY': 'Health Care',
    'IQV': 'Health Care',
    'ISRG': 'Health Care',
    'JNJ': 'Health Care',
    'LH': 'Health Care',
    'LLY': 'Health Care',
    'MCK': 'Health Care',
    'MDT': 'Health Care',
    'MRK': 'Health Care',
    'MRNA': 'Health Care',
    'MTD': 'Health Care',
    'PFE': 'Health Care',
    'PODD': 'Health Care',
    'REGN': 'Health Care',
    'RMD': 'Health Care',
    'RVTY': 'Health Care',
    'SOLV': 'Health Care',
    'STE': 'Health Care',
    'SYK': 'Health Care',
    'TECH': 'Health Care',
    'TMO': 'Health Care',
    'UHS': 'Health Care',
    'UNH': 'Health Care',
    'VEEV': 'Health Care',
    'VRTX': 'Health Care',
    'VTRS': 'Health Care',
    'WAT': 'Health Care',
    'WST': 'Health Care',
    'ZBH': 'Health Care',
    'ZTS': 'Health Care',
    # Industrials
    'ADP': 'Industrials',
    'ALLE': 'Industrials',
    'AME': 'Industrials',
    'AOS': 'Industrials',
    'AXON': 'Industrials',
    'BA': 'Industrials',
    'BLDR': 'Industrials',
    'BR': 'Industrials',
    'CARR': 'Industrials',
    'CAT': 'Industrials',
    'CHRW': 'Industrials',
    'CMI': 'Industrials',
    'CPRT': 'Industrials',
    'CSX': 'Industrials',
    'CTAS': 'Industrials',
    'DAL': 'Industrials',
    'DE': 'Industrials',
    'DOV': 'Industrials',
    'EFX': 'Industrials',
    'EME': 'Industrials',
    'EMR': 'Industrials',
    'ETN': 'Industrials',
    'EXPD': 'Industrials',
    'FAST': 'Industrials',
    'FDX': 'Industrials',
    'FDXF': 'Industrials',
    'FIX': 'Industrials',
    'FTV': 'Industrials',
    'GD': 'Industrials',
    'GE': 'Industrials',
    'GEV': 'Industrials',
    'GNRC': 'Industrials',
    'GWW': 'Industrials',
    'HII': 'Industrials',
    'HON': 'Industrials',
    'HUBB': 'Industrials',
    'HWM': 'Industrials',
    'IEX': 'Industrials',
    'IR': 'Industrials',
    'ITW': 'Industrials',
    'J': 'Industrials',
    'JBHT': 'Industrials',
    'JCI': 'Industrials',
    'LDOS': 'Industrials',
    'LHX': 'Industrials',
    'LII': 'Industrials',
    'LMT': 'Industrials',
    'LUV': 'Industrials',
    'MAS': 'Industrials',
    'MMM': 'Industrials',
    'NDSN': 'Industrials',
    'NOC': 'Industrials',
    'NSC': 'Industrials',
    'ODFL': 'Industrials',
    'OTIS': 'Industrials',
    'PAYX': 'Industrials',
    'PCAR': 'Industrials',
    'PH': 'Industrials',
    'PNR': 'Industrials',
    'PWR': 'Industrials',
    'ROK': 'Industrials',
    'ROL': 'Industrials',
    'RSG': 'Industrials',
    'RTX': 'Industrials',
    'SNA': 'Industrials',
    'SWK': 'Industrials',
    'TDG': 'Industrials',
    'TT': 'Industrials',
    'TXT': 'Industrials',
    'UAL': 'Industrials',
    'UBER': 'Industrials',
    'UNP': 'Industrials',
    'UPS': 'Industrials',
    'URI': 'Industrials',
    'VLTO': 'Industrials',
    'VRSK': 'Industrials',
    'VRT': 'Industrials',
    'WAB': 'Industrials',
    'WM': 'Industrials',
    'XYL': 'Industrials',
    # Information Technology
    'AAPL': 'Information Technology',
    'ACN': 'Information Technology',
    'ADBE': 'Information Technology',
    'ADI': 'Information Technology',
    'ADSK': 'Information Technology',
    'AKAM': 'Information Technology',
    'AMAT': 'Information Technology',
    'AMD': 'Information Technology',
    'ANET': 'Information Technology',
    'APH': 'Information Technology',
    'APP': 'Information Technology',
    'AVGO': 'Information Technology',
    'CDNS': 'Information Technology',
    'CDW': 'Information Technology',
    'CIEN': 'Information Technology',
    'COHR': 'Information Technology',
    'CRM': 'Information Technology',
    'CRWD': 'Information Technology',
    'CSCO': 'Information Technology',
    'CTSH': 'Information Technology',
    'DDOG': 'Information Technology',
    'DELL': 'Information Technology',
    'FFIV': 'Information Technology',
    'FICO': 'Information Technology',
    'FSLR': 'Information Technology',
    'FTNT': 'Information Technology',
    'GDDY': 'Information Technology',
    'GEN': 'Information Technology',
    'GLW': 'Information Technology',
    'HPE': 'Information Technology',
    'HPQ': 'Information Technology',
    'IBM': 'Information Technology',
    'INTC': 'Information Technology',
    'INTU': 'Information Technology',
    'IT': 'Information Technology',
    'JBL': 'Information Technology',
    'KEYS': 'Information Technology',
    'KLAC': 'Information Technology',
    'LITE': 'Information Technology',
    'LRCX': 'Information Technology',
    'MCHP': 'Information Technology',
    'MPWR': 'Information Technology',
    'MSFT': 'Information Technology',
    'MSI': 'Information Technology',
    'MU': 'Information Technology',
    'NOW': 'Information Technology',
    'NTAP': 'Information Technology',
    'NVDA': 'Information Technology',
    'NXPI': 'Information Technology',
    'ON': 'Information Technology',
    'ORCL': 'Information Technology',
    'PANW': 'Information Technology',
    'PLTR': 'Information Technology',
    'PTC': 'Information Technology',
    'Q': 'Information Technology',
    'QCOM': 'Information Technology',
    'ROP': 'Information Technology',
    'SMCI': 'Information Technology',
    'SNDK': 'Information Technology',
    'SNPS': 'Information Technology',
    'STX': 'Information Technology',
    'SWKS': 'Information Technology',
    'TDY': 'Information Technology',
    'TEL': 'Information Technology',
    'TER': 'Information Technology',
    'TRMB': 'Information Technology',
    'TXN': 'Information Technology',
    'TYL': 'Information Technology',
    'VRSN': 'Information Technology',
    'WDAY': 'Information Technology',
    'WDC': 'Information Technology',
    'ZBRA': 'Information Technology',
    # Materials
    'ALB': 'Materials',
    'AMCR': 'Materials',
    'APD': 'Materials',
    'AVY': 'Materials',
    'BALL': 'Materials',
    'CF': 'Materials',
    'CRH': 'Materials',
    'CTVA': 'Materials',
    'DD': 'Materials',
    'DOW': 'Materials',
    'ECL': 'Materials',
    'FCX': 'Materials',
    'IFF': 'Materials',
    'IP': 'Materials',
    'LIN': 'Materials',
    'LYB': 'Materials',
    'MLM': 'Materials',
    'MOS': 'Materials',
    'NEM': 'Materials',
    'NUE': 'Materials',
    'PKG': 'Materials',
    'PPG': 'Materials',
    'SHW': 'Materials',
    'STLD': 'Materials',
    'SW': 'Materials',
    'VMC': 'Materials',
    # Real Estate
    'AMT': 'Real Estate',
    'ARE': 'Real Estate',
    'AVB': 'Real Estate',
    'BXP': 'Real Estate',
    'CBRE': 'Real Estate',
    'CCI': 'Real Estate',
    'CPT': 'Real Estate',
    'CSGP': 'Real Estate',
    'DLR': 'Real Estate',
    'DOC': 'Real Estate',
    'EQIX': 'Real Estate',
    'EQR': 'Real Estate',
    'ESS': 'Real Estate',
    'EXR': 'Real Estate',
    'FRT': 'Real Estate',
    'HST': 'Real Estate',
    'INVH': 'Real Estate',
    'IRM': 'Real Estate',
    'KIM': 'Real Estate',
    'MAA': 'Real Estate',
    'O': 'Real Estate',
    'PLD': 'Real Estate',
    'PSA': 'Real Estate',
    'REG': 'Real Estate',
    'SBAC': 'Real Estate',
    'SPG': 'Real Estate',
    'UDR': 'Real Estate',
    'VICI': 'Real Estate',
    'VTR': 'Real Estate',
    'WELL': 'Real Estate',
    'WY': 'Real Estate',
    # Utilities
    'AEE': 'Utilities',
    'AEP': 'Utilities',
    'AES': 'Utilities',
    'ATO': 'Utilities',
    'AWK': 'Utilities',
    'CEG': 'Utilities',
    'CMS': 'Utilities',
    'CNP': 'Utilities',
    'D': 'Utilities',
    'DTE': 'Utilities',
    'DUK': 'Utilities',
    'ED': 'Utilities',
    'EIX': 'Utilities',
    'ES': 'Utilities',
    'ETR': 'Utilities',
    'EVRG': 'Utilities',
    'EXC': 'Utilities',
    'FE': 'Utilities',
    'LNT': 'Utilities',
    'NEE': 'Utilities',
    'NI': 'Utilities',
    'NRG': 'Utilities',
    'PCG': 'Utilities',
    'PEG': 'Utilities',
    'PNW': 'Utilities',
    'PPL': 'Utilities',
    'SO': 'Utilities',
    'SRE': 'Utilities',
    'VST': 'Utilities',
    'WEC': 'Utilities',
    'XEL': 'Utilities',
}

# =============================================================================
# Ticker lists
# =============================================================================

# All 503 S&P 500 constituents (current index membership)
ALL_TICKERS: list = [
    'MMM', 'AOS', 'ABT', 'ABBV', 'ACN', 'ADBE', 'AMD', 'AES', 'AFL',
    'A', 'APD', 'ABNB', 'AKAM', 'ALB', 'ARE', 'ALGN', 'ALLE', 'LNT',
    'ALL', 'GOOGL', 'GOOG', 'MO', 'AMZN', 'AMCR', 'AEE', 'AEP', 'AXP',
    'AIG', 'AMT', 'AWK', 'AMP', 'AME', 'AMGN', 'APH', 'ADI', 'AON',
    'APA', 'APO', 'AAPL', 'AMAT', 'APP', 'APTV', 'ACGL', 'ADM', 'ARES',
    'ANET', 'AJG', 'AIZ', 'T', 'ATO', 'ADSK', 'ADP', 'AZO', 'AVB',
    'AVY', 'AXON', 'BKR', 'BALL', 'BAC', 'BAX', 'BDX', 'BRK.B', 'BBY',
    'TECH', 'BIIB', 'BLK', 'BX', 'XYZ', 'BNY', 'BA', 'BKNG', 'BSX',
    'BMY', 'AVGO', 'BR', 'BRO', 'BF.B', 'BLDR', 'BG', 'BXP', 'CHRW',
    'CDNS', 'CPT', 'CPB', 'COF', 'CAH', 'CCL', 'CARR', 'CVNA', 'CASY',
    'CAT', 'CBOE', 'CBRE', 'CDW', 'COR', 'CNC', 'CNP', 'CF', 'CRL',
    'SCHW', 'CHTR', 'CVX', 'CMG', 'CB', 'CHD', 'CIEN', 'CI', 'CINF',
    'CTAS', 'CSCO', 'C', 'CFG', 'CLX', 'CME', 'CMS', 'KO', 'CTSH',
    'COHR', 'COIN', 'CL', 'CMCSA', 'FIX', 'CAG', 'COP', 'ED', 'STZ',
    'CEG', 'COO', 'CPRT', 'GLW', 'CPAY', 'CTVA', 'CSGP', 'COST', 'CRH',
    'CRWD', 'CCI', 'CSX', 'CMI', 'CVS', 'DHR', 'DRI', 'DDOG', 'DVA',
    'DECK', 'DE', 'DELL', 'DAL', 'DVN', 'DXCM', 'FANG', 'DLR', 'DG',
    'DLTR', 'D', 'DPZ', 'DASH', 'DOV', 'DOW', 'DHI', 'DTE', 'DUK',
    'DD', 'ETN', 'EBAY', 'SATS', 'ECL', 'EIX', 'EW', 'EA', 'ELV',
    'EME', 'EMR', 'ETR', 'EOG', 'EQT', 'EFX', 'EQIX', 'EQR', 'ERIE',
    'ESS', 'EL', 'EG', 'EVRG', 'ES', 'EXC', 'EXE', 'EXPE', 'EXPD',
    'EXR', 'XOM', 'FFIV', 'FDS', 'FICO', 'FAST', 'FRT', 'FDX', 'FDXF',
    'FIS', 'FITB', 'FSLR', 'FE', 'FISV', 'F', 'FTNT', 'FTV', 'FOXA',
    'FOX', 'BEN', 'FCX', 'GRMN', 'IT', 'GE', 'GEHC', 'GEV', 'GEN',
    'GNRC', 'GD', 'GIS', 'GM', 'GPC', 'GILD', 'GPN', 'GL', 'GDDY',
    'GS', 'HAL', 'HIG', 'HAS', 'HCA', 'DOC', 'HSIC', 'HSY', 'HPE',
    'HLT', 'HD', 'HON', 'HRL', 'HST', 'HWM', 'HPQ', 'HUBB', 'HUM',
    'HBAN', 'HII', 'IBM', 'IEX', 'IDXX', 'ITW', 'INCY', 'IR', 'PODD',
    'INTC', 'IBKR', 'ICE', 'IFF', 'IP', 'INTU', 'ISRG', 'IVZ', 'INVH',
    'IQV', 'IRM', 'JBHT', 'JBL', 'JKHY', 'J', 'JNJ', 'JCI', 'JPM',
    'KVUE', 'KDP', 'KEY', 'KEYS', 'KMB', 'KIM', 'KMI', 'KKR', 'KLAC',
    'KHC', 'KR', 'LHX', 'LH', 'LRCX', 'LVS', 'LDOS', 'LEN', 'LII',
    'LLY', 'LIN', 'LYV', 'LMT', 'L', 'LOW', 'LULU', 'LITE', 'LYB',
    'MTB', 'MPC', 'MAR', 'MRSH', 'MLM', 'MAS', 'MA', 'MKC', 'MCD',
    'MCK', 'MDT', 'MRK', 'META', 'MET', 'MTD', 'MGM', 'MCHP', 'MU',
    'MSFT', 'MAA', 'MRNA', 'TAP', 'MDLZ', 'MPWR', 'MNST', 'MCO', 'MS',
    'MOS', 'MSI', 'MSCI', 'NDAQ', 'NTAP', 'NFLX', 'NEM', 'NWSA', 'NWS',
    'NEE', 'NKE', 'NI', 'NDSN', 'NSC', 'NTRS', 'NOC', 'NCLH', 'NRG',
    'NUE', 'NVDA', 'NVR', 'NXPI', 'ORLY', 'OXY', 'ODFL', 'OMC', 'ON',
    'OKE', 'ORCL', 'OTIS', 'PCAR', 'PKG', 'PLTR', 'PANW', 'PSKY', 'PH',
    'PAYX', 'PYPL', 'PNR', 'PEP', 'PFE', 'PCG', 'PM', 'PSX', 'PNW',
    'PNC', 'POOL', 'PPG', 'PPL', 'PFG', 'PG', 'PGR', 'PLD', 'PRU',
    'PEG', 'PTC', 'PSA', 'PHM', 'PWR', 'QCOM', 'DGX', 'Q', 'RL',
    'RJF', 'RTX', 'O', 'REG', 'REGN', 'RF', 'RSG', 'RMD', 'RVTY',
    'HOOD', 'ROK', 'ROL', 'ROP', 'ROST', 'RCL', 'SPGI', 'CRM', 'SNDK',
    'SBAC', 'SLB', 'STX', 'SRE', 'NOW', 'SHW', 'SPG', 'SWKS', 'SJM',
    'SW', 'SNA', 'SOLV', 'SO', 'LUV', 'SWK', 'SBUX', 'STT', 'STLD',
    'STE', 'SYK', 'SMCI', 'SYF', 'SNPS', 'SYY', 'TMUS', 'TROW', 'TTWO',
    'TPR', 'TRGP', 'TGT', 'TEL', 'TDY', 'TER', 'TSLA', 'TXN', 'TPL',
    'TXT', 'TMO', 'TJX', 'TKO', 'TTD', 'TSCO', 'TT', 'TDG', 'TRV',
    'TRMB', 'TFC', 'TYL', 'TSN', 'USB', 'UBER', 'UDR', 'ULTA', 'UNP',
    'UAL', 'UPS', 'URI', 'UNH', 'UHS', 'VLO', 'VEEV', 'VTR', 'VLTO',
    'VRSN', 'VRSK', 'VZ', 'VRTX', 'VRT', 'VTRS', 'VICI', 'V', 'VST',
    'VMC', 'WRB', 'GWW', 'WAB', 'WMT', 'DIS', 'WBD', 'WM', 'WAT',
    'WEC', 'WFC', 'WELL', 'WST', 'WDC', 'WY', 'WSM', 'WMB', 'WTW',
    'WDAY', 'WYNN', 'XEL', 'XYL', 'YUM', 'ZBRA', 'ZBH', 'ZTS',
]

# Full company names for each S&P 500 constituent
TICKER_NAMES: dict = {
    'MMM': '3M',
    'AOS': 'A. O. Smith',
    'ABT': 'Abbott Laboratories',
    'ABBV': 'AbbVie',
    'ACN': 'Accenture',
    'ADBE': 'Adobe Inc.',
    'AMD': 'Advanced Micro Devices',
    'AES': 'AES Corporation',
    'AFL': 'Aflac',
    'A': 'Agilent Technologies',
    'APD': 'Air Products',
    'ABNB': 'Airbnb',
    'AKAM': 'Akamai Technologies',
    'ALB': 'Albemarle Corporation',
    'ARE': 'Alexandria Real Estate Equities',
    'ALGN': 'Align Technology',
    'ALLE': 'Allegion',
    'LNT': 'Alliant Energy',
    'ALL': 'Allstate',
    'GOOGL': 'Alphabet Inc. (Class A)',
    'GOOG': 'Alphabet Inc. (Class C)',
    'MO': 'Altria',
    'AMZN': 'Amazon',
    'AMCR': 'Amcor',
    'AEE': 'Ameren',
    'AEP': 'American Electric Power',
    'AXP': 'American Express',
    'AIG': 'American International Group',
    'AMT': 'American Tower',
    'AWK': 'American Water Works',
    'AMP': 'Ameriprise Financial',
    'AME': 'Ametek',
    'AMGN': 'Amgen',
    'APH': 'Amphenol',
    'ADI': 'Analog Devices',
    'AON': 'Aon plc',
    'APA': 'APA Corporation',
    'APO': 'Apollo Global Management',
    'AAPL': 'Apple Inc.',
    'AMAT': 'Applied Materials',
    'APP': 'AppLovin',
    'APTV': 'Aptiv',
    'ACGL': 'Arch Capital Group',
    'ADM': 'Archer Daniels Midland',
    'ARES': 'Ares Management',
    'ANET': 'Arista Networks',
    'AJG': 'Arthur J. Gallagher & Co.',
    'AIZ': 'Assurant',
    'T': 'AT&T',
    'ATO': 'Atmos Energy',
    'ADSK': 'Autodesk',
    'ADP': 'Automatic Data Processing',
    'AZO': 'AutoZone',
    'AVB': 'AvalonBay Communities',
    'AVY': 'Avery Dennison',
    'AXON': 'Axon Enterprise',
    'BKR': 'Baker Hughes',
    'BALL': 'Ball Corporation',
    'BAC': 'Bank of America',
    'BAX': 'Baxter International',
    'BDX': 'Becton Dickinson',
    'BRK.B': 'Berkshire Hathaway',
    'BBY': 'Best Buy',
    'TECH': 'Bio-Techne',
    'BIIB': 'Biogen',
    'BLK': 'BlackRock',
    'BX': 'Blackstone Inc.',
    'XYZ': 'Block, Inc.',
    'BNY': 'BNY Mellon',
    'BA': 'Boeing',
    'BKNG': 'Booking Holdings',
    'BSX': 'Boston Scientific',
    'BMY': 'Bristol Myers Squibb',
    'AVGO': 'Broadcom',
    'BR': 'Broadridge Financial Solutions',
    'BRO': 'Brown & Brown',
    'BF.B': 'Brown–Forman',
    'BLDR': 'Builders FirstSource',
    'BG': 'Bunge Global',
    'BXP': 'BXP, Inc.',
    'CHRW': 'C.H. Robinson',
    'CDNS': 'Cadence Design Systems',
    'CPT': 'Camden Property Trust',
    "CPB": "Campbell's Company (The)",
    'COF': 'Capital One',
    'CAH': 'Cardinal Health',
    'CCL': 'Carnival Corporation',
    'CARR': 'Carrier Global',
    'CVNA': 'Carvana',
    "CASY": "Casey's",
    'CAT': 'Caterpillar Inc.',
    'CBOE': 'Cboe Global Markets',
    'CBRE': 'CBRE Group',
    'CDW': 'CDW Corporation',
    'COR': 'Cencora',
    'CNC': 'Centene Corporation',
    'CNP': 'CenterPoint Energy',
    'CF': 'CF Industries',
    'CRL': 'Charles River Laboratories',
    'SCHW': 'Charles Schwab Corporation',
    'CHTR': 'Charter Communications',
    'CVX': 'Chevron Corporation',
    'CMG': 'Chipotle Mexican Grill',
    'CB': 'Chubb Limited',
    'CHD': 'Church & Dwight',
    'CIEN': 'Ciena',
    'CI': 'Cigna',
    'CINF': 'Cincinnati Financial',
    'CTAS': 'Cintas',
    'CSCO': 'Cisco',
    'C': 'Citigroup',
    'CFG': 'Citizens Financial Group',
    'CLX': 'Clorox',
    'CME': 'CME Group',
    'CMS': 'CMS Energy',
    'KO': 'Coca-Cola Company (The)',
    'CTSH': 'Cognizant',
    'COHR': 'Coherent Corp.',
    'COIN': 'Coinbase',
    'CL': 'Colgate-Palmolive',
    'CMCSA': 'Comcast',
    'FIX': 'Comfort Systems USA',
    'CAG': 'Conagra Brands',
    'COP': 'ConocoPhillips',
    'ED': 'Consolidated Edison',
    'STZ': 'Constellation Brands',
    'CEG': 'Constellation Energy',
    'COO': 'Cooper Companies (The)',
    'CPRT': 'Copart',
    'GLW': 'Corning Inc.',
    'CPAY': 'Corpay',
    'CTVA': 'Corteva',
    'CSGP': 'CoStar Group',
    'COST': 'Costco',
    'CRH': 'CRH plc',
    'CRWD': 'CrowdStrike',
    'CCI': 'Crown Castle',
    'CSX': 'CSX Corporation',
    'CMI': 'Cummins',
    'CVS': 'CVS Health',
    'DHR': 'Danaher Corporation',
    'DRI': 'Darden Restaurants',
    'DDOG': 'Datadog',
    'DVA': 'DaVita',
    'DECK': 'Deckers Brands',
    'DE': 'Deere & Company',
    'DELL': 'Dell Technologies',
    'DAL': 'Delta Air Lines',
    'DVN': 'Devon Energy',
    'DXCM': 'Dexcom',
    'FANG': 'Diamondback Energy',
    'DLR': 'Digital Realty',
    'DG': 'Dollar General',
    'DLTR': 'Dollar Tree',
    'D': 'Dominion Energy',
    "DPZ": "Domino's",
    'DASH': 'DoorDash',
    'DOV': 'Dover Corporation',
    'DOW': 'Dow Inc.',
    'DHI': 'D. R. Horton',
    'DTE': 'DTE Energy',
    'DUK': 'Duke Energy',
    'DD': 'DuPont',
    'ETN': 'Eaton Corporation',
    'EBAY': 'eBay Inc.',
    'SATS': 'EchoStar',
    'ECL': 'Ecolab',
    'EIX': 'Edison International',
    'EW': 'Edwards Lifesciences',
    'EA': 'Electronic Arts',
    'ELV': 'Elevance Health',
    'EME': 'Emcor',
    'EMR': 'Emerson Electric',
    'ETR': 'Entergy',
    'EOG': 'EOG Resources',
    'EQT': 'EQT Corporation',
    'EFX': 'Equifax',
    'EQIX': 'Equinix',
    'EQR': 'Equity Residential',
    'ERIE': 'Erie Indemnity',
    'ESS': 'Essex Property Trust',
    'EL': 'Estée Lauder Companies (The)',
    'EG': 'Everest Group',
    'EVRG': 'Evergy',
    'ES': 'Eversource Energy',
    'EXC': 'Exelon',
    'EXE': 'Expand Energy',
    'EXPE': 'Expedia Group',
    'EXPD': 'Expeditors International',
    'EXR': 'Extra Space Storage',
    'XOM': 'ExxonMobil',
    'FFIV': 'F5, Inc.',
    'FDS': 'FactSet',
    'FICO': 'Fair Isaac',
    'FAST': 'Fastenal',
    'FRT': 'Federal Realty Investment Trust',
    'FDX': 'FedEx',
    'FDXF': 'FedEx Freight',
    'FIS': 'Fidelity National Information Services',
    'FITB': 'Fifth Third Bancorp',
    'FSLR': 'First Solar',
    'FE': 'FirstEnergy',
    'FISV': 'Fiserv',
    'F': 'Ford Motor Company',
    'FTNT': 'Fortinet',
    'FTV': 'Fortive',
    'FOXA': 'Fox Corporation (Class A)',
    'FOX': 'Fox Corporation (Class B)',
    'BEN': 'Franklin Resources',
    'FCX': 'Freeport-McMoRan',
    'GRMN': 'Garmin',
    'IT': 'Gartner',
    'GE': 'GE Aerospace',
    'GEHC': 'GE HealthCare',
    'GEV': 'GE Vernova',
    'GEN': 'Gen Digital',
    'GNRC': 'Generac',
    'GD': 'General Dynamics',
    'GIS': 'General Mills',
    'GM': 'General Motors',
    'GPC': 'Genuine Parts Company',
    'GILD': 'Gilead Sciences',
    'GPN': 'Global Payments',
    'GL': 'Globe Life',
    'GDDY': 'GoDaddy',
    'GS': 'Goldman Sachs',
    'HAL': 'Halliburton',
    'HIG': 'Hartford (The)',
    'HAS': 'Hasbro',
    'HCA': 'HCA Healthcare',
    'DOC': 'Healthpeak Properties',
    'HSIC': 'Henry Schein',
    'HSY': 'Hershey Company (The)',
    'HPE': 'Hewlett Packard Enterprise',
    'HLT': 'Hilton Worldwide',
    'HD': 'Home Depot (The)',
    'HON': 'Honeywell',
    'HRL': 'Hormel Foods',
    'HST': 'Host Hotels & Resorts',
    'HWM': 'Howmet Aerospace',
    'HPQ': 'HP Inc.',
    'HUBB': 'Hubbell Incorporated',
    'HUM': 'Humana',
    'HBAN': 'Huntington Bancshares',
    'HII': 'Huntington Ingalls Industries',
    'IBM': 'IBM',
    'IEX': 'IDEX Corporation',
    'IDXX': 'Idexx Laboratories',
    'ITW': 'Illinois Tool Works',
    'INCY': 'Incyte',
    'IR': 'Ingersoll Rand',
    'PODD': 'Insulet Corporation',
    'INTC': 'Intel',
    'IBKR': 'Interactive Brokers',
    'ICE': 'Intercontinental Exchange',
    'IFF': 'International Flavors & Fragrances',
    'IP': 'International Paper',
    'INTU': 'Intuit',
    'ISRG': 'Intuitive Surgical',
    'IVZ': 'Invesco',
    'INVH': 'Invitation Homes',
    'IQV': 'IQVIA',
    'IRM': 'Iron Mountain',
    'JBHT': 'J.B. Hunt',
    'JBL': 'Jabil',
    'JKHY': 'Jack Henry & Associates',
    'J': 'Jacobs Solutions',
    'JNJ': 'Johnson & Johnson',
    'JCI': 'Johnson Controls',
    'JPM': 'JPMorgan Chase',
    'KVUE': 'Kenvue',
    'KDP': 'Keurig Dr Pepper',
    'KEY': 'KeyCorp',
    'KEYS': 'Keysight Technologies',
    'KMB': 'Kimberly-Clark',
    'KIM': 'Kimco Realty',
    'KMI': 'Kinder Morgan',
    'KKR': 'KKR & Co.',
    'KLAC': 'KLA Corporation',
    'KHC': 'Kraft Heinz',
    'KR': 'Kroger',
    'LHX': 'L3Harris',
    'LH': 'Labcorp',
    'LRCX': 'Lam Research',
    'LVS': 'Las Vegas Sands',
    'LDOS': 'Leidos',
    'LEN': 'Lennar',
    'LII': 'Lennox International',
    'LLY': 'Lilly (Eli)',
    'LIN': 'Linde plc',
    'LYV': 'Live Nation Entertainment',
    'LMT': 'Lockheed Martin',
    'L': 'Loews Corporation',
    "LOW": "Lowe's",
    'LULU': 'Lululemon Athletica',
    'LITE': 'Lumentum',
    'LYB': 'LyondellBasell',
    'MTB': 'M&T Bank',
    'MPC': 'Marathon Petroleum',
    'MAR': 'Marriott International',
    'MRSH': 'Marsh McLennan',
    'MLM': 'Martin Marietta Materials',
    'MAS': 'Masco',
    'MA': 'Mastercard',
    'MKC': 'McCormick & Company',
    "MCD": "McDonald's",
    'MCK': 'McKesson Corporation',
    'MDT': 'Medtronic',
    'MRK': 'Merck & Co.',
    'META': 'Meta Platforms',
    'MET': 'MetLife',
    'MTD': 'Mettler Toledo',
    'MGM': 'MGM Resorts',
    'MCHP': 'Microchip Technology',
    'MU': 'Micron Technology',
    'MSFT': 'Microsoft',
    'MAA': 'Mid-America Apartment Communities',
    'MRNA': 'Moderna',
    'TAP': 'Molson Coors Beverage Company',
    'MDLZ': 'Mondelez International',
    'MPWR': 'Monolithic Power Systems',
    'MNST': 'Monster Beverage',
    "MCO": "Moody's Corporation",
    'MS': 'Morgan Stanley',
    'MOS': 'Mosaic Company (The)',
    'MSI': 'Motorola Solutions',
    'MSCI': 'MSCI Inc.',
    'NDAQ': 'Nasdaq, Inc.',
    'NTAP': 'NetApp',
    'NFLX': 'Netflix',
    'NEM': 'Newmont',
    'NWSA': 'News Corp (Class A)',
    'NWS': 'News Corp (Class B)',
    'NEE': 'NextEra Energy',
    'NKE': 'Nike, Inc.',
    'NI': 'NiSource',
    'NDSN': 'Nordson Corporation',
    'NSC': 'Norfolk Southern',
    'NTRS': 'Northern Trust',
    'NOC': 'Northrop Grumman',
    'NCLH': 'Norwegian Cruise Line Holdings',
    'NRG': 'NRG Energy',
    'NUE': 'Nucor',
    'NVDA': 'Nvidia',
    'NVR': 'NVR, Inc.',
    'NXPI': 'NXP Semiconductors',
    'ORLY': 'O\'Reilly Automotive',
    'OXY': 'Occidental Petroleum',
    'ODFL': 'Old Dominion',
    'OMC': 'Omnicom Group',
    'ON': 'ON Semiconductor',
    'OKE': 'Oneok',
    'ORCL': 'Oracle Corporation',
    'OTIS': 'Otis Worldwide',
    'PCAR': 'Paccar',
    'PKG': 'Packaging Corporation of America',
    'PLTR': 'Palantir Technologies',
    'PANW': 'Palo Alto Networks',
    'PSKY': 'Paramount Skydance Corporation',
    'PH': 'Parker Hannifin',
    'PAYX': 'Paychex',
    'PYPL': 'PayPal',
    'PNR': 'Pentair',
    'PEP': 'PepsiCo',
    'PFE': 'Pfizer',
    'PCG': 'PG&E Corporation',
    'PM': 'Philip Morris International',
    'PSX': 'Phillips 66',
    'PNW': 'Pinnacle West Capital',
    'PNC': 'PNC Financial Services',
    'POOL': 'Pool Corporation',
    'PPG': 'PPG Industries',
    'PPL': 'PPL Corporation',
    'PFG': 'Principal Financial Group',
    'PG': 'Procter & Gamble',
    'PGR': 'Progressive Corporation',
    'PLD': 'Prologis',
    'PRU': 'Prudential Financial',
    'PEG': 'Public Service Enterprise Group',
    'PTC': 'PTC Inc.',
    'PSA': 'Public Storage',
    'PHM': 'PulteGroup',
    'PWR': 'Quanta Services',
    'QCOM': 'Qualcomm',
    'DGX': 'Quest Diagnostics',
    'Q': 'Qnity Electronics',
    'RL': 'Ralph Lauren Corporation',
    'RJF': 'Raymond James Financial',
    'RTX': 'RTX Corporation',
    'O': 'Realty Income',
    'REG': 'Regency Centers',
    'REGN': 'Regeneron Pharmaceuticals',
    'RF': 'Regions Financial Corporation',
    'RSG': 'Republic Services',
    'RMD': 'ResMed',
    'RVTY': 'Revvity',
    'HOOD': 'Robinhood Markets',
    'ROK': 'Rockwell Automation',
    'ROL': 'Rollins, Inc.',
    'ROP': 'Roper Technologies',
    'ROST': 'Ross Stores',
    'RCL': 'Royal Caribbean Group',
    'SPGI': 'S&P Global',
    'CRM': 'Salesforce',
    'SNDK': 'Sandisk',
    'SBAC': 'SBA Communications',
    'SLB': 'Schlumberger',
    'STX': 'Seagate Technology',
    'SRE': 'Sempra',
    'NOW': 'ServiceNow',
    'SHW': 'Sherwin-Williams',
    'SPG': 'Simon Property Group',
    'SWKS': 'Skyworks Solutions',
    'SJM': 'J.M. Smucker Company (The)',
    'SW': 'Smurfit Westrock',
    'SNA': 'Snap-on',
    'SOLV': 'Solventum',
    'SO': 'Southern Company',
    'LUV': 'Southwest Airlines',
    'SWK': 'Stanley Black & Decker',
    'SBUX': 'Starbucks',
    'STT': 'State Street Corporation',
    'STLD': 'Steel Dynamics',
    'STE': 'Steris',
    'SYK': 'Stryker Corporation',
    'SMCI': 'Supermicro',
    'SYF': 'Synchrony Financial',
    'SNPS': 'Synopsys',
    'SYY': 'Sysco',
    'TMUS': 'T-Mobile US',
    'TROW': 'T. Rowe Price',
    'TTWO': 'Take-Two Interactive',
    'TPR': 'Tapestry, Inc.',
    'TRGP': 'Targa Resources',
    'TGT': 'Target Corporation',
    'TEL': 'TE Connectivity',
    'TDY': 'Teledyne Technologies',
    'TER': 'Teradyne',
    'TSLA': 'Tesla, Inc.',
    'TXN': 'Texas Instruments',
    'TPL': 'Texas Pacific Land Corporation',
    'TXT': 'Textron',
    'TMO': 'Thermo Fisher Scientific',
    'TJX': 'TJX Companies',
    'TKO': 'TKO Group Holdings',
    'TTD': 'Trade Desk (The)',
    'TSCO': 'Tractor Supply',
    'TT': 'Trane Technologies',
    'TDG': 'TransDigm Group',
    'TRV': 'Travelers Companies (The)',
    'TRMB': 'Trimble Inc.',
    'TFC': 'Truist Financial',
    'TYL': 'Tyler Technologies',
    'TSN': 'Tyson Foods',
    'USB': 'U.S. Bancorp',
    'UBER': 'Uber',
    'UDR': 'UDR, Inc.',
    'ULTA': 'Ulta Beauty',
    'UNP': 'Union Pacific Corporation',
    'UAL': 'United Airlines Holdings',
    'UPS': 'United Parcel Service',
    'URI': 'United Rentals',
    'UNH': 'UnitedHealth Group',
    'UHS': 'Universal Health Services',
    'VLO': 'Valero Energy',
    'VEEV': 'Veeva Systems',
    'VTR': 'Ventas',
    'VLTO': 'Veralto',
    'VRSN': 'Verisign',
    'VRSK': 'Verisk Analytics',
    'VZ': 'Verizon',
    'VRTX': 'Vertex Pharmaceuticals',
    'VRT': 'Vertiv',
    'VTRS': 'Viatris',
    'VICI': 'Vici Properties',
    'V': 'Visa Inc.',
    'VST': 'Vistra Corp.',
    'VMC': 'Vulcan Materials Company',
    'WRB': 'W. R. Berkley Corporation',
    'GWW': 'W. W. Grainger',
    'WAB': 'Wabtec',
    'WMT': 'Walmart',
    'DIS': 'Walt Disney Company (The)',
    'WBD': 'Warner Bros. Discovery',
    'WM': 'Waste Management',
    'WAT': 'Waters Corporation',
    'WEC': 'WEC Energy Group',
    'WFC': 'Wells Fargo',
    'WELL': 'Welltower',
    'WST': 'West Pharmaceutical Services',
    'WDC': 'Western Digital',
    'WY': 'Weyerhaeuser',
    'WSM': 'Williams-Sonoma, Inc.',
    'WMB': 'Williams Companies',
    'WTW': 'Willis Towers Watson',
    'WDAY': 'Workday, Inc.',
    'WYNN': 'Wynn Resorts',
    'XEL': 'Xcel Energy',
    'XYL': 'Xylem Inc.',
    'YUM': 'Yum! Brands',
    'ZBRA': 'Zebra Technologies',
    'ZBH': 'Zimmer Biomet',
    'ZTS': 'Zoetis',
}

# Curated cross-sector selections for different study periods:
# all tickers have yfinance data available starting by the named year.
# _2_GICS lists: 2 per GICS sector (11 sectors × 2 = 22 tickers).
# _1_GICS lists: 1 per GICS sector (11 tickers) — market-cap sector leader from each pair.
#
# TICKERS_1985_* — oldest available; all pre-date Black Monday (Oct 1987)
# TICKERS_1995_* — mid-90s relevance; all have data by Jan 1995
# TICKERS_2005_* — early-2000s relevance; all have data by Jan 2005
# TICKERS_2015_* — post-financial-crisis relevance; all have data by Jan 2015

TICKERS_1985_2_GICS: list = [
    # Communication Services
    'DIS',  'CMCSA',
    # Consumer Discretionary
    'MCD',  'F',
    # Consumer Staples
    'MO',   'KO',
    # Energy
    'CVX',  'XOM',
    # Financials
    'AXP',  'WFC',
    # Health Care
    'JNJ',  'MRK',
    # Industrials
    'MMM',  'BA',
    # Information Technology
    'HPQ',  'IBM',
    # Materials
    'IP',   'DD',
    # Real Estate
    'FRT',  'WY',
    # Utilities
    'AEP',  'CNP',
]

TICKERS_1985_1_GICS: list = [
    'DIS',   # Communication Services
    'MCD',   # Consumer Discretionary
    'MO',    # Consumer Staples
    'CVX',   # Energy
    'AXP',   # Financials
    'JNJ',   # Health Care
    'MMM',   # Industrials
    'HPQ',   # Information Technology
    'IP',    # Materials
    'FRT',   # Real Estate
    'AEP',   # Utilities
]

TICKERS_1995_2_GICS: list = [
    # Communication Services
    'DIS',  'CMCSA',
    # Consumer Discretionary
    'MCD',  'HD',
    # Consumer Staples
    'PG',   'KO',
    # Energy
    'XOM',  'CVX',
    # Financials
    'JPM',  'BAC',
    # Health Care
    'JNJ',  'UNH',
    # Industrials
    'GE',   'CAT',
    # Information Technology
    'MSFT', 'INTC',
    # Materials
    'SHW',  'LIN',
    # Real Estate
    'AVB',  'O',
    # Utilities
    'NEE',  'DUK',
]

TICKERS_1995_1_GICS: list = [
    'DIS',   # Communication Services
    'MCD',   # Consumer Discretionary
    'PG',    # Consumer Staples
    'XOM',   # Energy
    'JPM',   # Financials
    'JNJ',   # Health Care
    'GE',    # Industrials
    'MSFT',  # Information Technology
    'SHW',   # Materials
    'AVB',   # Real Estate
    'NEE',   # Utilities
]

TICKERS_2005_2_GICS: list = [
    # Communication Services
    'GOOGL', 'DIS',
    # Consumer Discretionary
    'AMZN',  'HD',
    # Consumer Staples
    'PG',    'KO',
    # Energy
    'XOM',   'CVX',
    # Financials
    'JPM',   'BAC',
    # Health Care
    'UNH',   'JNJ',
    # Industrials
    'GE',    'CAT',
    # Information Technology
    'AAPL',  'MSFT',
    # Materials
    'SHW',   'LIN',
    # Real Estate
    'PLD',   'AMT',
    # Utilities
    'NEE',   'DUK',
]

TICKERS_2005_1_GICS: list = [
    'GOOGL', # Communication Services
    'AMZN',  # Consumer Discretionary
    'PG',    # Consumer Staples
    'XOM',   # Energy
    'JPM',   # Financials
    'UNH',   # Health Care
    'GE',    # Industrials
    'AAPL',  # Information Technology
    'SHW',   # Materials
    'PLD',   # Real Estate
    'NEE',   # Utilities
]

TICKERS_2015_2_GICS: list = [
    # Communication Services
    'GOOGL', 'META',
    # Consumer Discretionary
    'AMZN',  'MCD',
    # Consumer Staples
    'PG',    'KO',
    # Energy
    'XOM',   'CVX',
    # Financials
    'JPM',   'BAC',
    # Health Care
    'UNH',   'JNJ',
    # Industrials
    'GE',    'CAT',
    # Information Technology
    'AAPL',  'MSFT',
    # Materials
    'SHW',   'LIN',
    # Real Estate
    'PLD',   'AMT',
    # Utilities
    'NEE',   'DUK',
]

TICKERS_2015_1_GICS: list = [
    'GOOGL', # Communication Services
    'AMZN',  # Consumer Discretionary
    'PG',    # Consumer Staples
    'XOM',   # Energy
    'JPM',   # Financials
    'UNH',   # Health Care
    'GE',    # Industrials
    'AAPL',  # Information Technology
    'SHW',   # Materials
    'PLD',   # Real Estate
    'NEE',   # Utilities
]

# Convenience: DEFAULT_TICKERS points to the oldest set with the most history by default, but you can change it to any set.
DEFAULT_TICKERS: list = TICKERS_1985_2_GICS

# Recommended start dates for each ticker set — ensures all tickers have data
# from that date (no >5% NaN, no premature dropout by load_financial_series).
#   TICKERS_1985_* : all pre-1985 NYSE listings                → 1985-01-01
#   TICKERS_1995_* : LIN data via Praxair lineage from 1992    → 1995-01-01
#   TICKERS_2005_* : GOOGL (IPO Aug 2004) has ~2% NaN from Jan 2005 → 2005-01-01
#   TICKERS_2015_* : META (IPO May 2012) → 2015-01-01 (3 years of history → 0 % NaN)
TICKER_SET_DATE_START: dict = {
    'TICKERS_1985_2_GICS': '1985-01-01',
    'TICKERS_1985_1_GICS': '1985-01-01',
    'TICKERS_1995_2_GICS': '1995-01-01',
    'TICKERS_1995_1_GICS': '1995-01-01',
    'TICKERS_2005_2_GICS': '2005-01-01',
    'TICKERS_2005_1_GICS': '2005-01-01',
    'TICKERS_2015_2_GICS': '2015-01-01',
    'TICKERS_2015_1_GICS': '2015-01-01',
}


# =============================================================================
# Helper — yfinance download
# =============================================================================

def _download_yfinance(tickers, date_start=None, date_end=None):
    """
    Download adjusted closing prices from Yahoo Finance via yfinance.

    Parameters
    ----------
    tickers    : list[str]
    date_start : str or None   e.g. '2000-01-01'
    date_end   : str or None   e.g. '2024-12-31'

    Returns
    -------
    pd.DataFrame  — columns = ticker symbols, index = DatetimeIndex (daily)
    """
    try:
        import yfinance as yf
    except ImportError:
        raise ImportError(
            "yfinance is required for source='yfinance'.\n"
            "Install with:  pip install yfinance\n"
            "Or use source='local' to read the bundled CSV."
        )

    # yfinance default (no start) = last 30 days only.
    # Use 1980-01-01 as the default start to capture all available history
    # (most large-cap NYSE stocks have data back to the early 1980s).
    kw = {'start': date_start if date_start else '1980-01-01'}
    if date_end:
        kw['end'] = date_end

    print(f"  Downloading {len(tickers)} tickers from Yahoo Finance ...")
    raw = yf.download(
        tickers       = tickers,
        auto_adjust   = True,          # use split/dividend-adjusted prices
        progress      = False,
        threads       = True,
        **kw,
    )

    # yfinance returns MultiIndex columns when len(tickers) > 1
    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw['Close'].copy()
    else:
        # Single ticker — reshape to DataFrame
        prices = raw[['Close']].copy()
        prices.columns = [tickers[0]]

    return prices



# =============================================================================
# Main public function
# =============================================================================

def load_financial_series(
    tickers=None,
    date_start=None,
    date_end=None,
    use_returns=True,
    log_returns=True,
    source='yfinance',
    cache_path=None,
):
    """
    Load NYSE stock data and prepare it for IV-FDT analysis.

    Parameters
    ----------
    tickers : list[str] or None
        Ticker symbols to include.  ``None`` uses ``DEFAULT_TICKERS`` (TICKERS_1985_2_GICS).
    date_start : str or None
        Start date, e.g. ``'2000-01-01'``.  Defaults to earliest common date.
        Only used when downloading from yfinance.
    date_end : str or None
        End date, e.g. ``'2023-12-31'``.  Defaults to latest common date.
        Only used when downloading from yfinance.
    use_returns : bool
        If ``True`` (default), return log-returns  Δlog P_t = log(P_t / P_{t-1}).
        If ``False``, return raw adjusted closing prices.
        Only applied when downloading from yfinance; the local CSV cache is
        assumed to already contain log-returns.
    log_returns : bool
        If ``use_returns=True``, use log-returns (True, default) or simple
        arithmetic returns (False).
    source : str
        ``'yfinance'`` (default) — download from Yahoo Finance via yfinance.
        ``'local'`` — load from the local CSV cache.  If the cache does not
        exist, automatically falls back to a yfinance download and saves the
        result to ``cache_path`` for future use.
    cache_path : str or None
        Path to the local CSV cache file.  Defaults to
        ``'data/financial_data.csv'`` (relative to the current working
        directory).  Used only when ``source='local'``.

    Returns
    -------
    pd.DataFrame
        Rows  = trading days (DatetimeIndex)
        Columns = ticker symbols
        Values = log-returns (dimensionless) or adjusted prices (USD)

    Raises
    ------
    ImportError
        If ``yfinance`` is not installed and a download is required.
    RuntimeError
        If fewer than 3 tickers could be successfully loaded.

    Warnings
    --------
    - If T/d² < 5 (T = number of days, d = number of tickers), OU
      estimation may be ill-conditioned; consider using a smaller ticker set.

    Examples
    --------
    >>> df = load_financial_series()
    >>> print(df.shape)
    (5649, 16)   # approx. 22 years × 16 tickers

    >>> # Load from local cache (falls back to yfinance if cache is missing)
    >>> df = load_financial_series(source='local')

    >>> df_sub = load_financial_series(
    ...     tickers=['AIG', 'BA', 'CVX'],
    ...     date_start='2010-01-01',
    ...     date_end='2022-12-31',
    ... )
    """
    # ── Local CSV cache path ──────────────────────────────────────────────────
    if cache_path is None:
        cache_path = os.path.join(os.getcwd(), 'data', 'financial_data.csv')

    # ── source='local': try cache first, fall back to yfinance ───────────────
    if source == 'local':
        if os.path.exists(cache_path):
            print(f"Loading from cache: {cache_path}")
            df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
            df.index = pd.to_datetime(df.index)
            if tickers is not None:
                missing = [t for t in tickers if t not in df.columns]
                if missing:
                    print(f"  [WARN] {len(missing)} requested tickers not in cache: {missing}")
                df = df[[t for t in tickers if t in df.columns]]
            print(f"  {len(df)} trading days × {df.shape[1]} tickers, "
                  f"{df.index[0].date()} → {df.index[-1].date()}")
            return df
        else:
            print(f"Cache not found at '{cache_path}' — falling back to yfinance download ...")
            source = 'yfinance'   # proceed with download below
            _save_cache = cache_path  # remember to save after download
    else:
        _save_cache = None

    # ── source='yfinance': download from Yahoo Finance ────────────────────────
    if tickers is None:
        tickers = DEFAULT_TICKERS

    print("=" * 60)
    print("LOADING FINANCIAL TIME SERIES")
    print(f"Source  : yfinance (Yahoo Finance)")
    print(f"Returns : {'log-returns' if (use_returns and log_returns) else 'simple returns' if use_returns else 'raw prices'}")
    print(f"Tickers : {len(tickers)}")
    print("=" * 60)

    # ── Fetch prices ──────────────────────────────────────────────────────────
    try:
        prices = _download_yfinance(tickers, date_start, date_end)
    except ImportError:
        raise ImportError(
            "\n\nyfinance is not installed. Install it with:\n"
            "    pip install yfinance\n"
        )
    except Exception as exc:
        raise RuntimeError(
            f"yfinance network/data error: {exc}\n"
            "Check your internet connection and ticker symbols."
        ) from exc

    if prices.empty:
        raise RuntimeError("No price data could be loaded.")

    # ── Report per-ticker availability ────────────────────────────────────────
    print(f"\n  Raw price matrix: {prices.shape[0]} days × {prices.shape[1]} tickers")
    for col in prices.columns:
        n_valid = prices[col].notna().sum()
        fvi = prices[col].first_valid_index()
        lvi = prices[col].last_valid_index()
        fvi_s = fvi.date() if fvi is not None else 'N/A'
        lvi_s = lvi.date() if lvi is not None else 'N/A'
        print(f"    {col:<8s}  {n_valid} days  [{fvi_s} → {lvi_s}]")

    # ── Keep common window ────────────────────────────────────────────────────
    prices = prices.dropna(how='all')

    # ── Interpolate short gaps (≤ 2 trading days) ────────────────────────────
    prices = prices.interpolate(method='time', limit=2)

    # ── Drop tickers with too many NaNs (> 5 %) ──────────────────────────────
    max_nan_frac = 0.05
    good_cols = [c for c in prices.columns
                 if prices[c].isna().mean() <= max_nan_frac]
    dropped = set(prices.columns) - set(good_cols)
    if dropped:
        print(f"\n  [INFO] Dropping tickers with > 5 % NaNs: {sorted(dropped)}")
    prices = prices[good_cols].dropna()

    if prices.shape[1] < 3:
        raise RuntimeError(
            f"Only {prices.shape[1]} tickers remain after NaN filtering "
            "(need ≥ 3). Check tickers or date range."
        )

    # ── Convert to returns ────────────────────────────────────────────────────
    if use_returns:
        if log_returns:
            df = np.log(prices).diff().dropna()
            return_label = 'log-return'
        else:
            df = prices.pct_change().dropna()
            return_label = 'simple return'
    else:
        df = prices.copy()
        return_label = 'adjusted price (USD)'

    d = df.shape[1]
    T = len(df)
    print(f"\n  Final dataset : {T} trading days × {d} tickers")
    print(f"  Date range    : {df.index[0].date()} → {df.index[-1].date()}")
    print(f"  Units         : {return_label}")
    print(f"  Tickers kept  : {list(df.columns)}")

    if T / d ** 2 < 5:
        warnings.warn(
            f"T/d² = {T/d**2:.1f} (T={T}, d={d}). "
            "OU estimation may be ill-conditioned; "
            "consider using a smaller ticker set or a longer date range."
        )

    # ── Save to cache if we fell back from source='local' ────────────────────
    if _save_cache is not None:
        os.makedirs(os.path.dirname(os.path.abspath(_save_cache)), exist_ok=True)
        df.to_csv(_save_cache)
        print(f"\n  Saved to cache: {_save_cache}")

    return df


# =============================================================================
# Convenience: sector grouping helpers
# =============================================================================

def get_sector_order(node_names, sector_map=None):
    """
    Return a permutation index that groups ``node_names`` by sector.

    Useful for reordering IV-FDT matrices so that stocks in the same
    sector appear together.

    Parameters
    ----------
    node_names  : list[str]
    sector_map  : dict or None  (None → uses global SECTOR_MAP)

    Returns
    -------
    sorted_idx   : np.ndarray[int]   — indices into node_names
    sorted_names : list[str]         — node_names reordered
    sorted_sectors: list[str]        — sector label per sorted node
    sector_boundaries: list[int]     — boundary indices for sector blocks
    """
    if sector_map is None:
        sector_map = SECTOR_MAP

    labeled = [(sector_map.get(nm, 'Unknown'), nm) for nm in node_names]
    sorted_pairs = sorted(labeled, key=lambda x: (x[0], x[1]))

    sorted_names    = [p[1] for p in sorted_pairs]
    sorted_sectors  = [p[0] for p in sorted_pairs]
    sorted_idx      = np.array([node_names.index(nm) for nm in sorted_names])

    # Sector block boundaries
    sector_boundaries = []
    prev = None
    for i, sec in enumerate(sorted_sectors):
        if sec != prev:
            sector_boundaries.append(i)
            prev = sec

    return sorted_idx, sorted_names, sorted_sectors, sector_boundaries


def get_sector_colors(node_names, sector_map=None, cmap_name='tab10'):
    """
    Return a color array mapping each node to its sector color.

    Parameters
    ----------
    node_names  : list[str]
    sector_map  : dict or None
    cmap_name   : str  (matplotlib colormap name)

    Returns
    -------
    colors   : list  — one color per node (RGBA tuple)
    sector_legend: dict  — sector → color (for legend)
    """
    import matplotlib.pyplot as plt
    if sector_map is None:
        sector_map = SECTOR_MAP

    unique_sectors = sorted(set(sector_map.get(nm, 'Unknown')
                                for nm in node_names))
    cmap   = plt.get_cmap(cmap_name)
    palette = {sec: cmap(i / max(len(unique_sectors) - 1, 1))
               for i, sec in enumerate(unique_sectors)}

    colors       = [palette[sector_map.get(nm, 'Unknown')] for nm in node_names]
    sector_legend = palette
    return colors, sector_legend


# =============================================================================
# Module test / demo
# =============================================================================

if __name__ == "__main__":
    """
    Demonstration: load financial data and display summary.
    Requires internet access and yfinance (pip install yfinance).
    """
    print("\n" + "=" * 70)
    print("0_load_financial_data.py — Module Test")
    print("=" * 70)

    print("\n--- Test 1: yfinance download, default tickers ---")
    df = load_financial_series(date_start='2010-01-01', date_end='2023-12-31')
    print(f"\nShape    : {df.shape}")
    print(f"Tickers  : {list(df.columns)}")
    print(f"\nFirst 3 rows:\n{df.head(3)}")
    print(f"\nBasic statistics:\n{df.describe().round(6)}")

    print("\n--- Test 2: Sector map ---")
    print("=" * 40)
    for t in list(df.columns)[:10]:
        sec = SECTOR_MAP.get(t, 'Unknown')
        print(f"  {t:<8s}: {sec}")

    print("\n--- Test 3: Sector ordering ---")
    idx, names, sectors, boundaries = get_sector_order(list(df.columns))
    for nm, sec in zip(names, sectors):
        print(f"  {nm:<8s}: {sec}")

    print("\n✓ Module test complete")
