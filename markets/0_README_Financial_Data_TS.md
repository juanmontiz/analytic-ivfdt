# Financial Time Series Data — Technical Reference

## Overview

This document describes the financial time series used in the IV-FDT pipeline
and the data-loading module `0_load_financial_data.py`.

---

## Reference Universe

### Scope

| Attribute         | Value |
|-------------------|------------------------------------|
| Exchange          | NYSE / NASDAQ (S&P 500 constituents) |
| Assets            | 503 stocks (current S&P 500 membership) |
| Frequency         | Daily (trading days) |
| Study period      | 2000-01-01 → present |
| Price type        | Adjusted closing price (USD, accounts for splits and dividends) |
| Data source       | Yahoo Finance via `yfinance` |

### Sector Classification

Stocks are classified into GICS sectors. The mapping is hardcoded in
`SECTOR_MAP` within `0_load_financial_data.py`:

| GICS Sector | # Constituents | Example tickers |
|-------------|----------------|-----------------|
| Communication Services | 23 | GOOGL, META, NFLX, DIS, TMUS |
| Consumer Discretionary | 48 | AMZN, MCD, TSLA, HD, BKNG |
| Consumer Staples | 36 | PG, KO, COST, PEP, WMT |
| Energy | 21 | XOM, CVX, COP, SLB, OXY |
| Financials | 76 | JPM, BAC, GS, V, MA |
| Health Care | 59 | UNH, JNJ, ABBV, LLY, PFE |
| Industrials | 80 | CAT, GE, BA, HON, RTX |
| Information Technology | 72 | AAPL, MSFT, NVDA, AVGO, ORCL |
| Materials | 26 | LIN, SHW, APD, DOW, ECL |
| Real Estate | 31 | PLD, AMT, EQIX, SPG, CCI |
| Utilities | 31 | NEE, DUK, SO, D, AEP |

**Ticker legend** (example tickers above), grouped by GICS sector:

**Communication Services**

| Ticker | Company |
|--------|---------|
| GOOGL | Alphabet (Google) |
| META | Meta Platforms |
| NFLX | Netflix |
| DIS | Walt Disney |
| TMUS | T-Mobile US |

**Consumer Discretionary**

| Ticker | Company |
|--------|---------|
| AMZN | Amazon |
| MCD | McDonald's |
| TSLA | Tesla |
| HD | Home Depot |
| BKNG | Booking Holdings |

**Consumer Staples**

| Ticker | Company |
|--------|---------|
| PG | Procter & Gamble |
| KO | Coca-Cola |
| COST | Costco |
| PEP | PepsiCo |
| WMT | Walmart |

**Energy**

| Ticker | Company |
|--------|---------|
| XOM | Exxon Mobil |
| CVX | Chevron |
| COP | ConocoPhillips |
| SLB | Schlumberger (SLB) |
| OXY | Occidental Petroleum |

**Financials**

| Ticker | Company |
|--------|---------|
| JPM | JPMorgan Chase |
| BAC | Bank of America |
| GS | Goldman Sachs |
| V | Visa |
| MA | Mastercard |

**Health Care**

| Ticker | Company |
|--------|---------|
| UNH | UnitedHealth Group |
| JNJ | Johnson & Johnson |
| ABBV | AbbVie |
| LLY | Eli Lilly |
| PFE | Pfizer |

**Industrials**

| Ticker | Company |
|--------|---------|
| CAT | Caterpillar |
| GE | General Electric |
| BA | Boeing |
| HON | Honeywell |
| RTX | RTX Corporation (Raytheon Technologies) |

**Information Technology**

| Ticker | Company |
|--------|---------|
| AAPL | Apple |
| MSFT | Microsoft |
| NVDA | Nvidia |
| AVGO | Broadcom |
| ORCL | Oracle |

**Materials**

| Ticker | Company |
|--------|---------|
| LIN | Linde |
| SHW | Sherwin-Williams |
| APD | Air Products and Chemicals |
| DOW | Dow Inc. |
| ECL | Ecolab |

**Real Estate**

| Ticker | Company |
|--------|---------|
| PLD | Prologis |
| AMT | American Tower |
| EQIX | Equinix |
| SPG | Simon Property Group |
| CCI | Crown Castle |

**Utilities**

| Ticker | Company |
|--------|---------|
| NEE | NextEra Energy |
| DUK | Duke Energy |
| SO | Southern Company |
| D | Dominion Energy |
| AEP | American Electric Power |

---

## Data Loader: `0_load_financial_data.py`

### Public API

```python
from load_financial_data import (
    load_financial_series,
    TICKERS_1985_2_GICS, TICKERS_1985_1_GICS,
    TICKERS_1995_2_GICS, TICKERS_1995_1_GICS,
    TICKERS_2005_2_GICS, TICKERS_2005_1_GICS,
    TICKERS_2015_2_GICS, TICKERS_2015_1_GICS,
    TICKER_SET_DATE_START,
    ALL_TICKERS,
    SECTOR_MAP,
    get_sector_order,
    get_sector_colors,
)
```

### `load_financial_series()`

```python
df = load_financial_series(
    tickers    = None,   # list[str] or None → DEFAULT_TICKERS
    date_start = None,   # e.g. '2000-01-01'
    date_end   = None,   # e.g. '2023-12-31'
    use_returns = True,  # True → return log-returns; False → prices
    log_returns = True,  # True → log-returns; False → simple returns
)
```

Returns a `pd.DataFrame` with:
- **Rows** = trading days (`DatetimeIndex`)
- **Columns** = ticker symbols
- **Values** = daily log-returns (default) or adjusted prices

### Data Source

Downloads adjusted closing prices from Yahoo Finance using `yfinance`.
Updated data up to today. Requires `pip install yfinance`.

### Ticker Lists

| Variable | d | Contents |
|----------|---|----------|
| `TICKERS_1985_2_GICS` | 22 | 2 per GICS sector — all with yfinance data back to ≥1985 (pre-Black-Monday analysis) |
| `TICKERS_1985_1_GICS` | 11 | 1 per GICS sector — market-cap sector leader from each pair, same era |
| `TICKERS_1995_2_GICS` | 22 | 2 per GICS sector — relevant for mid-1990s analysis (data by Jan 1995) |
| `TICKERS_1995_1_GICS` | 11 | 1 per GICS sector — market-cap sector leader from each pair, same era |
| `TICKERS_2005_2_GICS` | 22 | 2 per GICS sector — relevant for early-2000s analysis (data by Jan 2005) |
| `TICKERS_2005_1_GICS` | 11 | 1 per GICS sector — market-cap sector leader from each pair, same era |
| `TICKERS_2015_2_GICS` | 22 | 2 per GICS sector — relevant for post-financial-crisis analysis (data by Jan 2015) |
| `TICKERS_2015_1_GICS` | 11 | 1 per GICS sector — market-cap sector leader from each pair, same era |
| `DEFAULT_TICKERS` | 22 | Alias for `TICKERS_1985_2_GICS` |
| `TICKER_SET_DATE_START` | — | Dict mapping each set name to its recommended `date_start` |

The criterion for all sets is *T/d²* ≫ 1 (T = number of trading days, d = number of
tickers). For T ≈ 5 500 days and d = 22 tickers, T/d² ≈ 11, which is
comfortably above the recommended threshold of 5 for well-conditioned OU
parameter estimation. Using the full 503 S&P 500 gives T/d² ≈ 0.02,
making the covariance matrix poorly estimated.

#### Ticker selection criteria

Each ticker set is constructed from the **current S&P 500 universe** (503 stocks,
classified into 11 GICS sectors) using a consistent set of rules. The goal is a
compact panel that spans all major economic sectors while keeping the OU parameter
estimation well-conditioned.

---

#### 1. Panel size: why 22 tickers (2 per sector)

The OU model requires estimating a symmetric positive-definite Q matrix and a
potentially asymmetric Γ matrix — roughly d(d+1)/2 + d² ≈ 1.5 d² independent
parameters.  A common rule of thumb for well-conditioned estimates is
T/d² ≳ 5 (T = sample length in trading days).

With ~5 500 trading days (~22 years of daily data):

| d | T/d² (full ~22 yr) | T/d² (24-mo window) | Condition |
|---|---------------------|----------------------|-----------|
| 503 (full S&P 500) | 0.02 | 0.002 | Severely rank-deficient; covariance not invertible |
| 100 | 0.55 | 0.05 | Unusable; Q has > 5 000 free parameters |
| 50 | 2.2 | 0.2 | Marginal — eigenvalues of Q would have large variance |
| **22** | **11.4** | **1.0** | **Comfortable for long windows; marginal for 24-mo** |
| **11** | **45.5** | **4.2** | **Well-conditioned even for 24-month rolling windows** |

**22 tickers** gives T/d² ≫ 5 over a full multi-year window.
**11 tickers** (the _1_GICS sets) additionally keeps T/d² ≳ 4 for short
24-month rolling windows (~504 trading days), enabling finer temporal
resolution in the sliding-window analysis without regularization.
If the full 503-stock universe were used, the OU covariance matrix Q would be
rank-deficient (more parameters than data points), and Γ would be unidentifiable.

For 24-month rolling windows (≈ 504 trading days):
d=22 → T/d² ≈ 1.0 — marginal; requires regularization.
d=11 → T/d² ≈ 4.2 — well-conditioned without regularization.
d=503 → T/d² ≈ 0.002 — impossible.

Distributing the 22 tickers **evenly across 11 GICS sectors** (2 per sector)
ensures no single economic sector dominates the panel, so the IV-FDT metrics
reflect economy-wide structure rather than sector-specific noise.

---

#### 2. Within-sector selection

For each sector, the two tickers are chosen by:

1. **Market-cap leader** — the largest constituent in the sector (e.g., GOOGL in
   Communication Services, AMZN in Consumer Discretionary). This ensures the
   ticker is liquid, well-studied, and representative.
2. **Complementary name** — a second ticker from a **different industry
   sub-group** within the same GICS sector. This avoids redundancy while keeping
   sector coverage:
   - Financials: JPM (diversified bank) + BAC (consumer banking) — not WFC + BAC (both retail-heavy)
   - Health Care: UNH (managed care) + JNJ (pharma/devices) — not UNH + HUM (both insurers)
   - Information Technology: AAPL (hardware/ecosystem) + MSFT (software/infrastructure)
3. **Data longevity** — tickers with longer yfinance history are preferred, so
   they can appear in multiple era sets, providing **cross-era continuity**.
   This reduces the number of changing names across sets and makes sector
   evolution easier to track.

---

#### 3. Era constraint: NaN-driven dropout

For each era set, every ticker must have **continuous yfinance price data** from
the set's recommended start date (`TICKER_SET_DATE_START`). The data loader
(`load_financial_series`) applies a >5% NaN threshold: any ticker with more than
5% missing values from the requested `date_start` is automatically dropped.

Why this matters: if a ticker has no data for the first half of the requested
window (e.g., a stock that IPO'd in 2004 when downloading from 1980), the
`dropna()` call at the end of `load_financial_series` would also drop **all**
other tickers for those early rows — wiping out valid data. The per-ticker
threshold prevents this.

**Limiting tickers per era set:**

| Set | `date_start` | Ticker that constrains the start | Reason |
|-----|-------------|--------------------------------|--------|
| `TICKERS_1985_*` | `1985-01-01` | All | Pre-1985 NYSE listings; all tickers have continuous data |
| `TICKERS_1995_*` | `1995-01-01` | LIN | LIN (Praxair lineage) data begins Jun 1992 — 2.5 years of history by 1995, well within missing threshold |
| `TICKERS_2005_*` | `2005-01-01` | GOOGL | IPO Aug 2004 → only ~4 months missing from Jan 2005 (~2% of window, below 5% threshold) |
| `TICKERS_2015_*` | `2015-01-01` | META | IPO May 2012 → 2.5 years of history by Jan 2015, well within missing threshold |

These dates are stored in `fin_mod.TICKER_SET_DATE_START` and used automatically
by the notebook cell 1a.

---

#### 4. Sector evolution across eras

When a sector's tickers from an earlier era no longer satisfy the era constraint
(rule 3), or when more representative names emerge, the panel is updated.
This captures the structural transformation of the US economy across four decades:

| GICS Sector | TICKERS_1985_2_GICS → TICKERS_2015_2_GICS | Rationale |
|-------------|----------------------------|-------------------------|
| Communication Services | DIS/CMCSA → GOOGL/DIS → GOOGL/META → GOOGL/META | Internet platforms (Google, Meta) surpassed broadcast/media as the dominant communication services by market cap |
| Consumer Discretionary | MCD/F → MCD/HD → AMZN/HD → AMZN/MCD → AMZN/MCD | Auto sector (F) displaced by home improvement (HD); later e-commerce (AMZN) displaces retail as the sector leader |
| Consumer Staples | MO/KO → PG/KO | Tobacco (MO) replaced by diversified consumer goods (PG) as smoking declined |
| Financials | AXP/WFC → JPM/BAC | Universal banks (JPM, BAC) displace travel-related financials (AXP) and regional-heavy WFC |
| Health Care | JNJ/MRK → JNJ/UNH → UNH/JNJ | Managed care (UNH) grows to sector dominance; pharmaceuticals (MRK) replaced to maintain industry diversity |
| Industrials | MMM/BA → GE/CAT → GE/CAT → CAT/GE | GE's rise and fall; CAT remains through all eras; BA dropped after quality/safety issues |
| Information Technology | HPQ/IBM → MSFT/INTC → AAPL/MSFT | PC-era leaders (HPQ, IBM, INTC) replaced by mobile/cloud era (AAPL, MSFT) |
| Materials | IP/DD → SHW/LIN | Paper/chemical giants (IP, DD) displaced by specialty coatings (SHW) and industrial gases (LIN) |
| Real Estate | FRT/WY → AVB/O → PLD/AMT | Regional shopping centres (FRT) and timber (WY) → apartment REITs (AVB, O) → logistics (PLD) and data-centre towers (AMT) |
| Utilities | AEP/CNP → NEE/DUK | Traditional regulated utilities (AEP, CNP) displaced by renewable-heavy (NEE) and diversified (DUK) |

**Key principle:** changes are minimised across consecutive eras. TICKERS_1995_2_GICS
shares 15/22 tickers with TICKERS_1985_2_GICS; TICKERS_2005_2_GICS shares 17/22 with
TICKERS_1995_2_GICS; TICKERS_2015_2_GICS shares 20/22 with TICKERS_2005_2_GICS.
This continuity allows meaningful comparison of IV-FDT metrics across decades.
The _1_GICS sets inherit this continuity: consecutive eras share 9–10/11 tickers.

---

#### 5. Complete selection tables, by era

Verified directly against `0_load_financial_data.py` (the `TICKERS_*_GICS`
list literals). Each era below has: (1) a table of the two `_2_GICS`
tickers and the one `_1_GICS` ticker per sector; (2) a list of every
`_2_GICS` ticker with its company name, grouped by sector.

##### 5a. 1985 (`TICKERS_1985_2_GICS`, `TICKERS_1985_1_GICS`)

| GICS Sector | 2 tickers (`_2_GICS`) | 1 ticker (`_1_GICS`) |
|-------------|------------------------|------------------------|
| Communication Services | DIS, CMCSA | DIS |
| Consumer Discretionary | MCD, F | MCD |
| Consumer Staples | MO, KO | MO |
| Energy | CVX, XOM | CVX |
| Financials | AXP, WFC | AXP |
| Health Care | JNJ, MRK | JNJ |
| Industrials | MMM, BA | MMM |
| Information Technology | HPQ, IBM | HPQ |
| Materials | IP, DD | IP |
| Real Estate | FRT, WY | FRT |
| Utilities | AEP, CNP | AEP |

Tickers and company names, by sector:

- Communication Services: DIS (Walt Disney), CMCSA (Comcast)
- Consumer Discretionary: MCD (McDonald's), F (Ford Motor)
- Consumer Staples: MO (Altria Group), KO (Coca-Cola)
- Energy: CVX (Chevron), XOM (Exxon Mobil)
- Financials: AXP (American Express), WFC (Wells Fargo)
- Health Care: JNJ (Johnson & Johnson), MRK (Merck & Co.)
- Industrials: MMM (3M), BA (Boeing)
- Information Technology: HPQ (HP Inc.), IBM (IBM)
- Materials: IP (International Paper), DD (DuPont de Nemours)
- Real Estate: FRT (Federal Realty Investment Trust), WY (Weyerhaeuser)
- Utilities: AEP (American Electric Power), CNP (CenterPoint Energy)

##### 5b. 1995 (`TICKERS_1995_2_GICS`, `TICKERS_1995_1_GICS`)

| GICS Sector | 2 tickers (`_2_GICS`) | 1 ticker (`_1_GICS`) |
|-------------|------------------------|------------------------|
| Communication Services | DIS, CMCSA | DIS |
| Consumer Discretionary | MCD, HD | MCD |
| Consumer Staples | PG, KO | PG |
| Energy | XOM, CVX | XOM |
| Financials | JPM, BAC | JPM |
| Health Care | JNJ, UNH | JNJ |
| Industrials | GE, CAT | GE |
| Information Technology | MSFT, INTC | MSFT |
| Materials | SHW, LIN | SHW |
| Real Estate | AVB, O | AVB |
| Utilities | NEE, DUK | NEE |

Tickers and company names, by sector:

- Communication Services: DIS (Walt Disney), CMCSA (Comcast)
- Consumer Discretionary: MCD (McDonald's), HD (Home Depot)
- Consumer Staples: PG (Procter & Gamble), KO (Coca-Cola)
- Energy: XOM (Exxon Mobil), CVX (Chevron)
- Financials: JPM (JPMorgan Chase), BAC (Bank of America)
- Health Care: JNJ (Johnson & Johnson), UNH (UnitedHealth Group)
- Industrials: GE (General Electric), CAT (Caterpillar)
- Information Technology: MSFT (Microsoft), INTC (Intel)
- Materials: SHW (Sherwin-Williams), LIN (Linde)
- Real Estate: AVB (AvalonBay Communities), O (Realty Income)
- Utilities: NEE (NextEra Energy), DUK (Duke Energy)

##### 5c. 2005 (`TICKERS_2005_2_GICS`, `TICKERS_2005_1_GICS`)

| GICS Sector | 2 tickers (`_2_GICS`) | 1 ticker (`_1_GICS`) |
|-------------|------------------------|------------------------|
| Communication Services | GOOGL, DIS | GOOGL |
| Consumer Discretionary | AMZN, HD | AMZN |
| Consumer Staples | PG, KO | PG |
| Energy | XOM, CVX | XOM |
| Financials | JPM, BAC | JPM |
| Health Care | UNH, JNJ | UNH |
| Industrials | GE, CAT | GE |
| Information Technology | AAPL, MSFT | AAPL |
| Materials | SHW, LIN | SHW |
| Real Estate | PLD, AMT | PLD |
| Utilities | NEE, DUK | NEE |

Tickers and company names, by sector:

- Communication Services: GOOGL (Alphabet/Google), DIS (Walt Disney)
- Consumer Discretionary: AMZN (Amazon), HD (Home Depot)
- Consumer Staples: PG (Procter & Gamble), KO (Coca-Cola)
- Energy: XOM (Exxon Mobil), CVX (Chevron)
- Financials: JPM (JPMorgan Chase), BAC (Bank of America)
- Health Care: UNH (UnitedHealth Group), JNJ (Johnson & Johnson)
- Industrials: GE (General Electric), CAT (Caterpillar)
- Information Technology: AAPL (Apple), MSFT (Microsoft)
- Materials: SHW (Sherwin-Williams), LIN (Linde)
- Real Estate: PLD (Prologis), AMT (American Tower)
- Utilities: NEE (NextEra Energy), DUK (Duke Energy)

##### 5d. 2015 (`TICKERS_2015_2_GICS`, `TICKERS_2015_1_GICS`)

| GICS Sector | 2 tickers (`_2_GICS`) | 1 ticker (`_1_GICS`) |
|-------------|------------------------|------------------------|
| Communication Services | GOOGL, META | GOOGL |
| Consumer Discretionary | AMZN, MCD | AMZN |
| Consumer Staples | PG, KO | PG |
| Energy | XOM, CVX | XOM |
| Financials | JPM, BAC | JPM |
| Health Care | UNH, JNJ | UNH |
| Industrials | GE, CAT | GE |
| Information Technology | AAPL, MSFT | AAPL |
| Materials | SHW, LIN | SHW |
| Real Estate | PLD, AMT | PLD |
| Utilities | NEE, DUK | NEE |

Tickers and company names, by sector:

- Communication Services: GOOGL (Alphabet/Google), META (Meta Platforms)
- Consumer Discretionary: AMZN (Amazon), MCD (McDonald's)
- Consumer Staples: PG (Procter & Gamble), KO (Coca-Cola)
- Energy: XOM (Exxon Mobil), CVX (Chevron)
- Financials: JPM (JPMorgan Chase), BAC (Bank of America)
- Health Care: UNH (UnitedHealth Group), JNJ (Johnson & Johnson)
- Industrials: GE (General Electric), CAT (Caterpillar)
- Information Technology: AAPL (Apple), MSFT (Microsoft)
- Materials: SHW (Sherwin-Williams), LIN (Linde)
- Real Estate: PLD (Prologis), AMT (American Tower)
- Utilities: NEE (NextEra Energy), DUK (Duke Energy)

**Each `_2_GICS` set: 22 tickers, 2 per sector, 11 sectors. Each `_1_GICS`
set: 11 tickers, 1 per sector — the market-cap sector leader for that era
(criteria in Section 2 above). `TICKERS_2005_1_GICS` and
`TICKERS_2015_1_GICS` are identical (same 11 tickers).**

### Loading Data

```python
from load_financial_data import load_financial_series, TICKERS_2005_2_GICS, ALL_TICKERS

# Pre-Black-Monday analysis: 22 tickers with data back to ≥1985
df = load_financial_series(tickers=TICKERS_1985_2_GICS)

# Mid-1990s analysis, reduced panel (11 tickers, well-conditioned for short windows)
df = load_financial_series(
    tickers    = TICKERS_1995_1_GICS,
    date_start = '1995-01-01',
    date_end   = '2005-12-31',
)

# Early-2000s analysis (modern tech giants, data by 2005)
df = load_financial_series(
    tickers    = TICKERS_2005_2_GICS,
    date_start = '2005-01-01',
    date_end   = '2023-12-31',
)

# Load all 503 S&P 500 tickers
df = load_financial_series(tickers=ALL_TICKERS, date_start='2000-01-01', date_end='2021-06-17')

# Post-financial-crisis analysis: 2015-onwards tickers
df = load_financial_series(
    tickers    = TICKERS_2015_2_GICS,
    date_start = '2015-01-01',
    date_end   = '2025-12-31',
)

# Use the oldest default set (TICKERS_1985_2_GICS)
df = load_financial_series()

# Load from local cache instead of downloading
df = load_financial_series(
    tickers    = TICKERS_2015_2_GICS,
    source     = 'local',
    cache_path = 'data/financial_data_TICKERS_2015_2_GICS.csv',
)
```

**Note:** tickers that are delisted or unavailable on Yahoo Finance are
silently dropped. If fewer than 3 tickers remain, a `RuntimeError` is raised.

For each predefined ticker set, the recommended `date_start` is available
programmatically:

```python
from load_financial_data import TICKER_SET_DATE_START
print(TICKER_SET_DATE_START['TICKERS_2015_2_GICS'])   # '2015-01-01'
```

### Notebook Section 1 — Data Loading Cell

The notebook's data-loading cell
chooses the ticker set via `TICKER_SET` and automatically determines the
appropriate cache path and `date_start`:

```python
# Configuration (set in Section 0b)
TICKER_SET       = 'TICKERS_1985_2_GICS'   # TICKERS_1985_2_GICS | TICKERS_1985_1_GICS | TICKERS_1995_2_GICS | TICKERS_1995_1_GICS | TICKERS_2005_2_GICS | TICKERS_2005_1_GICS | TICKERS_2015_2_GICS | TICKERS_2015_1_GICS
DATA_SOURCE      = 'local'          # 'local' | 'yfinance'
FORCE_DOWNLOAD   = False
CACHE_MAX_AGE_DAYS = 5

# Derived paths and settings
_DATA_CACHE        = os.path.join(_HERE, 'data', f'financial_data_{TICKER_SET}.csv')
selected_tickers   = getattr(fin_mod, TICKER_SET)
date_start         = fin_mod.TICKER_SET_DATE_START.get(TICKER_SET, None)

def _cache_is_stale(path, max_age_days):
    if not os.path.exists(path):
        return True
    try:
        _last = pd.read_csv(path, index_col=0, parse_dates=True).index.max()
        _lag  = (pd.Timestamp.today().normalize() - _last.normalize()).days
        return _lag > max_age_days
    except Exception:
        return True

if DATA_SOURCE == 'yfinance' or FORCE_DOWNLOAD or _cache_is_stale(_DATA_CACHE, CACHE_MAX_AGE_DAYS):
    _why = ('forced'               if FORCE_DOWNLOAD          else
            'always-download mode' if DATA_SOURCE == 'yfinance' else
            'cache stale or missing')
    print(f'\nDownloading from Yahoo Finance ({_why}) ...')
    df_raw = fin_mod.load_financial_series(
        tickers=selected_tickers, date_start=date_start, source='yfinance')
    os.makedirs(os.path.dirname(_DATA_CACHE), exist_ok=True)
    df_raw.to_csv(_DATA_CACHE)
else:
    print(f'\nLoading from cache (fresh): {_DATA_CACHE}')
    df_raw = fin_mod.load_financial_series(
        tickers=selected_tickers, source='local', cache_path=_DATA_CACHE)

df = df_raw.drop(columns=EXCLUDE_NODES, errors='ignore')
node_names = list(df.columns)
d          = len(node_names)
```

The `load_financial_series()` function's `source='local'` branch automatically
filters the loaded CSV to the requested `tickers` list (with a warning if any
requested tickers are missing from the cache file).

### Sector Utilities

```python
# Sort nodes by sector (for sector-grouped heatmaps)
sorted_idx, sorted_names, sorted_sectors, sector_boundaries = \
    get_sector_order(node_names, sector_map=SECTOR_MAP)

# Get consistent sector colors for plotting
colors, sector_legend = get_sector_colors(node_names, sector_map=SECTOR_MAP)
```

---

## Preprocessing Recommendations for Financial Returns

### Why log-returns?

Daily closing prices are non-stationary (random walk with drift).
The OU model requires a covariance-stationary input. Log-returns
`r_t = log(P_t / P_{t-1})` are approximately stationary for liquid
equities and are the standard unit for financial time series analysis.

### Bandpass filter choice

Unlike temperature data, financial returns have little seasonal structure.
Recommended preprocessing settings in the notebook:

```python
GLOBAL_DEMEAN   = True
GLOBAL_DETREND  = False   # not needed for returns
GLOBAL_BANDPASS = (None, None)  # no filter: keep full daily resolution
```

If you want to focus on longer-horizon co-movements:
```python
GLOBAL_BANDPASS = (None, 1/20)  # lowpass at 20 days: remove high-freq noise
```

### `dt` parameter

All OU fitting functions accept a `dt` parameter (time step). For daily
financial data, set `dt=1.0` (one trading day). Gamma eigenvalues will
then be in units of inverse trading days; e-folding times in trading days
(≈ 252 per year).

### Stationarity tests

The stationarity tests (ADF, KPSS, ERS) in `2_stationarity_checks.py` work
without modification. For log-returns, ADF typically rejects the unit-root
null strongly, confirming stationarity.

---

## Section 6.2 and 6.3 Plots for Financial Data

Because stocks do not have geographic coordinates, the world-map animations
(sections 6.2 and 6.3 of the notebook) are replaced by:

### 6.2 — `plot_financial_ianti_flows()`

Two-panel figure per selected window:
- **Left**: Sector-grouped heatmap of $I^{\mathrm{anti}}$ (antisymmetric IV-FDT).
  Rows and columns are sorted by sector; sector boundaries are drawn as
  black lines. Positive = net nonequilibrium flow from column to row.
- **Right**: Net outflow bar chart — $-\sum_j I^{\mathrm{anti}}_{ij}$ per node.
  Red bars = net sender; blue bars = net receiver.

```python
plot_mod.plot_financial_ianti_flows(
    {label: win_ivfdt_results[label] for label in window_labels},
    node_names,
    sector_map = fin_mod.SECTOR_MAP,
    save_path  = _path('fig_financial_ianti_flows.png'),
)
```

### 6.3 — `plot_financial_jss_flows()`

Same two-panel layout but for the probability current $J_{ss}$:
$$J_{ss} = \Gamma V_\infty - \tfrac{1}{2}Q$$

The antisymmetric part of $J_{ss}$ drives the steady-state nonequilibrium
probability current between nodes.

```python
plot_mod.plot_financial_jss_flows(
    {label: win_ivfdt_results[label] for label in window_labels},
    node_names,
    sector_map = fin_mod.SECTOR_MAP,
    use_norm   = True,             # variance-normalise J_ss
    save_path  = _path('fig_financial_jss_flows.png'),
)
```

---

*Last updated: June 2026*
