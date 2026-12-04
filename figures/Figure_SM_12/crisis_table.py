"""Supplementary Table 4: the five market stress episodes, with the crash onset and end
dates used by the node-level analysis of Fig. 5 (node_crisis_influence.CRISES) and the
structural / exogenous classification (app_structural_vs_exogenous_precursor.
CRISIS_ORIGIN), read from the pipeline modules so the table cannot drift from them.

Decimal years are converted back to dates with the pipeline convention
y + (day_of_year - 1) / (365 + leap).

Usage: python3 crisis_table.py  -> crisis_table.csv, crisis_table_rows.tex
"""
import datetime as dt
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sm_style import MARKETS_DIR  # noqa: E402

sys.path.insert(0, str(MARKETS_DIR))
import app_structural_vs_exogenous_precursor as sx  # noqa: E402
import node_crisis_influence as nci  # noqa: E402

INDEX = {'black_monday_1987': 'DJIA', 'dot_com_2000': 'NASDAQ', 'gfc_2008': 'S\\&P 500',
         'covid_2020': 'S\\&P 500', 'tariff_2025': 'S\\&P 500'}
# short paraphrase of CRISIS_ORIGIN[...]['why'] for the table
WHY = {'black_monday_1987': 'portfolio-insurance and program-trading cascade',
       'dot_com_2000': 'valuation bubble built up over years',
       'gfc_2008': 'leverage and credit bubble (subprime) unwinding',
       'covid_2020': 'pandemic declaration',
       'tariff_2025': 'tariff announcement (policy decision)'}
# calendar dates: crash start = first trading day after the index peak (Black Monday:
# the 14 Oct 1987 trigger day, as in the Appendix_Financial_Crises notebook), bear-market end = first close >= 1.2 x trough from daily index closes
# (2026-10-23, preliminary/crisis_dates_B; DJIA 1987-88 from the stevedata R package).
# The decimal years in the pipeline are within 3 days of these (checked below); with
# 1-month window steps the difference has no effect.
DOC = {'black_monday_1987': (dt.date(1987, 10, 14), dt.date(1988, 3, 18)),
       'dot_com_2000': (dt.date(2000, 3, 13), dt.date(2002, 11, 1)),
       'gfc_2008': (dt.date(2007, 10, 10), dt.date(2009, 3, 23)),
       'covid_2020': (dt.date(2020, 2, 20), dt.date(2020, 4, 8)),
       'tariff_2025': (dt.date(2025, 2, 20), dt.date(2025, 6, 6))}


def to_date(x):
    y = int(x)
    n = 366 if (y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)) else 365
    return dt.date(y, 1, 1) + dt.timedelta(days=round((x - y) * n))


def main():
    rows = []
    for key, c in nci.CRISES.items():
        o = sx.CRISIS_ORIGIN[key]
        rows.append(dict(key=key, episode=c['label'], kind=c['kind'], origin=o['origin'],
                         index=INDEX[key], onset=DOC[key][0], end=DOC[key][1],
                         drift_onset_days=(to_date(c['crash_start']) - DOC[key][0]).days,
                         drift_end_days=(to_date(c['crisis_end']) - DOC[key][1]).days,
                         why=WHY[key], why_full=o['why']))
        assert abs(rows[-1]['drift_onset_days']) <= 3 and abs(rows[-1]['drift_end_days']) <= 3
    t = pd.DataFrame(rows)
    t.to_csv(HERE / 'crisis_table.csv', index=False)
    fmt = lambda d: d.strftime('%d %b %Y').lstrip('0')  # noqa: E731
    with open(HERE / 'crisis_table_rows.tex', 'w') as f:
        for r in rows:
            f.write(f"{r['episode']} & {r['origin']} & {r['kind']} & {r['index']} & "
                    f"{fmt(r['onset'])} & {fmt(r['end'])} & {r['why']} \\\\\n")
        f.write('\\hline\n')
    print(t.drop(columns='why_full').to_string(index=False))


if __name__ == '__main__':
    main()
