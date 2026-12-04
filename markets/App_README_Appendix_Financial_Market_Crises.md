# Financial Crises and the IV-FDT Metrics (Appendix)

This document describes the methodology and plots implemented in
`IVFDT_Markets_Standard_OU_windows_overlapping_Appendix_Financial_Crises.ipynb`.
The notebook is standalone: it does not rerun the sliding-window OU fit,
it only reads the `.npz` results already saved by
`IVFDT_Markets_Standard_OU_windows_overlapping.ipynb` (causal variant,
`preprocess_causal()`; see `1_README_TS_Processing.md`). Nothing in this
notebook touches raw time-series filtering — it only visualizes
already-computed arrays against a reference calendar of historical
financial-crisis dates.

---

## 0. Setup

The parameters cell must match the run of the main notebook being read
(`TICKER_SET`, `WINDOW_MONTHS`, `STEP_MONTHS`, `WINDOW_TIME`,
`GRADIENT_DESCENT_WINDOWS`). The setup cell derives `OUT_DIR` with the
same formula as the main notebook, loads
`sliding_window_<W>mo_step<S>mo.npz` (raising `FileNotFoundError` with a
corrective message if it is missing), and loads `node_names` either from
the npz itself or from the sibling `financial_processed.npz`. All figures
are saved (PNG + PDF, `SAVE_FIGS=True`) under
`OUT_DIR/Appendix/`.

`w_times` (the x-axis for every plot in this notebook) is `window_ends`,
`window_starts`, or `window_centers` depending on `WINDOW_TIME`.

---

## 5.1 · Global scalar metrics

Plain evolution of the seven global scalar summaries of $I_{\mathrm{var}}$
that quantify the intensity of FDT violation and its symmetric /
antisymmetric decomposition, one panel each, no crisis overlay:

`I_self_rms`, `I_cross_rms`, `I_total_rms`, `I_skew_rms`,
`ratio_anti_sym` ($\|I_{\mathrm{anti}}\|/\|I_{\mathrm{sym}}\|$),
`frob_sym` ($\|I_{\mathrm{sym}}\|_F$), `frob_anti`
($\|I_{\mathrm{anti}}\|_F$).

Figure: `fig_sw_App_05a_global_metrics` (2×3 grid).

---

## 5.2 · Bull–Bear market periods

The same seven global metrics, now overlaid with a simple two-color
background: green spans for canonical S&P 500 **bull** markets, orange
spans for **bear** markets, using the standard peak-to-trough / ~20 %
decline convention (dates sourced mainly from Fisher Investments and
Guggenheim Investments historical tables). This is a coarse, binary
regime map spanning the full sample — every window falls in exactly one
bull or one bear span, defined in the code cell's `_crisis_spans` list
(`w_times[0]` → present, alternating bull/bear across: 1987 crash, 1990
recession, dot-com bust, GFC, COVID crash, 2022 inflation bear, and the
2025 tariff ("Liberation Day") crash).

Figure: `fig_sw_App_05b_global_metrics_bull_bear` (2×4 grid — 7 metric
panels + 1 legend panel).

---

## 5.3 · Financial Crisis Phase Annotations

Two complementary views of five *named* historical crises, each broken
into sub-phases (not just a single bull/bear span) using precisely
sourced dates. All decimal-year values follow

$$t = y + \frac{d_{\text{day of year}} - 1}{365 + \mathbb{1}_{\text{leap year}}}$$

**Terminology.** "Financial crisis" and "market crash" are not synonyms,
though this appendix (and surrounding notebooks) uses "crisis" loosely as
an umbrella term. A **market crash** is a sharp asset-price decline in a
specific market; it can be self-contained and recover without lasting
damage to financial intermediaries. A **financial crisis** is a systemic
breakdown of the financial system itself — bank insolvency, credit
freezes, liquidity spirals, counterparty contagion — where the price
crash is typically only a symptom. Each event below is tagged
accordingly (see the notebook's Section 5.3 markdown cell for the same
note, and the `[market crash]`/`[financial crisis]` tags on the crash-span
labels and the `kind` field driving the `fig_sw_App_05d_global_metrics_*`
dashboard suptitles). Of the five events tracked here, only the Global
Financial Crisis meets the stricter "financial crisis" definition; the
other four are market crashes without systemic banking/credit failure.

The reference-notes markdown cell documents, crisis by crisis, every
phase date/value with its source citation and a "phase notes" prose
summary:

1. **Black Monday (1987)** *(market crash)* — DJIA. Bull start (1982
   bottom) → boom → peak (Aug 25 1987) → burst (Oct 14–19) → bear-market
   end (+20 % from trough) → full price recovery. No NBER recession.
2. **Dot-com Bubble (1995–2002)** *(market crash)* — NASDAQ. Netscape
   IPO anchor → boom → peak (Mar 10 2000) → bust → NBER recession (2001)
   → bear-market end. Full price recovery (Apr 2015) is **excluded**
   from the figures because the GFC intervenes, making a single
   "aftermath" span misleading; the bear-market-end line and NBER band
   are used instead.
3. **Global Financial Crisis (2007–2009)** *(financial crisis)* — S&P
   500. Macro start (2003 Fed rate cut) → housing boom → crisis trigger
   (BNP Paribas, Aug 9 2007) → equity peak → crash → NBER recession
   (Dec 2007–Jun 2009) → bear-market end → full price recovery (Apr
   2013).
4. **COVID-19 & Aftermath (2020–2024)** *(market crash)* — S&P 500.
   Bull peak (Feb 19 2020) → crash (33 days, fastest bear market on
   record) → NBER recession (2 months, shortest on record) →
   bear-market end → full price recovery (Aug 2020) → new bull → 2022
   inflation bear (Fed hiking cycle) → inflation bear-market end → full
   ATH recovery (Jan 2024).
5. **2025 Tariff Crash ("Liberation Day")** *(market crash)* — S&P 500. Bull peak
   (Feb 19 2025, closing record 6,144.15) → crash triggered by the Apr 2
   2025 reciprocal-tariff announcement → trough (Apr 8 2025, −18.9 %,
   closing basis) → bear-market end (+20 % from trough, ≈ Jun 6 2025) →
   full price recovery / new ATH (Jun 27 2025, 6,173). No NBER recession;
   the closing-basis decline narrowly missed the standard 20 %
   bear-market threshold (the S&P 500 touched but never closed in bear
   territory, unlike the Nasdaq Composite and Russell 2000, which did).

A closing conceptual note explains the **three aftermath markers** used
throughout and why they can disagree: the NBER recession band (official,
economic-activity based), the bear-market-end line (finance-industry
standard, index +20 % from trough), and the full-price-recovery line
(index re-closes above its pre-crash peak). NBER dates economic activity,
not equity prices, so its band can start/end well before or after the
corresponding price-based markers (e.g. the GFC: NBER trough Jun 2009,
but the S&P 500 didn't re-close above its old high until Apr 2013).

Two figures render this reference table:

- **`fig_sw_App_05c_global_metrics_crises`** — the seven global metrics
  with every sub-phase from all five crises overlaid as vlines/spans on
  one shared timeline (2×4 grid: 7 metric panels + 1 legend panel).
  Single-day events (peaks, triggers) are drawn as `axvline`; multi-day
  phases as `axvspan`.
- **`fig_sw_App_05d_global_metrics_<crisis>`** — one dashboard per crisis
  (five figures total), each with four stacked components: (1) a context
  locator strip showing $I_{\mathrm{total}}^{\mathrm{rms}}$ over the full
  record with the current crisis's zoom window in amber and the other
  four crises greyed out; (2) a numbered phase-timeline bar, matching the
  legend numbering; (3) a 2×4 grid of all seven global metrics, re-scaled
  to the data *inside* the crisis's own zoom window (`xlim`); (4) a
  numbered legend panel (plus a free-text note where relevant, e.g. the
  dot-com "recovery not shown" caveat and the 2025 crash's "no NBER
  recession / did not close a full 20 % below peak" caveat).

Phase roles share a fixed color code across all five crises: `anchor`
(pre-crisis reference point), `boom` (expansion), `peak`
(all-time-high / trigger), `crash` (drawdown span), `infbear` (COVID-era
secondary bear), `nber` (recession span, hatched), `bear_end`
(+20 %-from-trough recovery marker).

---

## 5.3 (bis) · Node-level metrics

*(Section numbering as written in the notebook; this heading immediately
follows the crisis-annotation section above, i.e. it is not the same
"5.3" as the crisis section.)*

Three per-node quantities, tracked across every window:

- **Net outflow** (`net_outflow_arr`) — signed directional FDT
  violation; positive = net outflow / source.
- **Self violation** (`I_self_arr`) — diagonal entry of $I_{\mathrm{var}}$;
  how far each node's own auto-response deviates from FDT.
- **Perturbability** (`perturbability_arr`) — scalar static
  susceptibility $\chi_\infty$.

Two figures, no crisis overlay:

- **`fig_sw_App_06a_node_heatmaps`** — one heatmap per quantity
  (node × time), diverging `RdBu_r` colormap for net outflow (symmetric
  around 0, 99th-percentile clipped), sequential `viridis`/`plasma` for
  self-violation / perturbability.
- **`fig_sw_App_06b_node_lines`** — the same three quantities as
  per-node line trajectories over time, one color per node (tab10
  palette), shared legend.

---

## 5.4 · Matrix element trajectories

A $d \times d$ grid of small panels, one per node pair $(i,j)$:

- **Off-diagonal** ($i \neq j$): $I_{\mathrm{anti}}[i,j]$ (signed
  directional flow $j \to i$) overlaid with $I_{\mathrm{sym}}[i,j]$.
- **Diagonal** ($i = i$): $I_{\mathrm{var}}[i,i]$ (self FDT violation),
  plotted against a grey background to visually distinguish it from the
  off-diagonal panels.

Figure: `fig_sw_App_07_matrix_grid`.

---

## 5.5 · Γ and Q diagonals

The diagonal of the fitted OU damping matrix $\Gamma$ (relaxation rate
per node) and the diagonal of the noise-covariance matrix $Q$ (self-noise
variance per node), one line per node, side by side. Non-stationarity in
either trajectory indicates the effective per-node dynamics are changing
over the sample rather than staying fixed.

Figure: `fig_sw_App_08_gamma_q_diag`.

---

## Implementation notes

- All crisis/bull-bear date tables are defined inline in their
  respective code cells (`_crisis_spans` in 5.2 and 5.3,
  `_CRISES` list-of-dicts in the per-crisis dashboards of 5.3) — this
  notebook does not import `node_crisis_influence.py`'s `CRISES` table
  (see `App_README_Appendix_Node_Crisis_Influence.md`); the two crisis
  calendars are maintained independently and were updated together when
  the 2025 crash was added.
- Every crisis span/vline is clipped to `[w_times[0], w_times[-1]]`
  before drawing, so a crisis that only partially overlaps a given run's
  covered time range is still drawn correctly (and a crisis entirely
  outside the range is skipped in the per-crisis dashboards).
- `_save_plots_png_pdf()` saves every figure as both PNG and PDF; set
  `SAVE_FIGS=False` in the setup cell to disable saving and only display
  figures inline.
