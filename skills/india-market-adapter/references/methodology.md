# India Market Adapter: data and method

## Sources (all public, no key)

| Data | File | Notes |
|---|---|---|
| Daily prices, volume, traded value | NSE cash-market bhavcopy: `cmDDMONYYYYbhav.csv.zip` before 8 Jul 2024, UDiFF `BhavCopy_NSE_CM_0_0_0_YYYYMMDD_F_0000.csv.zip` after | Unadjusted end-of-day values. Both formats map to one schema. |
| Index closes | `ind_close_all_DDMMYYYY.csv` | Official NIFTY 500 / NIFTY 50 closes used as benchmark and price column. |
| Corporate actions | `PR{DDMMYY}.zip` -> `Bc*.csv` (action, ex-date, purpose) and `Pd*.csv` (`CORP_IND` ex-flags) | NSE's own record of bonuses, splits, consolidations, dividends, rights, demergers. |
| Symbol renames | `content/equities/symbolchange.csv` | Joined only when the ISIN is unchanged or the new symbol's first previous close equals the old last close (within 1%). |
| Industry labels | `ind_niftytotalmarket_list.csv`, `ind_nifty500list.csv` | Current labels applied to history (classification look-ahead; documented). |
| F&O end-of-day prices (option practice) | UDiFF `BhavCopy_NSE_FO_0_0_0_YYYYMMDD_F_0000.csv.zip` | Settlement prices, open interest and lot sizes; fetched one date at a time by `option_mc.py` (see `monte_carlo.md`). |
| Account holdings (optional) | Dhan `GET /v2/holdings` (free Trading API) | Read-only; token from the local environment only. |

Every calendar day is probed, weekends included, because NSE holds occasional
weekend sessions (for example the Sunday 1 Feb 2026 Budget session). A day with no
bhavcopy (HTTP 404) is a non-session; a download or parse failure is an error and
is retried on the next run, never treated as a holiday.

Downloads are sequential with at least 1.2 s between requests. NSE's CDN returns
HTTP 403 to bursts (observed 15 Dec 2026 with four parallel workers); the downloader
stops on the first 403/429 without retrying.

## Equity filter

Company equity shares only: ISIN prefix `INE` and security-type code `01` (ISIN characters 8-9; rights entitlements such as `RIL-RE` carry `20` and trade in series BE), series EQ, BE or BZ (ETFs and funds have
`INF` ISINs; SME, debt, REIT/InvIT series are excluded). When a symbol appears in
two series on one day, EQ is preferred, then BE, then BZ. Rows with non-positive or
missing prices or inconsistent OHLC are dropped and counted in `panel_qc.json`.

## Corporate-action adjustment

The old bhavcopy's `PREVCLOSE` is **not** adjusted on ex-dates (IOC's 1:1 bonus on
15 Mar 2018 shows PREVCLOSE 395.05 against a close of 192.05), so it cannot be the
adjustment source for 2018-2024. Evidence used, in order:

1. NSE corporate-action records: `BONUS a:b` -> factor b/(a+b); face-value split
   F -> f -> factor f/F; consolidation F -> f -> factor f/F. Two actions on one ex-date
   multiply. The factor is placed on the symbol's first traded session on or after
   the ex-date (within 10 calendar days).
2. An exchange-adjusted previous close (prevclose differs from the last close by more
   than one paisa) where NSE publishes one, accepted only when the ratio is a standard
   bonus (a:b with a, b <= 10), face-value split/consolidation among Rs 1/2/5/10/100, or
   a split combined with a small bonus. Its own residual (close/prevclose) is an ordinary
   move by construction, so the ratio test is what vets it.

3. Yahoo Finance split records (`yahoo_splits.py`, a secondary source), used only for a
   day that would otherwise break the series: the record must be dated within 3 calendar
   days and leave a residual inside the tighter band [0.80, 1.25]. Yahoo stores bonuses as
   splits and sometimes holds only part of a combined action (360 ONE's 2 Mar 2023 split
   plus bonus appears as 2:1), which the tighter band rejects. On the 2018-2026 build this
   recovered 13 actions missing from NSE's file, including Shriram Finance's 1:5 split of
   10 Jan 2025; 120 stocks with breaks and median traded value >= Rs 20 lakh were queried.

When NSE revises an ex-date between daily files, the ex-date from the most recently
published file wins (same symbol and purpose within 45 days).

An event is accepted only if the residual close-to-close move (gap / factor) lies in
[0.75, 1.333]: NSE price bands cap most stocks at 20% a day, so a larger residual means
the factor does not describe the prices. An event that does not fit is ignored (and
logged as `ignored_event`) when the close-to-close move is ordinary, because the price
chain is then continuous. A gap outside [0.70, 1.43] that no accepted event explains
**breaks the series**: rows before the break are renamed
`SYMBOL~YYYYMMDD` so that no moving average spans an unexplained discontinuity.
Nothing is snapped to a guessed ratio. Purposes that mention a bonus/split but cannot
be parsed are listed in `corporate_action_unparsed.csv` for review.

Not adjusted: ordinary and special dividends (price-return basis, as in the US skills),
rights issues (usually a small TERP effect), and demergers without a parseable ratio
(large ones trigger a series break).

Prices before an accepted event are multiplied by the product of later factors;
volumes are divided by it; traded value in rupees is unchanged.

## Universes

**Breadth universe (Nifty 500 stand-in).** At each month end, rank all company
equities by median daily traded value over the trailing 126 sessions (data through
that month end only) and keep the top 500 that traded on at least 95% of those
sessions. Hold for the next calendar month. Delisted names remain in history, so the
universe has no survivorship bias. It is liquidity-ranked, not free-float market-cap
ranked like the official index; the build reports its overlap with the official list.

**Uptrend universe.** Every company equity with close >= Rs 20 and 20-session mean
traded value >= Rs 1 crore on that day (Finviz's market-cap filter has no free
point-in-time NSE source).

## Indicator definitions

Breadth (port of TraderMonty `market_breadth.py`, MIT): share of eligible members with
close above the 200-session SMA computed on the session grid (a missing session blanks
the window, as upstream); EMA 200 and EMA 8 of that share; 0.001 hysteresis trend;
`Bearish_Signal = trend == -1 and EMA8 < EMA200`; `find_peaks` markers on the full
series (recent markers can change as new data arrives). Output starts on the first
session where at least 90% of the 500 members are MA-eligible.

Uptrend (dashboard definition): close > SMA20, close > SMA200, SMA50 > SMA200, close >=
1.3 x 252-session low, 20-session return > 0, computed over each stock's own traded
sessions. ratio = count/total; ma_10 = 10-session SMA; slope = ma_10.diff();
trend = up if slope > 0.

## Exposure-coach inputs (NSE stand-ins)

| Coach slot | NSE input | Rule (fixed in advance) | Score |
|---|---|---|---|
| regime (25%) | NIFTY 50 trend state | Uptrend: close > 1.015 x SMA50 and SMA50 above its value 10 sessions earlier. Downtrend: close < 0.985 x SMA50 and SMA50 below it. Otherwise sideways. Fixed before testing. | 80 / 50 / 20 |
| top_risk (20%) | India VIX stress | Percentile p of the latest India VIX close among the previous 252 sessions (strictly earlier). | 100 - p |

Over 2018-2026 the trend rule labels 43% of sessions uptrend, 39% sideways and 18%
downtrend; it read downtrend with India VIX at the 99.6th percentile on 23 Mar 2020.
India VIX gauges expected volatility; it often peaks near market lows, so it is a
stress input, not a topping signal.

### FII/DII positioning (`fii_dii.py`, report only by default)

Source: NSE's public participant-wise open-interest file
(`content/nsccl/fao_participant_oi_DDMMYYYY.csv`, contracts held by Client, DII, FII and
Pro). NSE's cash-market FII/DII buy/sell figures are only on the website API, not in the
archives, so they are not used. Fixed rule: FII index-futures long share =
long / (long plus short) contracts; `institutional_score` = its percentile among the previous 252
sessions (strictly earlier). Also reported: FII net index-futures contracts, their
5-session change, and the DII long share.

Check on 1,729 sessions (Jan 2020 - Dec 2026, 1,457 with a score): Spearman correlation
of the score with NIFTY 50's next-20-session return -0.04; mean next-20-session return
+0.30% when the score was >= 80, +1.24% when <= 20, +0.89% overall (overlapping windows,
descriptive only). The score did not anticipate the market; if anything, heavy FII
shorts came before slightly better returns. It is therefore shown in the summary but not
fed to exposure-coach unless `india_daily.py --institutional-in-exposure` is given.
Read the percentile with the level: a score of 92 can still mean FIIs hold only ~24% of
their index-futures contracts long, if the past year was even more short.

## Known limitations

- A series break (unexplained gap, rejected event, large demerger) starts a fresh
  history. The stock then fails the universe's trading-coverage test until 95% of a
  126-session window has accrued (about six months) and is MA-ineligible for 200
  sessions; it drops out of the breadth, VCP and RS universes meanwhile. Breaks are
  counted in `panel_qc.json` and listed in `adjustment_log.csv`.
- Uptrend price floors use the raw (as-traded) close; moving averages and returns use
  adjusted prices.
- End-of-day data only; quotes in the VCP adapter are the last completed session.
- The analyzers' fixed thresholds were calibrated on US data; see `india_calibration.md`.
- Industry labels are current, applied historically; stocks without a label count only
  in the "all" uptrend worksheet.
- Small corporate actions (for example a 1:10 bonus, about -9%) without an NSE record
  would leave an unadjusted step; NSE's record makes this rare.
- Charges in `india_equity_charges.json` were verified on 15 Dec 2026 and change over time.
