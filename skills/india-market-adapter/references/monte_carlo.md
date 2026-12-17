# Monte Carlo checks for the NSE swing rules and option practice

Two scripts, both analysis only. `monte_carlo.py` resamples the walk-forward output of
`swing_brain.py`; `option_mc.py` simulates an index-option position held to expiry.
Neither selects or tunes rules, so neither adds look-ahead to the history.

## Why resample

The walk-forward test (`self_evolving_brain.md`) is one path through 2021-2026. A
different order of the same months or trades could have produced a deeper drawdown or
a longer losing streak. Resampling shows the range of outcomes the same rules are
consistent with, which is what position size, the paper-trading verdict and the
yearly loss limit should be judged against.

## Methods (`monte_carlo.py`)

All resampling uses the stationary block bootstrap (Politis and Romano, 1994): blocks of
geometric length, mean 20 sessions for daily returns and 5 trades for trade sequences,
wrapping around the sample. Blocks keep short-range clustering (bad weeks follow bad
weeks); the i.i.d. bootstrap would understate drawdowns.

1. **Path risk.** Daily returns of three curves on the same sessions: the brain at equal
   size (the rules paper trading follows), the static default rules and NIFTY 50. One set
   of blocks is drawn for all three, so their correlation is kept and "behind NIFTY" is a
   paired comparison. Horizons: one year (252 sessions) and the full period.
2. **Losing streaks.** R multiples of the trades the equal-size brain portfolio took, in
   exit order; one year is the historical number of trades per year.
3. **Risk per trade.** The brain portfolio is re-run on history at 0.25, 0.5, 0.75, 1, 1.5
   and 2% risk per trade with every limit kept (8 positions, 25% per position, cash, 20%
   yearly loss), then resampled as in 1. Self-check: the 1% re-run must reproduce the
   walk-forward equal-size CAGR, or the script exits 1.
4. **Paper band.** Cumulative R after 1-60 trades under the trade bootstrap of 2.
   `india_paper_review.py` reports the paper ledger's percentile in this band; after 30
   trades a percentile below 5 is reported as below history (as is a 95% range of mean R
   that lies wholly below the history's range).
5. **Random-entry test.** Every closed out-of-sample signal is paired with 200 random
   stocks from that day's liquid top-500 universe, each entered at its next open with
   the signal's stop distance (percent), exit rule, charges and slippage. Only the
   choice of stock differs. 10,000 random signal sets (one random counterpart per signal)
   give the null distribution of the mean R; the one-sided p-value is the share at or
   above the signals' mean R. Signals cluster on the same days and stocks, so the p-value
   is approximate; the size of the gap matters more than its last digit. The random
   stocks need not be in an uptrend or breaking out, so the edge measures the whole
   signal (trend template, relative strength, breakout) against a random liquid stock.

## Results (data to 16 Dec 2026; 10,000 simulations, seed 7)

| | Brain, equal size (paper rules) | Static default | NIFTY 50 |
|---|---|---|---|
| History CAGR / max drawdown | 11.93% / -25.1% | 19.23% / -37.7% | 10.69% / -17.2% |
| 1-year return, median (5-95%) | 11.6% (-12.7 to 44.7%) | 18.7% (-19.6 to 81.5%) | 10.9% (-10.6 to 37.9%) |
| Chance of a losing year | 24% | 24% | 22% |
| Full-period max drawdown, median (5% worst) | -21.9% (-37.3%) | -31.6% (-50.7%) | -19.9% (-32.6%) |
| Chance of a 30% drawdown over the period | 16% | 57% | 8% |
| Chance of trailing NIFTY 50 over a year | 48% | 38% | - |

- **Losing streaks.** About 52 trades a year. The longest losing streak in a year is
  typically 9 (5-95%: 5 to 16); 41% of simulated years contain 10 or more losses in a row.
  History had a streak of 16 and a 23R fall. At 1% risk, a 10-loss streak costs about 9%
  (average loss -0.92R).
- **Risk per trade.** Historical CAGR rises from 3.5% at 0.25% risk to 11.9% at 1% and
  24.1% at 2%, while the historical drawdown grows from -7% to -25% and -28%. Above 1% the
  25%-per-position cap and cash bind, so higher risk mostly means fewer, larger positions.
  The chance of a 30% drawdown is 0% at 0.5%, 16% at 1% and 18-23% at 1.5-2%. The 2% line
  looks best on the one historical path, but that is not evidence it would stay best; paper
  trading stays at 1% unless the user decides otherwise.
- **Paper band.** After 30 trades the median total is +7.1R, 5-95% -12.8R to +31.7R, and
  30% of simulated histories are below zero. A negative start is therefore expected about
  one time in three and is not by itself evidence against the rules.
- **Random-entry test.** Brain signals averaged +0.188R against +0.054R for random stocks
  with the same day, stop distance and exit (edge +0.134R; no random set out of 10,000
  reached the signals, p <= 0.0001; 3,183 signals). Static signals: +0.258R against
  +0.092R (edge +0.166R, p <= 0.0001; 2,518 signals). No signal lacked random
  counterparts. The signals pick better stocks than chance, beyond what the exit rules
  and the 2021-2026 market drift give.

## Options (`option_mc.py`)

Prices are NSE settlement prices from the F&O bhavcopy (UDiFF). Implied volatility and
delta come from Black-76 on the same-expiry future. The index level at expiry is drawn
three ways: every overlapping h-session change since 2018 (historical); the same changes
rescaled to today's 20-session realized volatility (filtered historical simulation, the
ratio clipped to 0.5-2 because 20-session volatilities are noisy); and
a lognormal at the at-the-money implied volatility (the market's own pricing). Charges
follow `india_fo_charges.json`, including STT on the intrinsic value of long legs that
finish in the money and brokerage on every leg at expiry. Sessions to expiry are weekdays
less NSE's fixed national holidays (26 Jan, 1 May, 15 Aug, 2 Oct, 25 Dec); festival
holidays are added with `--holidays`. The 90% range of the historical expectation uses a
stationary bootstrap over the window series with mean block 3 x h, for the overlap of
windows and for volatility clustering.

Checks: Black-76 put-call parity and implied-volatility round trips are unit-tested; the
implied model's Monte Carlo mean matched the analytic Black-76 value of the position
within simulation error (-Rs 290 to -295 over three seeds of two million draws, vs -Rs 294).

Example (BANKNIFTY 29 Dec 2026 expiry, prices of 16 Dec, 15-delta short strikes, 500-point
wings, 1 lot of 30): credit 106.6 points, max profit Rs 3,198 and max loss Rs 11,802 before
charges, about Rs 210 of charges, breakevens 61,193 and 65,807; 8 sessions to expiry
(Christmas excluded).

| Model | P(profit) | P(max loss) | Expected P&L |
|---|---|---|---|
| Historical changes | 76% | 19% | -Rs 390 (90% range -1,060 to +223) |
| Scaled to today's realized volatility (22.4%; 22% of windows clipped) | 62% | 30% | -Rs 2,282 (-2,703 to -1,825) |
| Implied volatility (17.1%) | 74% | 19% | -Rs 507 |

A 62-76% chance of profit comes with an expectation at or below zero: frequent small
gains, rarer losses almost four times larger. On 2018-2026 history the expectation is
indistinguishable from zero after charges; at today's realized volatility, which is above
the implied volatility, the condor sold volatility below what the index was delivering.

## Limits

- Resampled daily paths do not re-apply the 20% yearly loss limit, so their drawdowns are
  if anything too deep.
- Block bootstraps cannot create market conditions absent from the sample (2021-2026 for
  the swing rules, 2018-2026 for options).
- Trade-sequence studies ignore overlap between positions; the daily-path studies include it.
- Option results ignore early exits, adjustments, margin, slippage beyond settlement prices
  and exchange holidays inside the holding period.

## Risk-adjusted scorecard (`strategy_scorecard.py`)

Added 18 Dec 2026 after a Dhan "AI and Algos" video ("Is your trading strategy actually
profitable?"): judge a strategy by return per unit of risk, not by return alone. The
video's subscription-algo platform part is not used; only the evaluation method is.

- Sharpe ratio on returns above a 6.5% fixed-deposit rate; Sortino ratio on the same excess
  return over downside deviation only (fast gains are not penalised). Rule of thumb quoted
  in the video: Sortino below 1 weak, 1-2 good, above 2 excellent.
- Calmar ratio, longest time under water (peak to new peak), current drawdown, and the trade
  figures the video lists (trades per month, win rate, average win and loss, payoff ratio).
- Six years give an uncertain ratio, so each comes with a 90% stationary-bootstrap range, and
  a strategy is called better than NIFTY 50 only when its Sortino ratio is higher in at least
  90% of jointly resampled histories.

Result (data to 17 Dec 2026): after the 6.5% risk-free rate every curve reads "weak" -
Sortino 0.59 for the equal-size brain (90% range -0.35 to 1.63), 0.91 for the static rules
and 0.50 for NIFTY 50. The brain beat NIFTY's Sortino in 56% of resamples and the static
rules in 74%, so neither is shown to be better than NIFTY 50 on a risk-adjusted basis. The
trades themselves have a positive expectancy (+0.27R and +0.38R) with 34-38% win rates and
payoff ratios of 2.4-3.2; the weakness is the long time under water (687 and 811 days).
