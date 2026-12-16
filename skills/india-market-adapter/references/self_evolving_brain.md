# Self-reviewing swing "brain": idea, implementation and results

## Source idea

Dhan video "Build Your Own AI Trading Brain That Learns & Evolves | Dhan MCP"
(youtube.com/watch?v=cITIOgab5mM, Hindi auto-captions read 16 Dec 2026). Its points:

- A trader succeeds through **learning** and **discipline**. Discipline = rules written
  as code; learning = a **feedback loop**: trade a month, review, revise the rules,
  trade the next month.
- Train on history month by month (the video starts January 2020): factors (gap,
  volume, support/resistance, VWAP, range), context (trend vs choppy days), a
  probability for each trade, and a size that grows with that probability; drop
  factors that stop working (volume, gaps) and add ones that do (VWAP, rejection wicks).
- Same constraints as a human hire: fixed capital (Rs 10 lakh in the video), out after
  losing 20% in a year, real brokerage and slippage.
- Specialise the "brain" for one style (option selling, buying, scalping, investing).
  Data come through Dhan MCP; the strategy can then be deployed on Dhan Cloud.

## What was implemented, and what was not

| Video element | Implementation (`swing_brain.py`) |
|---|---|
| Rules as code (discipline) | Fixed family of 108 rule variants: base depth 10/15/20%, breakout volume 1.0/1.5/2.0x, regime filter none/breadth/NIFTY-uptrend, four exits (`swing_trades.EXITS`). |
| Monthly review and revision | At each month start, every variant is scored on trades from the past 24 months that had **closed before the month began**; the best 80% lower confidence bound of mean net R wins (>= 30 trades). |
| "Drop what stops working" | A variant with a falling record loses the review automatically; if no variant has a positive bound, the brain holds **cash** that month. |
| Probability and size | Logistic model on the chosen variant's closed trades -> P(win); risk = 1% x clip(P / average P, 0.5, 1.5). |
| Human constraints | Starting capital, 1% base risk, <= 8 positions, <= 25% per position, cash check, new entries stop after a 20% calendar-year loss; Dhan delivery charges + 10 bp slippage each side. |
| Specialisation | Daily NSE equity swing breakouts (the data this project holds). |

Deliberately not copied:

- **A language model revising the rules on historical months.** A model trained on
  data from after those months knows what happened, so a "learned" historical record
  would contain hindsight. The review here is a deterministic, auditable search over
  rules fixed in advance.
- **Intraday option trades (VWAP, calls/puts).** They need intraday and option history;
  Dhan's Data API plan is inactive and free intraday history is short.
- **Live deployment on Dhan Cloud.** The project is paper only.

## Results (16 Dec 2026 data; out of sample Jan 2021 - Dec 2026; Rs 5 lakh)

| Strategy | CAGR | Sharpe | Max drawdown |
|---|---|---|---|
| Brain, probability sizing | 9.6% | 0.77 | -18.3% |
| Brain, equal sizing | 11.9% | 0.83 | -25.1% |
| Static default rules (base depth 15%, volume 1.5x, no regime filter, trail50) | 19.2% | 0.97 | -37.7% |
| NIFTY 50 (price index) | 10.7% | 0.80 | -17.2% |
| Equal-weight liquid universe (monthly, from rs_leaders_test.py) | 20.0% | 1.07 | -23.9% |

These numbers come from the code after the second review (sizing on the previous
session's equity, one position per symbol, sell-side costs on proceeds); an earlier
draft that showed the brain ahead contained those bugs.

- Trades the portfolio actually took: brain 310 (37.7% winners, mean +0.26R, 95% CI
  +0.05 to +0.50R); static 398 (34.4% winners, mean +0.37R, CI +0.14 to +0.62R). A
  per-trade edge after costs is present in both.
- The probability model does **not** beat a constant out of sample (Brier 0.239 vs
  0.232 for the base rate); paper trading therefore uses base risk.
- **The monthly review does not add return.** The fixed default rules earned more
  (19.2% vs 9.6-11.9% a year) at a larger drawdown (-37.7% vs -18.3 to -25.1%); the
  review mostly picked the deepest-base, low-volume variants, which trade more but
  earn less per trade. Its only measurable benefit is a smaller drawdown.
- Neither version beats an equal-weight holding of the liquid universe on a
  risk-adjusted basis (Sharpe 1.07).
- The brain held cash in 2 of 72 months.

Conclusion: the video's loop is implemented faithfully and tested without hindsight,
and on NSE daily breakouts it does not beat simple fixed rules or a broad equal-weight
holding. Forward paper trading continues so the result can be checked on new data.

## Forward paper trading

`india_paper.py` trades the brain's current-month rules on paper after every session
(same entry, stop and exit code as the history test), journals each trade in
trader-memory-core (`state/india/paper/theses`) and writes
`reports/india/india_paper_<date>.md`. Judge the rules on at least 30 closed paper trades
before any real money.
