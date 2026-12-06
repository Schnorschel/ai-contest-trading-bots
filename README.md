# AI contest trading bots (paper trading only)

Two strategies from the "Four AIs compete to build the best trading strategy" contest
(github.com/Revelio-Trading/ai-trading-contest), paper traded at Alpaca and run by GitHub Actions.
**Paper money only:** the code only talks to `paper-api.alpaca.markets`, refuses keys that do not start
with `PK` and refuses accounts whose number does not start with `PA`.

| Bot                     | Strategy                       | Symbol | Runs (New York time)                                   |
|-------------------------|--------------------------------|--------|--------------------------------------------------------|
| Three moving averages   | Grok's: 50/150/200-day averages | QQQ    | 19:13 evening run, 08:37 morning catch-up              |
| Opening range breakout  | ChatGPT's S&P 500 rules        | SPY    | 09:17 day run (until 12:00 at most), 12:23 safety run  |

Each bot has **its own Alpaca paper account**. They must not share an account with each other or with any other bot.

## The rules

**Three moving averages** (`three_moving_averages.py`, same rule as the contest's `strategies/grok.py`):
after each trading day, count how many of the 50-, 150- and 200-day simple moving averages of the close the
day's close is above. Hold that many thirds of the account in QQQ from the next open: whole shares, rounded
down, never more than 100% invested, never short, no stop loss. The evening run sends a market-on-open order
for the difference only. Alpaca rejects market-on-open orders sent between 9:28 and 19:00, so the run is at 19:13.
The 08:37 run only acts if there is no decision yet for that day's open. Daily bars: Alpaca's full-market bars
(free once 15 minutes old), IEX only if those are refused.

**Opening range breakout** (`opening_range_breakout.py`, same rules as the contest's ChatGPT strategy, S&P part
only, size 1.0):

- Opening range: the 5-minute bars from 9:30 to 10:00. Body = 10:00 close minus 9:30 open.
- Trade day only if the body is at least half the range, the range in % of the price is at least the median of
  the previous 20 days, and the range is at least 0.12% of the price.
- Entry: the first 5-minute bar that closes outside the range, by 11:00, in the body's direction (buy above,
  sell short below). If the first break goes the other way: no trade. One try a day. Market order right after
  that bar closes.
- Stop loss: the other side of the range (for a short, the high plus 0.006% of the price), held at Alpaca as a
  stop order attached to the entry.
- Exit: 12:00.
- Size: 2.5% of the account lost at the stop, whole shares, capped at **2 times the account** and at the buying
  power.
- Data: Alpaca's free IEX 5-minute bars, for today and for the previous 20 days.

## Backtest check

The rules were checked against the contest judge's backtests (the tests read the data from the author's local
folder, which is not in this repository, so on other machines they skip themselves):

| Check                                                          | Result                                        |
|----------------------------------------------------------------|-----------------------------------------------|
| Three moving averages: thirds held at each open, 2017-2026     | 2,488 opens, 0 differences from the judge     |
| Opening range breakout: trades 2021-2026 (SPY, size 1.0)       | 322 of 322 trades the same (day, side, entry time, stop, exit time, exit reason) |
| Opening range breakout: trades 2017-2026                       | 503 of 503 the same                           |
| Opening range breakout: live loop on a fake clock, 7 trade days and 4 quiet days | same entries, stops and exits as the judge; no order on quiet days |

Backtest results on $10,000 (2021-2026, Alpaca costs): three moving averages +12.9% a year (worst drop 14%);
opening range breakout capped at 2 times the account +5.2% a year (worst drop 8.7%).

## Setup

1. **Two new Alpaca paper accounts** (Alpaca dashboard, paper trading, "open new paper account"), one per bot,
   for example with $10,000 each. In the opening range breakout account, check that **shorting is enabled**.
   Create an API key in each. Paper keys start with `PK`.
2. **Create the GitHub repository** `ai-contest-trading-bots` (public) and push this folder to it.
3. **Add four repository secrets** (Settings, Secrets and variables, Actions, New repository secret):

   | Secret name                         | Value                                               |
   |-------------------------------------|-----------------------------------------------------|
   | `ALPACA_3_MOV_AVGS_API_KEY`         | API key of the three moving averages account        |
   | `ALPACA_3_MOV_AVGS_SECRET_KEY`      | secret key of the three moving averages account     |
   | `ALPACA_OPN_RNG_BRKOUT_API_KEY`     | API key of the opening range breakout account       |
   | `ALPACA_OPN_RNG_BRKOUT_SECRET_KEY`  | secret key of the opening range breakout account    |

4. **First manual runs** (Actions tab, choose the workflow, "Run workflow"):
   - Opening range breakout with `check`: prints the account, whether shorting is on, and the last day's range.
   - Three moving averages with `report`: prints today's signal without ordering.
5. From then on the schedules run by themselves on trading days. The bots skip market holidays and the
   opening range breakout skips days that do not open at 9:30.

GitHub's cron is in UTC, so each time has two cron lines, one for summer time and one for winter time. Both fire;
the one for the other season exits at once. Scheduled runs can start late (the opening range breakout starts
at 09:17 for that reason) or, rarely, be skipped. GitHub turns schedules off after 60 days without activity in
a public repository. The bots' daily log commits count as activity.

## Logs

The workflows commit the logs back to this repository after every run.

`logs/three_moving_averages/decisions.csv`: one row per decision.

| Column                         | Meaning                                                        |
|--------------------------------|----------------------------------------------------------------|
| `run`                          | evening or morning (catch-up)                                  |
| `signal_date`, `open_date`     | the day whose close decided, and the open the order is for     |
| `data_feed`                    | sip (full market) or iex                                       |
| `close`, `sma50/150/200`       | the close and the three moving averages                        |
| `thirds`                       | how many averages the close is above (0 to 3)                  |
| `equity`, `held_shares`, `target_shares` | account value, shares held, shares wanted            |
| `order_side`, `order_qty`, `client_order_id` | the market-on-open order sent                    |
| `status`                       | submitted, no change, refused or error                        |

`logs/three_moving_averages/fills.csv`: each order's fill against the official opening price
(`cost_per_share` > 0 means the fill was worse than the official open).

`logs/opening_range_breakout/days.csv`: every trading day: the range, the body, the range % against the median
of the previous 20 days, whether it was a trade day, the breakout bar and the outcome (traded, no trade, not run).

`logs/opening_range_breakout/trades.csv`: every trade: shares (and the size the rule wanted, and what capped it),
the stop, entry and exit fills and times, the exit reason (stop or 12:00) and the result.

`logs/opening_range_breakout/safety.csv`: anything the 12:23 safety run or a day run's start had to close. It
should stay empty.

## Running locally

```
pip install -r requirements.txt
python tests/test_units.py
python tests/test_backtest_match.py
python tests/test_live_simulation.py
```

With the keys in environment variables, `python three_moving_averages.py --report` and
`python opening_range_breakout.py --check` only read, and `--dry-run` sends no order and writes no log.
