"""Do the bots' rules give the same trades as the contest judge's backtests?

    Three moving averages: the bot's signal on QQQ daily bars, 2017-2026, against the judge's trades of grok.py
    (grok_test/runs/2017-2026/grok/trades.csv): the number of thirds held at every open must be the same.
    Opening range breakout: the bot's functions replayed on the SPY 5-minute bars (chatgpt_test/data_spy), against
    the judge's trades of chatgpt_sp.py at size 1.0 (chatgpt_test/runs/spy_alpaca_1c/size1.0_*): same days, side,
    entry time, stop, exit time and exit reason. Sizing is not compared here: the judge had no leverage cap.

The data stays in the finance folder (it is not put into the public repository), so these tests skip themselves
when it is not there, as on GitHub. Set CONTEST_DIR to the ai-trading-contest folder to run them from elsewhere.

Run:  python tests/test_backtest_match.py      (or: pytest tests)
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import opening_range_breakout as orb  # noqa: E402
import three_moving_averages as tma  # noqa: E402

NY = "America/New_York"
CONTEST = os.environ.get("CONTEST_DIR", os.path.abspath(os.path.join(HERE, "..", "..")))
QQQ = os.path.join(CONTEST, "grok_test", "data", "QQQ_D1.csv")
GROK_TRADES = os.path.join(CONTEST, "grok_test", "runs", "2017-2026", "grok", "trades.csv")
SPY = os.path.join(CONTEST, "chatgpt_test", "data_spy", "US500_M5.csv")
ORB_RUN = os.path.join(CONTEST, "chatgpt_test", "runs", "spy_alpaca_1c", "size1.0_{}", "chatgpt_sp", "trades.csv")
SPY_SPREAD = 0.01           # spread_fixed of SPY in the run's markets.csv: the judge checks short stops at high + 0.01


class Skip(Exception):
    pass


def need(*paths):
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        try:
            import pytest
            pytest.skip(f"backtest data not here: {missing[0]}")
        except ImportError:
            raise Skip(f"backtest data not here: {missing[0]}")


# ---- three moving averages ------------------------------------------------------------------------------------

def thirds_held_by_judge(trades, stamps):
    held = np.zeros(len(stamps), dtype=int)
    for _, tr in trades.iterrows():
        inside = (stamps >= tr["entry_time_utc"]) & (stamps < tr["exit_time_utc"])
        held[inside] = int(tr["tag"])
    return held


def test_three_moving_averages_matches_judge():
    need(QQQ, GROK_TRADES)
    bars = pd.read_csv(QQQ, parse_dates=["time"])
    trades = pd.read_csv(GROK_TRADES, parse_dates=["entry_time_utc", "exit_time_utc"])
    closes = bars["close"].to_numpy(dtype=float)
    stamps = bars["time"].to_numpy()
    # The bot's thirds at each close, held from the next bar's open.
    bot = np.full(len(bars), -1)
    for i in range(tma.WINDOWS[-1] - 1, len(bars) - 1):
        bot[i + 1] = tma.thirds_from_closes(closes[: i + 1])
    first = int(np.searchsorted(stamps, trades["entry_time_utc"].min().to_datetime64()))
    last = len(bars)                  # after the judge's last exit it holds nothing, to the end of the data
    judge = thirds_held_by_judge(trades, stamps)
    window = slice(first, last)
    diff = np.flatnonzero(bot[window] != judge[window])
    changes = int(np.sum(np.diff(bot[window]) != 0))
    print(f"three moving averages: {last - first} daily opens {bars['time'].iloc[first]:%Y-%m-%d} to "
          f"{bars['time'].iloc[last - 1]:%Y-%m-%d}, {changes} changes, {len(trades)} judge trades, "
          f"{len(diff)} days differ")
    assert len(diff) == 0, f"first differing opens: {[str(stamps[first + k])[:10] for k in diff[:5]]}"


def test_three_moving_averages_target_shares_example():
    # On 2026-12-04 QQQ closed 654.41, below all three averages: the bot would hold nothing.
    assert tma.target_shares(0, 10_000, 654.41) == 0
    assert tma.target_shares(3, 10_000, 654.41) == 15
    assert tma.target_shares(1, 10_000, 654.41) == 5


# ---- opening range breakout -----------------------------------------------------------------------------------

def replay_orb(bars, start, end):
    """The bot's rule functions replayed day by day like the judge runs chatgpt_sp.py. Returns a DataFrame of
    trades: date, side, entry_time_utc, stop, exit_time_utc, reason."""
    bars = bars.copy()
    local = bars["time"].dt.tz_localize("UTC").dt.tz_convert(NY)
    bars["day"] = local.dt.date
    bars["utc"] = bars["time"].dt.tz_localize("UTC")
    history, out = [], []
    for day, b in bars.groupby("day", sort=True):
        if pd.Timestamp(day).weekday() >= 5:
            continue
        open_utc = pd.Timestamp(f"{day} 09:30", tz=NY).tz_convert("UTC")
        db = b[["utc", "open", "high", "low", "close"]].rename(columns={"utc": "time"}).reset_index(drop=True)
        rng = orb.opening_range(db, open_utc)
        if rng is None:
            continue
        median = orb.prior_median(history)
        history.append(rng["activity"])
        if not (start <= day <= end) or not orb.is_eligible(rng, median):
            continue
        brk = orb.first_breakout(db, rng)
        if brk is None:
            continue
        plan = orb.plan_trade(rng, brk["close"], 10_000.0, None, leverage_cap=None)
        if plan is None:
            continue
        after = db[db["time"] > brk["time"]].reset_index(drop=True)
        if after.empty:
            continue
        exit_at = open_utc + pd.Timedelta(minutes=orb.EXIT_MINUTES)
        side, stop = plan["side"], plan["stop"]
        reason = exit_time = None
        for k, bar in after.iterrows():
            if k > 0:                                   # at the open of a later bar: time exit, or a gap over the stop
                if bar["time"] >= exit_at:
                    reason, exit_time = "strategy", bar["time"]
                    break
                if (bar["open"] <= stop) if side > 0 else (bar["open"] + SPY_SPREAD >= stop):
                    reason, exit_time = "stop", bar["time"]
                    break
            if (bar["low"] <= stop) if side > 0 else (bar["high"] + SPY_SPREAD >= stop):
                reason, exit_time = "stop", bar["time"]
                break
        out.append({"date": day, "side": "long" if side > 0 else "short", "entry_time_utc": after["time"].iloc[0],
                    "stop": stop, "exit_time_utc": exit_time, "reason": reason})
    return pd.DataFrame(out)


def compare_orb(period):
    path = ORB_RUN.format(period)
    need(SPY, path)
    bars = pd.read_csv(SPY, parse_dates=["time"])
    judge = pd.read_csv(path, parse_dates=["entry_time_utc", "exit_time_utc"])
    judge["entry_time_utc"] = judge["entry_time_utc"].dt.tz_localize("UTC")
    judge["exit_time_utc"] = judge["exit_time_utc"].dt.tz_localize("UTC")
    judge["date"] = judge["entry_time_utc"].dt.tz_convert(NY).dt.date
    first_year, last_year = (int(y) for y in period.split("-"))
    start = pd.Timestamp(f"{first_year}-01-01").date()
    end = bars["time"].iloc[-1].date()
    bot = replay_orb(bars, start, end)
    m = judge.merge(bot, on="date", how="outer", suffixes=("_judge", "_bot"), indicator=True)
    only_judge = m[m["_merge"] == "left_only"]
    only_bot = m[m["_merge"] == "right_only"]
    both = m[m["_merge"] == "both"]
    bad = both[(both["side_judge"] != both["side_bot"])
               | (both["entry_time_utc_judge"] != both["entry_time_utc_bot"])
               | ((both["stop_judge"] - both["stop_bot"]).abs() > 1e-4)
               | (both["exit_time_utc_judge"] != both["exit_time_utc_bot"])
               | (both["reason_judge"] != both["reason_bot"])]
    print(f"opening range breakout {period}: judge {len(judge)} trades, bot {len(bot)}; same day {len(both)}, "
          f"only judge {len(only_judge)}, only bot {len(only_bot)}, same day but different {len(bad)}")
    cols = ["date", "side_judge", "side_bot", "entry_time_utc_judge", "entry_time_utc_bot", "stop_judge",
            "stop_bot", "exit_time_utc_judge", "exit_time_utc_bot", "reason_judge", "reason_bot"]
    for name, rows in (("only judge", only_judge), ("only bot", only_bot), ("different", bad)):
        if len(rows):
            print(f"  {name}:\n{rows[cols].head(10).to_string(index=False)}")
    assert len(only_judge) == 0 and len(only_bot) == 0 and len(bad) == 0


def test_opening_range_breakout_matches_judge_2021_2026():
    compare_orb("2021-2026")


def test_opening_range_breakout_matches_judge_2017_2026():
    compare_orb("2017-2026")


if __name__ == "__main__":
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Skip as e:
                print(f"SKIP {name}: {e}")
            except AssertionError as e:
                failed += 1
                print(f"FAIL {name}: {e}")
    sys.exit(1 if failed else 0)
