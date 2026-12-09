"""Opening range breakout bot (ChatGPT's S&P 500 rules from the AI trading contest), on SPY, in an Alpaca paper account.

The rules (the same as chatgpt_test/chatgpt_sp.py, size 1.0), on 5-minute bars, New York time:
    Opening range: the six 5-minute bars from 9:30 to 10:00. High, low, and the body = 10:00 close - 9:30 open.
    Trade only when all of these hold:
        - the body is at least half the range (high - low)
        - the range as a % of the price is at least the median of the previous 20 days' opening ranges
        - the range is at least 20 x 0.006% of the price (the contest's spread filter)
    Entry: the first 5-minute bar that closes outside the range, closing by 11:00. It must break in the body's
           direction: above the range after an up body (buy), below after a down body (sell short). If the first
           break goes the other way, there is no trade that day. One try a day.
           The order is a market order sent right after that bar closes (the backtest fills at the next open).
    Stop loss: the other side of the range (for a short, the high + 0.006% of the price). It sits at Alpaca as a
           stop order attached to the entry, so it works even if this script stops.
    Exit: at 12:00, if the stop was not hit.
    Size: the planned loss at the stop is 2.5% of the account, in whole shares, but never more than 2 x the account
          (LEVERAGE_CAP, the user's choice) and never more than Alpaca's buying power.

Data: Alpaca's free IEX 5-minute bars, for today and for the previous 20 days' ranges (like with like).

Logs (committed back to the repository by the workflow):
    logs/opening_range_breakout/days.csv   - every trading day: the range, the filters and what the bot did
    logs/opening_range_breakout/trades.csv - every trade: entry and exit fills and the result
    logs/opening_range_breakout/safety.csv - what the 12:23 safety run had to close (should stay empty)

Run:  python opening_range_breakout.py [--dry-run] [--safety] [--check]
    --dry-run  watches the day and prints what it would do, but sends no order and writes no log
    --safety   the 12:23 safety run: closes any SPY position and cancels this bot's open orders
    --check    prints the account, the market calendar and the last complete day's range, then exits
"""
import argparse
import math
import os
import sys
import time
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from alpaca_paper import AlpacaError, AlpacaPaper
from common import LOGS, NY, append_csv, cron_matches_season, now_ny, read_csv, say

SYMBOL = "SPY"
PREFIX = "orb"
FEED = "iex"
KEY_ENV, SECRET_ENV = "ALPACA_OPN_RNG_BRKOUT_API_KEY", "ALPACA_OPN_RNG_BRKOUT_SECRET_KEY"

RANGE_MINUTES, ENTRY_END, EXIT_MINUTES = 30, 90, 150      # minutes after the 9:30 open
RISK_PCT, MAX_SIZE_PCT = 2.5, 1000.0                       # chatgpt_sp.py at SIZE_TIMES = 1.0
MIN_SPREADS, SPREAD_FRACTION = 20.0, 0.00006               # the contest's spread filter and short-stop offset
ACTIVITY_DAYS = 20
LEVERAGE_CAP = 2.0                                         # the user's choice: at most 2 x the account
BAR_WAIT_SECONDS = 8                                       # wait after a bar ends before asking for it

CRON_ZONES = {
    "17 13 * * 1-5": "EDT",   # 09:17 EDT day run
    "17 14 * * 1-5": "EST",   # 09:17 EST day run
    "23 16 * * 1-5": "EDT",   # 12:23 EDT safety run
    "23 17 * * 1-5": "EST",   # 12:23 EST safety run
}
LOG_DIR = os.path.join(LOGS, "opening_range_breakout")
DAYS = os.path.join(LOG_DIR, "days.csv")
TRADES = os.path.join(LOG_DIR, "trades.csv")
SAFETY = os.path.join(LOG_DIR, "safety.csv")
DAY_FIELDS = ["date", "run_start_ny", "data_feed", "range_high", "range_low", "range_close", "body", "range_pct",
              "median_pct_prev20", "history_days", "eligible", "breakout_bar_ny", "breakout_close", "side",
              "outcome", "note"]
TRADE_FIELDS = ["date", "side", "shares", "breakout_close", "stop", "size_pct_wanted", "shares_wanted",
                "capped_by", "equity_before", "entry_order_id", "entry_time_ny", "entry_fill", "exit_reason",
                "exit_time_ny", "exit_fill", "result_usd", "result_pct_of_equity"]
SAFETY_FIELDS = ["date", "time_ny", "closed_shares", "fill", "cancelled_orders", "note"]


# ---- the rules (pure functions, tested against the contest's backtest) --------------------------------------

def opening_range(day_bars, open_utc):
    """The opening range from the six 5-minute bars starting at open_utc (bar start times, UTC).
    day_bars: DataFrame with time (UTC bar start), open, high, low, close. Returns a dict, or None if a bar is
    missing or broken (then there is no range that day, as in chatgpt_sp.py)."""
    n = RANGE_MINUTES // 5
    expected = [open_utc + pd.Timedelta(minutes=5 * k) for k in range(n)]
    b = day_bars[day_bars["time"].isin(expected)].sort_values("time")
    if len(b) != n or list(b["time"]) != expected:
        return None
    o, h, l, c = (b[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
    for v in (o, h, l, c):
        if not np.all(np.isfinite(v)) or np.any(v <= 0):
            return None
    if np.any(h < np.maximum(o, c)) or np.any(l > np.minimum(o, c)) or np.any(h < l):
        return None
    high, low, final_close = float(h.max()), float(l.min()), float(c[-1])
    body = final_close - float(o[0])
    width = high - low
    return {"high": high, "low": low, "close": final_close, "body": body, "width": width,
            "activity": width / final_close, "end_utc": expected[-1] + pd.Timedelta(minutes=5)}


def prior_median(history):
    """The median of the previous 20 days' range % (history: oldest first). None with fewer than 20 days."""
    if len(history) < ACTIVITY_DAYS:
        return None
    return float(np.median(history[-ACTIVITY_DAYS:]))


def is_eligible(rng, median):
    if rng is None:
        return False
    w = rng["width"]
    return bool(w > 0 and w >= MIN_SPREADS * rng["close"] * SPREAD_FRACTION and abs(rng["body"]) >= 0.5 * w
                and median is not None and rng["activity"] >= median)


# ---- notes for days.csv: why the day ended as it did ---------------------------------------------------------

def filter_note(rng, median):
    """Every filter the opening range failed, with its numbers."""
    w, close, body = rng["width"], rng["close"], rng["body"]
    minimum = MIN_SPREADS * close * SPREAD_FRACTION
    failed = []
    if w <= 0:
        failed.append("the range has no width")
    elif w < minimum:
        failed.append(f"the range {w:.2f} is smaller than the minimum of {minimum:.2f} (20 spreads)")
    if abs(body) < 0.5 * w:
        failed.append(f"the body {body:+.2f} is less than half the range {w:.2f} ({0.5 * w:.2f})")
    if median is not None and rng["activity"] < median:
        failed.append(f"the range was {100 * rng['activity']:.3f}% of the price, below the 20-day median of "
                      f"{100 * median:.3f}%")
    return "no trade: " + "; ".join(failed)


def break_words(rng, close):
    """'above the range high 391.69' or 'below the range low 389.77' for a close outside the range."""
    return f"above the range high {rng['high']:.2f}" if close > rng["high"] else         f"below the range low {rng['low']:.2f}"


def body_word(rng):
    return "up" if rng["body"] > 0 else "down"


def against_body_note(rng, bar_ny, close):
    return (f"no trade: the first close outside the range ({bar_ny} bar, {close:.2f}) was "
            f"{break_words(rng, close)}, but the body was {body_word(rng)} ({rng['body']:+.2f})")


def no_break_note(rng):
    return f"no trade: no 5-minute close above {rng['high']:.2f} or below {rng['low']:.2f} by 11:00"


def traded_note(side, shares, bar_ny, close, rng, stop, exit_reason, result):
    return (f"traded {side} {shares} {SYMBOL}: the {bar_ny} bar closed at {close:.2f}, {break_words(rng, close)}, "
            f"after {'an up' if rng['body'] > 0 else 'a down'} body; stop {stop:.2f}; {exit_reason} exit, result {result} USD")


def first_breakout(bars_after, rng):
    """The first bar after the range that closes outside it and closes by 11:00 (bar start <= 10:55).
    bars_after: bars starting at or after the range's end, oldest first. Returns that row, or None.
    Bars after 10:55 are ignored, so a later first break means no trade."""
    last_start = rng["end_utc"] + pd.Timedelta(minutes=ENTRY_END - RANGE_MINUTES - 5)
    b = bars_after[(bars_after["time"] >= rng["end_utc"]) & (bars_after["time"] <= last_start)]
    out = b[(b["close"] > rng["high"]) | (b["close"] < rng["low"])]
    return None if out.empty else out.iloc[0]


def plan_trade(rng, breakout_close, equity, buying_power=None, leverage_cap=LEVERAGE_CAP):
    """Side, stop and whole shares for a breakout. Returns None when the break goes against the body or the stop
    is on the wrong side. Sizing as in chatgpt_sp.py: value = min(1000%, 2.5% x entry / distance) of the account,
    then whole shares, at most leverage_cap x the account and the buying power."""
    price = float(breakout_close)
    side = 1 if price > rng["high"] else -1 if price < rng["low"] else 0
    direction = 1 if rng["body"] > 0 else -1
    if side == 0 or side != direction:
        return None
    sp = price * SPREAD_FRACTION
    expected_entry = price + sp if side > 0 else price
    stop = rng["low"] if side > 0 else rng["high"] + sp
    distance = side * (expected_entry - stop)
    if distance <= 0 or stop <= 0 or equity <= 0:
        return None
    size_pct = min(MAX_SIZE_PCT, RISK_PCT * expected_entry / distance)
    wanted = equity * size_pct / 100.0 / expected_entry
    limits = {"none": wanted}
    if leverage_cap is not None:
        limits["leverage cap"] = leverage_cap * equity / expected_entry
    if buying_power is not None:
        limits["buying power"] = buying_power / expected_entry
    capped_by = min(limits, key=limits.get)
    shares = int(math.floor(limits[capped_by] + 1e-9))
    return {"side": side, "stop": stop, "size_pct": size_pct, "shares_wanted": wanted, "shares": shares,
            "capped_by": "" if capped_by == "none" else capped_by, "expected_entry": expected_entry}


def stop_price_for_order(side, stop):
    """Alpaca wants whole cents. Round away from the position, so the stop is never tighter than the rule's."""
    return math.floor(stop * 100 + 1e-6) / 100 if side > 0 else math.ceil(stop * 100 - 1e-6) / 100


def daily_ranges(bars, days, open_minute=570):
    """Range % (activity) for each of the given days that has a complete opening range, oldest first."""
    out = []
    for d in days:
        open_utc = pd.Timestamp(datetime(d.year, d.month, d.day), tz=NY) + pd.Timedelta(minutes=open_minute)
        open_utc = open_utc.tz_convert("UTC")
        day_bars = bars[(bars["time"] >= open_utc) & (bars["time"] < open_utc + pd.Timedelta(minutes=RANGE_MINUTES))]
        r = opening_range(day_bars, open_utc)
        if r is not None:
            out.append((d, r["activity"]))
    return out


# ---- live helpers ---------------------------------------------------------------------------------------------

def sleep_until(t_ny):
    while True:
        left = (t_ny - now_ny()).total_seconds()
        if left <= 0:
            return
        time.sleep(min(left, 30))


def check_account(api):
    acct = api.account()
    if acct.get("trading_blocked") or acct.get("account_blocked"):
        raise RuntimeError("the account is blocked")
    positions = api.positions()
    others = [p["symbol"] for p in positions if p["symbol"] != SYMBOL]
    if others:
        raise RuntimeError(f"the account holds {others}; this bot's account may only hold {SYMBOL}")
    # The stop leg of an entry has a client order id from Alpaca, so in this account every open SPY order counts
    # as this bot's own; an order in any other symbol does not.
    strangers = [f"{o.get('symbol')} {o.get('client_order_id')}" for o in api.orders(status="open")
                 if o.get("symbol") != SYMBOL]
    if strangers:
        raise RuntimeError(f"open orders that this bot did not send: {strangers}")
    held = sum(float(p["qty"]) for p in positions if p["symbol"] == SYMBOL)
    return acct, held


def cancel_own_orders(api):
    """Cancels every open SPY order (entries and their stop legs) in this bot's account."""
    n = 0
    for o in api.orders(status="open"):
        if o.get("symbol") == SYMBOL:
            api.cancel_order(o["id"])
            n += 1
    return n


def wait_for_fill(api, order_id, seconds=90):
    end = time.time() + seconds
    o = api.get_order(order_id)
    while o.get("status") not in ("filled", "canceled", "expired", "rejected") and time.time() < end:
        time.sleep(2)
        o = api.get_order(order_id)
    return o


def flatten(api, note):
    """Cancels this bot's open orders and closes the SPY position. Returns (shares closed, fill price, n orders)."""
    n = cancel_own_orders(api)
    time.sleep(2)
    held = sum(float(p["qty"]) for p in api.positions() if p["symbol"] == SYMBOL)
    if held == 0:
        return 0.0, None, n
    order = api.close_position(SYMBOL)
    fill = None
    if order:
        o = wait_for_fill(api, order["id"])
        fill = float(o["filled_avg_price"]) if o.get("filled_avg_price") else None
    say(f"{note}: closed {held:g} {SYMBOL} at {fill}")
    return held, fill, n


def today_bars(api, open_utc, until_utc):
    """Today's complete IEX 5-minute bars that start at or after the open and end by until_utc."""
    b = api.bars(SYMBOL, "5Min", open_utc, until_utc, FEED)
    return b[(b["time"] >= open_utc) & (b["time"] + pd.Timedelta(minutes=5) <= until_utc)].reset_index(drop=True)


def wait_for_bar(api, open_utc, bar_start_utc, tries=8):
    """Asks for today's bars until the bar starting at bar_start_utc is there (or gives up after ~1 minute)."""
    until = bar_start_utc + pd.Timedelta(minutes=5)
    for k in range(tries):
        b = today_bars(api, open_utc, until)
        if (b["time"] == bar_start_utc).any():
            return b, True
        time.sleep(8)
    return b, False


# ---- one day --------------------------------------------------------------------------------------------------

def logged_today(today):
    """True when days.csv already has a row for today: a second day run (for example a manual start plus a late
    GitHub schedule) must not run the day again."""
    return any(r.get("date") == today.isoformat() for r in read_csv(DAYS))


def run_day(api, args, t, cal):
    today = t.date()
    day = {"date": today, "run_start_ny": t, "data_feed": FEED}

    def log_day(outcome, note=""):
        say(f"day result: {outcome}. {note}")
        if not args.dry_run:
            append_csv(DAYS, {**day, "outcome": outcome, "note": note}, DAY_FIELDS)

    open_ny = pd.Timestamp(datetime(today.year, today.month, today.day, 9, 30), tz=NY)
    open_utc = open_ny.tz_convert("UTC")
    range_end_ny = open_ny + pd.Timedelta(minutes=RANGE_MINUTES)
    last_signal_ny = open_ny + pd.Timedelta(minutes=ENTRY_END)
    exit_ny = open_ny + pd.Timedelta(minutes=EXIT_MINUTES)

    acct, held = check_account(api)
    if held != 0:
        say(f"the account already holds {held:g} {SYMBOL} at the start: closing it after the open")
        sleep_until(open_ny + pd.Timedelta(seconds=20))
        if not args.dry_run:
            shares, fill, n = flatten(api, "leftover position")
            append_csv(SAFETY, {"date": today, "time_ny": now_ny(), "closed_shares": shares, "fill": fill or "",
                                "cancelled_orders": n, "note": "leftover position at the day run's start"},
                       SAFETY_FIELDS)
    if now_ny() >= last_signal_ny:
        return log_day("not run", "the run started after 11:00, too late to trade")

    # The previous 20 days' ranges (IEX, like today's).
    hist_start = pd.Timestamp(datetime(today.year, today.month, today.day), tz=NY) - pd.Timedelta(days=50)
    hist_bars = api.bars(SYMBOL, "5Min", hist_start, open_utc, FEED)
    past_days = [datetime.strptime(r["date"], "%Y-%m-%d").date()
                 for r in api.calendar(hist_start.date().isoformat(), (today - timedelta(days=1)).isoformat())]
    history = [a for _, a in daily_ranges(hist_bars, past_days)]
    median = prior_median(history)
    day["history_days"] = min(len(history), ACTIVITY_DAYS)
    day["median_pct_prev20"] = "" if median is None else round(100 * median, 4)

    # Today's opening range, once the 9:55 bar is complete.
    sleep_until(range_end_ny + pd.Timedelta(seconds=BAR_WAIT_SECONDS))
    bars, ok = wait_for_bar(api, open_utc, open_utc + pd.Timedelta(minutes=RANGE_MINUTES - 5))
    rng = opening_range(bars, open_utc)
    if rng is None:
        return log_day("no trade", "no complete opening range (an IEX bar is missing)")
    day.update({"range_high": rng["high"], "range_low": rng["low"], "range_close": rng["close"],
                "body": round(rng["body"], 4), "range_pct": round(100 * rng["activity"], 4)})
    eligible = is_eligible(rng, median)
    day["eligible"] = eligible
    say(f"range {rng['low']:.2f}-{rng['high']:.2f}, body {rng['body']:+.2f}, range {100 * rng['activity']:.3f}%"
        f" vs median {day['median_pct_prev20']}% of {day['history_days']} days -> "
        f"{'trade day' if eligible else 'no trade day'}")
    if median is None:
        return log_day("no trade", f"only {len(history)} earlier days with a range; 20 needed")
    if not eligible:
        return log_day("no trade", filter_note(rng, median))

    # Watch each 5-minute bar from 10:00 until the one ending at 11:00.
    bar_end = range_end_ny + pd.Timedelta(minutes=5)
    while bar_end <= last_signal_ny:
        if now_ny() < bar_end + pd.Timedelta(seconds=BAR_WAIT_SECONDS):
            sleep_until(bar_end + pd.Timedelta(seconds=BAR_WAIT_SECONDS))
        newest_start = (bar_end - pd.Timedelta(minutes=5)).tz_convert("UTC")
        bars, ok = wait_for_bar(api, open_utc, newest_start)
        brk = first_breakout(bars, rng)
        if brk is not None:
            brk_ny = brk["time"].tz_convert(NY)
            day.update({"breakout_bar_ny": brk_ny.strftime("%H:%M"), "breakout_close": float(brk["close"])})
            if brk["time"] != newest_start or now_ny() > bar_end + pd.Timedelta(minutes=2):
                return log_day("no trade", "the first break happened before the bot saw it (late start)")
            acct = api.account()
            plan = plan_trade(rng, brk["close"], float(acct["equity"]), float(acct["buying_power"]))
            if plan is None:
                day["side"] = "long" if brk["close"] > rng["high"] else "short"
                return log_day("no trade", against_body_note(rng, day["breakout_bar_ny"], float(brk["close"])))
            day["side"] = "long" if plan["side"] > 0 else "short"
            return enter_and_manage(api, args, day, log_day, plan, brk, float(acct["equity"]), exit_ny, rng)
        if not ok and now_ny() > bar_end + pd.Timedelta(minutes=2):
            say(f"the bar ending {bar_end:%H:%M} did not arrive; carrying on")
        bar_end += pd.Timedelta(minutes=5)
    return log_day("no trade", no_break_note(rng))


def enter_and_manage(api, args, day, log_day, plan, brk, equity, exit_ny, rng):
    today = day["date"]
    side = "buy" if plan["side"] > 0 else "sell"
    stop = stop_price_for_order(plan["side"], plan["stop"])
    trade = {"date": today, "side": day["side"], "shares": plan["shares"], "breakout_close": float(brk["close"]),
             "stop": stop, "size_pct_wanted": round(plan["size_pct"], 2),
             "shares_wanted": round(plan["shares_wanted"], 2), "capped_by": plan["capped_by"],
             "equity_before": equity}
    say(f"{day['side']} breakout at the {day['breakout_bar_ny']} bar, close {float(brk['close']):.2f}: "
        f"{side} {plan['shares']} {SYMBOL}, stop {stop:.2f} (wanted {plan['shares_wanted']:.1f} shares, "
        f"{plan['size_pct']:.0f}% of the account{', capped by ' + plan['capped_by'] if plan['capped_by'] else ''})")
    if plan["shares"] < 1:
        return log_day("no trade", "the size rounds down to 0 shares")
    cid = f"{PREFIX}-{today}-{side}-{plan['shares']}"
    if args.dry_run:
        return log_day("dry run", f"would send {side} {plan['shares']} with stop {stop:.2f}, id {cid}")
    try:
        order = api.submit_order(symbol=SYMBOL, qty=str(plan["shares"]), side=side, type="market",
                                 time_in_force="day", order_class="oto", stop_loss={"stop_price": f"{stop:.2f}"},
                                 client_order_id=cid)
    except AlpacaError as e:
        return log_day("order refused", str(e)[:200])
    o = wait_for_fill(api, order["id"])
    if o.get("status") != "filled":
        flatten(api, "entry not filled in 90 s")
        return log_day("entry not filled", f"order status {o.get('status')}")
    entry_fill = float(o["filled_avg_price"])
    trade.update({"entry_order_id": cid, "entry_fill": entry_fill,
                  "entry_time_ny": pd.Timestamp(o["filled_at"]).tz_convert(NY).strftime("%H:%M:%S")})
    say(f"filled {o['filled_qty']} at {entry_fill:.2f}; waiting for the stop or 12:00")

    # Wait for 12:00, checking now and then whether the stop has closed the trade.
    stop_leg = (o.get("legs") or [None])[0]
    while now_ny() < exit_ny:
        time.sleep(min(60, max(1, (exit_ny - now_ny()).total_seconds())))
        if stop_leg is not None:
            leg = api.get_order(stop_leg["id"])
            if leg.get("status") == "filled":
                trade.update({"exit_reason": "stop", "exit_fill": float(leg["filled_avg_price"]),
                              "exit_time_ny": pd.Timestamp(leg["filled_at"]).tz_convert(NY).strftime("%H:%M:%S")})
                break
    if not trade.get("exit_reason"):
        shares, fill, _ = flatten(api, "12:00 exit")
        if shares == 0 and stop_leg is not None:       # the stop filled in the last moments
            leg = api.get_order(stop_leg["id"])
            trade.update({"exit_reason": "stop", "exit_fill": float(leg.get("filled_avg_price") or 0) or ""})
        else:
            trade.update({"exit_reason": "12:00", "exit_fill": fill if fill is not None else ""})
        trade["exit_time_ny"] = now_ny().strftime("%H:%M:%S")
    if trade.get("exit_fill") not in ("", None):
        result = plan["side"] * (trade["exit_fill"] - entry_fill) * plan["shares"]
        trade.update({"result_usd": round(result, 2), "result_pct_of_equity": round(100 * result / equity, 3)})
    append_csv(TRADES, trade, TRADE_FIELDS)
    say(f"trade closed: {trade.get('exit_reason')} at {trade.get('exit_fill')}, result {trade.get('result_usd')}")
    return log_day("traded", traded_note(day["side"], plan["shares"], day["breakout_bar_ny"], float(brk["close"]),
                                         rng, stop, trade.get("exit_reason"), trade.get("result_usd")))


def check(api, t):
    acct, held = check_account(api)
    say(f"paper account {api.account_number}: equity ${float(acct['equity']):,.2f}, buying power "
        f"${float(acct['buying_power']):,.2f}, shorting {'on' if acct.get('shorting_enabled') else 'OFF'}, "
        f"holds {held:g} {SYMBOL}")
    today = t.date()
    days = [datetime.strptime(r["date"], "%Y-%m-%d").date()
            for r in api.calendar((today - timedelta(days=50)).isoformat(), today.isoformat())]
    done = [d for d in days if d < today or (d == today and t.hour >= 11)]
    start = pd.Timestamp(datetime(done[0].year, done[0].month, done[0].day), tz=NY)
    bars = api.bars(SYMBOL, "5Min", start, pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=1), FEED)
    ranges = daily_ranges(bars, done)
    d, last = ranges[-1]
    median = prior_median([a for _, a in ranges[:-1]])
    say(f"last complete day {d}: range {100 * last:.3f}% of the price; median of the 20 days before "
        f"{'n/a' if median is None else f'{100 * median:.3f}%'} ({len(ranges) - 1} earlier days with IEX ranges)")
    if not acct.get("shorting_enabled"):
        say("WARNING: shorting is off in this paper account; short breakouts would be refused")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--safety", action="store_true")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)

    t = now_ny()
    ok, why = cron_matches_season(os.environ.get("CRON", ""), CRON_ZONES, t)
    say(f"opening range breakout bot, {t:%Y-%m-%d %H:%M %Z}; {why}")
    if not ok:
        say("not this season's run: nothing to do")
        return 0
    api = AlpacaPaper(KEY_ENV, SECRET_ENV)
    if args.check:
        check(api, t)
        return 0
    cal = api.calendar_day(t.date().isoformat())
    if cal is None:
        say("the market is closed today")
        return 0
    if cal.get("open") != "09:30":
        say(f"the market opens at {cal.get('open')} today, not 9:30: no trade")
        return 0
    if args.safety:
        acct, held = check_account(api)
        if args.dry_run:
            say(f"dry run: holds {held:g} {SYMBOL}; would close it and cancel this bot's orders")
            return 0
        shares, fill, n = flatten(api, "safety run")
        if shares or n:
            append_csv(SAFETY, {"date": t.date(), "time_ny": now_ny(), "closed_shares": shares, "fill": fill or "",
                                "cancelled_orders": n, "note": "safety run"}, SAFETY_FIELDS)
        else:
            say("safety run: nothing open")
        return 0
    if not args.dry_run and logged_today(t.date()):
        say(f"the day run already ran today ({t.date()} is in days.csv): nothing to do")
        return 0
    if (t.hour, t.minute) >= (11, 0):
        say("the day run only starts between 9:00 and 11:00 New York time")
        if not args.dry_run:
            append_csv(DAYS, {"date": t.date(), "run_start_ny": t, "data_feed": FEED, "outcome": "not run",
                              "note": "the run started after 11:00, too late to trade"}, DAY_FIELDS)
        return 0
    if t.hour < 9:
        say("the day run only starts between 9:00 and 11:00 New York time")
        return 0
    run_day(api, args, t, cal)
    return 0


if __name__ == "__main__":
    sys.exit(main())
