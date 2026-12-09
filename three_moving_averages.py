"""Three moving averages bot (Grok's strategy from the AI trading contest), on QQQ, in an Alpaca paper account.

The rule (the same as strategies/grok.py in the contest, size 1.0):
    After each trading day, count how many of the 50-, 150- and 200-day simple moving averages of the closing
    price the day's close is above (0 to 3). Hold that many thirds of the account in QQQ, from the next open.
    Only buys and sells QQQ; never short, never more than 100% invested, no stop loss.

How it trades:
    Evening run (19:13 New York time, trading days): reads the daily bars, works out the target number of whole
    shares = floor(thirds / 3 x account value / close) and sends a market-on-open order for the difference to
    what the account holds. Alpaca rejects market-on-open orders sent between 9:28 and 19:00, which is why the
    run is after 19:00.
    Morning run (08:37 New York time): a catch-up. It only acts when there is no decision yet for today's open,
    for example when GitHub skipped the evening run.

Logs (committed back to the repository by the workflow):
    logs/three_moving_averages/decisions.csv - one row per decision
    logs/three_moving_averages/fills.csv     - how each order was filled, against the official opening price

Run:  python three_moving_averages.py [--dry-run] [--report]
    --dry-run  works everything out and prints it, but sends no order and writes no log
    --report   prints the signal for the last complete day and exits (any time of day)
"""
import argparse
import math
import os
import sys
from datetime import date, timedelta

import numpy as np
import pandas as pd

from alpaca_paper import AlpacaError, AlpacaPaper
from common import LOGS, NY, append_csv, cron_matches_season, now_ny, read_csv, say

SYMBOL = "QQQ"
WINDOWS = (50, 150, 200)
PREFIX = "3ma"
KEY_ENV, SECRET_ENV = "ALPACA_3_MOV_AVGS_API_KEY", "ALPACA_3_MOV_AVGS_SECRET_KEY"
# The cron lines of .github/workflows/three_moving_averages.yml and the New York season each one is for.
CRON_ZONES = {
    "13 23 * * 1-5": "EDT",   # 19:13 EDT evening run
    "13 0 * * 2-6": "EST",    # 19:13 EST evening run (00:13 UTC is already the next day)
    "37 12 * * 1-5": "EDT",   # 08:37 EDT morning catch-up
    "37 13 * * 1-5": "EST",   # 08:37 EST morning catch-up
}
LOG_DIR = os.path.join(LOGS, "three_moving_averages")
DECISIONS = os.path.join(LOG_DIR, "decisions.csv")
FILLS = os.path.join(LOG_DIR, "fills.csv")
DECISION_FIELDS = ["run_time_ny", "run", "signal_date", "open_date", "data_feed", "close", "sma50", "sma150",
                   "sma200", "thirds", "equity", "held_shares", "target_shares", "order_side", "order_qty",
                   "client_order_id", "status", "note"]
FILL_FIELDS = ["open_date", "client_order_id", "side", "qty", "filled_qty", "fill_price", "official_open",
               "cost_per_share", "cost_usd", "order_status", "checked_ny"]


# ---- the rule (pure functions, tested against the contest's backtest) ---------------------------------------

def thirds_from_closes(closes):
    """How many of the three moving averages the last close is above: 0, 1, 2 or 3 (grok.py's 'slices')."""
    closes = np.asarray(closes, dtype=float)
    if len(closes) < max(WINDOWS):
        raise ValueError(f"need {max(WINDOWS)} closes, got {len(closes)}")
    price = closes[-1]
    return sum(1 for w in WINDOWS if price > closes[-w:].mean())


def target_shares(thirds, equity, close):
    """Whole shares worth thirds/3 of the account at the close, rounded down."""
    if thirds <= 0 or equity <= 0 or close <= 0:
        return 0
    return int(math.floor(thirds / len(WINDOWS) * equity / close + 1e-9))


def average_names(windows):
    """(50, 200) -> '50- and 200-day averages'; (150,) -> '150-day average'."""
    w = [str(x) for x in windows]
    if len(w) == 1:
        return f"{w[0]}-day average"
    return "-, ".join(w[:-1]) + f"- and {w[-1]}-day averages"


def decision_note(close, smas, thirds, target, held, side, qty):
    """Why the run did what it did, in words, for the note column of decisions.csv."""
    above = [w for w in WINDOWS if close > smas[w]]
    below = [w for w in WINDOWS if w not in above]
    if not below:
        where = "above all three averages"
    elif not above:
        where = "below all three averages"
    else:
        where = f"above the {average_names(above)} but below the {average_names(below)}"
    values = ", ".join(f"{w}-day {smas[w]:.2f}" for w in WINDOWS)
    result = "no order" if qty == 0 else f"{side} {qty} placed"
    return (f"{result}: {SYMBOL} closed at {close:.2f}, {where} ({values}), so the target is {thirds} of 3 thirds"
            f" = {target} shares; the account holds {held}")


def which_run(t):
    """'evening' after 19:00, 'morning' from 06:00 to 09:27, otherwise None (no order can be sent)."""
    hm = (t.hour, t.minute)
    if hm >= (19, 0):
        return "evening"
    if (6, 0) <= hm < (9, 28):
        return "morning"
    return None


# ---- Alpaca ---------------------------------------------------------------------------------------------------

def daily_bars(api, end_day):
    """Daily bars of QQQ up to end_day (inclusive). Full-market (SIP) bars first: the free plan allows them once
    they are 15 minutes old. IEX bars only if SIP is refused."""
    start = pd.Timestamp(end_day - timedelta(days=420), tz=NY)
    end = min(pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=16),
              pd.Timestamp(end_day + timedelta(days=1), tz=NY))
    for feed in ("sip", "iex"):
        try:
            df = api.bars(SYMBOL, "1Day", start, end, feed)
        except AlpacaError as e:
            say(f"{feed} daily bars refused ({e.status}); trying the next source")
            continue
        df["day"] = df["time"].dt.tz_convert(NY).dt.date
        return df[df["day"] <= end_day].reset_index(drop=True), feed
    raise RuntimeError("no daily bars from Alpaca (SIP and IEX both refused)")


def trading_days(api, start, end):
    return [date.fromisoformat(r["date"]) for r in api.calendar(start.isoformat(), end.isoformat())]


def check_account(api):
    """Only QQQ may be in this account: anything else means the keys belong to another account or bot."""
    acct = api.account()
    if acct.get("trading_blocked") or acct.get("account_blocked"):
        raise RuntimeError("the account is blocked")
    positions = api.positions()
    others = [p["symbol"] for p in positions if p["symbol"] != SYMBOL]
    if others:
        raise RuntimeError(f"the account holds {others}; this bot's account may only hold {SYMBOL}")
    held = 0.0
    for p in positions:
        if p["symbol"] == SYMBOL:
            held = float(p["qty"])
    if held < 0:
        raise RuntimeError(f"the account is short {SYMBOL}; this bot never shorts")
    open_orders = api.orders(status="open")
    strangers = [o.get("client_order_id") for o in open_orders
                 if not str(o.get("client_order_id", "")).startswith(PREFIX + "-")]
    if strangers:
        raise RuntimeError(f"open orders that this bot did not send: {strangers}")
    return acct, held, open_orders


def decision_exists(open_day):
    return any(r["open_date"] == open_day.isoformat() and r["status"] in ("submitted", "no change")
               for r in read_csv(DECISIONS))


def record_fills(api, bars):
    """Adds a fills.csv row for every submitted order whose open has passed and that is not in fills.csv yet."""
    done = {r["client_order_id"] for r in read_csv(FILLS)}
    opens = {d.isoformat(): o for d, o in zip(bars["day"], bars["open"])}
    for r in read_csv(DECISIONS):
        cid = r["client_order_id"]
        if r["status"] != "submitted" or not cid or cid in done or r["open_date"] not in opens:
            continue
        o = api.order_by_client_id(cid)
        if o is None:
            continue
        status = o.get("status")
        if status not in ("filled", "canceled", "expired", "rejected", "done_for_day"):
            continue
        qty = float(o.get("filled_qty") or 0)
        price = float(o["filled_avg_price"]) if o.get("filled_avg_price") else None
        official = float(opens[r["open_date"]])
        side = o.get("side")
        cost = None if price is None else (price - official if side == "buy" else official - price)
        append_csv(FILLS, {"open_date": r["open_date"], "client_order_id": cid, "side": side, "qty": o.get("qty"),
                           "filled_qty": qty, "fill_price": price if price is not None else "",
                           "official_open": official, "cost_per_share": "" if cost is None else round(cost, 4),
                           "cost_usd": "" if cost is None else round(cost * qty, 2), "order_status": status,
                           "checked_ny": now_ny()}, FILL_FIELDS)
        say(f"fill recorded: {cid} {status} {qty:g} at {price} (official open {official})")


# ---- one run --------------------------------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args(argv)

    t = now_ny()
    ok, why = cron_matches_season(os.environ.get("CRON", ""), CRON_ZONES, t)
    say(f"three moving averages bot, {t:%Y-%m-%d %H:%M %Z}; {why}")
    if not ok:
        say("not this season's run: nothing to do")
        return 0

    api = AlpacaPaper(KEY_ENV, SECRET_ENV)
    acct, held, open_orders = check_account(api)
    equity = float(acct["equity"])
    say(f"paper account {api.account_number}: equity ${equity:,.2f}, holds {held:g} {SYMBOL}")

    today = t.date()
    days = trading_days(api, today - timedelta(days=15), today + timedelta(days=15))
    run = None if args.report else which_run(t)
    if run == "evening" and today in days:
        signal_day = today
        open_day = min(d for d in days if d > today)
    elif run == "morning" and today in days:
        signal_day = max(d for d in days if d < today)
        open_day = today
    else:
        run = "report"
        signal_day = max(d for d in days if d < today or (d == today and t.hour >= 17))
        open_day = min(d for d in days if d > signal_day)

    bars, feed = daily_bars(api, signal_day)
    if not args.dry_run and run != "report":
        record_fills(api, bars)

    if bars.empty or bars["day"].iloc[-1] != signal_day:
        last = None if bars.empty else bars["day"].iloc[-1]
        msg = f"the daily bar of {signal_day} is missing (last bar: {last}); no decision"
        say(msg)
        if run != "report" and not args.dry_run:
            append_csv(DECISIONS, {"run_time_ny": t, "run": run, "signal_date": signal_day, "open_date": open_day,
                                   "data_feed": feed, "status": "error", "note": msg}, DECISION_FIELDS)
        return 1

    closes = bars["close"].to_numpy(dtype=float)
    close = closes[-1]
    smas = {w: closes[-w:].mean() for w in WINDOWS}
    thirds = thirds_from_closes(closes)
    target = target_shares(thirds, equity, close)
    held_whole = int(math.floor(held + 1e-9))
    diff = target - held_whole
    side = "buy" if diff > 0 else "sell" if diff < 0 else ""
    qty = abs(diff)
    say(f"{signal_day} close {close:.2f}; 50-day {smas[50]:.2f}, 150-day {smas[150]:.2f}, 200-day {smas[200]:.2f}"
        f" -> above {thirds} of 3 -> target {target} shares for the open of {open_day} ({feed} bars)")

    row = {"run_time_ny": t, "run": run, "signal_date": signal_day, "open_date": open_day, "data_feed": feed,
           "close": close, "sma50": round(smas[50], 4), "sma150": round(smas[150], 4),
           "sma200": round(smas[200], 4), "thirds": thirds, "equity": equity, "held_shares": held,
           "target_shares": target, "order_side": side, "order_qty": qty,
           "note": decision_note(close, smas, thirds, target, held_whole, side, qty)}

    if run == "report":
        say("report only (outside the order windows or --report): no order")
        return 0
    if decision_exists(open_day) or any(str(o.get("client_order_id", "")).startswith(f"{PREFIX}-{open_day}")
                                        for o in open_orders):
        say(f"a decision for the open of {open_day} already exists: nothing to do")
        return 0
    if qty == 0:
        say("the account already holds the target: no order")
        if not args.dry_run:
            append_csv(DECISIONS, {**row, "status": "no change"}, DECISION_FIELDS)
        return 0

    cid = f"{PREFIX}-{open_day}-{side}-{qty}"
    if args.dry_run:
        say(f"dry run: would send {side} {qty} {SYMBOL} market-on-open, id {cid}")
        return 0
    try:
        order = api.submit_order(symbol=SYMBOL, qty=str(qty), side=side, type="market", time_in_force="opg",
                                 client_order_id=cid)
        say(f"sent {side} {qty} {SYMBOL} market-on-open for {open_day}: status {order.get('status')}")
        append_csv(DECISIONS, {**row, "client_order_id": cid, "status": "submitted"}, DECISION_FIELDS)
    except AlpacaError as e:
        say(f"order refused: {e}")
        note = row["note"].replace(" placed:", " not placed:", 1) + f"; Alpaca refused the order: {str(e)[:200]}"
        append_csv(DECISIONS, {**row, "client_order_id": cid, "status": "refused", "note": note},
                   DECISION_FIELDS)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
