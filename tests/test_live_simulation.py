"""The bots' live code, run against a fake Alpaca and a fake clock on historical days.

Opening range breakout: the whole day loop (wait for 10:00, watch each bar, send the order with its stop, wait for
12:00 or the stop) on SPY days from the backtest data, compared with the judge's trade of that day.
Three moving averages: an evening run on a QQQ day, checking the market-on-open order it sends.

Needs the backtest data in the finance folder (see test_backtest_match.py); skips itself otherwise.
Run:  python tests/test_live_simulation.py      (or: pytest tests)
"""
import os
import sys
import tempfile
from datetime import date, datetime, timedelta

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import common  # noqa: E402
import opening_range_breakout as orb  # noqa: E402
import three_moving_averages as tma  # noqa: E402
from test_backtest_match import ORB_RUN, QQQ, SPY, Skip, need  # noqa: E402

NY = common.NY


class Clock:
    def __init__(self, t):
        self.t = t

    def now(self):
        return self.t

    def sleep(self, seconds):
        self.t = self.t + timedelta(seconds=seconds)


class FakeAlpaca:
    """Serves the historical 5-minute bars up to the fake clock and fills orders at the next bar's open."""

    def __init__(self, bars, clock, equity=10_000.0):
        self.bars_all, self.clock, self.equity = bars, clock, equity
        self.account_number = "PA1TEST"
        self.orders_sent, self.parent, self.leg, self.closed = [], None, None, None

    def account(self):
        return {"account_number": "PA1TEST", "equity": str(self.equity), "buying_power": str(2 * self.equity),
                "shorting_enabled": True}

    def calendar(self, start, end):
        days = sorted({d for d in self.bars_all["day"] if start <= d.isoformat() <= end})
        return [{"date": d.isoformat(), "open": "09:30", "close": "16:00"} for d in days]

    def calendar_day(self, day):
        rows = self.calendar(day, day)
        return rows[0] if rows else None

    def bars(self, symbol, timeframe, start, end, feed, adjustment="split"):
        now = pd.Timestamp(self.clock.now()).tz_convert("UTC")
        end = min(pd.Timestamp(end).tz_convert("UTC"), now)
        b = self.bars_all
        b = b[(b["time"] >= pd.Timestamp(start).tz_convert("UTC")) & (b["time"] + pd.Timedelta(minutes=5) <= end)]
        return b[["time", "open", "high", "low", "close", "volume"]].reset_index(drop=True)

    def _bar_at_or_after(self, t):
        b = self.bars_all[self.bars_all["time"] >= t]
        return b.iloc[0]

    def submit_order(self, **o):
        self.orders_sent.append(o)
        now = pd.Timestamp(self.clock.now()).tz_convert("UTC")
        bar = self._bar_at_or_after(now.floor("5min"))
        self.parent = {"id": "p1", "status": "filled", "filled_qty": o["qty"], "filled_avg_price": str(bar["open"]),
                       "filled_at": bar["time"].isoformat(), "side": o["side"], "qty": int(o["qty"])}
        self.leg = {"id": "leg1", "status": "held", "stop": float(o["stop_loss"]["stop_price"]),
                    "from": bar["time"], "side": o["side"]}
        self.parent["legs"] = [dict(self.leg)]
        return {"id": "p1", "status": "accepted"}

    def _update_leg(self):
        if self.leg is None or self.leg["status"] != "held":
            return
        now = pd.Timestamp(self.clock.now()).tz_convert("UTC")
        b = self.bars_all
        b = b[(b["time"] >= self.leg["from"]) & (b["time"] + pd.Timedelta(minutes=5) <= now)]
        for _, bar in b.iterrows():
            long = self.leg["side"] == "buy"
            if (bar["low"] <= self.leg["stop"]) if long else (bar["high"] >= self.leg["stop"]):
                price = min(bar["open"], self.leg["stop"]) if long else max(bar["open"], self.leg["stop"])
                self.leg.update({"status": "filled", "filled_avg_price": str(price),
                                 "filled_at": bar["time"].isoformat()})
                return

    def get_order(self, order_id):
        self._update_leg()
        if order_id == "p1":
            return self.parent
        if order_id == "leg1":
            return dict(self.leg)
        return self.closed

    def orders(self, status="all", **kw):
        self._update_leg()
        if self.leg and self.leg["status"] == "held":
            return [{"id": "leg1", "symbol": "SPY", "client_order_id": "x"}]
        return []

    def cancel_order(self, order_id):
        if self.leg and order_id == "leg1" and self.leg["status"] == "held":
            self.leg["status"] = "canceled"

    def positions(self):
        self._update_leg()
        if self.parent and self.leg["status"] != "filled" and self.closed is None:
            q = self.parent["qty"] * (1 if self.parent["side"] == "buy" else -1)
            return [{"symbol": "SPY", "qty": str(q)}]
        return []

    def close_position(self, symbol):
        now = pd.Timestamp(self.clock.now()).tz_convert("UTC")
        bar = self._bar_at_or_after(now.floor("5min"))
        self.closed = {"id": "c1", "status": "filled", "filled_avg_price": str(bar["open"]),
                       "filled_at": bar["time"].isoformat()}
        return {"id": "c1"}


class Args:
    dry_run = False


def patch_clock(clock):
    orb.now_ny = tma.now_ny = clock.now
    orb.time.sleep = clock.sleep


def load_spy():
    bars = pd.read_csv(SPY, parse_dates=["time"])
    bars["time"] = bars["time"].dt.tz_localize("UTC")
    bars["day"] = bars["time"].dt.tz_convert(NY).dt.date
    return bars


def simulate_orb_day(bars, day, tmp):
    for name in ("DAYS", "TRADES", "SAFETY"):
        setattr(orb, name, os.path.join(tmp, f"{name.lower()}.csv"))
    start = datetime(day.year, day.month, day.day, 9, 17, tzinfo=NY)
    clock = Clock(start)
    real_sleep = orb.time.sleep
    patch_clock(clock)
    try:
        api = FakeAlpaca(bars[bars["day"] >= day - timedelta(days=60)], clock)
        orb.run_day(api, Args(), start, api.calendar_day(day.isoformat()))
    finally:
        orb.time.sleep = real_sleep
    days = pd.read_csv(orb.DAYS)
    trades = pd.read_csv(orb.TRADES) if os.path.exists(orb.TRADES) else pd.DataFrame()
    return days.iloc[-1], (trades.iloc[-1] if len(trades) else None), api


def test_opening_range_breakout_live_loop_on_backtest_days():
    path = ORB_RUN.format("2021-2026")
    try:
        need(SPY, path)
    except Skip:
        raise
    bars = load_spy()
    judge = pd.read_csv(path, parse_dates=["entry_time_utc", "exit_time_utc"])
    judge["date"] = judge["entry_time_utc"].dt.tz_localize("UTC").dt.tz_convert(NY).dt.date
    stops = judge[judge["reason"] == "stop"].head(3)
    timed = judge[(judge["reason"] == "strategy") & (judge["side"] == "short")].head(2)
    longs = judge[(judge["reason"] == "strategy") & (judge["side"] == "long")].head(2)
    traded_days = set(judge["date"])
    sample = pd.concat([stops, timed, longs])
    with tempfile.TemporaryDirectory() as tmp:
        for _, j in sample.iterrows():
            row, trade, api = simulate_orb_day(bars, j["date"], tmp)
            assert row["outcome"] == "traded", (j["date"], row["outcome"], row["note"])
            assert trade["side"] == j["side"], j["date"]
            entry_ny = pd.Timestamp(j["entry_time_utc"]).tz_localize("UTC").tz_convert(NY).strftime("%H:%M:%S")
            assert trade["entry_time_ny"] == entry_ny, (j["date"], trade["entry_time_ny"], entry_ny)
            assert abs(trade["stop"] - orb.stop_price_for_order(1 if j["side"] == "long" else -1, j["stop"])) < 1e-9
            want = "stop" if j["reason"] == "stop" else "12:00"
            assert trade["exit_reason"] == want, (j["date"], trade["exit_reason"], want)
            print(f"  {j['date']} {j['side']:5} entry {trade['entry_time_ny']} at {trade['entry_fill']}, "
                  f"stop {trade['stop']}, exit {trade['exit_reason']} at {trade['exit_fill']}: "
                  f"{int(trade['shares'])} shares ({trade['capped_by'] if isinstance(trade['capped_by'], str) else 'not capped'})"
                  f", result {trade['result_usd']}")
        # A few days without a judge trade must end without a trade.
        quiet = [d for d in sorted(set(bars["day"])) if d.year == 2021 and d not in traded_days][20:24]
        for d in quiet:
            row, trade, api = simulate_orb_day(bars, d, tmp)
            assert row["outcome"] == "no trade" and not api.orders_sent, (d, row["outcome"], row["note"])
            print(f"  {d} no trade: {row['note']}")


def test_three_moving_averages_evening_run():
    need(QQQ)
    daily = pd.read_csv(QQQ, parse_dates=["time"])
    daily["day"] = (daily["time"] + pd.Timedelta(hours=7)).dt.date        # the contest stamps 17:00 the day before
    day = date(2026, 11, 20)

    class FakeDaily:
        account_number = "PA1TEST"

        def __init__(self):
            self.sent = []

        def account(self):
            return {"account_number": "PA1TEST", "equity": "10000"}

        def positions(self):
            return [{"symbol": "QQQ", "qty": "5"}]

        def orders(self, status="all", **kw):
            return []

        def calendar(self, start, end):
            return [{"date": d.isoformat()} for d in daily["day"] if start <= d.isoformat() <= end] + \
                   [{"date": "2026-11-30"}, {"date": "2026-12-01"}]

        def bars(self, symbol, timeframe, start, end, feed, adjustment="split"):
            b = daily[daily["day"] <= day].copy()
            b["time"] = pd.to_datetime(b["day"]).dt.tz_localize(NY).dt.tz_convert("UTC")
            return b[["time", "open", "high", "low", "close", "volume"]]

        def submit_order(self, **o):
            self.sent.append(o)
            return {"status": "accepted"}

        def order_by_client_id(self, cid):
            return None

    fake = FakeDaily()
    clock = Clock(datetime(2026, 11, 20, 19, 13, tzinfo=NY))
    patch_clock(clock)
    with tempfile.TemporaryDirectory() as tmp:
        tma.DECISIONS, tma.FILLS = os.path.join(tmp, "d.csv"), os.path.join(tmp, "f.csv")
        tma.AlpacaPaper = lambda *a: fake
        assert tma.main([]) == 0
        closes = daily[daily["day"] <= day]["close"].to_numpy()
        thirds = tma.thirds_from_closes(closes)
        target = tma.target_shares(thirds, 10_000, closes[-1])
        d = pd.read_csv(tma.DECISIONS).iloc[-1]
        print(f"  {day}: close {closes[-1]}, above {thirds} of 3, target {target}, held 5 -> {d['status']} "
              f"{d['order_side']} {d['order_qty']}")
        if target == 5:
            assert not fake.sent and d["status"] == "no change"
        else:
            o = fake.sent[0]
            assert o["time_in_force"] == "opg" and o["symbol"] == "QQQ"
            assert int(o["qty"]) == abs(target - 5) and o["side"] == ("buy" if target > 5 else "sell")
            assert d["open_date"] == "2026-11-23"
        # A second run for the same open does nothing.
        n = len(fake.sent)
        assert tma.main([]) == 0 and len(fake.sent) == n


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
                print(f"FAIL {name}: {e!r}")
    sys.exit(1 if failed else 0)
