"""Unit tests on made-up data: paper-only safety checks, the cron season check, sizing and the 2x cap, and the time
windows. They need no keys and no market data, so they also run on GitHub.

Run:  python tests/test_units.py      (or: pytest tests)
"""
import os
import re
import sys
import tempfile
from datetime import datetime

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import alpaca_paper  # noqa: E402
import opening_range_breakout as orb  # noqa: E402
import three_moving_averages as tma  # noqa: E402
from common import NY, append_csv, cron_matches_season, read_csv  # noqa: E402


def raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc:
        return True
    raise AssertionError(f"{fn.__name__} did not raise {exc.__name__}")


# ---- paper only -----------------------------------------------------------------------------------------------

class FakeResponse:
    def __init__(self, js, status=200):
        self.status_code, self._js, self.text = status, js, "x"

    def json(self):
        return self._js


class FakeSession:
    def __init__(self, account_number):
        self.headers, self.account_number, self.urls = {}, account_number, []

    def request(self, method, url, **kw):
        self.urls.append(url)
        return FakeResponse({"account_number": self.account_number})


def with_keys(key, secret="s"):
    os.environ["TEST_KEY"], os.environ["TEST_SECRET"] = key, secret


def test_live_key_is_refused():
    with_keys("AKLIVE123")
    raises(alpaca_paper.NotPaper, alpaca_paper.AlpacaPaper, "TEST_KEY", "TEST_SECRET", FakeSession("PA1"))


def test_missing_key_is_refused():
    with_keys("")
    raises(alpaca_paper.NotPaper, alpaca_paper.AlpacaPaper, "TEST_KEY", "TEST_SECRET", FakeSession("PA1"))


def test_live_account_number_is_refused():
    with_keys("PKTEST")
    api = alpaca_paper.AlpacaPaper("TEST_KEY", "TEST_SECRET", FakeSession("123456789"))
    raises(alpaca_paper.NotPaper, api.account)


def test_silent_flip_account_is_refused():
    with_keys("PKTEST")
    api = alpaca_paper.AlpacaPaper("TEST_KEY", "TEST_SECRET", FakeSession("PA3HJHLAW"))
    raises(alpaca_paper.NotPaper, api.account)


def test_only_the_paper_address_is_used():
    with_keys("PKTEST")
    s = FakeSession("PA1TEST")
    api = alpaca_paper.AlpacaPaper("TEST_KEY", "TEST_SECRET", s)
    api.account()
    assert s.urls == ["https://paper-api.alpaca.markets/v2/account"]
    assert alpaca_paper.PAPER_URL == "https://paper-api.alpaca.markets"


# ---- cron lines and seasons -----------------------------------------------------------------------------------

def crons_in(workflow):
    text = open(os.path.join(ROOT, ".github", "workflows", workflow), encoding="utf-8").read()
    return set(re.findall(r'cron:\s*"([^"]+)"', text))


def test_workflow_cron_lines_are_known_to_the_scripts():
    assert crons_in("three_moving_averages.yml") == set(tma.CRON_ZONES)
    assert crons_in("opening_range_breakout.yml") == set(orb.CRON_ZONES)


def test_no_cron_on_the_full_hour():
    for zones in (tma.CRON_ZONES, orb.CRON_ZONES):
        assert all(line.split()[0] != "0" for line in zones)


def test_each_cron_line_fires_at_its_new_york_time():
    """Every cron line, read in UTC, must land at the intended New York time in its own season."""
    summer, winter = pd.Timestamp("2026-07-15", tz="UTC"), pd.Timestamp("2026-01-15", tz="UTC")
    wanted = {"three": {(19, 13), (8, 37)}, "orb": {(9, 17), (12, 23)}}
    for key, zones in (("three", tma.CRON_ZONES), ("orb", orb.CRON_ZONES)):
        for line, zone in zones.items():
            minute, hour = (int(x) for x in line.split()[:2])
            base = summer if zone == "EDT" else winter
            ny = (base + pd.Timedelta(hours=hour, minutes=minute)).tz_convert(NY)
            assert (ny.hour, ny.minute) in wanted[key], (line, ny)


def test_season_check():
    july = datetime(2026, 7, 15, 19, 13, tzinfo=NY)
    jan = datetime(2026, 1, 15, 19, 13, tzinfo=NY)
    assert cron_matches_season("13 23 * * 1-5", tma.CRON_ZONES, july)[0]
    assert not cron_matches_season("13 0 * * 2-6", tma.CRON_ZONES, july)[0]
    assert cron_matches_season("13 0 * * 2-6", tma.CRON_ZONES, jan)[0]
    assert not cron_matches_season("13 23 * * 1-5", tma.CRON_ZONES, jan)[0]
    assert cron_matches_season("", tma.CRON_ZONES, jan)[0]                  # manual run
    assert not cron_matches_season("1 2 * * *", tma.CRON_ZONES, jan)[0]     # unknown line


# ---- three moving averages ------------------------------------------------------------------------------------

def test_thirds():
    rising = np.linspace(100, 300, 250)
    assert tma.thirds_from_closes(rising) == 3
    assert tma.thirds_from_closes(rising[::-1]) == 0
    raises(ValueError, tma.thirds_from_closes, rising[:199])


def test_target_shares_rounds_down_and_never_levers():
    assert tma.target_shares(3, 10_000, 333.0) == 30
    assert tma.target_shares(2, 10_000, 333.0) == 20
    assert tma.target_shares(3, 10_000, 10_001) == 0
    assert tma.target_shares(3, -5, 100) == 0
    for thirds in range(4):
        assert tma.target_shares(thirds, 12_345.67, 456.78) * 456.78 <= 12_345.67


def test_run_windows():
    def at(h, m):
        return datetime(2026, 12, 7, h, m, tzinfo=NY)
    assert tma.which_run(at(19, 13)) == "evening"
    assert tma.which_run(at(18, 59)) is None            # Alpaca rejects market-on-open orders before 19:00
    assert tma.which_run(at(8, 37)) == "morning"
    assert tma.which_run(at(9, 27)) == "morning"
    assert tma.which_run(at(9, 28)) is None
    assert tma.which_run(at(16, 30)) is None


# ---- opening range breakout -----------------------------------------------------------------------------------

def make_day(rows, day="2026-12-07"):
    """rows: (open, high, low, close) for consecutive 5-minute bars from 9:30 New York."""
    start = pd.Timestamp(f"{day} 09:30", tz=NY).tz_convert("UTC")
    return pd.DataFrame([{"time": start + pd.Timedelta(minutes=5 * k), "open": o, "high": h, "low": l, "close": c}
                         for k, (o, h, l, c) in enumerate(rows)]), start


UP_RANGE = [(100, 100.5, 99.8, 100.4), (100.4, 100.9, 100.3, 100.8), (100.8, 101.0, 100.6, 100.9),
            (100.9, 101.2, 100.7, 101.1), (101.1, 101.3, 100.9, 101.2), (101.2, 101.4, 101.0, 101.3)]


def test_opening_range_and_filters():
    bars, open_utc = make_day(UP_RANGE)
    r = orb.opening_range(bars, open_utc)
    assert (r["high"], r["low"], r["close"]) == (101.4, 99.8, 101.3)
    assert abs(r["body"] - 1.3) < 1e-9
    assert orb.is_eligible(r, median=r["activity"])            # equal to the median is enough
    assert not orb.is_eligible(r, median=r["activity"] * 1.01)
    assert not orb.is_eligible(r, median=None)                 # fewer than 20 earlier days
    assert orb.prior_median([0.01] * 19) is None
    assert orb.prior_median([0.0] * 5 + [0.01] * 20) == 0.01  # only the last 20 count


def test_missing_bar_means_no_range():
    bars, open_utc = make_day(UP_RANGE)
    assert orb.opening_range(bars.drop(index=3), open_utc) is None


def test_small_body_is_not_eligible():
    rows = UP_RANGE[:-1] + [(101.2, 101.4, 99.9, 100.1)]       # closes near where it opened
    bars, open_utc = make_day(rows)
    r = orb.opening_range(bars, open_utc)
    assert not orb.is_eligible(r, median=0.0)


def test_first_breakout_and_entry_window():
    inside = [(101.0, 101.3, 100.9, 101.2)] * 11
    bars, open_utc = make_day(UP_RANGE + inside + [(101.2, 101.8, 101.1, 101.7)])    # break on the 10:55 bar
    r = orb.opening_range(bars, open_utc)
    brk = orb.first_breakout(bars, r)
    assert brk is not None and brk["time"].tz_convert(NY).strftime("%H:%M") == "10:55"
    bars, open_utc = make_day(UP_RANGE + inside + [(101.0, 101.3, 100.9, 101.2)] + [(101.2, 101.8, 101.1, 101.7)])
    assert orb.first_breakout(bars, r) is None                 # 11:00 bar: too late


def test_break_against_the_body_is_no_trade():
    bars, open_utc = make_day(UP_RANGE)
    r = orb.opening_range(bars, open_utc)
    assert orb.plan_trade(r, 99.5, 10_000) is None             # below the range after an up body


def test_long_sizing_and_two_times_cap():
    rows = [(100.0, 100.1, 99.95, 100.05)] + [(100.05, 100.25, 100.0, 100.2)] * 5     # narrow range: 99.95-100.25
    bars, open_utc = make_day(rows)
    r = orb.opening_range(bars, open_utc)
    p = orb.plan_trade(r, 100.3, 10_000, buying_power=20_000)
    entry = 100.3 * (1 + orb.SPREAD_FRACTION)
    assert p["side"] == 1 and p["stop"] == 99.95
    assert abs(p["size_pct"] - 2.5 * entry / (entry - 99.95)) < 1e-9
    assert p["size_pct"] > 200 and p["capped_by"] == "leverage cap"   # wants ~7x the account
    assert p["shares"] == int(2 * 10_000 / entry)
    assert p["shares"] * entry <= 2 * 10_000
    small = orb.plan_trade(r, 100.3, 10_000, buying_power=5_000)
    assert small["capped_by"] == "buying power" and small["shares"] == int(5_000 / entry)
    wide = orb.plan_trade(orb.opening_range(*make_day(UP_RANGE)), 101.6, 10_000, buying_power=20_000)
    assert wide["capped_by"] == "" and wide["size_pct"] < 200   # a 1.8 stop wants only ~1.4x


def test_uncapped_size_when_the_stop_is_far():
    rows = [(100, 104, 96, 103.5)] + [(103.5, 103.9, 103.0, 103.8)] * 5
    bars, open_utc = make_day(rows)
    r = orb.opening_range(bars, open_utc)
    p = orb.plan_trade(r, 104.5, 10_000, buying_power=20_000)
    assert p["capped_by"] == ""
    assert p["shares"] == int(p["shares_wanted"])


def test_short_stop_has_the_spread_offset_and_rounds_up():
    rows = [(101.3, 101.4, 101.0, 101.1)] + [(101.1, 101.2, 99.9, 100.0)] * 5
    bars, open_utc = make_day(rows)
    r = orb.opening_range(bars, open_utc)
    p = orb.plan_trade(r, 99.7, 10_000)
    assert p["side"] == -1
    assert abs(p["stop"] - (101.4 + 99.7 * orb.SPREAD_FRACTION)) < 1e-9
    assert orb.stop_price_for_order(-1, p["stop"]) == 101.41
    assert orb.stop_price_for_order(1, 99.806) == 99.80


# ---- the day run's start: late runs leave a row, a second run on the same day does nothing -------------------

class StartApi:
    account_number = "PA1TEST"

    def calendar_day(self, day):
        return {"date": day, "open": "09:30", "close": "16:00"}


def run_main_at(hour, minute, tmp, argv=()):
    """orb.main() at a fake New York time on a trading day, with run_day replaced; returns the run_day calls."""
    calls = []
    saved = orb.now_ny, orb.AlpacaPaper, orb.run_day, orb.DAYS, os.environ.get("CRON")
    orb.now_ny = lambda: datetime(2026, 12, 8, hour, minute, tzinfo=NY)
    orb.AlpacaPaper = lambda *a: StartApi()
    orb.run_day = lambda api, args, t, cal: calls.append(t)
    orb.DAYS = os.path.join(tmp, "days.csv")
    os.environ["CRON"] = ""
    try:
        assert orb.main(list(argv)) == 0
    finally:
        orb.now_ny, orb.AlpacaPaper, orb.run_day, orb.DAYS, cron = saved
        if cron is None:
            os.environ.pop("CRON", None)
        else:
            os.environ["CRON"] = cron
    return calls


def day_rows(tmp):
    return read_csv(os.path.join(tmp, "days.csv"))


def test_late_day_run_leaves_one_not_run_row():
    with tempfile.TemporaryDirectory() as tmp:
        assert run_main_at(22, 30, tmp) == []
        rows = day_rows(tmp)
        assert [(r["date"], r["outcome"], r["run_start_ny"]) for r in rows] ==             [("2026-12-08", "not run", "2026-12-08 22:30:00")]
        assert run_main_at(23, 5, tmp) == [] and len(day_rows(tmp)) == 1


def test_early_day_run_leaves_no_row():
    with tempfile.TemporaryDirectory() as tmp:
        assert run_main_at(8, 40, tmp) == [] and day_rows(tmp) == []
        assert len(run_main_at(9, 17, tmp)) == 1


def test_second_day_run_on_the_same_day_does_nothing():
    with tempfile.TemporaryDirectory() as tmp:
        assert len(run_main_at(9, 17, tmp)) == 1
        orb_days = os.path.join(tmp, "days.csv")
        append_csv(orb_days, {"date": datetime(2026, 12, 8).date(), "outcome": "no trade"}, orb.DAY_FIELDS)
        assert run_main_at(10, 1, tmp) == []
        assert run_main_at(13, 0, tmp) == [] and len(day_rows(tmp)) == 1
        # A dry run is not stopped by the log and writes nothing.
        assert len(run_main_at(10, 1, tmp, ["--dry-run"])) == 1 and len(day_rows(tmp)) == 1


# ---- the reason notes in the logs ----------------------------------------------------------------------------

def test_three_moving_averages_decision_notes():
    smas = {50: 694.554, 150: 709.012, 200: 685.646}
    assert tma.decision_note(649.73, smas, 0, 0, 0, "", 0) == (
        "no order: QQQ closed at 649.73, below all three averages (50-day 694.55, 150-day 709.01, 200-day 685.65),"
        " so the target is 0 of 3 thirds = 0 shares; the account holds 0")
    assert tma.decision_note(700.10, smas, 2, 10, 5, "buy", 5).startswith(
        "buy 5 placed: QQQ closed at 700.10, above the 50- and 200-day averages but below the 150-day average (")
    assert "above all three averages" in tma.decision_note(720.0, smas, 3, 13, 13, "", 0)
    assert "above the 200-day average but below the 50- and 150-day averages" in         tma.decision_note(690.0, smas, 1, 4, 10, "sell", 6)


def test_opening_range_breakout_notes():
    rng = {"high": 391.69, "low": 389.77, "close": 391.0, "body": -0.83, "width": 1.92, "activity": 0.00341}
    assert orb.against_body_note(rng, "10:15", 391.80) == (
        "no trade: the first close outside the range (10:15 bar, 391.80) was above the range high 391.69, but the"
        " body was down (-0.83)")
    assert "after an up body" in orb.traded_note("long", 3, "10:05", 392.0, {**rng, "body": 0.9}, 389.77, "12:00", 5.1)
    assert orb.no_break_note(rng) == "no trade: no 5-minute close above 391.69 or below 389.77 by 11:00"
    assert orb.traded_note("short", 12, "10:20", 389.50, rng, 391.71, "stop", -26.4) == (
        "traded short 12 SPY: the 10:20 bar closed at 389.50, below the range low 389.77, after a down body;"
        " stop 391.71; stop exit, result -26.4 USD")
    # Two filters failed: a small body and a quiet day.
    quiet = {**rng, "body": 0.40, "width": 0.87, "activity": 0.00223}
    assert orb.filter_note(quiet, 0.003114) == (
        "no trade: the body +0.40 is less than half the range 0.87 (0.43); the range was 0.223% of the price,"
        " below the 20-day median of 0.311%")
    assert orb.filter_note({**rng, "width": 0.3, "body": 0.3}, 0.001).startswith(
        "no trade: the range 0.30 is smaller than the minimum of 0.47 (20 spreads)")


if __name__ == "__main__":
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except AssertionError as e:
                failed += 1
                print(f"FAIL {name}: {e}")
    sys.exit(1 if failed else 0)
