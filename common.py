"""Helpers both bots use: New York time, the winter/summer cron check, and the CSV logs."""
import csv
import os
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

NY = ZoneInfo("America/New_York")
HERE = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.join(HERE, "logs")


def now_ny():
    return datetime.now(timezone.utc).astimezone(NY)


def ny_zone_name(t):
    """'EDT' (summer time, UTC-4) or 'EST' (winter time, UTC-5) for a New York time."""
    return "EDT" if t.utcoffset().total_seconds() == -4 * 3600 else "EST"


def cron_matches_season(cron, cron_zones, t):
    """GitHub's cron runs in UTC, so each run time has two cron lines: one for summer time and one for winter
    time. Both fire every day; the one written for the other season must do nothing.

    cron       - the cron line that started this run (github.event.schedule), or "" for a manual run
    cron_zones - {cron line: "EDT" or "EST"}, the same lines as in the workflow file
    Returns (ok, reason). A manual run (no cron line) is always ok.
    """
    cron = (cron or "").strip()
    if not cron:
        return True, "manual run"
    zone = cron_zones.get(cron)
    if zone is None:
        return False, f"unknown cron line {cron!r}; it must be added to the script's CRON_ZONES"
    current = ny_zone_name(t)
    if zone != current:
        return False, f"cron line {cron!r} is for {zone}, but New York is on {current} now"
    return True, f"cron line for {zone}"


def append_csv(path, row, fields):
    """Adds one row to a CSV log, writing the header when the file is new. Unknown keys are an error."""
    extra = set(row) - set(fields)
    if extra:
        raise ValueError(f"not in the log's columns: {sorted(extra)}")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    new = not os.path.exists(path) or os.path.getsize(path) == 0
    with open(path, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        if new:
            w.writeheader()
        w.writerow({k: fmt(row.get(k, "")) for k in fields})


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def fmt(v):
    if isinstance(v, float):
        return f"{v:.6g}" if abs(v) < 1000 else f"{v:.2f}"
    if isinstance(v, datetime):
        return v.strftime("%Y-%m-%d %H:%M:%S")
    return v


def say(*parts):
    print(now_ny().strftime("%H:%M:%S"), *parts, flush=True)
