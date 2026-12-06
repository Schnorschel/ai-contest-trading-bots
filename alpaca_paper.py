"""A small connection to an Alpaca **paper** account, using only `requests`.

It refuses to work with anything but paper trading:
  - the trading address is fixed to paper-api.alpaca.markets and cannot be changed
  - the key must start with "PK" (Alpaca's paper keys do; live keys start with "AK")
  - the account number reported by Alpaca must start with "PA" (paper accounts do)

Each bot reads its own pair of keys from environment variables (GitHub secrets on GitHub).
"""
import os
import time

import pandas as pd
import requests

PAPER_URL = "https://paper-api.alpaca.markets"
DATA_URL = "https://data.alpaca.markets"
# The Silent Flip trader's account. These bots must never trade in it.
FORBIDDEN_ACCOUNTS = {"PA3HJHLAW"}


class NotPaper(RuntimeError):
    """Raised when anything suggests the keys are not for a separate paper account."""


class AlpacaError(RuntimeError):
    def __init__(self, status, text):
        super().__init__(f"Alpaca answered {status}: {text[:300]}")
        self.status = status
        self.text = text


def check_paper_key(key):
    if not key or not key.startswith("PK"):
        raise NotPaper("the API key does not start with PK, so it is not a paper key; refusing to run")


class AlpacaPaper:
    def __init__(self, key_env, secret_env, session=None):
        key = os.environ.get(key_env, "").strip()
        secret = os.environ.get(secret_env, "").strip()
        if not key or not secret:
            raise NotPaper(f"{key_env} and {secret_env} must both be set")
        check_paper_key(key)
        self.http = session or requests.Session()
        self.http.headers.update({"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret})
        self.account_number = None

    # ---- plumbing -------------------------------------------------------------------------------------------

    def _call(self, method, base, path, params=None, body=None, tries=4):
        url = base + path
        for attempt in range(tries):
            try:
                r = self.http.request(method, url, params=params, json=body, timeout=30)
            except requests.RequestException as e:
                if attempt == tries - 1:
                    raise
                print(f"  network problem ({e}); trying again")
                time.sleep(2 + 3 * attempt)
                continue
            if r.status_code == 429 or r.status_code >= 500:
                if attempt == tries - 1:
                    raise AlpacaError(r.status_code, r.text)
                time.sleep(2 + 3 * attempt)
                continue
            if r.status_code >= 400:
                raise AlpacaError(r.status_code, r.text)
            if r.status_code == 204 or not r.text:
                return None
            return r.json()
        return None

    def trading(self, method, path, params=None, body=None):
        return self._call(method, PAPER_URL, path, params, body)

    def data(self, path, params=None):
        return self._call("GET", DATA_URL, path, params)

    # ---- account --------------------------------------------------------------------------------------------

    def account(self):
        a = self.trading("GET", "/v2/account")
        number = str(a.get("account_number", ""))
        if not number.startswith("PA"):
            raise NotPaper(f"account number {number!r} does not look like a paper account; refusing to run")
        if number in FORBIDDEN_ACCOUNTS:
            raise NotPaper(f"account {number} belongs to the Silent Flip trader; these bots need their own accounts")
        self.account_number = number
        return a

    def positions(self):
        return self.trading("GET", "/v2/positions") or []

    def orders(self, status="all", after=None, limit=500, symbols=None, nested=False):
        """Orders, newest first. With nested=False the stop legs of an entry are listed as orders of their own."""
        params = {"status": status, "limit": limit, "direction": "desc", "nested": "true" if nested else "false"}
        if after is not None:
            params["after"] = pd.Timestamp(after).tz_convert("UTC").isoformat()
        if symbols:
            params["symbols"] = ",".join(symbols)
        return self.trading("GET", "/v2/orders", params) or []

    def order_by_client_id(self, client_order_id):
        try:
            return self.trading("GET", "/v2/orders:by_client_order_id", {"client_order_id": client_order_id})
        except AlpacaError as e:
            if e.status == 404:
                return None
            raise

    def get_order(self, order_id):
        return self.trading("GET", f"/v2/orders/{order_id}", {"nested": "true"})

    def submit_order(self, **order):
        return self.trading("POST", "/v2/orders", body=order)

    def cancel_order(self, order_id):
        try:
            self.trading("DELETE", f"/v2/orders/{order_id}")
        except AlpacaError as e:
            if e.status not in (404, 422):         # already filled or already cancelled
                raise

    def close_position(self, symbol):
        try:
            return self.trading("DELETE", f"/v2/positions/{symbol}")
        except AlpacaError as e:
            if e.status == 404:                    # no position
                return None
            raise

    def calendar_day(self, day):
        """Alpaca's market calendar entry for a date ('YYYY-MM-DD'), or None when the market is closed that day."""
        rows = self.trading("GET", "/v2/calendar", {"start": day, "end": day}) or []
        for row in rows:
            if row.get("date") == day:
                return row
        return None

    def calendar(self, start, end):
        return self.trading("GET", "/v2/calendar", {"start": start, "end": end}) or []

    # ---- market data ----------------------------------------------------------------------------------------

    def bars(self, symbol, timeframe, start, end, feed, adjustment="split"):
        """Bars as a DataFrame with columns time (bar start, UTC), open, high, low, close, volume."""
        params = {"timeframe": timeframe, "start": pd.Timestamp(start).tz_convert("UTC").isoformat(),
                  "end": pd.Timestamp(end).tz_convert("UTC").isoformat(), "feed": feed,
                  "adjustment": adjustment, "limit": 10000}
        rows, token = [], None
        while True:
            if token:
                params["page_token"] = token
            js = self.data(f"/v2/stocks/{symbol}/bars", params) or {}
            rows.extend(js.get("bars") or [])
            token = js.get("next_page_token")
            if not token:
                break
        df = pd.DataFrame(rows)
        if df.empty:
            return pd.DataFrame(columns=["time", "open", "high", "low", "close", "volume"])
        df = df.rename(columns={"t": "time", "o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"})
        df["time"] = pd.to_datetime(df["time"], utc=True)
        return df[["time", "open", "high", "low", "close", "volume"]].sort_values("time").reset_index(drop=True)
