"""Read-only Dhan client and offline portfolio review tests (no network)."""

import ast
from pathlib import Path

import dhan_holdings
import pandas as pd
import pytest
from india_portfolio_review import market_context, read_csv_holdings, review

SCRIPTS = Path(dhan_holdings.__file__).resolve().parent
TOKEN = "secret-token-value-123"


class _Resp:
    def __init__(self, status, body):
        self.status_code = status
        self._body = body

    def json(self):
        if isinstance(self._body, Exception):
            raise self._body
        return self._body


class _Session:
    def __init__(self, resp):
        self.resp = resp
        self.calls = []

    def get(self, url, headers=None, timeout=None, allow_redirects=True):
        assert allow_redirects is False, "token header must not follow redirects"
        self.calls.append((url, dict(headers or {}), timeout))
        return self.resp


SAMPLE = [
    {
        "exchange": "ALL",
        "tradingSymbol": "IDEA",
        "securityId": "14366",
        "isin": "INE669E01016",
        "totalQty": 1,
        "dpQty": 1,
        "t1Qty": 0,
        "mtf_t1_qty": 0,
        "mtf_qty": 0,
        "availableQty": 1,
        "collateralQty": 0,
        "avgCostPrice": 12.97,
        "lastTradedPrice": 12.97,
    }
]


def test_fetch_uses_only_get_holdings_with_token_header(monkeypatch):
    monkeypatch.setenv("DHAN_ACCESS_TOKEN", TOKEN)
    session = _Session(_Resp(200, SAMPLE))
    rows = dhan_holdings.normalize(dhan_holdings.fetch_holdings(session))
    url, headers, timeout = session.calls[0]
    assert url == "https://api.dhan.co/v2/holdings" and timeout
    assert headers["access-token"] == TOKEN
    assert rows[0]["symbol"] == "IDEA" and rows[0]["totalQty"] == 1
    assert rows[0]["avgCostPrice"] == 12.97


def test_missing_token_fails_without_request(monkeypatch):
    monkeypatch.delenv("DHAN_ACCESS_TOKEN", raising=False)
    session = _Session(_Resp(200, SAMPLE))
    with pytest.raises(dhan_holdings.DhanError, match="not set"):
        dhan_holdings.fetch_holdings(session)
    assert session.calls == []


def test_http_error_message_never_contains_token(monkeypatch):
    monkeypatch.setenv("DHAN_ACCESS_TOKEN", TOKEN)
    body = {"errorType": "Invalid_Authentication", "errorCode": "DH-901", "errorMessage": "bad"}
    with pytest.raises(dhan_holdings.DhanError) as info:
        dhan_holdings.fetch_holdings(_Session(_Resp(401, body)))
    assert "DH-901" in str(info.value) and TOKEN not in str(info.value)


def test_unexpected_shape_and_bad_rows_rejected(monkeypatch):
    monkeypatch.setenv("DHAN_ACCESS_TOKEN", TOKEN)
    with pytest.raises(dhan_holdings.DhanError, match="shape"):
        dhan_holdings.fetch_holdings(_Session(_Resp(200, {"data": []})))
    for bad_value in (-1, float("nan"), float("inf"), True, 1.5):
        with pytest.raises(dhan_holdings.DhanError, match="totalQty"):
            dhan_holdings.normalize([dict(SAMPLE[0], totalQty=bad_value)])
    row = dhan_holdings.normalize([dict(SAMPLE[0], avgCostPrice=float("nan"))])[0]
    assert row["avgCostPrice"] is None


def test_module_has_no_order_or_write_calls():
    """Static guard: the Dhan module only ever issues GET requests to /v2/holdings."""
    tree = ast.parse((SCRIPTS / "dhan_holdings.py").read_text(encoding="utf-8"))
    verbs = {
        node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    assert not verbs & {"post", "put", "delete", "patch", "request"}
    strings = {
        n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
    }
    assert not any("/v2/orders" in s or "/v2/super" in s or "/v2/forever" in s for s in strings)


def _panel():
    days = pd.bdate_range("2025-01-01", periods=260)
    rows = []
    for sym, start, end, value in (("AAA", 100, 200, 5e7), ("BBB", 200, 100, 5e5)):
        closes = pd.Series(range(len(days)), dtype=float) / (len(days) - 1) * (end - start) + start
        for d, c in zip(days, closes):
            rows.append(
                {
                    "date": d,
                    "symbol": sym,
                    "close": c,
                    "raw_close": c,
                    "high": c * 1.01,
                    "value": value,
                }
            )
    return pd.DataFrame(rows)


def test_review_weights_pnl_and_flags():
    holdings = [
        {"symbol": "AAA", "quantity": 100, "avg_cost": 150.0, "price": None},
        {"symbol": "BBB", "quantity": 10, "avg_cost": 150.0, "price": None},
        {"symbol": "ZZZ", "quantity": 5, "avg_cost": 10.0, "price": None},
    ]
    context, last = market_context(_panel(), ["AAA", "BBB", "ZZZ"])
    industry = pd.Series({"AAA": "Information Technology", "BBB": "Power"})
    out = review(holdings, context, industry, max_position_pct=50, max_industry_pct=60)
    rows = {r["symbol"]: r for r in out["positions"]}
    assert rows["AAA"]["value"] == pytest.approx(20000.0)  # 100 x 200
    assert rows["AAA"]["unrealized_pnl"] == pytest.approx(5000.0)
    assert rows["BBB"]["value"] == pytest.approx(1000.0)
    assert out["gross_value"] == pytest.approx(21000.0)
    assert rows["AAA"]["above_sma200"] is True and rows["BBB"]["above_sma200"] is False
    assert any("AAA: weight" in f for f in out["flags"])
    assert any("BBB: 20-session median traded value" in f for f in out["flags"])
    assert any("ZZZ: no price" in f for f in out["flags"])
    assert out["industry_weights_pct"]["Information Technology"] == pytest.approx(95.24, abs=0.01)


def test_csv_holdings_validation(tmp_path):
    good = tmp_path / "h.csv"
    good.write_text("symbol,quantity,avg_cost\nm&m,10,2500\n", encoding="utf-8")
    assert read_csv_holdings(good)[0]["symbol"] == "M&M"
    bad = tmp_path / "b.csv"
    bad.write_text("symbol,quantity,avg_cost\nAAA,1.5,10\n", encoding="utf-8")
    with pytest.raises(ValueError, match="whole positive quantity"):
        read_csv_holdings(bad)


def test_vcp_markdown_is_relabelled_for_nse():
    import india_vcp

    src = (
        "**Universe:** S&P 500 (496 stocks)\n## Finviz Charts\n"
        "- Breakouts: https://finviz.com/screener.ashx?t=AAA\n"
        "| AAA | $159.95 | 12M RS vs SPY |\n"
    )
    out = india_vcp.localize_markdown(src)
    assert "finviz.com" not in out and "$1" not in out
    assert "Rs 159.95" in out and "NIFTY 500" in out and "NSE top-500 universe" in out
