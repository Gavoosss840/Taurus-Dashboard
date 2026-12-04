"""
Tests du rééchantillonnage des cours Yahoo.

Les barres mensuelles de Yahoo appliquent mal l'ajustement du dividende sur
certains titres hors États-Unis, et la corruption est silencieuse. Mesuré côté
algo sur 2009-2026 : CPG.L faux de +66 à +70 % jusqu'en 2014, III.L à −99 % sur
trois mois, 23 des 31 titres du CAC 40 touchés au-delà de 1 %.
"""

import pandas as pd
import pytest

from taurus_core.providers import prices as px


def test_the_daily_interval_is_requested_not_the_monthly_one(monkeypatch):
    """Le cœur du correctif : ne plus faire confiance au mensuel de Yahoo."""
    seen = {}

    def fake_get_json(url, params=None, **kwargs):
        seen.update(params or {})
        return None

    monkeypatch.setattr(px.http, "get_json", fake_get_json)
    px._from_yahoo("AAPL", pd.Timestamp("2020-01-01"), pd.Timestamp("2026-01-01"))
    assert seen.get("interval") == "1d"


def _chart(dates, values, currency="USD"):
    stamps = [int(pd.Timestamp(d).timestamp()) for d in dates]
    last = next(v for v in reversed(values) if v is not None)
    return {"chart": {"result": [{
        "timestamp": stamps,
        "indicators": {"adjclose": [{"adjclose": values}],
                       "quote": [{"close": values}]},
        "meta": {"currency": currency, "regularMarketPrice": last},
    }]}}


def test_daily_bars_are_reduced_to_the_last_session_of_each_month(monkeypatch):
    dates = pd.date_range("2019-01-01", "2026-06-30", freq="B")
    values = [100.0 + i * 0.01 for i in range(len(dates))]
    monkeypatch.setattr(px.http, "get_json", lambda *a, **k: _chart(dates, values))

    history = px._from_yahoo("TEST", pd.Timestamp("2019-01-01"), pd.Timestamp("2026-06-30"))
    assert history is not None
    # Une observation par mois, et non une par séance.
    assert len(history) == len(pd.date_range("2019-01-31", "2026-06-30", freq="ME"))
    assert history.monthly.index.is_monotonic_increasing
    # La valeur retenue est la DERNIÈRE séance du mois, pas la première.
    january = [v for d, v in zip(dates, values) if d.month == 1 and d.year == 2019]
    assert history.monthly.iloc[0] == pytest.approx(max(january))


def test_gaps_in_the_daily_series_do_not_create_empty_months(monkeypatch):
    """Un jour férié ou une suspension ne doit pas produire de NaN mensuel."""
    dates = list(pd.date_range("2019-01-01", "2026-06-30", freq="B"))
    values = [100.0 + i * 0.01 for i in range(len(dates))]
    values[5] = None
    values[200] = None
    monkeypatch.setattr(px.http, "get_json", lambda *a, **k: _chart(dates, values))

    history = px._from_yahoo("TEST", pd.Timestamp("2019-01-01"), pd.Timestamp("2026-06-30"))
    assert history is not None
    assert not history.monthly.isna().any()


def test_a_series_too_short_is_refused(monkeypatch):
    dates = pd.date_range("2026-01-01", "2026-03-31", freq="B")
    values = [100.0] * len(dates)
    monkeypatch.setattr(px.http, "get_json", lambda *a, **k: _chart(dates, values))
    assert px._from_yahoo("TEST", pd.Timestamp("2026-01-01"),
                          pd.Timestamp("2026-03-31")) is None


def test_the_cache_key_changed_so_a_corrupted_series_is_not_reused():
    """Une entrée v1 porte la série mensuelle corrompue."""
    import inspect
    assert "prices_v2_d_" in inspect.getsource(px.get_monthly_prices)
