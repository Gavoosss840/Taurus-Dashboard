"""
Tests du coût du capital à cinq facteurs.

Le défaut corrigé est un biais de variable omise : si les rendements sont
engendrés par cinq facteurs et que le risque n'est tarifé que sur l'un d'eux,
les primes omises biaisent le coût du capital — et ce biais passe dans chaque
valeur intrinsèque, donc dans chaque prix cible.
"""

import math

import numpy as np
import pandas as pd
import pytest

from taurus_core import cost_of_capital as coc
from taurus_core.config import ValuationConfig

CFG = ValuationConfig()


def premia_table() -> pd.DataFrame:
    return pd.DataFrame({
        "Mkt-RF": {"north_america": 0.0679, "japan": 0.0482},
        "SMB":    {"north_america": 0.0144, "japan": 0.0051},
        "HML":    {"north_america": 0.0413, "japan": 0.0518},
        "RMW":    {"north_america": 0.0289, "japan": 0.0134},
        "CMA":    {"north_america": 0.0267, "japan": 0.0221},
    })


# --------------------------------------------------------------------------- #
#  Prime de marché                                                            #
# --------------------------------------------------------------------------- #

def test_the_region_premium_replaces_the_flat_one():
    assert coc.market_premium("north_america", premia_table(), CFG) == pytest.approx(0.0679)
    assert coc.market_premium("japan", premia_table(), CFG) == pytest.approx(0.0482)


def test_an_unknown_region_keeps_the_flat_premium():
    assert coc.market_premium("mars", premia_table(), CFG) == CFG.equity_risk_premium


def test_an_empty_table_keeps_the_flat_premium():
    assert coc.market_premium("japan", pd.DataFrame(), CFG) == CFG.equity_risk_premium
    assert coc.market_premium("japan", None, CFG) == CFG.equity_risk_premium


def test_a_non_positive_premium_is_an_estimation_failure():
    """Elle actualiserait au taux sans risque : ce n'est pas une mesure."""
    table = premia_table()
    table.loc["japan", "Mkt-RF"] = -0.01
    assert coc.market_premium("japan", table, CFG) == CFG.equity_risk_premium


# --------------------------------------------------------------------------- #
#  Supplément factoriel                                                       #
# --------------------------------------------------------------------------- #

def test_the_extra_premium_is_the_sum_of_loadings_times_premia():
    loadings = {"SMB": 0.5, "HML": -1.0, "RMW": 0.8, "CMA": 0.2}
    total, detail = coc.extra_premium(loadings, "north_america", premia_table())
    expected = (0.5 * 0.0144) + (-1.0 * 0.0413) + (0.8 * 0.0289) + (0.2 * 0.0267)
    assert total == pytest.approx(expected)
    assert set(detail) == set(coc.FF5_PRICED)


def test_the_market_loading_is_not_counted_twice():
    """Le marché garde son chemin : dé-leviérisé puis re-leviérisé sur la dette."""
    loadings = {"Mkt-RF": 2.0, "HML": 1.0}
    total, detail = coc.extra_premium(loadings, "north_america", premia_table())
    assert "Mkt-RF" not in detail
    assert total == pytest.approx(0.0413)


def test_a_growth_stock_gets_a_lower_cost_of_capital():
    """Charge HML négative : c'est le signe mesuré sur MSFT (−3,88 points)."""
    growth, _ = coc.extra_premium({"HML": -1.0}, "north_america", premia_table())
    value, _ = coc.extra_premium({"HML": +1.0}, "north_america", premia_table())
    assert growth < 0 < value


def test_an_absurd_loading_is_bounded_not_trusted():
    total, _ = coc.extra_premium({"HML": 40.0}, "north_america", premia_table())
    bounded, _ = coc.extra_premium({"HML": coc.LOADING_CLIP}, "north_america", premia_table())
    assert total == pytest.approx(bounded)


def test_missing_loadings_restore_the_single_factor_path_exactly():
    assert coc.extra_premium({}, "north_america", premia_table()) == (0.0, {})
    assert coc.extra_premium(None, "north_america", premia_table()) == (0.0, {})
    assert coc.extra_premium({"HML": 1.0}, "north_america", pd.DataFrame()) == (0.0, {})


def test_a_non_finite_loading_is_skipped_not_propagated():
    total, detail = coc.extra_premium(
        {"HML": float("nan"), "RMW": 1.0}, "north_america", premia_table(),
    )
    assert "HML" not in detail and total == pytest.approx(0.0289)


# --------------------------------------------------------------------------- #
#  Bornes du taux                                                             #
# --------------------------------------------------------------------------- #

def test_the_rate_is_bounded_both_ways():
    assert coc.clip_rate(0.001) == coc.RATE_BOUNDS[0]
    assert coc.clip_rate(0.95) == coc.RATE_BOUNDS[1]
    assert coc.clip_rate(0.09) == pytest.approx(0.09)


def test_a_non_finite_rate_passes_through_unchanged():
    assert math.isnan(coc.clip_rate(float("nan")))


# --------------------------------------------------------------------------- #
#  Rétrécissement entre régions                                               #
# --------------------------------------------------------------------------- #

def test_a_noisy_region_is_pulled_towards_the_pooled_mean(monkeypatch):
    """Le Japon : +2,25 % sur 36 ans, erreur-type 3,13 %, t = 0,72.

    Utilisée brute, cette prime actualiserait les actions japonaises à peine
    au-dessus du taux sans risque et ferait paraître tout le marché bon marché.
    """
    index = pd.date_range("1990-01-31", periods=430, freq="ME")

    # Construites UNE fois : un générateur partagé renverrait une série
    # différente à chaque appel, et le test comparerait deux échantillons.
    frames = {}
    for seed, (region, (mean, vol)) in enumerate(
        (("north_america", (0.0060, 0.040)), ("japan", (0.0019, 0.075)))
    ):
        # Amérique du Nord : prime franche et peu dispersée. Japon : moyenne
        # faible noyée dans une volatilité presque deux fois plus grande.
        #
        # Graine explicite, et surtout pas `hash(region)` : le hachage des
        # chaînes est randomisé par processus, ce qui rendait ce test
        # dépendant de PYTHONHASHSEED — il a passé par chance jusqu'ici.
        rng = np.random.default_rng(1000 + seed)
        frames[region] = pd.DataFrame(
            {"Mkt-RF": rng.normal(mean, vol, len(index)),
             "SMB": rng.normal(0.001, 0.03, len(index)),
             "HML": rng.normal(0.002, 0.03, len(index)),
             "RMW": rng.normal(0.002, 0.02, len(index)),
             "CMA": rng.normal(0.002, 0.02, len(index)),
             "RF": np.full(len(index), 0.003)},
            index=index,
        )

    def fake_factors(region, cfg=None):
        return frames.get(region)

    monkeypatch.setattr(coc.factors_provider, "get_ff5_factors", fake_factors)
    monkeypatch.setattr(coc.factors_provider, "FACTOR_FILES",
                        {"north_america": "x", "japan": "y"})
    monkeypatch.setattr(coc.cache, "memoize", lambda key, producer, cfg=None: producer())

    table = coc.long_run_premia(CFG)
    assert not table.empty
    raw_japan = frames["japan"]["Mkt-RF"].mean() * 12.0
    # La prime retenue est tirée AU-DESSUS de la brute, vers la commune.
    assert table.loc["japan", "Mkt-RF"] > raw_japan
    # Et le t-statistique de la brute reste exposé, pour que la faiblesse
    # de l'estimation reste lisible après rétrécissement.
    assert abs(table.loc["japan", "Mkt-RF_t"]) < 2.0


def test_a_region_with_too_little_history_is_skipped(monkeypatch):
    index = pd.date_range("2024-01-31", periods=24, freq="ME")
    short = pd.DataFrame({"Mkt-RF": [0.005] * 24, "SMB": [0.001] * 24,
                          "HML": [0.001] * 24, "RMW": [0.001] * 24,
                          "CMA": [0.001] * 24}, index=index)
    monkeypatch.setattr(coc.factors_provider, "get_ff5_factors",
                        lambda region, cfg=None: short)
    monkeypatch.setattr(coc.factors_provider, "FACTOR_FILES", {"japan": "y"})
    monkeypatch.setattr(coc.cache, "memoize", lambda key, producer, cfg=None: producer())
    assert coc.long_run_premia(CFG).empty


def test_no_downloadable_region_leaves_the_flat_premium_in_use(monkeypatch):
    monkeypatch.setattr(coc.factors_provider, "get_ff5_factors",
                        lambda region, cfg=None: None)
    monkeypatch.setattr(coc.cache, "memoize", lambda key, producer, cfg=None: producer())
    assert coc.long_run_premia(CFG).empty
