"""
Tests du modèle de revenu résiduel.

Ce qui remplace l'APV : une forme fermée sans horizon à choisir,

    V = B + B × (R0 − r) × q / (1 − q),     q = φ / (1 + r)

et un seul paramètre non mesuré. Le portage a été vérifié contre
l'algorithme de production sur dix titres : AAPL −90,1 % contre −90,3 %,
JPM −54,3 % contre −55,0 %, XOM −58,0 % contre −58,8 %.

La limite est connue, mesurée et assumée : la base de capital comptable exclut
les incorporels, donc le modèle ne peut pas soutenir un niveau de prix. C'est
pourquoi le pilier ne pèse pas sur le verdict du dashboard.
"""

import json
import math

import pytest

from taurus_core.config import ValuationConfig
from taurus_core.providers.fundamentals import Fundamentals
from taurus_core.residual_income import (
    LENDERS,
    calibration_key,
    intrinsic_value,
    load_calibration,
    sector_calibration,
)

CFG = ValuationConfig()
NAN = float("nan")

CALIB = {
    "quarter": "2026Q4",
    "sectors": {
        "Technology": {"metric": "roic", "phi": 0.828, "anchor": 0.16},
        "Financial Services": {"metric": "roe", "phi": 0.808, "anchor": 0.1303},
        "Utilities": {"metric": None, "phi": None, "anchor": None},
    },
}


def book(**overrides) -> Fundamentals:
    base = dict(
        ticker="TEST", sector="Information Technology", currency="USD",
        total_debt=2.0e10, total_equity=5.0e10, cash=1.0e10,
        ebit=1.2e10, effective_tax_rate=0.21, tax_rate=0.21,
        equity_common=5.0e10, equity_common_prev=4.6e10,
        equity_common_avg=4.8e10, net_income_common=8.0e9, roe=8.0e9 / 4.8e10,
    )
    base.update(overrides)
    return Fundamentals(**base)


# --------------------------------------------------------------------------- #
#  Correspondance des nomenclatures                                            #
# --------------------------------------------------------------------------- #

def test_gics_names_map_onto_the_calibration_names():
    """Sans cette table, AUCUN titre du dashboard ne serait valorisé.

    La calibration vient de l'algo, dont les secteurs sortent de yfinance ; le
    dashboard déduit les siens du code SIC, en GICS.
    """
    assert calibration_key("Information Technology") == "Technology"
    assert calibration_key("Consumer Discretionary") == "Consumer Cyclical"
    assert calibration_key("Consumer Staples") == "Consumer Defensive"
    assert calibration_key("Financials") == "Financial Services"
    assert calibration_key("Health Care") == "Healthcare"
    assert calibration_key("Materials") == "Basic Materials"


def test_names_shared_by_both_taxonomies_pass_through():
    for sector in ("Energy", "Industrials", "Real Estate", "Utilities",
                   "Communication Services"):
        assert calibration_key(sector) == sector


def test_every_gics_sector_of_the_dashboard_exists_in_the_shipped_calibration():
    """Le test qui attrape une dérive de nomenclature entre les deux dépôts."""
    from taurus_core.providers.sectors import _SIC_RANGES

    shipped = load_calibration(CFG)
    assert shipped, "la calibration livrée doit être lisible"
    for sector in {s for _, _, s in _SIC_RANGES}:
        assert calibration_key(sector) in shipped["sectors"], sector


def test_an_unknown_sector_has_no_calibration():
    assert sector_calibration("Inconnu", CALIB) == {}


# --------------------------------------------------------------------------- #
#  Lecture de l'archive                                                       #
# --------------------------------------------------------------------------- #

def test_a_missing_archive_yields_an_empty_dict_not_an_exception(tmp_path):
    """Sans calibration le pilier est indisponible, pas une page d'erreur."""
    assert load_calibration(CFG, directory=tmp_path) == {}


def test_a_malformed_archive_is_refused(tmp_path):
    (tmp_path / CFG.calibration_file).write_text('{"pas_de_secteurs": 1}')
    assert load_calibration(CFG, directory=tmp_path) == {}


def test_a_missing_file_falls_back_to_the_latest_quarter(tmp_path):
    (tmp_path / "valuation_2026Q3.json").write_text(json.dumps(CALIB))
    assert load_calibration(CFG, directory=tmp_path)["quarter"] == "2026Q4"


# --------------------------------------------------------------------------- #
#  La forme fermée                                                            #
# --------------------------------------------------------------------------- #

def test_the_closed_form_matches_a_hand_computation():
    """B + B(R0 − r)q/(1 − q), moins la dette nette pour une métrique ROIC."""
    f = book()
    out = intrinsic_value(f, 1.0e11, 1.0, 0.04, CALIB, 1.0e9, CFG)
    assert out.eligible

    base = f.invested_capital                     # 20 + 50 − 10 = 60 Md
    rate = 0.04 + 1.0 * CFG.equity_risk_premium   # 9 %
    r0 = f.roic
    q = 0.828 / (1.0 + rate)
    expected = base + base * (r0 - rate) * q / (1.0 - q) - (2.0e10 - 1.0e10)
    assert out.intrinsic_equity == pytest.approx(expected, rel=1e-12)


def test_the_value_grows_with_the_excess_return():
    low = intrinsic_value(book(ebit=4.0e9), 1.0e11, 1.0, 0.04, CALIB, 1.0e9, CFG)
    high = intrinsic_value(book(ebit=2.0e10), 1.0e11, 1.0, 0.04, CALIB, 1.0e9, CFG)
    assert high.intrinsic_equity > low.intrinsic_equity


def test_the_value_grows_with_persistence():
    patient = {"quarter": "x", "sectors": {"Technology": {"metric": "roic", "phi": 0.95}}}
    brief = {"quarter": "x", "sectors": {"Technology": {"metric": "roic", "phi": 0.30}}}
    a = intrinsic_value(book(), 1.0e11, 1.0, 0.04, patient, 1.0e9, CFG)
    b = intrinsic_value(book(), 1.0e11, 1.0, 0.04, brief, 1.0e9, CFG)
    assert a.intrinsic_equity > b.intrinsic_equity


def test_the_divergence_is_signed_both_ways():
    """Tout l'intérêt : l'écart MM ne pouvait être que ≤ 0."""
    cheap = intrinsic_value(book(), 1.0e10, 1.0, 0.04, CALIB, 1.0e9, CFG)
    rich = intrinsic_value(book(), 1.0e12, 1.0, 0.04, CALIB, 1.0e9, CFG)
    assert cheap.divergence_pct > 0 and rich.divergence_pct < 0


def test_a_return_equal_to_its_cost_is_worth_exactly_the_capital_base():
    """Aucun excédent, aucune création de valeur au-delà du capital."""
    f = book()
    rate = 0.04 + 1.0 * CFG.equity_risk_premium
    ebit = rate * f.invested_capital / (1.0 - 0.21)
    out = intrinsic_value(book(ebit=ebit), 1.0e11, 1.0, 0.04, CALIB, 1.0e9, CFG)
    assert out.intrinsic_equity == pytest.approx(
        f.invested_capital - f.net_debt, rel=1e-9,
    )


# --------------------------------------------------------------------------- #
#  Les refus, avec leur raison                                                #
# --------------------------------------------------------------------------- #

def test_a_sector_without_a_metric_is_refused_with_its_reason():
    """Les services publics : φ = −0,21, R² = 0,065 — aucune persistance.

    Économiquement cohérent : un rendement régulé est fixé par le régulateur,
    donc les écarts transversaux ne persistent pas.
    """
    out = intrinsic_value(book(sector="Utilities"), 1.0e11, 1.0, 0.04, CALIB, 1.0e9, CFG)
    assert not out.eligible and math.isnan(out.intrinsic_equity)
    assert "métrique exploitable" in out.reason


def test_an_unknown_sector_is_refused():
    out = intrinsic_value(book(sector="Inconnu"), 1.0e11, 1.0, 0.04, CALIB, 1.0e9, CFG)
    assert not out.eligible and out.reason


def test_a_return_outside_the_plausible_band_is_refused():
    """Au-delà, le dénominateur s'est effondré : le chiffre est un artefact."""
    out = intrinsic_value(
        book(ebit=5.0e11), 1.0e11, 1.0, 0.04, CALIB, 1.0e9, CFG,
    )
    assert not out.eligible and "hors de la bande plausible" in out.reason


def test_non_positive_invested_capital_is_refused():
    out = intrinsic_value(
        book(total_equity=-5.0e10, cash=5.0e10), 1.0e11, 1.0, 0.04, CALIB, 1.0e9, CFG,
    )
    assert not out.eligible and "Capital investi" in out.reason


def test_negative_common_equity_is_refused_on_a_roe_sector():
    out = intrinsic_value(
        book(sector="Financials", equity_common_avg=-1.0e9, equity_common=-1.0e9,
             total_equity=-1.0e9),
        1.0e11, 1.0, 0.04, CALIB, 1.0e9, CFG,
    )
    assert not out.eligible and "Capitaux propres communs" in out.reason


def test_no_market_cap_means_no_comparison():
    out = intrinsic_value(book(), NAN, 1.0, 0.04, CALIB, 1.0e9, CFG)
    assert not out.eligible and "Capitalisation" in out.reason
    assert math.isfinite(out.intrinsic_equity)   # la valeur, elle, est calculée


def test_an_invalid_persistence_is_refused():
    broken = {"quarter": "x", "sectors": {"Technology": {"metric": "roic", "phi": 1.4}}}
    out = intrinsic_value(book(), 1.0e11, 1.0, 0.04, broken, 1.0e9, CFG)
    assert not out.eligible and "Persistance" in out.reason


# --------------------------------------------------------------------------- #
#  Base de capital par secteur                                                #
# --------------------------------------------------------------------------- #

def test_a_lender_is_valued_on_equity_not_invested_capital():
    """Le capital investi n'est pas défini pour une banque."""
    out = intrinsic_value(book(sector="Financials"), 1.0e11, 1.0, 0.04, CALIB, 1.0e9, CFG)
    assert out.metric == "roe"
    assert out.capital_base == pytest.approx(4.8e10)
    assert calibration_key("Financials") in LENDERS


def test_a_roic_sector_uses_invested_capital():
    out = intrinsic_value(book(), 1.0e11, 1.0, 0.04, CALIB, 1.0e9, CFG)
    assert out.metric == "roic"
    assert out.capital_base == pytest.approx(6.0e10)


def test_invested_capital_is_immune_to_a_buyback():
    """Sur trésorerie : capitaux propres −X et trésorerie −X, donc inchangé."""
    before = book().invested_capital
    after = book(total_equity=4.0e10, cash=0.0).invested_capital
    assert before == pytest.approx(after)


def test_the_share_price_is_only_set_when_shares_are_known():
    with_shares = intrinsic_value(book(), 1.0e11, 1.0, 0.04, CALIB, 1.0e9, CFG)
    without = intrinsic_value(book(), 1.0e11, 1.0, 0.04, CALIB, NAN, CFG)
    assert math.isfinite(with_shares.fair_value_per_share)
    assert math.isnan(without.fair_value_per_share)


def test_the_constant_capital_base_is_disclosed():
    """La simplification qui domine le résultat doit être dite, pas enfouie."""
    out = intrinsic_value(book(), 1.0e11, 1.0, 0.04, CALIB, 1.0e9, CFG)
    assert any("constante" in note for note in out.notes)
