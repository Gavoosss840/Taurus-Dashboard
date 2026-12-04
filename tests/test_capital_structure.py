"""
Tests de l'écran de crédit Modigliani-Miller.

MM ne valorise plus. Sa valeur non endettée était déduite du cours, si bien que
son écart se réduisait algébriquement à −(détresse + agence)/capitalisation,
donc toujours ≤ 0 : « sous-évaluée » n'est jamais sortie sur le S&P 500, 0 fois
sur 482. Ce que ce module garde est ce qu'un écran MM peut légitimement dire —
ce bilan est fragile — et le bêta d'actif dont le modèle de revenu résiduel a
besoin.
"""

import math

import pytest

from taurus_core.capital_structure import (
    LENDER_SECTORS,
    SECTOR_DISTRESS_RATE,
    credit_screen,
    credit_spread,
    debt_beta,
    distress_rate,
    unlever_beta,
    unlevered_cost_of_capital,
)
from taurus_core.config import ValuationConfig

CFG = ValuationConfig()


def firm(**overrides) -> dict:
    """Société rentable et modérément endettée ; les variantes la déforment."""
    base = dict(
        total_debt=2.0e10,
        total_equity=5.0e10,
        total_assets=1.2e11,
        cash=1.0e10,
        ebit=1.2e10,
        interest_expense=8.0e8,
        tax_rate=0.21,
        fcf=9.0e9,
        sector="Information Technology",
    )
    base.update(overrides)
    return base


# --------------------------------------------------------------------------- #
#  Taux sectoriels, spread, bêta de dette                                      #
# --------------------------------------------------------------------------- #

def test_distress_rate_is_sector_specific():
    assert distress_rate("Information Technology", CFG) > distress_rate("Utilities", CFG)
    assert distress_rate("Inconnu du barème", CFG) == SECTOR_DISTRESS_RATE["Unknown"]


def test_credit_spread_grows_with_leverage_and_is_capped():
    assert credit_spread(0.2, CFG) < credit_spread(1.0, CFG) < credit_spread(3.0, CFG)
    assert credit_spread(50.0, CFG) <= 0.10


def test_debt_beta_grows_with_the_spread_and_is_capped():
    assert debt_beta(0.01, CFG) < debt_beta(0.05, CFG)
    assert debt_beta(1.0, CFG) <= 0.4


def test_unlever_beta_reduces_beta_when_debt_is_present():
    assert unlever_beta(1.2, 5.0e10, 1.0e11, 0.21) < 1.2


def test_unlever_beta_is_identity_without_debt():
    assert unlever_beta(1.1, 0.0, 1.0e11, 0.21) == pytest.approx(1.1)


def test_unlever_beta_is_undefined_without_equity():
    assert math.isnan(unlever_beta(1.1, 1.0e10, 0.0, 0.21))


def test_cost_of_capital_stays_above_the_risk_free_rate():
    assert unlevered_cost_of_capital(0.0, CFG) > CFG.risk_free_rate_annual
    assert unlevered_cost_of_capital(float("nan"), CFG) > CFG.risk_free_rate_annual


# --------------------------------------------------------------------------- #
#  L'écran lui-même                                                            #
# --------------------------------------------------------------------------- #

def test_a_sound_balance_sheet_carries_no_credit_risk():
    out = credit_screen(firm(), 1.0e11, 0.28, 1.1, CFG)
    assert out is not None
    assert not out.credit_risk and out.credit_reason == ""


def test_thin_interest_coverage_is_flagged():
    out = credit_screen(firm(interest_expense=1.0e10), 1.0e11, 0.28, 1.1, CFG)
    assert out.interest_coverage < CFG.min_interest_coverage
    assert out.credit_risk and "Couverture des intérêts" in out.credit_reason


def test_an_operating_loss_with_debt_is_flagged():
    """Et le calcul ne s'interrompt plus : c'est le cas que l'écran doit dire."""
    out = credit_screen(firm(ebit=-1.0e9), 1.0e11, 0.28, 1.1, CFG)
    assert out is not None
    assert out.credit_risk and "négatif" in out.credit_reason


def test_a_negative_ebit_no_longer_aborts_the_screen():
    """L'ancien `mm_valuation` renvoyait None : la fragilité restait muette."""
    assert credit_screen(firm(ebit=-5.0e9, total_debt=0.0), 1.0e11, 0.28, 1.1, CFG) is not None


# Les capitaux propres doivent rester d'un ordre comparable à la dette pour
# que la probabilité de défaut monte : la volatilité d'actif est dé-leviérisée
# par E/(E+D), donc des capitaux propres minuscules l'écrasent et font
# paradoxalement RECULER la probabilité. D'où une dette de 400 Md, une
# capitalisation de 80 Md et une volatilité de 150 % : PD mesurée à 23,4 %.
STRESSED = dict(total_debt=4.0e11, cash=0.0, total_equity=5.0e10,
                ebit=1.2e10, interest_expense=8.0e8, fcf=1.0e9)
STRESSED_CAP, STRESSED_VOL = 8.0e10, 1.5


def test_a_high_default_probability_is_flagged():
    out = credit_screen(firm(**STRESSED), STRESSED_CAP, STRESSED_VOL, 1.6, CFG)
    assert out.prob_default > CFG.max_prob_default
    assert out.credit_risk and "défaut" in out.credit_reason


def test_no_market_cap_means_no_screen():
    assert credit_screen(firm(), float("nan"), 0.28, 1.1, CFG) is None
    assert credit_screen(firm(), 0.0, 0.28, 1.1, CFG) is None


# --------------------------------------------------------------------------- #
#  L'exemption des prêteurs                                                    #
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("sector", sorted(LENDER_SECTORS))
def test_interest_cover_does_not_apply_to_a_lender(sector):
    """La charge d'intérêts d'une banque est le coût de sa matière première.

    EBIT / intérêts est structurellement bas pour toute banque existante : le
    test condamnerait le secteur entier. Mesuré en direct : JPM 0,76×,
    BAC 0,51×, GS 0,33×, WFC 0,77× — tous sous le seuil de 1,5×.
    """
    row = firm(sector=sector, ebit=7.0e10, interest_expense=7.9e10)
    out = credit_screen(row, 6.0e11, 0.25, 1.0, CFG)
    assert out.interest_coverage < CFG.min_interest_coverage
    assert out.is_lender and not out.credit_risk


def test_the_same_balance_sheet_outside_a_lender_sector_is_flagged():
    row = firm(sector="Industrials", ebit=7.0e10, interest_expense=7.9e10)
    out = credit_screen(row, 6.0e11, 0.25, 1.0, CFG)
    assert not out.is_lender and out.credit_risk


def test_a_lender_is_still_screened_on_its_default_probability():
    """L'exemption couvre la couverture des intérêts, pas l'insolvabilité."""
    out = credit_screen(
        firm(sector="Financials", **STRESSED), STRESSED_CAP, STRESSED_VOL, 1.6, CFG,
    )
    assert out.is_lender and out.credit_risk
    assert "défaut" in out.credit_reason


# --------------------------------------------------------------------------- #
#  Ce que le revenu résiduel vient chercher ici                                #
# --------------------------------------------------------------------------- #

def test_the_screen_returns_an_asset_beta_and_its_cost_of_capital():
    out = credit_screen(firm(), 1.0e11, 0.28, 1.2, CFG)
    assert 0.0 < out.unlevered_beta < 1.2          # dé-leviérisé
    assert out.discount_rate > CFG.risk_free_rate_annual


def test_a_missing_beta_falls_back_to_the_configured_default():
    out = credit_screen(firm(), 1.0e11, 0.28, float("nan"), CFG)
    assert out.unlevered_beta == CFG.default_unlevered_beta
    assert any("Bêta de marché non estimable" in n for n in out.notes)


def test_negative_book_equity_does_not_explode_the_leverage_ratio():
    out = credit_screen(firm(total_equity=-5.0e9), 1.0e11, 0.28, 1.1, CFG)
    assert out.leverage_ratio <= 10.0
    assert any("Capitaux propres comptables négatifs" in n for n in out.notes)


def test_unreported_interest_is_imputed_not_ignored():
    out = credit_screen(firm(interest_expense=0.0), 1.0e11, 0.28, 1.1, CFG)
    assert out.interest_imputed
    assert math.isfinite(out.interest_coverage)
