"""Tests de l'orchestrateur : agrégation des piliers et verdict.

Les fournisseurs de données sont remplacés par des doublures : ces tests ne
touchent jamais le réseau et restent donc reproductibles.
"""

import math

import numpy as np
import pandas as pd
import pytest

from taurus_core import valuation
from taurus_core.config import ValuationConfig
from taurus_core.providers.fundamentals import Fundamentals
from taurus_core.providers.prices import PriceHistory
from taurus_core.providers.quotes import Quote
from taurus_core.valuation import (
    InvalidTickerError,
    Pillar,
    TickerError,
    VERDICT_FAIR,
    VERDICT_OVERVALUED,
    VERDICT_UNDERVALUED,
    _combine,
    _verdict_from_score,
    analyze,
    normalise_ticker,
)

CFG = ValuationConfig()

# Les facteurs synthétiques présentent un mois très volatil qui déclenche le
# régime de krach : la moitié du poids du momentum bascule alors sur l'alpha,
# ce qui change les seuils et rend certains scénarios inatteignables. Les tests
# qui portent sur la zone d'achat le neutralisent pour isoler ce qu'ils mesurent.
CFG_CALM = ValuationConfig(momentum_crash_dampen=False)


# ── Doublures ────────────────────────────────────────────────────────────

def build_factors(n_months: int = 84, seed: int = 4) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    index = pd.date_range("2019-01-31", periods=n_months, freq="ME")
    return pd.DataFrame(
        {
            "Mkt-RF": rng.normal(0.006, 0.040, n_months),
            "SMB": rng.normal(0.001, 0.020, n_months),
            "HML": rng.normal(0.001, 0.024, n_months),
            "RMW": rng.normal(0.002, 0.017, n_months),
            "CMA": rng.normal(0.001, 0.015, n_months),
            "RF": np.full(n_months, 0.0035),
        },
        index=index,
    )


def build_prices(factors: pd.DataFrame, alpha: float = 0.002,
                 beta: float = 1.0, seed: int = 9) -> PriceHistory:
    rng = np.random.default_rng(seed)
    returns = (
        alpha + beta * factors["Mkt-RF"].values + factors["RF"].values
        + rng.normal(0.0, 0.02, len(factors))
    )
    prices = 100.0 * np.cumprod(1.0 + returns)
    series = pd.Series(prices, index=factors.index)
    return PriceHistory(series, source="doublure", last_price=float(prices[-1]))


def build_fundamentals(**overrides) -> Fundamentals:
    data = Fundamentals(ticker="TEST", source="doublure")
    data.company_name = "Société de test"
    data.sector = "Industrials"
    data.total_debt = 2.0e10
    data.total_equity = 5.0e10
    data.total_assets = 1.2e11
    data.cash = 1.0e10
    data.ebit = 1.2e10
    data.interest_expense = 8.0e8
    data.revenue = 6.0e10
    data.net_income = 8.0e9
    data.fcf = 9.0e9
    data.tax_rate = 0.21
    data.shares_outstanding = 1.0e9
    # Champs du modèle de revenu résiduel. Sans eux, le secteur « Industrials »
    # est valorisé sur le ROE et ressortirait « non calculable ».
    data.effective_tax_rate = 0.21
    data.tax_rate_source = "effectif"
    data.equity_common = 5.0e10
    data.equity_common_prev = 4.6e10
    data.equity_common_avg = 4.8e10
    data.net_income_common = 8.0e9
    data.roe = 8.0e9 / 4.8e10
    for key, value in overrides.items():
        setattr(data, key, value)
    # Un override d'`ebit` vise le rendement sur capital : on le répercute sur
    # le résultat et donc sur le ROE, pour que les deux métriques racontent la
    # même histoire quel que soit le secteur de la doublure.
    if "ebit" in overrides and "roe" not in overrides:
        data.net_income_common = data.ebit * (1.0 - data.tax_rate)
        data.roe = (data.net_income_common / data.equity_common_avg
                    if data.equity_common_avg else float("nan"))
    return data


def build_fair_value(price: float, **overrides) -> dict:
    """Réponse typique de `taurus.fair_value`, en mode estimé.

    Les ordres de grandeur sont ceux mesurés en direct sur AAPL : juste valeur
    113,60 dans une fourchette 96,32-135,42, soit ±17,2 %, un WACC de 12,38 %
    et 43 % du prix venant de la perpétuité.
    """
    fair = price * 0.62
    data = {
        "ticker": "TEST",
        "ok": True,
        "reason": "",
        "mode": "estimated",
        "currency": "USD",
        "fair_value": fair,
        "low": fair * 0.85,
        "high": fair * 1.19,
        "band_pct": 17.2,
        "price": price,
        "upside_pct": (fair / price - 1.0) * 100.0,
        "wacc": 0.1238,
        "cost_of_equity": 0.1251,
        "growth": 0.1106,
        "growth_source": "trend",
        "terminal_share": 0.4255,
        "implied_growth": 0.1680,
        "growth_gap_pts": 5.74,
        "beta_source": "sector pool, re-levered, Blume",
        "universe": "sp500",
        "notes": ["SMB/HML/RMW/CMA omitted: no sector pool for a single ticker"],
    }
    data.update(overrides)
    return data


def build_quote(market_cap: float = 1.0e11, **overrides) -> Quote:
    data = {
        "market_cap": market_cap,
        "currency": "USD",
        "sector": "Industrials",
        "source": "doublure",
    }
    data.update(overrides)
    return Quote(**data)


@pytest.fixture
def stub_providers(monkeypatch):
    """Installe des fournisseurs déterministes et renvoie leur état mutable.

    Couvre toute la chaîne — cours, facteurs, fondamentaux, cotation, change —
    pour qu'aucun test ne touche le réseau.
    """
    factors = build_factors()
    prices = build_prices(factors)
    state = {
        "prices": prices,
        "factors": factors,
        "fundamentals": build_fundamentals(),
        # Capitalisation cohérente avec la doublure de cours et d'actions.
        "quote": build_quote(prices.last_price * 1.0e9),
        # Réponse de `taurus.fair_value`. Sans doublure, l'analyse importerait
        # le module de l'algorithme, qui télécharge le panel entier de son
        # univers au premier appel : une suite de tests ne doit pas faire ça.
        "fair_value": build_fair_value(prices.last_price),
    }
    monkeypatch.setattr(
        valuation.prices_provider, "get_monthly_prices",
        lambda ticker, cfg=CFG, failures=None: state["prices"],
    )
    monkeypatch.setattr(
        valuation.factors_provider, "get_ff5_factors",
        lambda region="north_america", cfg=CFG: state["factors"],
    )
    monkeypatch.setattr(
        valuation.fundamentals_provider, "get_fundamentals",
        lambda ticker, cfg=CFG: state["fundamentals"],
    )
    monkeypatch.setattr(
        valuation.quotes_provider, "get_quote",
        lambda ticker, cfg=CFG: state["quote"],
    )
    monkeypatch.setattr(
        valuation.fair_value_bridge, "estimate",
        lambda ticker, **kw: state["fair_value"],
    )
    return state


# ── Validation du ticker ─────────────────────────────────────────────────

@pytest.mark.parametrize("raw,expected", [
    ("aapl", "AAPL"), ("  msft ", "MSFT"), ("brk-b", "BRK-B"), ("BRK.B", "BRK.B"),
    # Places locales : le suffixe fait partie du ticker.
    ("mc.pa", "MC.PA"), ("7203.t", "7203.T"), ("0700.hk", "0700.HK"),
    ("reliance.ns", "RELIANCE.NS"),
])
def test_normalise_ticker_accepts_valid_forms(raw, expected):
    assert normalise_ticker(raw) == expected


@pytest.mark.parametrize("raw", ["", "   ", "@@@", "A B", "A" * 17, "-ABC"])
def test_normalise_ticker_rejects_invalid_forms(raw):
    with pytest.raises(InvalidTickerError):
        normalise_ticker(raw)


def test_invalid_ticker_is_a_ticker_error():
    """Le code appelant peut n'attraper que TickerError."""
    assert issubclass(InvalidTickerError, TickerError)


# ── Seuils du verdict ────────────────────────────────────────────────────

@pytest.mark.parametrize("score,expected", [
    (1.50, VERDICT_UNDERVALUED), (0.75, VERDICT_UNDERVALUED),
    (0.49, VERDICT_FAIR), (0.00, VERDICT_FAIR), (-0.49, VERDICT_FAIR),
    (-0.75, VERDICT_OVERVALUED), (-1.50, VERDICT_OVERVALUED),
])
def test_verdict_thresholds(score, expected):
    verdict, _ = _verdict_from_score(score, CFG)
    assert verdict == expected


def test_strong_qualifier_beyond_one():
    _, moderate = _verdict_from_score(0.70, CFG)
    _, strong = _verdict_from_score(1.40, CFG)
    assert "fortement" not in moderate.lower()
    assert "fortement" in strong.lower()


# ── Agrégation des piliers ───────────────────────────────────────────────

def make_pillar(key, score, weight, available=True):
    return Pillar(key=key, name=key, score=score, weight=weight,
                  available=available, headline="", verdict="", explanation="")


def test_combine_is_the_weighted_average():
    pillars = [
        make_pillar("alpha", 1.0, 0.40),
        make_pillar("capital_structure", -1.0, 0.30),
        make_pillar("momentum", 0.5, 0.30),
    ]
    assert _combine(pillars, False, CFG) == pytest.approx(0.4 - 0.3 + 0.15)


def test_missing_pillar_weight_is_redistributed():
    """Un signal absent n'est pas un signal neutre.

    Le compter comme un zéro diluerait mécaniquement les piliers disponibles
    vers le verdict « au juste prix ».
    """
    pillars = [
        make_pillar("alpha", 1.0, 0.40),
        make_pillar("capital_structure", 0.0, 0.30, available=False),
        make_pillar("momentum", 1.0, 0.30),
    ]
    # Sans redistribution : 0,40 + 0,30 = 0,70. Avec : 1,00.
    assert _combine(pillars, False, CFG) == pytest.approx(1.0)


def test_crash_regime_shifts_weight_from_momentum_to_alpha():
    """En régime de krach, la moitié du poids du momentum passe à l'alpha."""
    pillars = [
        make_pillar("alpha", 1.0, 0.40),
        make_pillar("capital_structure", 0.0, 0.30),
        make_pillar("momentum", -1.0, 0.30),
    ]
    calm = _combine(pillars, False, CFG)
    crash = _combine(pillars, True, CFG)
    # Le momentum étant négatif et l'alpha positif, l'amortissement remonte
    # le score : 0,40−0,30 = 0,10 devient 0,55−0,15 = 0,40.
    assert crash > calm
    assert crash == pytest.approx(0.55 - 0.15)


def test_combine_returns_zero_without_any_pillar():
    pillars = [make_pillar("alpha", 1.0, 0.40, available=False)]
    assert _combine(pillars, False, CFG) == 0.0


# ── Analyse complète ─────────────────────────────────────────────────────

def test_analyze_returns_three_pillars(stub_providers):
    result = analyze("TEST", CFG)
    assert [p.key for p in result.pillars] == [
        "alpha", "valuation", "momentum",
    ]
    assert result.ticker == "TEST"
    assert result.company_name == "Société de test"


def test_analyze_is_undervalued_when_cheap(stub_providers):
    """Un alpha franc et un momentum porteur emportent le verdict.

    Le pilier de valorisation ne pèse plus : son niveau est dominé par
    l'absence des incorporels dans la base de capital comptable. Le verdict
    repose donc sur l'alpha et le momentum, et son poids leur est reporté.
    """
    stub_providers["fundamentals"] = build_fundamentals(ebit=4.0e10)
    stub_providers["prices"] = build_prices(
        stub_providers["factors"], alpha=0.010, beta=1.0,
    )
    result = analyze("TEST", CFG)

    assert result.verdict == VERDICT_UNDERVALUED
    # Il y a désormais un écart au juste prix, puisque `taurus.fair_value`
    # produit un prix depuis l'EBIT — mais il ne pèse pas sur le verdict.
    assert math.isfinite(result.upside_pct)


def test_the_valuation_pillar_never_scores(stub_providers):
    """La garantie structurelle : ce pilier ne peut plus emporter de verdict.

    Son niveau est dominé par l'absence des incorporels — l'algo a mesuré que
    justifier le multiple médian du CAC 40 exigerait une persistance
    supérieure à 1, valeur à laquelle la série diverge. Un rendement sur
    capital spectaculaire ne doit donc pas produire un signal d'achat.
    """
    stub_providers["fundamentals"] = build_fundamentals(ebit=4.0e10)
    result = analyze("TEST", CFG)

    pillar = next(p for p in result.pillars if p.key == "valuation")
    assert pillar.score == 0.0
    assert pillar.available is False
    assert pillar.details.get("scores_verdict") is False
    # Mais il reste informatif : le prix ET sa fourchette sont exposés.
    assert pillar.details.get("fair_value") is not None
    assert pillar.details.get("low") is not None
    assert pillar.details.get("high") is not None


def test_analyze_is_overvalued_when_the_measured_pillars_say_so(stub_providers):
    """Alpha négatif : c'est l'alpha et le momentum qui rendent le verdict."""
    stub_providers["prices"] = build_prices(
        stub_providers["factors"], alpha=-0.012, beta=1.0,
    )
    result = analyze("TEST", CFG)
    assert result.verdict == VERDICT_OVERVALUED


def test_a_derisory_ebit_no_longer_drives_the_verdict(stub_providers):
    """Ce qui a changé : un EBIT dérisoire ne suffit plus à dire surévaluée."""
    stub_providers["fundamentals"] = build_fundamentals(ebit=6.0e8)
    result = analyze("TEST", CFG)
    pillar = next(p for p in result.pillars if p.key == "valuation")
    assert pillar.score == 0.0


def test_analyze_without_fundamentals_still_produces_a_verdict(stub_providers):
    """Le pilier MM manquant ne doit pas bloquer l'analyse."""
    stub_providers["fundamentals"] = None
    result = analyze("TEST", CFG)

    pillar = next(p for p in result.pillars if p.key == "valuation")
    assert pillar.available is False
    assert any("fondamentaux" in w.lower() for w in result.warnings)
    # Les deux autres piliers portent alors tout le poids.
    assert result.confidence < 1.0
    assert result.verdict in (VERDICT_UNDERVALUED, VERDICT_FAIR, VERDICT_OVERVALUED)


def test_analyze_without_prices_raises(stub_providers):
    stub_providers["prices"] = None
    with pytest.raises(TickerError):
        analyze("TEST", CFG)


def test_analyze_warns_when_dividends_are_excluded(stub_providers):
    history = stub_providers["prices"]
    stub_providers["prices"] = PriceHistory(
        history.monthly, source="Nasdaq Data",
        last_price=history.last_price, total_return=False,
    )
    result = analyze("TEST", CFG)
    assert any("dividende" in w.lower() for w in result.warnings)


def test_analyze_without_factors_refuses_rather_than_inventing_a_verdict(stub_providers):
    """Sans facteurs il ne reste rien : l'alpha et le momentum en dépendent.

    Le pilier de valorisation ne rend pas de verdict à lui seul, donc publier
    « au juste prix » ici serait un verdict sans aucune mesure derrière.
    """
    stub_providers["factors"] = None
    with pytest.raises(TickerError) as excinfo:
        analyze("TEST", CFG)
    assert "Fama-French" in str(excinfo.value)


def test_confidence_drops_with_warnings(stub_providers):
    clean = analyze("TEST", CFG).confidence
    stub_providers["fundamentals"] = build_fundamentals(
        warnings=["données incomplètes", "bilan périmé"],
    )
    noisy = analyze("TEST", CFG).confidence
    assert noisy < clean


def test_a_negative_ebit_is_refused_with_its_reason(stub_providers):
    """L'écran de crédit, lui, continue : c'est le cas qu'il doit signaler."""
    stub_providers["fundamentals"] = build_fundamentals(ebit=-2.0e9)
    result = analyze("TEST", CFG)

    pillar = next(p for p in result.pillars if p.key == "valuation")
    assert pillar.available is False
    assert result.credit is not None and result.credit.credit_risk


def test_summary_reports_divergent_pillars(stub_providers):
    """Le désaccord entre piliers doit apparaître dans la synthèse."""
    result = analyze("TEST", CFG)
    under = [p for p in result.pillars if p.available and p.verdict == VERDICT_UNDERVALUED]
    over = [p for p in result.pillars if p.available and p.verdict == VERDICT_OVERVALUED]
    if under and over:
        assert "divergent" in result.summary.lower()


def test_market_cap_comes_from_the_quote_provider(stub_providers):
    """La capitalisation vient du titre coté, pas de « actions × cours ».

    Un ADR Toyota vaut dix actions ordinaires : reconstituer la capitalisation
    à partir du nombre d'actions publié à la SEC la multiplierait par dix.
    """
    result = analyze("TEST", CFG)
    assert result.market_cap == pytest.approx(stub_providers["quote"].market_cap)


def test_market_cap_falls_back_to_shares_times_price(stub_providers):
    """À défaut de fournisseur de cotation, la reconstitution reprend la main."""
    stub_providers["quote"] = None
    result = analyze("TEST", CFG)
    expected = (
        stub_providers["fundamentals"].shares_outstanding
        * stub_providers["prices"].last_price
    )
    assert result.market_cap == pytest.approx(expected)


def test_filed_sic_sector_wins_over_the_quote_provider(stub_providers):
    """Nasdaq classe Altria, cigarettier, en « Health Care ».

    Le secteur pilote le taux de destruction en faillite du modèle
    Modigliani-Miller — 35 % pour la santé contre 20 % pour la consommation de
    base — l'erreur n'est donc pas cosmétique. Le code SIC déposé à la SEC est
    stable et auditable : il prime.
    """
    stub_providers["fundamentals"] = build_fundamentals(sector="Consumer Staples")
    stub_providers["quote"] = build_quote(1.0e11, sector="Health Care")
    assert analyze("TEST", CFG).sector == "Consumer Staples"


def test_quote_sector_fills_in_when_the_sic_is_unknown(stub_providers):
    stub_providers["fundamentals"] = build_fundamentals(sector="Unknown")
    stub_providers["quote"] = build_quote(1.0e11, sector="Information Technology")
    assert analyze("TEST", CFG).sector == "Information Technology"


def test_region_defaults_to_north_america(stub_providers):
    result = analyze("TEST", CFG)
    assert result.region == "north_america"


def test_region_follows_the_ticker_suffix(stub_providers):
    """Un suffixe de place détermine la région sans ambiguïté."""
    assert analyze("MC.PA", CFG).region == "europe"
    assert analyze("7203.T", CFG).region == "japan"
    assert analyze("0700.HK", CFG).region == "asia_pacific"


def test_region_follows_the_filing_country(stub_providers):
    stub_providers["fundamentals"] = build_fundamentals(country="Japan")
    assert analyze("TEST", CFG).region == "japan"


# ── Devises ──────────────────────────────────────────────────────────────

def test_market_cap_is_displayed_in_the_quote_currency(stub_providers):
    """La capitalisation s'affiche à côté du cours : même devise que lui.

    L'écran Modigliani-Miller raisonne dans la devise des COMPTES — ASML
    publie en euros — mais montrer 544 milliards d'euros sous un symbole
    dollar induirait en erreur.
    """
    from taurus_core.providers import fx as fx_module

    stub_providers["fundamentals"] = build_fundamentals(currency="EUR")
    stub_providers["quote"] = build_quote(1.0e11, currency="USD")
    # 1 USD = 0,90 EUR, donc 1 EUR = 1,111 USD.
    rates = {("USD", "EUR"): 0.90, ("EUR", "USD"): 1.0 / 0.90}
    original = fx_module.latest_rate
    fx_module.latest_rate = lambda a, b, cfg=None: rates.get((a.upper(), b.upper()))
    try:
        result = analyze("TEST", CFG)
    finally:
        fx_module.latest_rate = original

    assert result.currency == "USD"
    # Affichée telle quelle : la cotation est déjà en dollars.
    assert result.market_cap == pytest.approx(1.0e11)


def test_valuation_converts_accounts_to_the_market_cap_currency(stub_providers):
    """Comptes et capitalisation doivent être rapprochés dans une seule devise.

    Sans conversion, la divergence mesurerait la parité de change, pas une
    décote.
    """
    from taurus_core.providers import fx as fx_module

    baseline = analyze("TEST", CFG)

    # Mêmes chiffres, mais déclarés en euros avec une capitalisation en
    # dollars : le rapprochement doit appliquer le taux, donc changer la
    # divergence.
    stub_providers["fundamentals"] = build_fundamentals(currency="EUR")
    rates = {("USD", "EUR"): 0.50, ("EUR", "USD"): 2.0}
    original = fx_module.latest_rate
    fx_module.latest_rate = lambda a, b, cfg=None: rates.get((a.upper(), b.upper()))
    try:
        converted = analyze("TEST", CFG)
    finally:
        fx_module.latest_rate = original

    # La seconde lecture (revenu résiduel, calculée dans le tableau de bord)
    # rapproche comptes et capitalisation : c'est elle qui doit bouger quand
    # la devise des comptes change.
    base_pillar = next(p for p in baseline.pillars if p.key == "valuation")
    conv_pillar = next(p for p in converted.pillars if p.key == "valuation")
    base_div = base_pillar.details.get("residual_income_divergence_pct")
    conv_div = conv_pillar.details.get("residual_income_divergence_pct")
    assert base_div is not None and conv_div is not None
    assert conv_div != pytest.approx(base_div)


def test_missing_exchange_rate_neutralises_the_valuation(stub_providers):
    """Le dollar de Taïwan n'est pas publié par la BCE.

    Supposer la parité comparerait une capitalisation en dollars à des comptes
    en TWD — un facteur trente, silencieusement.
    """
    from taurus_core.providers import fx as fx_module

    stub_providers["fundamentals"] = build_fundamentals(currency="TWD")
    original = fx_module.latest_rate
    fx_module.latest_rate = lambda a, b, cfg=None: None
    try:
        result = analyze("TEST", CFG)
    finally:
        fx_module.latest_rate = original

    pillar = next(p for p in result.pillars if p.key == "valuation")
    assert pillar.details.get("residual_income_divergence_pct") is None
    assert any("change" in w.lower() for w in result.warnings)


# ── Formulation du pilier alpha ──────────────────────────────────────────

def alpha_pillar_for(tstat: float, n_obs: int = 60):
    """Construit le pilier alpha pour un t-stat donné."""
    from taurus_core.alpha import AlphaResult
    from taurus_core.valuation import _build_alpha_pillar

    result = AlphaResult(
        alpha_monthly=0.01, alpha_annual=0.122, alpha_tstat=tstat,
        alpha_stderr=0.01 / max(abs(tstat), 1e-9), t_critical=2.0,
        p_value=0.25, r_squared=0.49, n_obs=n_obs,
        betas={"Mkt-RF": 1.0}, window_start="2021-01-31", window_end="2025-12-31",
    )
    return _build_alpha_pillar(result, CFG)


def test_a_non_significant_alpha_is_not_called_proven():
    """Un t de 1,17 penche sans démontrer.

    Le verdict du pilier suit le score (t / seuil = 0,58, donc au-dessus de
    0,5), mais l'annoncer « sous-évaluée » tout en écrivant « pas
    significatif » était contradictoire à l'écran.
    """
    pillar = alpha_pillar_for(1.17)
    assert pillar.verdict == VERDICT_UNDERVALUED     # le score le justifie
    assert "n'atteint pas le seuil" in pillar.explanation
    assert "penche" in pillar.explanation
    # Et surtout : plus d'affirmation de significativité.
    assert "est statistiquement significatif" not in pillar.explanation


def test_a_significant_alpha_says_so():
    pillar = alpha_pillar_for(2.60)
    assert "statistiquement significatif" in pillar.explanation


def test_a_weak_alpha_is_plainly_noise():
    pillar = alpha_pillar_for(0.38)
    assert pillar.verdict == "NEUTRE"
    assert "distinguer du bruit" in pillar.explanation


def test_months_needed_follows_the_square_root_law():
    """Le t-stat croît comme la racine du nombre d'observations.

    Passer de 1,17 à 2,00 demande de multiplier T par (2,00/1,17)² ≈ 2,9.
    """
    pillar = alpha_pillar_for(1.17, n_obs=60)
    needed = pillar.details["months_for_significance"]
    assert needed == round(60 * (2.0 / 1.17) ** 2)
    assert 165 <= needed <= 180
    assert "ans" in pillar.explanation


def test_no_months_estimate_when_already_significant():
    assert alpha_pillar_for(2.60).details["months_for_significance"] is None


def test_r_squared_is_always_reported():
    for tstat in (0.38, 1.17, 2.60):
        assert "variance des rendements" in alpha_pillar_for(tstat).explanation


# ── Rendement total reconstitué ──────────────────────────────────────────

def dividend_history(prices, quarterly_yield: float = 0.015):
    quarters = prices.index[2::3]
    return pd.Series(prices.reindex(quarters) * quarterly_yield, index=quarters)


def test_price_only_source_triggers_reconstruction(stub_providers):
    """Sans dividendes, l'alpha d'une valeur de rendement est faux de ~0,9 point."""
    history = stub_providers["prices"]
    stub_providers["prices"] = PriceHistory(
        history.monthly, source="Nasdaq Data",
        last_price=history.last_price, total_return=False,
    )
    stub_providers["fundamentals"] = build_fundamentals(
        dividends_per_share=dividend_history(history.monthly),
    )
    result = analyze("TEST", CFG)

    assert result.data_sources.get("dividendes") == "SEC EDGAR (reconstitués)"
    assert any("reconstitués" in w for w in result.warnings)


def test_reconstruction_raises_the_measured_alpha(stub_providers):
    history = stub_providers["prices"]
    price_only = PriceHistory(
        history.monthly, source="Nasdaq Data",
        last_price=history.last_price, total_return=False,
    )

    stub_providers["prices"] = price_only
    stub_providers["fundamentals"] = build_fundamentals()          # sans dividendes
    without = analyze("TEST", CFG)

    stub_providers["fundamentals"] = build_fundamentals(
        dividends_per_share=dividend_history(history.monthly),
    )
    with_dividends = analyze("TEST", CFG)

    alpha_before = next(p for p in without.pillars if p.key == "alpha")
    alpha_after = next(p for p in with_dividends.pillars if p.key == "alpha")
    assert alpha_after.details["alpha_annual"] > alpha_before.details["alpha_annual"]


def test_reconstruction_leaves_price_and_market_cap_alone(stub_providers):
    """Le cours affiché et la capitalisation restent sur la base des cours.

    Seules la régression et le momentum travaillent sur l'indice de rendement
    total : un indice n'est pas un prix de marché.
    """
    history = stub_providers["prices"]
    stub_providers["prices"] = PriceHistory(
        history.monthly, source="Nasdaq Data",
        last_price=history.last_price, total_return=False,
    )
    stub_providers["fundamentals"] = build_fundamentals(
        dividends_per_share=dividend_history(history.monthly),
    )
    result = analyze("TEST", CFG)

    assert result.price == pytest.approx(history.last_price)
    assert result.market_cap == pytest.approx(stub_providers["quote"].market_cap)


def test_warning_survives_when_reconstruction_is_impossible(stub_providers):
    """Exxon ne publie que deux trimestres : l'avertissement doit rester."""
    history = stub_providers["prices"]
    stub_providers["prices"] = PriceHistory(
        history.monthly, source="Nasdaq Data",
        last_price=history.last_price, total_return=False,
    )
    stub_providers["fundamentals"] = build_fundamentals(
        dividends_per_share=dividend_history(history.monthly).iloc[:3],
    )
    result = analyze("TEST", CFG)

    assert "dividendes" not in result.data_sources
    assert any("sous-estimés" in w for w in result.warnings)


def test_total_return_source_is_left_untouched(stub_providers):
    """Yahoo avec `adjclose` fournit déjà un rendement total."""
    result = analyze("TEST", CFG)
    assert "dividendes" not in result.data_sources
    assert not any("dividende" in w.lower() for w in result.warnings)


# ── Message d'échec : la cause, pas une accusation ───────────────────────

def test_a_local_venue_failure_does_not_blame_the_ticker(stub_providers, monkeypatch):
    """« MC.PA » est correct : c'est la source qui manque, pas la saisie.

    Renvoyer « vérifiez le ticker » envoie corriger une saisie qui n'a rien à
    se reprocher, et masque la seule action utile — cotation américaine ou clé
    d'API.
    """
    monkeypatch.delenv("FMP_API_KEY", raising=False)
    stub_providers["prices"] = None
    monkeypatch.setattr(
        valuation.prices_provider, "get_monthly_prices",
        lambda ticker, cfg=CFG, failures=None: None,
    )

    with pytest.raises(TickerError) as excinfo:
        analyze("MC.PA", CFG)

    message = str(excinfo.value)
    assert "place locale" in message
    assert "Vérifiez l'orthographe" not in message
    assert "Financial Modeling Prep" in message


def test_the_message_notes_a_configured_key(stub_providers, monkeypatch):
    monkeypatch.setenv("FMP_API_KEY", "clé-de-test")
    monkeypatch.setattr(
        valuation.prices_provider, "get_monthly_prices",
        lambda ticker, cfg=CFG, failures=None: None,
    )

    with pytest.raises(TickerError) as excinfo:
        analyze("MC.PA", CFG)

    # Inutile de signaler l'absence d'une clé qui est là.
    assert "Aucune clé Financial Modeling Prep n'est configurée" not in str(excinfo.value)


def test_an_unknown_ticker_is_named_as_such(stub_providers, monkeypatch):
    """Quand chaque source répond mais qu'aucune ne connaît le titre."""
    def nothing_found(ticker, cfg=CFG, failures=None):
        if failures is not None:
            failures.update({name: "aucune donnée exploitable"
                             for name in ("yahoo", "nasdaq")})
        return None

    monkeypatch.setattr(valuation.prices_provider, "get_monthly_prices", nothing_found)

    with pytest.raises(TickerError) as excinfo:
        analyze("ZZZQQQ", CFG)

    assert "orthographe" in str(excinfo.value)


def test_a_transient_failure_points_at_the_diagnostic(stub_providers, monkeypatch):
    """Sources injoignables : ni le ticker ni la place ne sont en cause."""
    def unreachable(ticker, cfg=CFG, failures=None):
        if failures is not None:
            failures.update({"yahoo": "ConnectionError", "nasdaq": "Timeout"})
        return None

    monkeypatch.setattr(valuation.prices_provider, "get_monthly_prices", unreachable)

    with pytest.raises(TickerError) as excinfo:
        analyze("AAPL", CFG)

    assert "Diagnostic des sources" in str(excinfo.value)


# ── Zone d'achat : le seuil du verdict traduit en cours ──────────────────

# --------------------------------------------------------------------------- #
#  Aucun prix cible : le modèle ne peut pas en soutenir un                     #
# --------------------------------------------------------------------------- #

def test_a_fair_value_is_emitted_with_its_band(stub_providers):
    """Jamais un nombre nu.

    Un prix sans sa fourchette se lit comme une mesure, et un flux de
    trésorerie actualisé n'en est pas une : en mode estimé la demi-largeur vaut
    15 à 30 %, parce qu'un point de taux déplace la valeur de 15 à 20 % et
    qu'un point EST l'erreur d'estimation ordinaire.
    """
    result = analyze("TEST", CFG)
    assert math.isfinite(result.fair_value)
    assert math.isfinite(result.fair_value_low)
    assert math.isfinite(result.fair_value_high)
    assert result.fair_value_low < result.fair_value < result.fair_value_high
    assert math.isfinite(result.fair_value_band_pct)


def test_the_rate_that_produced_the_price_is_exposed(stub_providers):
    """« Surévaluée de 40 % » veut dire « si ce taux est le bon »."""
    result = analyze("TEST", CFG)
    assert math.isfinite(result.required_return_used)
    assert result.valuation_mode in ("estimated", "required")


def test_no_buy_zone_is_emitted(stub_providers):
    """Un prix existe, mais le traduire en seuil en ferait un verdict.

    Mesuré en amont sur le S&P 500, la juste valeur médiane de ce modèle
    ressort à 0,58× le prix : le niveau absolu n'est pas tranché, seul le
    classement entre titres est robuste. Nommer le bas de la fourchette « zone
    d'achat » en ferait un déclencheur que le modèle ne soutient pas.
    """
    result = analyze("TEST", CFG)
    assert math.isnan(result.buy_below)
    assert math.isnan(result.sell_above)
    assert result.buy_below_reason == "fourchette_affichee"


def test_a_quota_failure_is_named_as_such(stub_providers):
    """« no growth estimate » est le symptôme du quota, pas une propriété.

    Mesuré : le même titre a été valorisé puis refusé pour ce motif à trois
    appels d'intervalle, le temps que le quota du fournisseur tombe.
    """
    stub_providers["fair_value"] = {
        "ticker": "TEST", "ok": False, "mode": "estimated",
        "reason": "no growth estimate: the panel carries neither a multi-year "
                  "trend nor a usable year-on-year change",
    }
    result = analyze("TEST", CFG)
    pillar = next(p for p in result.pillars if p.key == "valuation")
    assert pillar.details.get("likely_quota") is True
    assert "quota" in pillar.explanation.lower()
    assert math.isnan(result.fair_value)


def test_a_bank_is_refused_with_the_reason_the_model_gives(stub_providers):
    """Un établissement financier n'a pas d'EBIT au sens industriel."""
    stub_providers["fair_value"] = {
        "ticker": "TEST", "ok": False, "mode": "estimated", "reason": "no EBIT",
    }
    result = analyze("TEST", CFG)
    pillar = next(p for p in result.pillars if p.key == "valuation")
    assert "établissement financier" in pillar.explanation
    assert math.isnan(result.fair_value)


def test_the_module_being_absent_is_said_with_its_remedy(stub_providers):
    """Pas de repli silencieux sur un modèle que l'algorithme a abandonné."""
    stub_providers["fair_value"] = None
    result = analyze("TEST", CFG)
    pillar = next(p for p in result.pillars if p.key == "valuation")
    assert "TAURUS_PATH" in pillar.explanation
    assert any("TAURUS_PATH" in w for w in result.warnings)


def test_the_models_own_notes_reach_the_warnings(stub_providers):
    """La troisième limite : SMB/HML/RMW/CMA omis pour un titre isolé."""
    result = analyze("TEST", CFG)
    assert any("SMB/HML/RMW/CMA" in w for w in result.warnings)


def test_a_cheaper_price_no_longer_moves_the_verdict(stub_providers):
    """Les piliers qui comptent mesurent des RENDEMENTS, pas un niveau.

    L'alpha porte sur quarante-huit mois et le momentum sur douze mois arrêtés
    il y a un mois : un prix hypothétique aujourd'hui ne les réécrit pas. Il
    n'existe donc aucun cours auquel le verdict basculerait, et prétendre le
    contraire reviendrait à inventer une zone d'achat.
    """
    baseline = analyze("TEST", CFG)
    stub_providers["quote"] = build_quote(market_cap=1.0e11 / 3.0)
    cheaper = analyze("TEST", CFG)
    assert cheaper.composite_score == pytest.approx(baseline.composite_score)


# --------------------------------------------------------------------------- #
#  Vérification croisée de la capitalisation                                   #
# --------------------------------------------------------------------------- #

def test_a_depositary_ratio_is_flagged(stub_providers):
    """Trois erreurs se détectent par la même mesure.

    Une devise mal étiquetée, un certificat de dépôt dont le ratio n'est pas 1,
    et un nombre d'actions portant sur une autre ligne déplacent tous le
    rapport entre la capitalisation publiée et le produit actions × cours.
    Mesuré en direct sur Toyota : facteur 11,1 — un ADR vaut dix actions.
    """
    # Dix fois trop d'actions pour la capitalisation publiée.
    stub_providers["fundamentals"] = build_fundamentals(shares_outstanding=1.0e10)
    result = analyze("TEST", CFG)
    assert any("actions × cours" in w for w in result.warnings)


def test_a_coherent_pair_is_not_flagged(stub_providers):
    """La capitalisation de la doublure et son cours sont cohérents."""
    result = analyze("TEST", CFG)
    assert not any("actions × cours" in w for w in result.warnings)


def test_the_published_market_cap_is_still_the_one_used(stub_providers):
    """On signale, on ne corrige pas : on ne sait pas laquelle a tort."""
    published = stub_providers["quote"].market_cap
    stub_providers["fundamentals"] = build_fundamentals(shares_outstanding=1.0e10)
    result = analyze("TEST", CFG)
    assert result.market_cap == pytest.approx(published)


# --------------------------------------------------------------------------- #
#  Le mode exigé, et l'unité du prix                                           #
# --------------------------------------------------------------------------- #

def test_the_normalised_price_is_what_reaches_the_module(stub_providers):
    """L'unité principale, pas la sous-unité de cotation.

    Le module calcule sa juste valeur par action depuis les comptes, donc dans
    l'unité principale de la devise de publication. Mesuré sur Shell : un prix
    en pence donne un écart de −98,4 %, le même prix en livres +60,9 %. La
    documentation de l'amont demande l'inverse ; le code et la mesure disent
    ceci, et une erreur de cent sur chaque titre londonien n'est pas une
    nuance.
    """
    seen = {}

    def spy(ticker, **kw):
        seen.update(kw)
        return build_fair_value(kw.get("price") or 100.0)

    # La doublure du fixture est remplacée par un espion, via le même point
    # d'attache, pour qu'elle soit restaurée en fin de test.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(valuation.fair_value_bridge, "estimate", spy)
        result = analyze("TEST", CFG)

    # `price` de l'analyse est déjà normalisé par `fx.normalise_currency` :
    # c'est lui qui doit partir, pas le cours brut en sous-unité.
    assert seen["price"] == pytest.approx(result.price)


def test_a_band_note_is_treated_as_a_configuration_error(stub_providers):
    """Il est non vide exactement quand le calcul est parti en mode estimé.

    Ce mode fait 15 à 30 % de fourchette par construction et télécharge le
    panel entier d'un univers : ce n'est pas une remarque, c'est une erreur de
    réglage du tableau de bord.
    """
    stub_providers["fair_value"] = build_fair_value(
        100.0, mode="estimated",
        band_note="estimated-rate mode: the band is wide BY CONSTRUCTION",
    )
    result = analyze("TEST", CFG)
    assert any("Erreur de configuration" in w for w in result.warnings)
    assert any("TAURUS_REQUIRED_RETURN" in w for w in result.warnings)


def test_the_required_mode_says_where_the_rate_came_from(stub_providers):
    stub_providers["fair_value"] = build_fair_value(
        100.0, mode="required", rate_source="configuration", band_note="",
    )
    pillar = next(p for p in analyze("TEST", CFG).pillars if p.key == "valuation")
    assert "que vous avez fixé" in pillar.explanation


def test_the_estimated_mode_is_flagged_as_the_wrong_one(stub_providers):
    stub_providers["fair_value"] = build_fair_value(100.0, mode="estimated")
    pillar = next(p for p in analyze("TEST", CFG).pillars if p.key == "valuation")
    assert "ATTENTION" in pillar.explanation
    assert "TAURUS_REQUIRED_RETURN" in pillar.explanation


def test_the_gap_is_presented_as_a_rank_not_a_verdict(stub_providers):
    """Au taux exigé presque tout ressort surévalué : c'est mécanique."""
    pillar = next(p for p in analyze("TEST", CFG).pillars if p.key == "valuation")
    assert "RANG" in pillar.explanation
    assert "moins chère des sept" in pillar.explanation


def test_a_terminal_share_above_three_quarters_reaches_the_warnings(stub_providers):
    """Toyota : +40,5 % avec ±1,9 % de fourchette et 87 % de valeur terminale.

    Sans la note, ça ressemble à une occasion sûre.
    """
    stub_providers["fair_value"] = build_fair_value(
        100.0, terminal_share=0.87,
        notes=["terminal value is 87% of the answer: this price is mostly an "
               "assumption about perpetual growth"],
    )
    result = analyze("TEST", CFG)
    assert any("87%" in w for w in result.warnings)
    pillar = next(p for p in result.pillars if p.key == "valuation")
    assert pillar.details["terminal_share"] == pytest.approx(0.87)


def test_the_region_comes_from_the_module_not_from_a_mapping(stub_providers):
    stub_providers["fair_value"] = build_fair_value(100.0, region="Japan")
    pillar = next(p for p in analyze("TEST", CFG).pillars if p.key == "valuation")
    assert pillar.details["region"] == "Japan"


def test_an_asymmetric_band_is_accepted(stub_providers):
    """Quand la croissance est plafonnée, la fourchette devient asymétrique.

    Mesuré sur Shell : low et fair_value confondus à 61,65. Elle est alors plus
    ÉTROITE sans être plus sûre, et `notes` le dit.
    """
    stub_providers["fair_value"] = build_fair_value(
        100.0, fair_value=61.652, low=61.652, high=66.773, band_pct=4.15,
        notes=["growth capped from -11.1% to 0.0% (cannot exceed ROIC 15.2%)"],
    )
    result = analyze("TEST", CFG)
    assert result.fair_value_low == pytest.approx(result.fair_value)
    assert any("capped" in w for w in result.warnings)


def test_the_rate_shown_is_the_required_one_not_the_wacc(stub_providers):
    """Le WACC mêle le coût de la dette : il n'est pas le seuil.

    Mesuré au même taux exigé, Shell ressort à 9,04 % de WACC et Microsoft à
    10,68 % — l'écart vient de leur dette, pas d'une décision. Afficher le WACC
    sous le libellé « taux exigé » laisserait croire que le seuil change d'un
    titre à l'autre.
    """
    stub_providers["fair_value"] = build_fair_value(
        100.0, mode="required", cost_of_equity=0.1079, wacc=0.0904,
    )
    result = analyze("TEST", CFG)
    assert result.required_return_used == pytest.approx(0.1079)
    pillar = next(p for p in result.pillars if p.key == "valuation")
    assert pillar.details["wacc"] == pytest.approx(0.0904)
    assert pillar.details["cost_of_equity"] == pytest.approx(0.1079)
    assert "9.04" in pillar.explanation or "9,04" in pillar.explanation


def test_the_summary_does_not_turn_the_gap_into_a_verdict(stub_providers):
    """Live Nation : « sous-évaluée » à côté d'un « potentiel de −83 % ».

    Les deux phrases répondent à deux questions différentes — le verdict vient
    de l'alpha et du momentum, l'écart vient d'un flux actualisé au taux exigé
    auquel presque tout ressort surévalué. Les juxtaposer dans la même phrase
    les faisait se contredire.
    """
    stub_providers["fair_value"] = build_fair_value(
        195.93, fair_value=32.97, low=30.49, high=33.17, band_pct=4.06,
        upside_pct=-83.17, mode="required",
    )
    result = analyze("TEST", CFG)
    assert "potentiel" not in result.summary
    assert "Modigliani" not in result.summary
    # L'écart reste disponible, étiqueté comme un rang sur la carte.
    assert result.upside_pct == pytest.approx(-83.17)


def test_the_multiple_carries_the_price_when_the_dcf_refuses(stub_providers):
    """Le cas pour lequel le second avis existe.

    Le pilier sortait en avance dès que le DCF refusait, donc il jetait le
    multiple exactement quand il sert. L'amont avait trouvé le même défaut
    dans son propre code. Mesuré sur NextEra : DCF refusé pour dette nette
    supérieure à la valeur actualisée, multiple à 56,79 ±13,2 % avec un R²
    ajusté de 0,66 sur 27 pairs.
    """
    stub_providers["fair_value"] = {
        "ticker": "TEST", "ok": False, "mode": "required", "currency": "USD",
        "reason": "net debt exceeds discounted firm value",
        "multiple_ok": True, "multiple_fair_value": 56.79,
        "multiple_low": 49.29, "multiple_high": 64.29,
        "multiple_band_pct": 13.21, "multiple_adj_r2": 0.665,
        "multiple_n_peers": 27,
    }
    result = analyze("TEST", CFG)
    assert result.fair_value == pytest.approx(56.79)
    assert result.fair_value_low == pytest.approx(49.29)
    assert result.valuation_mode == "multiple"
    assert math.isfinite(result.upside_pct)

    pillar = next(p for p in result.pillars if p.key == "valuation")
    assert pillar.details["source"] == "multiple sectoriel"
    assert pillar.details["multiple_n_peers"] == 27
    # Le motif du refus du DCF reste visible : il explique d'où vient le prix.
    assert "net debt" in pillar.details["dcf_reason"]
    assert "R² ajusté de 0.67" in pillar.explanation   # 0,665 arrondi
    # Et la limite du multiple est dite, pas masquée.
    assert "combien le marché paie" in pillar.explanation


def test_a_refusal_without_a_multiple_stays_a_refusal(stub_providers):
    """Les banques : ni le DCF ni le multiple ne sait les valoriser."""
    stub_providers["fair_value"] = {
        "ticker": "TEST", "ok": False, "mode": "required", "reason": "no EBIT",
        "multiple_ok": False, "multiple_reason": "sector did not cross-validate",
    }
    result = analyze("TEST", CFG)
    assert math.isnan(result.fair_value)
    pillar = next(p for p in result.pillars if p.key == "valuation")
    assert "établissement financier" in pillar.explanation


def test_the_half_width_is_computed_from_the_bounds_not_taken_on_trust(stub_providers):
    """Le champ band_pct du module ne concorde pas avec ses propres bornes.

    Mesuré sur NextEra : il annonce 13,45 % alors que la fourchette
    45,31 – 73,14 autour de 58,35 fait ±23,85 %, et qu'elle est asymétrique
    (−22,35 % / +25,36 %). Les deux ne peuvent pas être vraies ; les bornes
    sont ce que l'utilisateur lit, donc c'est d'elles qu'on déduit la
    demi-largeur. La valeur du module reste exposée à part.
    """
    stub_providers["fair_value"] = {
        "ticker": "TEST", "ok": False, "mode": "required", "currency": "USD",
        "reason": "net debt exceeds discounted firm value",
        "multiple_ok": True, "multiple_fair_value": 58.3469,
        "multiple_low": 45.3055, "multiple_high": 73.1422,
        "multiple_band_pct": 13.449, "multiple_adj_r2": 0.6896,
        "multiple_n_peers": 24,
    }
    result = analyze("TEST", CFG)
    assert result.fair_value_band_pct == pytest.approx(23.85, abs=0.05)
    pillar = next(p for p in result.pillars if p.key == "valuation")
    assert pillar.details["multiple_band_pct"] == pytest.approx(23.85, abs=0.05)
    # Et l'écart avec le chiffre du module reste visible.
    assert pillar.details["multiple_band_pct_module"] == pytest.approx(13.449)


def test_a_declined_multiple_says_why(stub_providers):
    """CBRE n'affichait rien : ni prix, ni raison de ne pas en avoir."""
    stub_providers["fair_value"] = {
        "ticker": "TEST", "ok": False, "mode": "required",
        "reason": "net debt exceeds discounted firm value",
        "multiple_ok": False,
        "multiple_reason": "sector did not cross-validate",
    }
    result = analyze("TEST", CFG)
    pillar = next(p for p in result.pillars if p.key == "valuation")
    assert "second avis" in pillar.explanation
    assert "cross-validate" in pillar.explanation
    assert pillar.details["multiple_reason"] == "sector did not cross-validate"
