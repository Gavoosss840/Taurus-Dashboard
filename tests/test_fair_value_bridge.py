"""
Tests de la passerelle vers `taurus.fair_value`.

Le module est IMPORTÉ et non recopié : le modèle de valorisation de
l'algorithme a changé trois fois en cinq semaines — APV, revenu résiduel, flux
actualisés — et chaque copie affichait entre deux reports un modèle déjà
abandonné en amont. Le prix de ce choix est une dépendance optionnelle, que ces
tests couvrent dans ses deux états.
"""

import sys
import types

import pytest

from taurus_core import fair_value_bridge as bridge
from taurus_core.config import ValuationConfig

CFG = ValuationConfig()


@pytest.fixture(autouse=True)
def clear_memo():
    bridge._MODULE_MEMO.clear()
    yield
    bridge._MODULE_MEMO.clear()


def fake_module(result=None, raises=None):
    module = types.ModuleType("taurus.fair_value")

    def fair_value(ticker, **kw):
        if raises is not None:
            raise raises
        out = dict(result or {})
        out["_kwargs"] = kw
        return out

    module.fair_value = fair_value
    module.suggested_required_return = lambda universe: {
        "required_return": 0.1079, "risk_free": 0.0432, "premium": 0.0647,
    }
    return module


# --------------------------------------------------------------------------- #
#  Import optionnel                                                          #
# --------------------------------------------------------------------------- #

def test_a_missing_module_yields_none_not_an_exception(monkeypatch):
    monkeypatch.setattr(bridge, "_candidate_roots", lambda cfg: [])
    monkeypatch.setitem(sys.modules, "taurus", None)
    assert bridge.load_module(CFG) is None
    assert bridge.estimate("AAPL", cfg=CFG) is None


def test_the_failure_is_memoised(monkeypatch):
    """Réessayer un import à chaque analyse coûte un parcours de sys.path."""
    calls = []

    def roots(cfg):
        calls.append(1)
        return []

    monkeypatch.setattr(bridge, "_candidate_roots", roots)
    monkeypatch.setitem(sys.modules, "taurus", None)
    bridge.load_module(CFG)
    bridge.load_module(CFG)
    assert len(calls) == 1


def test_the_remedy_names_taurus_path_and_the_places_tried():
    message = bridge.unavailable_message(CFG)
    assert "TAURUS_PATH" in message
    assert "Trading-strategy-Taurus" in message


def test_a_configured_path_is_tried_first():
    cfg = ValuationConfig()
    cfg.taurus_path = "/un/chemin/explicite"
    roots = [str(r) for r in bridge._candidate_roots(cfg)]
    assert roots[0] == "/un/chemin/explicite"


# --------------------------------------------------------------------------- #
#  L'appel                                                                    #
# --------------------------------------------------------------------------- #

def test_price_and_market_cap_are_passed_through(monkeypatch):
    """Le fournisseur throttle son endpoint de cotation avant ses comptes.

    Sans eux il n'y a ni écart au prix ni croissance implicite, et le tableau
    de bord les a déjà.
    """
    monkeypatch.setattr(bridge, "load_module", lambda cfg=CFG: fake_module({"ok": True}))
    out = bridge.estimate("AAPL", price=230.0, market_cap=3.4e12, cfg=CFG)
    assert out["_kwargs"]["price"] == 230.0
    assert out["_kwargs"]["market_cap"] == 3.4e12


# --------------------------------------------------------------------------- #
#  Le taux exigé est obligatoire                                              #
# --------------------------------------------------------------------------- #

def test_the_callers_rate_is_passed_through(monkeypatch):
    monkeypatch.setattr(bridge, "load_module", lambda cfg=CFG: fake_module({"ok": True}))
    out = bridge.estimate("AAPL", required_return=0.09, cfg=CFG)
    assert out["_kwargs"]["required_return"] == 0.09
    assert out["rate_source"] == "appelant"


def test_a_configured_rate_wins_over_the_suggestion():
    cfg = ValuationConfig()
    cfg.required_return = 0.085
    assert bridge.resolved_rate(cfg) == (0.085, "configuration")


def test_without_a_configured_rate_the_suggestion_is_used(monkeypatch):
    """Jamais d'appel sans taux : le mode estimé fait 15-30 % et télécharge
    le panel entier d'un univers."""
    monkeypatch.setattr(bridge, "load_module", lambda cfg=CFG: fake_module({"ok": True}))
    monkeypatch.setattr(bridge.cache, "memoize",
                        lambda key, producer, cfg=None: producer())
    cfg = ValuationConfig()
    cfg.required_return = None
    rate, source = bridge.resolved_rate(cfg)
    assert rate == 0.1079 and source == "suggéré par l'algorithme"

    out = bridge.estimate("AAPL", cfg=cfg)
    assert out["_kwargs"]["required_return"] == 0.1079


def test_an_unresolvable_rate_is_reported_as_a_misconfiguration(monkeypatch):
    module = fake_module({"ok": True})
    module.suggested_required_return = lambda universe: None
    monkeypatch.setattr(bridge, "load_module", lambda cfg=CFG: module)
    monkeypatch.setattr(bridge.cache, "memoize",
                        lambda key, producer, cfg=None: producer())
    cfg = ValuationConfig()
    cfg.required_return = None
    out = bridge.estimate("AAPL", cfg=cfg)
    assert "required_return" not in out["_kwargs"]
    assert any("TAURUS_REQUIRED_RETURN" in n for n in out["notes"])


def test_a_non_finite_price_is_not_passed(monkeypatch):
    monkeypatch.setattr(bridge, "load_module", lambda cfg=CFG: fake_module({"ok": True}))
    out = bridge.estimate("AAPL", price=float("nan"), market_cap=0.0, cfg=CFG)
    assert "price" not in out["_kwargs"] and "market_cap" not in out["_kwargs"]


def test_the_models_own_notes_are_left_alone(monkeypatch):
    monkeypatch.setattr(
        bridge, "load_module",
        lambda cfg=CFG: fake_module({"ok": True, "notes": ["note du modèle"]}),
    )
    out = bridge.estimate("0700.HK", region="asia_pacific", cfg=CFG)
    assert out["notes"] == ["note du modèle"]


def test_no_universe_is_forced_on_the_module(monkeypatch):
    """La devise, l'unité et la région viennent du suffixe du ticker.

    La table région → univers que la passerelle portait forçait un univers
    américain pour l'Asie-Pacifique et les marchés émergents ; l'amont couvre
    désormais 39 places et cinq régions de primes.
    """
    monkeypatch.setattr(bridge, "load_module", lambda cfg=CFG: fake_module({"ok": True}))
    out = bridge.estimate("7203.T", region="japan", cfg=CFG)
    assert "universe" not in out["_kwargs"]


def test_a_raising_module_becomes_a_stated_failure(monkeypatch):
    """Pas de trace d'exception dans le tableau de bord : un motif lisible."""
    monkeypatch.setattr(
        bridge, "load_module",
        lambda cfg=CFG: fake_module(raises=RuntimeError("boom")),
    )
    out = bridge.estimate("AAPL", cfg=CFG)
    assert out["ok"] is False and "RuntimeError" in out["reason"]


def test_the_suggested_rate_comes_from_the_module(monkeypatch):
    monkeypatch.setattr(bridge, "load_module", lambda cfg=CFG: fake_module({"ok": True}))
    assert bridge.suggested_rate("north_america", CFG)["required_return"] == 0.1079


def test_no_suggested_rate_without_the_module(monkeypatch):
    monkeypatch.setattr(bridge, "load_module", lambda cfg=CFG: None)
    assert bridge.suggested_rate("north_america", CFG) is None


# --------------------------------------------------------------------------- #
#  L'unité de prix : aller-retour                                             #
# --------------------------------------------------------------------------- #
# Le contrat a été inversé en amont le 14 décembre 2026 : le prix se passe
# désormais dans l'unité de COTATION et les prix reviennent dans cette unité.
# Le tableau de bord manipule l'unité PRINCIPALE partout ailleurs, donc la
# passerelle dé-normalise avant l'appel et renormalise après. Mesuré avant
# correction : Shell ressortait à +16 073 % au lieu de +61,7 %.

GBP_FACTOR = 0.01          # Londres cote en pence


def test_the_price_is_denormalised_before_the_call(monkeypatch):
    monkeypatch.setattr(bridge, "load_module", lambda cfg=CFG: fake_module({"ok": True}))
    out = bridge.estimate("SHEL.L", price=38.325, subunit_factor=GBP_FACTOR,
                          required_return=0.11, cfg=CFG)
    # 38,325 livres -> 3 832,5 pence
    assert out["_kwargs"]["price"] == pytest.approx(3832.5)


def test_the_returned_prices_are_renormalised(monkeypatch):
    monkeypatch.setattr(bridge, "load_module", lambda cfg=CFG: fake_module({
        "ok": True, "fair_value": 6198.36, "low": 6198.36, "high": 6716.60,
        "price": 3832.5,
    }))
    out = bridge.estimate("SHEL.L", price=38.325, subunit_factor=GBP_FACTOR,
                          required_return=0.11, cfg=CFG)
    assert out["fair_value"] == pytest.approx(61.9836)
    assert out["high"] == pytest.approx(67.1660)
    assert out["price"] == pytest.approx(38.325)


def test_the_multiple_prices_are_renormalised_too(monkeypatch):
    """Le second avis vient dans la même unité que le premier."""
    monkeypatch.setattr(bridge, "load_module", lambda cfg=CFG: fake_module({
        "ok": True, "multiple_fair_value": 5000.0, "multiple_low": 4000.0,
        "multiple_high": 6000.0,
    }))
    out = bridge.estimate("SHEL.L", price=38.325, subunit_factor=GBP_FACTOR,
                          required_return=0.11, cfg=CFG)
    assert out["multiple_fair_value"] == pytest.approx(50.0)
    assert out["multiple_low"] == pytest.approx(40.0)


def test_a_major_unit_venue_is_untouched(monkeypatch):
    """Le facteur vaut 1 sur les places sans sous-unité : rien ne bouge."""
    monkeypatch.setattr(bridge, "load_module", lambda cfg=CFG: fake_module({
        "ok": True, "fair_value": 131.98, "price": 338.65,
    }))
    out = bridge.estimate("AAPL", price=338.65, subunit_factor=1.0,
                          required_return=0.11, cfg=CFG)
    assert out["_kwargs"]["price"] == pytest.approx(338.65)
    assert out["fair_value"] == pytest.approx(131.98)


def test_an_absurd_factor_is_ignored_rather_than_propagated(monkeypatch):
    monkeypatch.setattr(bridge, "load_module", lambda cfg=CFG: fake_module({
        "ok": True, "fair_value": 100.0,
    }))
    for bad in (0.0, -1.0, float("nan")):
        out = bridge.estimate("AAPL", price=50.0, subunit_factor=bad,
                              required_return=0.11, cfg=CFG)
        assert out["_kwargs"]["price"] == pytest.approx(50.0)
        assert out["fair_value"] == pytest.approx(100.0)


def test_the_market_cap_stays_in_the_major_unit(monkeypatch):
    """Le module le compare à des capitaux propres issus des comptes."""
    monkeypatch.setattr(bridge, "load_module", lambda cfg=CFG: fake_module({"ok": True}))
    out = bridge.estimate("SHEL.L", price=38.325, market_cap=2.15e11,
                          subunit_factor=GBP_FACTOR, required_return=0.11, cfg=CFG)
    assert out["_kwargs"]["market_cap"] == pytest.approx(2.15e11)


# --------------------------------------------------------------------------- #
#  Le mur de dette nette franchi de justesse                                   #
# --------------------------------------------------------------------------- #
# Les capitaux propres valent « valeur d'entreprise − dette nette » ; quand les
# deux sont presque égaux, l'erreur relative sur leur différence explose.
# Mesuré sur NextEra après le passage à la prime implicite : 0,22 $ l'action
# contre un cours de 79,20, soit 0,3 %. Avant la baisse du taux, le même titre
# était proprement refusé et le multiple prenait le relais à 58,35.

def module_two_calls(first, second):
    """Un module qui renvoie `first` puis `second` sur deux appels."""
    import types
    module = types.ModuleType("taurus.fair_value")
    appels = []

    def fair_value(ticker, **kw):
        appels.append(kw)
        out = dict(second if len(appels) > 1 else first)
        out["_kwargs"] = kw
        return out

    module.fair_value = fair_value
    module.suggested_required_return = lambda universe: {"required_return": 0.0793}
    module._appels = appels
    return module


def test_a_derisory_residual_is_treated_as_a_refusal(monkeypatch):
    module = module_two_calls(
        {"ok": True, "fair_value": 0.22, "price": 79.20},
        {"ok": True, "fair_value": 0.22, "price": 79.20,
         "multiple_ok": True, "multiple_fair_value": 58.35},
    )
    monkeypatch.setattr(bridge, "load_module", lambda cfg=CFG: module)
    out = bridge.estimate("NEE", region="north_america", price=79.20,
                          required_return=0.0793, cfg=CFG)
    # Le second avis a été demandé malgré un ok=True initial.
    assert len(module._appels) == 2
    assert module._appels[1].get("multiple_fallback") is True
    assert out["ok"] is False
    assert out["net_debt_residual"] is True
    assert out["multiple_fair_value"] == pytest.approx(58.35)
    assert "mur de dette nette" in out["reason"]


def test_a_plausible_value_is_left_alone(monkeypatch):
    """Une vraie surévaluation de 60 % n'est pas un résidu."""
    module = module_two_calls(
        {"ok": True, "fair_value": 32.00, "price": 79.20}, {},
    )
    monkeypatch.setattr(bridge, "load_module", lambda cfg=CFG: module)
    out = bridge.estimate("X", region="north_america", price=79.20,
                          required_return=0.0793, cfg=CFG)
    assert len(module._appels) == 1          # pas de second appel
    assert out["ok"] is True
    assert not out.get("net_debt_residual")
