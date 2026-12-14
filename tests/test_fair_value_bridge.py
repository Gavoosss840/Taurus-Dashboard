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
