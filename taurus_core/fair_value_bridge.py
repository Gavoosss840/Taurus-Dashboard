"""
Taurus Dashboard – Passerelle vers `taurus.fair_value`.

`taurus.fair_value` est un composant **discrétionnaire** de l'algorithme, écrit
pour ce tableau de bord : rien dans Taurus ne l'importe, aucune quantité
d'ordre ne le lit, et l'appeler n'écrit aucun fichier que la stratégie relira.
Voir `docs/FAIR_VALUE.md` du dépôt Trading-strategy-Taurus.

Pourquoi l'IMPORTER et non le recopier
--------------------------------------
Le modèle de valorisation de l'algorithme a changé trois fois en cinq semaines
— APV, puis revenu résiduel, puis flux de trésorerie actualisé. Chaque copie a
dû être reportée, et entre deux reports le tableau de bord affichait un modèle
que l'algorithme avait déjà abandonné. Appeler le module supprime ce décalage :
il n'y a plus qu'une seule implémentation, et c'est celle qui est mesurée en
amont.

Le prix de ce choix est une dépendance optionnelle. Le tableau de bord
fonctionne sans — le pilier de valorisation indique alors ce qui manque et
comment le fournir — mais il ne fabrique pas de prix de son côté.

Où la passerelle cherche le dépôt
---------------------------------
1. `cfg.taurus_path`, c'est-à-dire la variable d'environnement `TAURUS_PATH` ;
2. un dossier voisin nommé `Trading-strategy-Taurus` ;
3. un paquet `taurus` déjà importable (`pip install -e`).

Le taux exigé est OBLIGATOIRE
----------------------------
Omettre `required_return` sélectionne silencieusement le mode « taux estimé »,
dont la fourchette fait 15 à 30 % par construction — et qui télécharge le panel
entier d'un univers pour construire son pool sectoriel de bêtas. En mode exigé
la fourchette tombe vers 5 % et aucun pool n'est construit : sept titres en
vingt et une secondes.

La passerelle résout donc toujours un taux : celui de la configuration s'il est
fixé, sinon celui que l'amont suggère (taux sans risque + prime de marché de
long terme). Le champ `band_note` que le module renvoie est non vide quand on
s'est retrouvé dans le mauvais mode ; la passerelle le traite comme une erreur
de configuration, pas comme une remarque.

Le second avis : le multiple sectoriel
--------------------------------------
L'amont a ajouté un multiple EV/EBIT sectoriel, et a mesuré que l'argument qui
plaidait pour — une fourchette observée plutôt que postulée — se retourne à
l'échelle de l'indice : R² de 0,042 et fourchette de ±66 %, soit huit à dix
fois celle du flux actualisé. Rien n'est codé en dur : le modèle se valide par
un-contre-tous à chaque appel et refuse s'il ne bat pas la médiane de son
secteur d'un dixième. Quatre secteurs passent — collectivités (±12 %),
immobilier (±34 %), technologie, santé.

Il sert là où le flux actualisé échoue : NextEra et CBRE sont refusés par le
DCF et valorisés par le multiple. Il coûte le téléchargement d'un panel de
pairs, que le mode « taux exigé » évite. Le tableau de bord ne le paie donc
que sur refus du DCF, sauf si `cfg.second_opinion` vaut "always" — auquel cas
il sert aussi de contre-expertise, ce qui a son intérêt : sur American Tower
le DCF répond 57 par action contre 190 de cours et 214 au multiple, un
désaccord d'un facteur 3,7 dont le DCF seul ne donne aucun signe.

Inutile de le demander pour une banque : ni l'un ni l'autre ne sait valoriser
un établissement financier, et le multiple y sort à ±296 % sur un R² ajusté
négatif.

L'unité de prix : le contrat a été inversé en amont
---------------------------------------------------
Jusqu'au 14 décembre 2026, le module calculait `fair_value = capitaux propres /
actions`, donc dans l'unité PRINCIPALE de la devise de publication, alors que
sa documentation demandait un prix en unité de cotation. Mesuré sur Shell, un
prix en pence donnait alors −98,4 % et le même prix en livres +60,9 %. La
passerelle envoyait donc le prix normalisé.

Le commit d18d96e a inversé le contrat, et c'est le bon sens : **le prix se
passe désormais dans l'unité de COTATION**, celle que l'utilisateur voit à
l'écran, et la conversion se fait à l'intérieur. Les prix RENVOYÉS — juste
valeur, bas et haut de fourchette — reviennent eux aussi dans l'unité de
cotation.

Conséquence mesurée pour la passerelle, qui envoyait encore l'unité principale :

    Shell, prix en pence (nouveau contrat)   ->  upside  +61,7 %
    Shell, prix en livres (ce qu'on envoyait) ->  upside  +16 073 %

La passerelle envoie donc le prix BRUT de cotation et renormalise les prix
reçus. Envoyer brut, recevoir brut, normaliser en sortie : une seule frontière
d'unité, au même endroit que celle du reste du tableau de bord.
"""

from __future__ import annotations

import logging
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from . import cache
from .config import DEFAULT_CONFIG, ValuationConfig

logger = logging.getLogger(__name__)

# `universe` n'est plus transmis : depuis la couverture mondiale de l'amont, la
# devise, l'unité de cotation et la région de primes se déduisent du suffixe du
# ticker — 39 places et cinq régions de primes, Asie-Pacifique et marchés
# émergents compris. La table région → univers que la passerelle portait
# auparavant forçait un univers américain pour ces deux régions, avec
# l'avertissement qui allait avec ; elle n'a plus lieu d'être.
#
# Un suffixe inconnu retombe sur le dollar et la région américaine, et le
# module émet alors sa propre note : une mauvaise devise est un mauvais prix.

# Univers de pairs pour le multiple sectoriel. Il ne sert QU'À ÇA : la devise,
# l'unité de cotation et la région de primes viennent du suffixe du ticker.
# Une région sans équivalent n'obtient pas de second avis — des pairs d'un
# autre continent vaudraient moins que pas de second avis du tout.
_PEER_UNIVERSE: Dict[str, str] = {
    "north_america": "sp500",
    "europe":        "stoxx_europe",
    "japan":         "nikkei225",
}

_MODULE_MEMO: Dict[str, object] = {}

# Détail du dernier taux résolu : source de la prime, sa valeur, la note
# éventuelle. Exposé pour que le tableau de bord puisse dire D'OÙ vient le
# taux, ce qui décide de la lecture du prix.
_RATE_DETAIL: Dict[str, object] = {}


def _candidate_roots(cfg: ValuationConfig) -> List[Path]:
    roots: List[Path] = []
    configured = getattr(cfg, "taurus_path", "") or os.environ.get("TAURUS_PATH", "")
    if configured:
        roots.append(Path(configured).expanduser())
    here = Path(__file__).resolve().parent.parent
    roots.append(here.parent / "Trading-strategy-Taurus")
    roots.append(here / "Trading-strategy-Taurus")
    return roots


def load_module(cfg: ValuationConfig = DEFAULT_CONFIG):
    """Renvoie le module `taurus.fair_value`, ou None s'il est introuvable.

    L'échec est mémorisé pour la durée du processus : réessayer un import à
    chaque analyse coûte un parcours de `sys.path` pour rien.
    """
    if "module" in _MODULE_MEMO:
        return _MODULE_MEMO["module"]

    for root in _candidate_roots(cfg):
        if not (root / "taurus" / "fair_value.py").exists():
            continue
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        break

    try:
        from taurus import fair_value as module       # type: ignore
    except Exception as exc:
        logger.info("taurus.fair_value introuvable (%s).", exc)
        _MODULE_MEMO["module"] = None
        return None

    logger.info("taurus.fair_value chargé depuis %s.", getattr(module, "__file__", "?"))
    _MODULE_MEMO["module"] = module
    return module


def unavailable_message(cfg: ValuationConfig = DEFAULT_CONFIG) -> str:
    """Ce qui manque, et comment le fournir."""
    tried = "\n".join(f"  • {root}" for root in _candidate_roots(cfg))
    return (
        "Le module de valorisation `taurus.fair_value` n'est pas accessible : "
        "il vit dans le dépôt Trading-strategy-Taurus, que ce tableau de bord "
        "importe plutôt que de le recopier — une copie se périmerait à chaque "
        "évolution du modèle.\n\nEmplacements essayés :\n" + tried +
        "\n\nPour le fournir : placer le dépôt à côté de celui-ci, ou définir "
        "la variable d'environnement TAURUS_PATH sur son chemin."
    )


def resolved_rate(cfg: ValuationConfig = DEFAULT_CONFIG) -> Tuple[Optional[float], str]:
    """Taux exigé effectif, et d'où il vient.

    Jamais None : omettre le taux bascule en mode estimé, dont la fourchette
    fait 15 à 30 % et qui télécharge le panel entier d'un univers.
    """
    configured = getattr(cfg, "required_return", None)
    if configured is not None:
        return float(configured), "configuration"

    def _produce():
        module = load_module(cfg)
        if module is None:
            return None
        try:
            # Prime IMPLICITE par défaut : celle que le marché price
            # aujourd'hui, et non la moyenne de 63 ans de rendements réalisés.
            # Mesuré en amont : 3,42 % contre 6,77 % historique. C'était tout
            # le décalage de niveau — à 6,77 % le modèle valorisait l'indice à
            # 0,64× sa capitalisation, à 3,42 % exactement 1,00×.
            return module.suggested_required_return("sp500")
        except Exception as exc:
            logger.warning("Taux suggéré indisponible (%s).", exc)
            return None

    # Le taux suggéré exige les primes longues de Kenneth French : on le
    # mémorise, il ne bouge qu'avec le fichier mensuel.
    # v2 : la prime par défaut est passée d'historique à implicite, ce qui
    # change le taux de plus de trois points. Une entrée v1 servirait l'ancien.
    data = cache.memoize("fair_value_suggested_rate_v2", _produce, cfg)
    if not data:
        return None, "indisponible"
    try:
        rate = float(data["required_return"])
    except (KeyError, TypeError, ValueError):
        return None, "indisponible"

    source = str(data.get("premium_source") or "")
    if source == "implied":
        label = "prime implicite du marché"
    elif source == "historical":
        # À signaler haut et fort : la prime historique fait environ le double
        # de l'implicite, et elle SOUS-ESTIME donc chaque valeur.
        label = "prime HISTORIQUE — sous-estime chaque valeur"
    else:
        label = "suggéré par l'algorithme"
    _RATE_DETAIL.update({
        "premium_source": source,
        "premium": data.get("premium"),
        "risk_free": data.get("risk_free"),
        "note": str(data.get("note") or ""),
        "required_return": rate,
    })
    return rate, label


def estimate(
    ticker: str,
    *,
    region: str = "",
    currency: str = "",
    price: Optional[float] = None,
    market_cap: Optional[float] = None,
    required_return: Optional[float] = None,
    subunit_factor: float = 1.0,
    second_opinion: str = "",
    cfg: ValuationConfig = DEFAULT_CONFIG,
) -> Optional[Dict]:
    """Appelle `taurus.fair_value` et renvoie son dictionnaire, ou None.

    `region` et `currency` ne servent plus à choisir un univers — le module les
    déduit du suffixe du ticker — mais restent acceptés pour la compatibilité
    des appelants.

    `price` est attendu dans l'unité PRINCIPALE, telle que le tableau de bord
    la manipule partout ailleurs ; `subunit_factor` est le facteur de
    `fx.normalise_currency` (0,01 pour les pence). La passerelle dé-normalise
    avant l'appel et renormalise les prix reçus, de sorte qu'il n'existe qu'une
    seule frontière d'unité dans tout le tableau de bord — ici.

    `market_cap`, lui, reste dans l'unité principale des deux côtés : le module
    le compare à une valeur de capitaux propres issue des comptes, qui est dans
    cette unité.
    """
    module = load_module(cfg)
    if module is None:
        return None

    second_opinion = second_opinion or getattr(cfg, "second_opinion", "on_failure")
    rate = required_return
    source = "appelant"
    if rate is None:
        rate, source = resolved_rate(cfg)

    factor = float(subunit_factor) if subunit_factor else 1.0
    if not math.isfinite(factor) or factor <= 0:
        factor = 1.0

    kwargs: Dict[str, object] = {}
    if price is not None and math.isfinite(price) and price > 0:
        # Dé-normalisation : le module veut l'unité de cotation.
        kwargs["price"] = float(price) / factor
    if market_cap is not None and math.isfinite(market_cap) and market_cap > 0:
        kwargs["market_cap"] = float(market_cap)
    if rate is not None:
        kwargs["required_return"] = float(rate)

    peers = _PEER_UNIVERSE.get(region or "")
    if peers and second_opinion == "always":
        kwargs["universe"] = peers
        kwargs["multiple_fallback"] = True

    try:
        result = module.fair_value(ticker, **kwargs)
        # Le multiple sectoriel coûte le téléchargement d'un panel de pairs,
        # que le mode « taux exigé » évite justement. On ne le paie donc que
        # lorsque le flux actualisé a refusé le titre — c'est là qu'il sert :
        # NextEra et CBRE sont refusés par le DCF et valorisés par le multiple
        # à ±12 % et ±34 %.
        # Le mur de dette nette, franchi de justesse, n'est pas une
        # valorisation. Les capitaux propres valent « valeur d'entreprise −
        # dette nette » ; quand les deux sont presque égaux, l'erreur relative
        # sur leur différence explose. Mesuré sur NextEra après le passage à
        # la prime implicite : 0,22 $ l'action contre un cours de 79,20, soit
        # 0,3 % — économiquement indiscernable d'une valeur négative, que le
        # module supprime déjà. Avant la baisse du taux, le même titre était
        # proprement refusé et le multiple prenait le relais à 58,35.
        #
        # On traite donc un résidu dérisoire comme un refus, pour que le second
        # avis reprenne la main.
        residu = False
        if result.get("ok"):
            try:
                fv_px, mkt_px = float(result.get("fair_value")), float(result.get("price"))
                residu = (math.isfinite(fv_px) and math.isfinite(mkt_px)
                          and mkt_px > 0 and 0 < fv_px < 0.10 * mkt_px)
            except (TypeError, ValueError):
                residu = False
            if residu:
                logger.info(
                    "%s : juste valeur %.2f contre un cours de %.2f (%.1f %%) — "
                    "résidu du mur de dette nette, traité comme un refus.",
                    ticker, fv_px, mkt_px, fv_px / mkt_px * 100)
                result["net_debt_residual"] = True

        if (peers and second_opinion == "on_failure"
                and (not result.get("ok") or residu)
                and "no EBIT" not in str(result.get("reason") or "")):
            retry = dict(kwargs)
            retry["universe"] = peers
            retry["multiple_fallback"] = True
            second = module.fair_value(ticker, **retry)
            if second.get("multiple_ok"):
                motif = result.get("reason") or (
                    "la valeur des capitaux propres n'est qu'un résidu du mur "
                    "de dette nette, trop mal conditionné pour être un prix"
                    if residu else "")
                result = second
                result["reason"] = motif
                result["ok"] = False
                result["net_debt_residual"] = residu
            else:
                # Le multiple a décliné : on garde le résultat du flux
                # actualisé, mais on rapatrie SON motif. Sans ça, l'utilisateur
                # voit « pas de second avis » sans savoir si on ne l'a pas
                # demandé ou si le modèle a refusé de se prononcer — mesuré sur
                # CBRE, qui n'affichait rien du tout.
                result["multiple_reason"] = (
                    second.get("multiple_reason")
                    or "le multiple sectoriel n'a pas validé sa propre "
                       "régression sur ce secteur"
                )
                result["multiple_ok"] = False
    except Exception as exc:
        logger.warning("taurus.fair_value en erreur pour %s : %s", ticker, exc)
        return {
            "ticker": ticker, "ok": False,
            "reason": f"le module de valorisation a échoué ({type(exc).__name__})",
            "mode": "required" if rate is not None else "estimated",
        }

    # Renormalisation des prix reçus, qui reviennent en unité de cotation.
    if factor != 1.0:
        for key in ("fair_value", "low", "high", "price",
                    "multiple_fair_value", "multiple_low", "multiple_high"):
            value = result.get(key)
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                result[key] = float(value) * factor

    result["rate_source"] = source
    if _RATE_DETAIL:
        result["premium_source"] = _RATE_DETAIL.get("premium_source")
        result["equity_premium"] = _RATE_DETAIL.get("premium")
        result["rate_note"] = _RATE_DETAIL.get("note")
    if rate is None:
        # On n'a pas pu résoudre de taux : le module est donc parti en mode
        # estimé, ce qui est une erreur de configuration côté tableau de bord
        # et non une propriété du titre.
        result.setdefault("notes", []).append(
            "Aucun taux exigé n'a pu être résolu : le calcul est parti en mode "
            "« taux estimé », dont la fourchette fait 15 à 30 % par "
            "construction. Fixez TAURUS_REQUIRED_RETURN."
        )
    return result


def suggested_rate(
    region: str = "",
    cfg: ValuationConfig = DEFAULT_CONFIG,
) -> Optional[Dict]:
    """Taux sans risque + prime de marché de long terme, tel que l'amont le donne.

    C'est un CHOIX, pas une estimation par titre : le même seuil pour toutes
    les sociétés, donc son erreur sort du calcul et la fourchette tombe vers
    5 % au lieu de 15 à 30 %. Le prix à payer est qu'il ignore le risque propre
    à la société — une compagnie des eaux et un fabricant de semi-conducteurs
    reçoivent le même seuil. Pour COMPARER des titres c'est un avantage,
    l'hypothèse partagée s'annule ; pour un verdict absolu sur un titre isolé
    c'est une simplification qu'il faut connaître.
    """
    module = load_module(cfg)
    if module is None:
        return None
    try:
        return module.suggested_required_return("sp500")
    except Exception as exc:
        logger.warning("Taux suggéré indisponible (%s).", exc)
        return None
