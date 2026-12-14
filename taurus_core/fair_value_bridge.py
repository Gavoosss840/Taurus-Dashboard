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

L'unité de prix, mesurée et non supposée
----------------------------------------
Londres cote en pence, Tel Aviv en agorot, Johannesburg en cents. La
documentation de l'amont demande de passer `price=` « dans la même unité que la
cotation », mais le code dit l'inverse dès que le nombre d'actions est connu :
`fair_value = valeur_des_capitaux_propres / actions`, donc dans l'unité
PRINCIPALE de la devise de publication. Mesuré sur Shell (SHEL.L) :

    price=3832,5 (pence)  ->  upside_pct = −98,4 %
    price=38,325 (livres) ->  upside_pct = +60,9 %

La passerelle passe donc le prix NORMALISÉ par `fx.normalise_currency`, c'est-à-
dire en unité principale. Avec le prix en pence, le tableau de bord afficherait
une surévaluation catastrophique sur chaque titre londonien.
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

_MODULE_MEMO: Dict[str, object] = {}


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
            return module.suggested_required_return("sp500")
        except Exception as exc:
            logger.warning("Taux suggéré indisponible (%s).", exc)
            return None

    # Le taux suggéré exige les primes longues de Kenneth French : on le
    # mémorise, il ne bouge qu'avec le fichier mensuel.
    data = cache.memoize("fair_value_suggested_rate_v1", _produce, cfg)
    if not data:
        return None, "indisponible"
    try:
        return float(data["required_return"]), "suggéré par l'algorithme"
    except (KeyError, TypeError, ValueError):
        return None, "indisponible"


def estimate(
    ticker: str,
    *,
    region: str = "",
    currency: str = "",
    price: Optional[float] = None,
    market_cap: Optional[float] = None,
    required_return: Optional[float] = None,
    cfg: ValuationConfig = DEFAULT_CONFIG,
) -> Optional[Dict]:
    """Appelle `taurus.fair_value` et renvoie son dictionnaire, ou None.

    `region` et `currency` ne servent plus à choisir un univers — le module les
    déduit du suffixe du ticker — mais restent acceptés pour la compatibilité
    des appelants.

    `price` doit être dans l'unité PRINCIPALE de la devise, pas dans la
    sous-unité de cotation : voir l'en-tête du module pour la mesure.
    """
    module = load_module(cfg)
    if module is None:
        return None

    rate = required_return
    source = "appelant"
    if rate is None:
        rate, source = resolved_rate(cfg)

    kwargs: Dict[str, object] = {}
    if price is not None and math.isfinite(price) and price > 0:
        kwargs["price"] = float(price)
    if market_cap is not None and math.isfinite(market_cap) and market_cap > 0:
        kwargs["market_cap"] = float(market_cap)
    if rate is not None:
        kwargs["required_return"] = float(rate)

    try:
        result = module.fair_value(ticker, **kwargs)
    except Exception as exc:
        logger.warning("taurus.fair_value en erreur pour %s : %s", ticker, exc)
        return {
            "ticker": ticker, "ok": False,
            "reason": f"le module de valorisation a échoué ({type(exc).__name__})",
            "mode": "required" if rate is not None else "estimated",
        }

    result["rate_source"] = source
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
