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
"""

from __future__ import annotations

import logging
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .config import DEFAULT_CONFIG, ValuationConfig

logger = logging.getLogger(__name__)

# Région du tableau de bord → univers de l'algorithme. L'univers y fixe le taux
# sans risque, la prime de marché de long terme et le pool sectoriel de bêtas.
_REGION_UNIVERSE: Dict[str, str] = {
    "north_america": "sp500",
    "europe":        "stoxx_eur",
    "japan":         "nikkei225",
}

# Un titre d'une région sans équivalent chez l'algorithme est valorisé avec le
# taux sans risque et la prime de marché AMÉRICAINS. Ce n'est pas neutre — la
# prime japonaise de long terme ressort à 4,8 % contre 6,8 % en Amérique du
# Nord — donc c'est dit, pas masqué.
_REGION_WITHOUT_COUNTERPART = ("asia_pacific", "emerging")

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


def universe_for(region: str, currency: str = "") -> Tuple[str, Optional[str]]:
    """Univers de l'algorithme pour une région, et l'avertissement éventuel."""
    if region == "europe" and (currency or "").upper() == "GBP":
        # L'univers britannique porte la bonne devise de cotation ; l'univers
        # en euros convertirait une cotation en pence par le taux EUR.
        return "stoxx_uk", None
    universe = _REGION_UNIVERSE.get(region)
    if universe:
        return universe, None
    note = (
        f"La région « {region} » n'a pas d'univers correspondant dans "
        "l'algorithme : le taux sans risque, la prime de marché de long terme "
        "et le pool sectoriel de bêtas sont ceux des États-Unis. La prime "
        "américaine valant 6,8 % contre 4,8 % au Japon, l'écart n'est pas "
        "négligeable et le prix obtenu est à lire comme un ordre de grandeur."
    )
    return "sp500", note


def estimate(
    ticker: str,
    *,
    region: str = "north_america",
    currency: str = "",
    price: Optional[float] = None,
    market_cap: Optional[float] = None,
    required_return: Optional[float] = None,
    cfg: ValuationConfig = DEFAULT_CONFIG,
) -> Optional[Dict]:
    """Appelle `taurus.fair_value` et renvoie son dictionnaire, ou None.

    `price` et `market_cap` sont transmis parce que le tableau de bord les a
    déjà : l'endpoint de cotation du fournisseur est throttlé bien avant ses
    états financiers, et sans eux il n'y a ni écart au prix ni croissance
    implicite.
    """
    module = load_module(cfg)
    if module is None:
        return None

    universe, note = universe_for(region, currency)
    kwargs: Dict[str, object] = {"universe": universe}
    if price is not None and math.isfinite(price) and price > 0:
        kwargs["price"] = float(price)
    if market_cap is not None and math.isfinite(market_cap) and market_cap > 0:
        kwargs["market_cap"] = float(market_cap)
    if required_return is not None:
        kwargs["required_return"] = float(required_return)

    try:
        result = module.fair_value(ticker, **kwargs)
    except Exception as exc:
        logger.warning("taurus.fair_value en erreur pour %s : %s", ticker, exc)
        return {
            "ticker": ticker, "ok": False,
            "reason": f"le module de valorisation a échoué ({type(exc).__name__})",
            "mode": "required" if required_return is not None else "estimated",
        }

    if note:
        result.setdefault("notes", []).append(note)
    result["universe"] = universe
    return result


def suggested_rate(
    region: str = "north_america",
    cfg: ValuationConfig = DEFAULT_CONFIG,
) -> Optional[Dict]:
    """Taux sans risque + prime de marché de long terme de la région.

    C'est un CHOIX, pas une estimation par titre : le même seuil pour toutes
    les sociétés, donc son erreur sort du calcul et la fourchette tombe vers
    5 % au lieu de 15 à 30 %. Le prix à payer est qu'il ignore le risque propre
    à la société — une compagnie des eaux et un fabricant de semi-conducteurs
    reçoivent le même seuil.
    """
    module = load_module(cfg)
    if module is None:
        return None
    universe, _ = universe_for(region)
    try:
        return module.suggested_required_return(universe)
    except Exception as exc:
        logger.warning("Taux suggéré indisponible (%s).", exc)
        return None
