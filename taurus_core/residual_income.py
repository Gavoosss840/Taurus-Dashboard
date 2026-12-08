"""
Taurus Dashboard – Pilier 2 : valeur intrinsèque par le revenu résiduel.

Porté de `taurus/valuation.py` de l'algorithme de production, qui a remplacé
l'écran Modigliani-Miller en novembre 2026.  La raison est dans le docstring de
`capital_structure.py` : MM déduit la valeur non endettée du cours, donc son
écart de valorisation est toujours ≤ 0 et ne peut jamais désigner une décote.

Modèle : revenu résiduel sous forme autorégressive (Ohlson / Penman).  Une
entreprise vaut sa base de capital, plus la valeur actuelle des rendements
qu'elle obtient AU-DESSUS de son coût du capital, cet excédent décroissant vers
zéro à une vitesse mesurée :

    V = B + B × (R0 − r) × q / (1 − q),      q = φ / (1 + r)

B la base de capital, R0 le rendement courant, r le coût de ce capital, φ la
persistance mesurée de l'excédent.  Comme φ < 1 < 1 + r, on a q < 1 et la somme
infinie converge en forme fermée : il n'y a AUCUN horizon à choisir.  C'est ce
qui distingue ce modèle de la perpétuité à deux étages qu'il remplace — chaque
paramètre libre est une prise pour le surajustement, et il n'en reste ici qu'un
seul qui ne soit pas mesuré.

Quelle base de capital, par secteur
-----------------------------------
Assignée par les données, pas par un manuel, sur quatre critères mesurés par
secteur et par métrique côté algo : couverture, persistance φ, contamination
par le levier, et valeurs implausibles.  C'est la persistance qui tranche —
une métrique qui ne se prédit pas elle-même ne peut pas soutenir une
projection.

  ROIC  = EBIT × (1 − taux effectif) / capital investi, actualisé au coût du
          capital NON ENDETTÉ.  Insensible aux rachats d'actions : un rachat
          financé sur trésorerie déplace les capitaux propres de −X et la
          trésorerie de −X, donc le capital investi (D + E − C) est inchangé ;
          financé par dette, +X et −X, inchangé également.

  ROE   = résultat attribuable aux actionnaires ordinaires / capitaux propres
          communs moyens, actualisé au coût des fonds propres AVEC levier.
          Conservé là où les données le disent, ce qui inclut les prêteurs :
          le capital investi n'est pas défini pour une banque — sa charge
          d'intérêts est un revenu, pas un coût de financement.

Les services publics n'obtiennent NI l'un NI l'autre : φ ressort à −0,21 avec
R² = 0,065 sur le ROE et R² = 0,147 sur le ROIC, donc aucune persistance d'un
côté comme de l'autre.  C'est économiquement cohérent — un rendement régulé est
fixé par le régulateur, donc les écarts transversaux ne persistent pas d'une
manière qu'une projection puisse exploiter.  Ces titres restent jugés sur les
deux autres piliers ; ils n'obtiennent simplement pas de prix cible.

Calibration
-----------
La PROCÉDURE est figée, les NOMBRES sont réestimés par trimestre dans l'algo et
archivés avec leur date de production.  Mettre à jour des estimations sous une
règle inchangée est de la maintenance ; changer la règle parce que les
estimations déplaisent est du surajustement, et les deux ne doivent pas être
confondus.  Le dashboard LIT cette archive, il ne la recalcule pas : la
calibration exige un panel de plusieurs centaines de sociétés, ce qu'une
analyse mono-titre n'a pas.

Écart assumé avec l'algorithme
------------------------------
L'algo estime le bêta d'actif par SECTEUR, en mutualisant les observations de
toutes les sociétés du secteur puis en dé-leviérisant par le D/E médian — ce
qui retire le risque financier et ne laisse que le risque d'exploitation.  Le
dashboard ne voit qu'un titre : il dé-leviérise le bêta Fama-French de ce titre
par son PROPRE D/E (`capital_structure.unlever_beta`).  Le résultat est plus
bruité et porte l'histoire de levier de cette société, ce qui peut déplacer le
coût du capital de quelques dizaines de points de base et donc le prix cible de
quelques pourcents.  C'est inhérent à une analyse mono-titre, et c'est signalé
à l'utilisateur plutôt que masqué.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from .config import DEFAULT_CONFIG, ValuationConfig
from .cost_of_capital import clip_rate

logger = logging.getLogger(__name__)

NAN = float("nan")
CALIBRATION_DIR = Path(__file__).parent / "calibration"


# --------------------------------------------------------------------------- #
#  Correspondance des nomenclatures                                            #
# --------------------------------------------------------------------------- #
# La calibration est produite par l'algo, dont les secteurs viennent de
# yfinance ; le dashboard déduit les siens du code SIC de la SEC, en GICS.  Les
# deux nomenclatures couvrent les mêmes onze secteurs sous des noms différents,
# et sans cette table TOUS les titres du dashboard tomberaient dans un secteur
# inconnu de la calibration — donc aucun ne serait valorisé.
_GICS_TO_CALIBRATION: Dict[str, str] = {
    "Materials":              "Basic Materials",
    "Communication Services": "Communication Services",
    "Consumer Discretionary": "Consumer Cyclical",
    "Consumer Staples":       "Consumer Defensive",
    "Energy":                 "Energy",
    "Financials":             "Financial Services",
    "Health Care":            "Healthcare",
    "Industrials":            "Industrials",
    "Real Estate":            "Real Estate",
    "Information Technology": "Technology",
    "Utilities":              "Utilities",
}


def calibration_key(sector: str) -> str:
    """Nom du secteur tel que la calibration de l'algo le nomme."""
    label = (sector or "Unknown").strip()
    return _GICS_TO_CALIBRATION.get(label, label)


# Secteurs où le capital investi n'est pas un dénominateur qui ait un sens,
# quelle que soit la persistance mesurée : la charge d'intérêts d'un prêteur
# est un revenu.
LENDERS = frozenset({"Financial Services", "Financials", "Banks", "Insurance"})


# --------------------------------------------------------------------------- #
#  Lecture de la calibration                                                   #
# --------------------------------------------------------------------------- #

def load_calibration(
    cfg: ValuationConfig = DEFAULT_CONFIG,
    directory: Optional[Path] = None,
) -> dict:
    """Charge l'archive de calibration, ou {} si elle est absente.

    Renvoyer {} plutôt que de lever : sans calibration le pilier est déclaré
    indisponible et les deux autres continuent, ce qui vaut mieux qu'une page
    d'erreur.
    """
    folder = Path(directory) if directory is not None else CALIBRATION_DIR
    path = folder / cfg.calibration_file
    if not path.exists():
        candidates = sorted(folder.glob("valuation_*.json")) if folder.exists() else []
        if not candidates:
            logger.warning("Aucune calibration trouvée dans %s.", folder)
            return {}
        path = candidates[-1]
        logger.info("Calibration %s absente : repli sur %s.",
                    cfg.calibration_file, path.name)
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError) as exc:
        logger.warning("Calibration illisible (%s) : %s", path.name, exc)
        return {}
    if not isinstance(data, dict) or "sectors" not in data:
        logger.warning("Calibration %s mal formée.", path.name)
        return {}
    return data


def sector_calibration(sector: str, calibration: dict) -> dict:
    """Paramètres du secteur (metric, phi, anchor), ou {} s'il n'y en a pas."""
    sectors = (calibration or {}).get("sectors") or {}
    return sectors.get(calibration_key(sector), {}) or {}


# --------------------------------------------------------------------------- #
#  Résultat                                                                    #
# --------------------------------------------------------------------------- #

@dataclass
class IntrinsicValue:
    """Valeur intrinsèque des capitaux propres, et de quoi la relire."""

    metric: str = ""                  # "roic" | "roe" | "" si inéligible
    capital_base: float = NAN         # B
    metric_value: float = NAN         # R0
    cost_of_capital: float = NAN      # r
    market_premium: float = NAN       # prime de marché de la région retenue
    extra_premium: float = NAN        # supplément SMB/HML/RMW/CMA
    premium_detail: Dict[str, float] = field(default_factory=dict)
    rate_was_clipped: bool = False
    persistence: float = NAN          # phi
    intrinsic_equity: float = NAN     # V, en devise des comptes
    market_cap: float = NAN           # pour mémoire, même devise
    divergence_pct: float = NAN       # (V − capi) / capi × 100, SIGNÉ
    fair_value_per_share: float = NAN
    excess_return: float = NAN        # R0 − r
    eligible: bool = False
    reason: str = ""
    calibration_quarter: str = ""
    notes: List[str] = field(default_factory=list)

    @property
    def undervalued(self) -> bool:
        return (self.eligible
                and self.divergence_pct > DEFAULT_CONFIG.leverage_gap_threshold * 100)

    @property
    def overvalued(self) -> bool:
        return (self.eligible
                and self.divergence_pct < -DEFAULT_CONFIG.leverage_gap_threshold * 100)


# --------------------------------------------------------------------------- #
#  La valorisation                                                             #
# --------------------------------------------------------------------------- #

def intrinsic_value(
    fundamentals,
    market_cap: float,
    beta_asset: float,
    risk_free: float,
    calibration: dict,
    shares_outstanding: float = NAN,
    cfg: ValuationConfig = DEFAULT_CONFIG,
    erp: Optional[float] = None,
    extra_premium: float = 0.0,
    premium_detail: Optional[Dict[str, float]] = None,
) -> IntrinsicValue:
    """Valeur intrinsèque des capitaux propres d'un titre.

    Parameters
    ----------
    fundamentals      : objet `Fundamentals` (devise des comptes)
    market_cap        : capitalisation DANS LA DEVISE DES COMPTES
    beta_asset        : bêta d'actif, dé-leviérisé (voir l'écart assumé, en
                        tête de module)
    risk_free         : taux sans risque annuel, mesuré sur le facteur RF
    calibration       : archive chargée par `load_calibration`
    shares_outstanding: pour ramener la valeur à un prix par action
    erp               : prime de marché de la RÉGION ; à défaut, la prime
                        forfaitaire de la configuration
    extra_premium     : somme des charges du titre sur SMB/HML/RMW/CMA
                        multipliées par leurs primes longues. Sans lui, le
                        taux d'actualisation est un MEDAF à facteur unique :
                        si les rendements sont engendrés par cinq facteurs et
                        que le risque n'est tarifé que sur l'un d'eux, les
                        primes omises biaisent le coût du capital, et ce biais
                        passe dans chaque valeur intrinsèque.

    Une société que le modèle ne peut pas valoriser obtient NaN et une RAISON,
    jamais un nombre plausible mis à la place.
    """
    erp = cfg.equity_risk_premium if erp is None else float(erp)
    sector = str(getattr(fundamentals, "sector", "Unknown") or "Unknown")
    scfg = sector_calibration(sector, calibration)
    quarter = str((calibration or {}).get("quarter") or "")
    out = IntrinsicValue(
        calibration_quarter=quarter, market_cap=market_cap,
        market_premium=erp, extra_premium=float(extra_premium),
        premium_detail=dict(premium_detail or {}),
    )

    metric = scfg.get("metric")
    if not metric:
        out.reason = (
            f"Le secteur « {sector} » n'a pas de métrique exploitable dans la "
            "calibration : aucun rendement sur capital n'y persiste assez pour "
            "soutenir une projection."
        )
        return out
    out.metric = str(metric)

    phi = scfg.get("phi")
    try:
        phi = float(phi)
    except (TypeError, ValueError):
        phi = NAN
    if not (0.0 < phi < 1.0):
        out.reason = "Persistance non valide pour ce secteur."
        return out
    out.persistence = phi

    tax = getattr(fundamentals, "effective_tax_rate", NAN)
    if not (isinstance(tax, float) and math.isfinite(tax)):
        tax = getattr(fundamentals, "tax_rate", 0.25)
    debt = getattr(fundamentals, "total_debt", 0.0)
    cash = getattr(fundamentals, "cash", 0.0)
    debt = 0.0 if not math.isfinite(debt) else debt
    cash = 0.0 if not math.isfinite(cash) else cash
    net_debt = debt - cash

    beta = beta_asset if math.isfinite(beta_asset) else cfg.default_unlevered_beta

    if out.metric == "roic":
        base = fundamentals.invested_capital
        r0 = fundamentals.roic
        if not (math.isfinite(base) and base > 0):
            out.reason = "Capital investi non positif : la base de capital n'existe pas."
            return out
        # Coût du capital NON endetté : le flux d'exploitation est avant
        # service de la dette, donc l'actualiser au coût des fonds propres
        # compterait le levier deux fois.
        rate = risk_free + beta * erp + extra_premium
    else:
        base = getattr(fundamentals, "equity_common_avg", NAN)
        if not math.isfinite(base):
            base = getattr(fundamentals, "equity_common", NAN)
        if not math.isfinite(base):
            base = getattr(fundamentals, "total_equity", NAN)
        r0 = getattr(fundamentals, "roe", NAN)
        if not (math.isfinite(base) and base > 0):
            out.reason = (
                "Capitaux propres communs négatifs ou nuls : un rendement sur "
                "ces capitaux propres n'a pas de sens."
            )
            return out
        # Re-leviérisation de Hamada : le levier propre à la société entre
        # dans son coût des fonds propres par son propre D/E.
        ratio = min(max(debt / base, 0.0), 10.0) if base > 0 else 0.0
        beta_equity = beta * (1.0 + (1.0 - tax) * ratio)
        rate = risk_free + min(max(beta_equity, 0.20), 3.00) * erp + extra_premium

    out.capital_base = float(base)
    # Borné plutôt que rejeté : hors des bornes, le prix cible est un artefact
    # du taux et non un énoncé sur l'entreprise. Le titre garde donc un prix,
    # et le fait que le taux ait été borné est rapporté.
    bounded = clip_rate(rate)
    out.rate_was_clipped = bool(
        math.isfinite(rate) and abs(bounded - rate) > 1e-12
    )
    rate = bounded
    out.cost_of_capital = float(rate)

    if not (isinstance(r0, float) and math.isfinite(r0)):
        out.reason = f"{out.metric.upper()} non calculable sur les comptes publiés."
        return out
    low, high = cfg.return_winsor
    if not (low <= r0 <= high):
        # Hors de cette bande, le dénominateur s'est effondré : le chiffre est
        # un artefact, et le projeter donnerait un prix cible arbitraire.
        out.metric_value = float(r0)
        out.reason = (
            f"{out.metric.upper()} de {r0:.0%}, hors de la bande plausible "
            f"[{low:.0%}, {high:.0%}] : le dénominateur s'est effondré."
        )
        return out
    out.metric_value = float(r0)

    if rate <= 0:
        out.reason = "Coût du capital nul ou négatif."
        return out

    q = phi / (1.0 + rate)
    if not (0.0 < q < 1.0):
        out.reason = "Série divergente : la persistance dépasse le coût du capital."
        return out

    value = base + base * (r0 - rate) * q / (1.0 - q)
    if out.metric == "roic":
        # On passe d'une valeur de FIRME à une valeur de CAPITAUX PROPRES.
        value -= net_debt
    if not math.isfinite(value):
        out.reason = "Valeur non calculable."
        return out

    out.excess_return = float(r0 - rate)
    out.intrinsic_equity = float(value)

    if math.isfinite(market_cap) and market_cap > 0:
        out.divergence_pct = (value - market_cap) / market_cap * 100.0
        out.eligible = True
    else:
        out.reason = "Capitalisation boursière indisponible : aucune comparaison possible."
        return out

    shares = shares_outstanding
    if math.isfinite(shares) and shares > 0:
        out.fair_value_per_share = float(value / shares)

    # La base de capital est tenue CONSTANTE, là où en réalité elle croît avec
    # les bénéfices mis en réserve. C'est la forme standard pour un signal de
    # valeur relative, mais elle sous-estime une société en croissance — et
    # donc son prix cible. Signalé, puisque c'est le prix cible que
    # l'utilisateur va lire.
    out.notes.append(
        "La base de capital est supposée constante, alors qu'elle croît avec "
        "les bénéfices mis en réserve : le prix cible est prudent pour une "
        "société en croissance."
    )
    if out.metric == "roe" and sector in LENDERS:
        out.notes.append(
            "Secteur prêteur : la valorisation se fait sur les capitaux propres "
            "et non sur le capital investi, qui n'est pas défini pour une banque."
        )
    return out
