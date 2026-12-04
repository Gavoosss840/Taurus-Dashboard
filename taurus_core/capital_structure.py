"""
Taurus Dashboard – Écran de crédit Modigliani-Miller.

Ce module ne valorise plus. Il mesurait la juste valeur par la valeur actuelle
ajustée (APV) ; l'algorithme de production a retiré ce rôle à Modigliani-Miller
en novembre 2026 (`refactor(mm): retire the valuation flags, keep MM as a credit
veto`), et le dashboard suit.

La raison, mesurée côté algo : la valeur non endettée y était déduite du cours
(V_U = capitalisation + dette nette − bouclier fiscal), si bien que l'écart de
valorisation se réduisait algébriquement à

    divergence = −(VA détresse + VA agence) / capitalisation

vérifié sur le code à 1,4·10⁻¹⁴. La capitalisation s'annule, le bouclier
fiscal s'annule, et les deux termes survivants sont positifs par construction :
l'écart est TOUJOURS ≤ 0. Sur le S&P 500, « sous-évaluée » n'est jamais sortie —
0 fois sur 482 — et l'écart va de −0,00 % à −1,32 %. Retirer complètement
l'écran de la sélection déplace le Sharpe de 0,00 sur les quatre univers.

Le dashboard avait contourné le problème en estimant V_U depuis les
fondamentaux par APV. Cette estimation marchait, mais elle reposait sur une
perpétuité à deux étages dont la croissance de départ est l'hypothèse la plus
structurante — et une perpétuité de NOPAT n'a rien à dire d'une banque, d'une
foncière ou d'une société à capitaux propres négatifs. La valorisation est
désormais confiée au modèle de revenu résiduel (`taurus_core/residual_income.py`),
qui n'a qu'un seul paramètre non mesuré.

Ce qu'un écran MM peut légitimement dire, et que ce module garde : non pas
« cette entreprise est mal valorisée » — il prend le cours en entrée — mais
« ce bilan est fragile », à partir de trois lectures indépendantes :

  1. la couverture des intérêts (EBIT / charge d'intérêts) ;
  2. une perte d'exploitation chez une société endettée ;
  3. la probabilité de défaut de Merton, qui lit la valeur des capitaux
     propres contre la barrière de dette.

Le modèle de Merton traite les capitaux propres comme une option d'achat sur
l'actif économique, dont le prix d'exercice est la dette. La loi de Student
(ν = 5) y remplace la loi normale pour tenir compte des queues épaisses des
rendements, qu'une loi normale sous-estime gravement.

Les deux premières lectures ne s'appliquent pas aux prêteurs : la charge
d'intérêts d'une banque est le coût de sa matière première, pas un signal de
solvabilité. EBIT / intérêts est structurellement bas pour toute banque, et le
test condamnerait le secteur entier. Assureurs et foncières portent un levier
structurellement élevé pour des raisons du même ordre. Ces secteurs sont
screenés sur la seule probabilité de défaut, qui reste interprétable pour eux.

`unlever_beta` et `unlevered_cost_of_capital` restent exportés : le modèle de
revenu résiduel en a besoin pour obtenir un bêta d'actif.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
from scipy.stats import norm, t as student_t

from .config import DEFAULT_CONFIG, ValuationConfig

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
#  Coûts de détresse par secteur                                               #
# --------------------------------------------------------------------------- #
# Fraction de la valeur de la firme détruite en cas de faillite.  Une société
# technologique perd son capital humain, sa propriété intellectuelle et ses
# contrats ; un service public réglementé conserve des actifs physiques que le
# liquidateur revend près de leur valeur comptable.
# Sources : Altman (1984), Andrade & Kaplan (1998), Bris et al. (2006).

SECTOR_DISTRESS_RATE: Dict[str, float] = {
    "Information Technology": 0.40,
    "Communication Services": 0.35,
    "Health Care": 0.35,
    "Consumer Discretionary": 0.25,
    "Consumer Staples": 0.20,
    "Industrials": 0.18,
    "Materials": 0.15,
    "Energy": 0.15,
    "Financials": 0.10,
    "Real Estate": 0.08,
    "Utilities": 0.10,
    "Unknown": 0.20,
}

FLAT_DISTRESS_RATE = 0.20
FLAT_CREDIT_SPREAD = 0.02


@dataclass
class CreditResult:
    """Lecture de la solidité du bilan. Aucune juste valeur ici."""

    market_cap: float
    net_debt: float
    leverage_ratio: float
    interest_coverage: float
    prob_default: float
    credit_spread: float
    distress_rate: float
    pv_distress: float
    pv_agency: float
    pv_tax_shield: float
    unlevered_beta: float
    discount_rate: float          # r_U, utilisé par le revenu résiduel
    sector: str = "Unknown"
    is_lender: bool = False
    interest_imputed: bool = False
    credit_risk: bool = False
    credit_reason: str = ""
    notes: List[str] = field(default_factory=list)


def distress_rate(sector: str, cfg: ValuationConfig = DEFAULT_CONFIG) -> float:
    """Taux de destruction de valeur en faillite, propre au secteur."""
    if not cfg.industry_distress_costs:
        return FLAT_DISTRESS_RATE
    return SECTOR_DISTRESS_RATE.get(sector, SECTOR_DISTRESS_RATE["Unknown"])


def credit_spread(leverage_ratio: float, cfg: ValuationConfig = DEFAULT_CONFIG) -> float:
    """Spread de crédit estimé à partir du levier (dette / capitaux propres).

    Calage indicatif sur les spreads américains :
        D/E < 0,5 → ~100 pb (AAA/AA)      D/E = 2,0 → ~400 pb (BB)
        D/E = 1,0 → ~200 pb (A/BBB)       D/E > 5,0 → plafonné à 1 000 pb
    """
    if not cfg.variable_credit_spread:
        return FLAT_CREDIT_SPREAD
    spread = 0.005 + 0.03 * min(max(leverage_ratio, 0.0), 5.0)
    return float(np.clip(spread, 0.005, 0.10))


def debt_beta(spread: float, cfg: ValuationConfig = DEFAULT_CONFIG) -> float:
    """Risque systématique porté par la dette elle-même, déduit de son spread.

    La forme classique de Hamada suppose une dette SANS RISQUE (β_D = 0). Chez
    une société très endettée, cette hypothèse abaisse beaucoup trop β_U, donc
    r_U, donc gonfle la perpétuité : le modèle récompenserait l'endettement,
    précisément l'inversion contre laquelle la comparaison au niveau des
    capitaux propres met déjà en garde. Une société à D/E = 1,5 avec β_L = 0,95
    se dé-leviérise en β_U = 0,44 sous β_D = 0 — un bêta d'actif inférieur à
    celui d'un service public, pour une cyclique endettée.

    Une prime de crédit ne rémunère qu'en partie le risque systématique ; le
    reste couvre la perte attendue en cas de défaut et l'illiquidité. En
    retenir la moitié est l'approximation usuelle (Cooper & Davydenko, 2007),
    plafonnée à 0,4 : au-delà, la créance se comporte comme une action et la
    séparation dette / capitaux propres perd son sens.
    """
    if cfg.equity_risk_premium <= 0:
        return 0.0
    return float(np.clip(0.5 * spread / cfg.equity_risk_premium, 0.0, 0.4))


def unlever_beta(
    levered_beta: float,
    total_debt: float,
    equity_value: float,
    tax_rate: float,
    beta_debt: float = 0.0,
) -> float:
    """Dé-leviérisation d'un bêta de capitaux propres en bêta d'actif.

        β_U = (E·β_L + D(1 − τ)·β_D) / (E + D(1 − τ))

    qui se réduit à la forme de Hamada β_L / (1 + (1 − τ)·D/E) quand β_D = 0.

    Le bêta estimé par la régression Fama-French est celui des CAPITAUX
    PROPRES : il intègre le risque financier créé par la dette. Actualiser un
    flux d'exploitation à ce taux compterait le levier deux fois — une fois
    dans le taux, une fois dans la dette retranchée en fin de calcul.

    Le ratio D/E est pris en VALEUR DE MARCHÉ des capitaux propres, comme le
    veut la pratique : la valeur comptable est déformée par les rachats
    d'actions, au point de devenir négative. Il subsiste donc un couplage
    résiduel entre le cours et la juste valeur — un cours plus élevé abaisse
    D/E, relève β_U, relève r_U et abaisse la valeur actualisée. Ce couplage
    est d'un ordre de grandeur inférieur à celui du modèle d'origine (une
    hausse de 200 % du cours déplace la valeur non endettée de moins de 10 %,
    contre 100 % auparavant) et il joue dans le sens stabilisant : il renforce
    le signal au lieu de l'annuler.
    """
    if not math.isfinite(levered_beta) or equity_value <= 0:
        return float("nan")
    debt_value = max(total_debt, 0.0) * (1.0 - tax_rate)
    return float(
        (equity_value * levered_beta + debt_value * beta_debt)
        / (equity_value + debt_value)
    )


def unlevered_cost_of_capital(
    unlevered_beta_value: float,
    cfg: ValuationConfig = DEFAULT_CONFIG,
) -> float:
    """MEDAF sans effet de levier : r_U = rf + β_U × prime de risque actions."""
    beta = (
        unlevered_beta_value if math.isfinite(unlevered_beta_value)
        else cfg.default_unlevered_beta
    )
    # Un bêta négatif ou nul donnerait un taux d'actualisation inférieur au
    # taux sans risque, donc une valeur de perpétuité aberrante.
    beta = max(beta, 0.2)
    return float(cfg.risk_free_rate_annual + beta * cfg.equity_risk_premium)



def _clean(value: object, default: float = 0.0) -> float:
    """Convertit en flottant fini, ou renvoie `default`."""
    try:
        number = float(value)   # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


# Secteurs dont le levier est l'activité elle-même : la couverture des intérêts
# n'y signale rien. Ils restent screenés sur la probabilité de défaut.
LENDER_SECTORS = frozenset({
    "Financials", "Financial Services", "Banks", "Insurance", "Real Estate",
})


def credit_screen(
    fundamentals: Dict,
    market_cap: float,
    equity_volatility: float,
    levered_beta: float = float("nan"),
    cfg: ValuationConfig = DEFAULT_CONFIG,
) -> Optional[CreditResult]:
    """Fragilité du bilan d'un titre, et bêta d'actif pour la valorisation.

    Parameters
    ----------
    fundamentals      : dict avec total_debt, total_equity, cash, ebit,
                        interest_expense, tax_rate, fcf, sector
    market_cap        : capitalisation boursière courante
    equity_volatility : volatilité annualisée des capitaux propres (Merton)
    levered_beta      : bêta de marché issu de la régression Fama-French ;
                        à défaut, `cfg.default_unlevered_beta` est retenu

    Renvoie None si la capitalisation est inconnue : sans elle, ni Merton ni le
    levier de marché ne sont calculables. Contrairement à l'ancien
    `mm_valuation`, un EBIT négatif n'interrompt PLUS le calcul — c'est
    précisément le cas que l'écran de crédit doit signaler.
    """
    market_cap = _clean(market_cap, 0.0)
    if market_cap <= 0:
        logger.info("Capitalisation boursière indisponible — écran de crédit impossible.")
        return None

    total_debt = max(_clean(fundamentals.get("total_debt")), 0.0)
    cash = max(_clean(fundamentals.get("cash")), 0.0)
    book_equity = _clean(fundamentals.get("total_equity"))
    ebit = _clean(fundamentals.get("ebit"), float("nan"))
    interest_expense = _clean(fundamentals.get("interest_expense"))
    tax_rate = _clean(fundamentals.get("tax_rate"), cfg.default_tax_rate)
    free_cash_flow = _clean(fundamentals.get("fcf"))
    sector = str(fundamentals.get("sector") or "Unknown")
    sigma_equity = _clean(equity_volatility, 0.30) or 0.30

    risk_free = cfg.risk_free_rate_annual
    notes: List[str] = []
    net_debt = max(total_debt - cash, 0.0)

    # ── Levier ─────────────────────────────────────────────────────────── #
    # Les entreprises qui rachètent massivement leurs actions affichent des
    # capitaux propres comptables négatifs. Diviser par ces capitaux propres
    # donnerait un levier absurde : on bascule alors sur la capitalisation
    # boursière comme assiette, et on plafonne le ratio.
    equity_base = book_equity if book_equity > 0 else market_cap
    if book_equity <= 0:
        notes.append(
            "Capitaux propres comptables négatifs ou nuls (rachats d'actions) : "
            "le levier est calculé sur la capitalisation boursière."
        )
    leverage_ratio = min(total_debt / max(equity_base, 1.0), 10.0)

    # ── Coût de la dette et charge d'intérêts ──────────────────────────── #
    spread = credit_spread(leverage_ratio, cfg)
    interest_imputed = False
    if interest_expense <= 0 and total_debt > 0:
        interest_expense = total_debt * (risk_free + spread)
        interest_imputed = True
        notes.append(
            "Charge d'intérêts non publiée : imputée au coût de la dette estimé "
            f"({(risk_free + spread) * 100:.1f} %)."
        )

    shield_discount = risk_free + spread
    pv_tax_shield = (
        tax_rate * max(interest_expense, 0.0) / shield_discount
        if shield_discount > 0 else 0.0
    )

    # ── Bêta d'actif, pour le modèle de revenu résiduel ────────────────── #
    beta_unlevered = unlever_beta(
        levered_beta, total_debt, market_cap, tax_rate,
        beta_debt=debt_beta(spread, cfg),
    )
    if not math.isfinite(beta_unlevered):
        beta_unlevered = cfg.default_unlevered_beta
        notes.append(
            "Bêta de marché non estimable : bêta dé-leviérisé supposé égal à "
            f"{cfg.default_unlevered_beta:.1f}."
        )
    discount_rate = unlevered_cost_of_capital(beta_unlevered, cfg)

    # ── Probabilité de défaut (Merton) ─────────────────────────────────── #
    # Convention en dette BRUTE de bout en bout : valeur de firme = E + D,
    # barrière de défaut = D, et volatilité d'actif dé-leviérisée par E/(E+D).
    equity_value = max(market_cap, 1.0)
    debt_barrier = max(total_debt, 1.0)
    firm_value = equity_value + debt_barrier

    sigma_assets = sigma_equity * (equity_value / (equity_value + debt_barrier))
    probability_default = 0.0
    try:
        if sigma_assets > 0:
            d2 = (
                math.log(firm_value / debt_barrier)
                + (risk_free - 0.5 * sigma_assets ** 2)
            ) / sigma_assets
            if cfg.return_df and cfg.return_df > 2:
                probability_default = float(student_t.cdf(-d2, df=cfg.return_df))
            else:
                probability_default = float(norm.cdf(-d2))
    except (ValueError, ZeroDivisionError, OverflowError) as exc:
        logger.debug("Calcul de Merton impossible (%s) — probabilité de défaut nulle.", exc)
        notes.append("Probabilité de défaut non calculable : supposée nulle.")

    sector_rate = distress_rate(sector, cfg)
    pv_distress = probability_default * sector_rate * firm_value

    # ── Coûts d'agence (Jensen, 1986) ──────────────────────────────────── #
    # Conservés comme information de contexte : ils ne pèsent plus sur un
    # verdict de valorisation, mais un flux libre très élevé mal employé reste
    # une observation utile.
    agency_score = 0.0
    if leverage_ratio > 2.0:
        agency_score += (leverage_ratio - 2.0) * 0.05
    fcf_yield = max(free_cash_flow, 0.0) / market_cap
    if fcf_yield > 0.10:
        agency_score += (fcf_yield - 0.10) * 0.5
    pv_agency = agency_score * market_cap

    # ── Couverture des intérêts ────────────────────────────────────────── #
    coverage = float("inf")
    if interest_expense > 0 and math.isfinite(ebit):
        coverage = ebit / interest_expense

    # ── Le veto ────────────────────────────────────────────────────────── #
    is_lender = sector in LENDER_SECTORS
    thin_cover = (not is_lender) and coverage < cfg.min_interest_coverage
    loss_with_debt = (
        (not is_lender) and math.isfinite(ebit) and ebit < 0 and total_debt > 0
    )
    high_pd = probability_default > cfg.max_prob_default

    reason = ""
    if loss_with_debt:
        reason = (
            "Résultat d'exploitation négatif alors que la société porte de la "
            "dette : risque de solvabilité."
        )
    elif thin_cover:
        reason = (
            f"Couverture des intérêts de {coverage:.2f}× "
            f"(seuil {cfg.min_interest_coverage:.1f}×) : le résultat "
            "d'exploitation couvre à peine le service de la dette."
        )
    elif high_pd:
        reason = (
            f"Probabilité de défaut à un an de {probability_default * 100:.1f} % "
            f"(seuil {cfg.max_prob_default * 100:.0f} %) selon le modèle de "
            "Merton sous loi de Student."
        )

    if is_lender:
        notes.append(
            "Secteur prêteur : la couverture des intérêts n'y signale rien — la "
            "charge d'intérêts est le coût de la matière première, pas du "
            "financement. Seule la probabilité de défaut est retenue."
        )

    return CreditResult(
        market_cap=market_cap,
        net_debt=net_debt,
        leverage_ratio=leverage_ratio,
        interest_coverage=coverage,
        prob_default=probability_default,
        credit_spread=spread,
        distress_rate=sector_rate,
        pv_distress=pv_distress,
        pv_agency=pv_agency,
        pv_tax_shield=pv_tax_shield,
        unlevered_beta=beta_unlevered,
        discount_rate=discount_rate,
        sector=sector,
        is_lender=is_lender,
        interest_imputed=interest_imputed,
        credit_risk=bool(thin_cover or loss_with_debt or high_pd),
        credit_reason=reason,
        notes=notes,
    )
