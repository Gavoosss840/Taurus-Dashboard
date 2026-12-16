"""
Taurus Dashboard – Orchestrateur : du ticker au verdict.

Enchaîne les trois piliers de la stratégie Taurus sur un titre unique, puis
les agrège en un score composite et un verdict lisible.

Passage du cross-sectionnel à l'absolu
───────────────────────────────────────
L'algorithme de production est un long/short : il classe ~500 titres les uns
par rapport aux autres et retient les 25 meilleurs et les 25 pires.  Ce
classement n'a aucun sens sur un titre isolé.  Chaque pilier est donc rapporté
au SEUIL DE DÉCLENCHEMENT que l'algorithme utilise déjà en absolu :

    score = signal / seuil,  borné à ±2

Un score de +1 signifie « ce pilier déclenche exactement son signal d'achat » ;
+2 et au-delà, « il le déclenche deux fois plus fort ».  Le bornage empêche
une valeur aberrante — un t-stat de 40 sur un titre au cours figé — d'écraser
les deux autres piliers.

    • Alpha FF5   : t-stat / valeur critique de Student (typiquement 2,00)
    • Structure MM: divergence / 25 % (cfg.leverage_gap_threshold)
    • Momentum    : écart de momentum-Sharpe au marché / 0,50

Le score composite reprend la pondération de `TaurusConfig` :
0,40 alpha + 0,30 structure du capital + 0,30 momentum.
"""

from __future__ import annotations

import logging
import math
import os
import re
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from .alpha import AlphaResult, compute_alpha
from .capital_structure import CreditResult, credit_screen
from .cost_of_capital import extra_premium as factor_premium
from .cost_of_capital import long_run_premia, market_premium
from . import fair_value_bridge
from .residual_income import IntrinsicValue, intrinsic_value, load_calibration
from .config import DEFAULT_CONFIG, ValuationConfig
from .momentum import MomentumResult, compute_momentum
from .total_return import reconstruct as reconstruct_total_return
from .providers import factors as factors_provider
from .providers import fundamentals as fundamentals_provider
from .providers import fx as fx_provider
from .providers import prices as prices_provider
from .providers import quotes as quotes_provider
from .providers import regions as regions_provider

logger = logging.getLogger(__name__)

# Un ticker boursier, cotation américaine ou place locale : lettres, chiffres,
# point, tiret. Le suffixe de place peut allonger la chaîne — « RELIANCE.NS »
# fait onze caractères, « BRK-B » cinq, « 7203.T » six.
TICKER_PATTERN = re.compile(r"^[A-Z0-9][A-Z0-9.\-]{0,15}$")

VERDICT_UNDERVALUED = "SOUS-ÉVALUÉE"
VERDICT_OVERVALUED = "SUR-ÉVALUÉE"
VERDICT_FAIR = "AU JUSTE PRIX"


class TickerError(ValueError):
    """Ticker introuvable chez tous les fournisseurs de données."""


class InvalidTickerError(TickerError):
    """Ticker mal formé : la saisie elle-même est en cause, pas les données."""


@dataclass
class Pillar:
    """Un pilier d'analyse, normalisé pour l'affichage."""

    key: str
    name: str
    score: float                 # borné à ±cfg.score_clip
    weight: float
    available: bool
    headline: str                # valeur principale, déjà formatée
    verdict: str                 # SOUS-ÉVALUÉE / SUR-ÉVALUÉE / NEUTRE
    explanation: str
    details: Dict[str, object] = field(default_factory=dict)


@dataclass
class Analysis:
    """Résultat complet de l'analyse d'un titre."""

    ticker: str
    company_name: str
    sector: str
    currency: str            # devise de cotation
    region: str              # région Fama-French retenue
    region_label: str

    verdict: str
    verdict_label: str           # libellé nuancé (« fortement sous-évaluée »)
    composite_score: float
    confidence: float            # 0 → 1
    summary: str

    price: float
    fair_value: float
    upside_pct: float
    market_cap: float
    # Seuils du verdict traduits en COURS, tous piliers confondus : sous
    # `buy_below` le score composite passe en « sous-évaluée », au-dessus de
    # `sell_above` en « sur-évaluée ». NaN quand aucun cours n'y suffit —
    # le pilier Modigliani-Miller sature et les deux autres s'y opposent.
    buy_below: float
    sell_above: float
    # Pourquoi la zone d'achat n'existe pas. Vaut « fourchette_affichee » :
    # une juste valeur EST produite, avec sa fourchette, mais la traduire en
    # seuil de déclenchement en ferait un verdict que le modèle ne soutient
    # pas — son niveau absolu n'est pas tranché (médiane 0,58× le prix sur le
    # S&P 500), seul le classement entre titres est robuste.
    buy_below_reason: str

    pillars: List[Pillar]
    warnings: List[str]
    data_sources: Dict[str, str]
    computed_at: str
    elapsed_seconds: float

    # Fourchette de juste valeur. Jamais un nombre nu : un prix sans sa
    # fourchette se lit comme une mesure, et un flux de trésorerie actualisé
    # n'en est pas une. En mode estimé la demi-largeur vaut 15 à 30 % ; avec un
    # taux exigé donné, 3 à 8 %.
    fair_value_low: float = float("nan")
    fair_value_high: float = float("nan")
    fair_value_band_pct: float = float("nan")
    valuation_mode: str = ""           # "estimated" | "required"
    required_return_used: float = float("nan")

    # Objets bruts, exposés pour les tests et un éventuel export
    alpha: Optional[AlphaResult] = None
    valuation: Optional[IntrinsicValue] = None
    credit: Optional[CreditResult] = None
    momentum: Optional[MomentumResult] = None


# --------------------------------------------------------------------------- #
#  Normalisation d'un signal en score borné                                    #
# --------------------------------------------------------------------------- #

def _normalise(value: float, threshold: float, cfg: ValuationConfig) -> float:
    """Rapporte un signal à son seuil de déclenchement, borné à ±score_clip."""
    if not math.isfinite(value) or threshold <= 0:
        return 0.0
    return float(np.clip(value / threshold, -cfg.score_clip, cfg.score_clip))


def _pillar_verdict(score: float) -> str:
    if score >= 0.5:
        return VERDICT_UNDERVALUED
    if score <= -0.5:
        return VERDICT_OVERVALUED
    return "NEUTRE"


def _format_amount(value: float, currency: str = "USD") -> str:
    """Formate un montant en notation courte (Md, M)."""
    if not math.isfinite(value):
        return "n/d"
    symbol = {"USD": "$", "EUR": "€", "GBP": "£"}.get(currency, "")
    absolute = abs(value)
    if absolute >= 1e12:
        return f"{symbol}{value / 1e12:.2f} Bn"
    if absolute >= 1e9:
        return f"{symbol}{value / 1e9:.1f} Md"
    if absolute >= 1e6:
        return f"{symbol}{value / 1e6:.1f} M"
    return f"{symbol}{value:,.0f}".replace(",", " ")


# --------------------------------------------------------------------------- #
#  Construction des piliers                                                    #
# --------------------------------------------------------------------------- #

def _build_alpha_pillar(result: Optional[AlphaResult], cfg: ValuationConfig) -> Pillar:
    if result is None:
        return Pillar(
            key="alpha", name="Alpha Fama-French 5 facteurs", score=0.0,
            weight=cfg.w_alpha, available=False, headline="n/d", verdict="NEUTRE",
            explanation=(
                "Historique de cours trop court pour estimer l'alpha : il faut "
                f"au moins {cfg.hard_min_obs} mois de données."
            ),
        )

    score = _normalise(result.alpha_tstat, result.t_critical, cfg)

    # Le verdict du pilier suit le score (seuil 0,5), c'est-à-dire la moitié du
    # seuil de significativité. La formulation doit refléter ces trois bandes,
    # faute de quoi un t de 1,17 serait étiqueté « sous-évaluée » tout en étant
    # décrit comme non significatif — deux affirmations contradictoires.
    leaning_threshold = result.t_critical * cfg.verdict_threshold
    magnitude = abs(result.alpha_tstat) if math.isfinite(result.alpha_tstat) else 0.0

    # Nombre de mois qu'il faudrait pour que ce même alpha devienne
    # significatif : le t-stat croît comme la racine du nombre d'observations.
    months_needed = 0
    if 0 < magnitude < result.t_critical:
        months_needed = int(round(result.n_obs * (result.t_critical / magnitude) ** 2))

    if result.significant:
        sense = "supérieure" if result.direction > 0 else "inférieure"
        explanation = (
            f"Sur {result.n_obs} mois, le titre dégage une performance {sense} "
            f"de {abs(result.alpha_annual) * 100:.1f} % par an à ce que son "
            f"exposition aux cinq facteurs de risque justifie. L'écart est "
            f"statistiquement significatif (t = {result.alpha_tstat:.2f}, "
            f"p = {result.p_value:.3f}), donc peu susceptible d'être dû au hasard."
        )
    elif magnitude >= leaning_threshold:
        sense = "au-dessus" if result.direction > 0 else "en dessous"
        explanation = (
            f"L'alpha ressort à {result.alpha_annual * 100:+.1f} % par an, soit "
            f"{sense} de ce que l'exposition aux cinq facteurs de risque "
            f"justifie. Le signe est net mais l'écart n'atteint pas le seuil de "
            f"significativité (t = {result.alpha_tstat:.2f}, seuil "
            f"{result.t_critical:.2f}) : la tendance penche dans ce sens sans "
            "être démontrée. Ce pilier ne compte donc que pour une fraction de "
            "son poids."
        )
        if months_needed:
            explanation += (
                f" Au même rythme, il faudrait environ {months_needed} mois "
                f"({months_needed / 12:.0f} ans) d'historique pour conclure."
            )
    else:
        explanation = (
            f"L'alpha ressort à {result.alpha_annual * 100:+.1f} % par an mais "
            f"n'est pas significatif (t = {result.alpha_tstat:.2f}, seuil "
            f"{result.t_critical:.2f}) : sur {result.n_obs} mois, on ne peut pas "
            "le distinguer du bruit."
        )

    explanation += (
        f" Les cinq facteurs de risque expliquent "
        f"{result.r_squared * 100:.0f} % de la variance des rendements."
    )

    return Pillar(
        key="alpha",
        name="Alpha Fama-French 5 facteurs",
        score=score,
        weight=cfg.w_alpha,
        available=True,
        headline=f"{result.alpha_annual * 100:+.1f} % / an",
        verdict=_pillar_verdict(score),
        explanation=explanation,
        details={
            "alpha_annual": result.alpha_annual,
            "alpha_monthly": result.alpha_monthly,
            "t_stat": result.alpha_tstat,
            "t_critical": result.t_critical,
            "p_value": result.p_value,
            "significant": result.significant,
            "months_for_significance": months_needed or None,
            "r_squared": result.r_squared,
            "n_obs": result.n_obs,
            "betas": result.betas,
            "window": f"{result.window_start} → {result.window_end}",
        },
    )


def _half_width_pct(fair: float, low: float, high: float) -> float:
    """Demi-largeur de la fourchette, calculée et non reprise du fournisseur.

    Le champ `band_pct` du module de valorisation ne concorde pas avec les
    bornes qu'il renvoie lui-même : mesuré sur NextEra, il annonce 13,45 %
    alors que la fourchette 45,31 – 73,14 autour de 58,35 fait ±23,85 %, et
    qu'elle est de surcroît asymétrique (−22,35 % / +25,36 %). Les deux ne
    peuvent pas être vraies.

    Les bornes sont ce que l'utilisateur lit ; on en déduit donc la
    demi-largeur, et la valeur annoncée par le module est conservée à part pour
    que l'écart reste visible plutôt que masqué.
    """
    if not all(isinstance(x, float) and math.isfinite(x) for x in (fair, low, high)):
        return float("nan")
    if fair <= 0:
        return float("nan")
    return (high - low) / 2.0 / fair * 100.0


def _build_valuation_pillar(
    fv: Optional[Dict[str, object]],
    value: Optional[IntrinsicValue],
    credit: Optional[CreditResult],
    cfg: ValuationConfig,
) -> Pillar:
    """Pilier de valorisation, lu de `taurus.fair_value`.

    Ce pilier est **informatif et ne pèse pas sur le verdict**, et ce n'est pas
    un oubli. Mesuré en amont sur le S&P 500, la juste valeur médiane ressort
    autour de **0,58× le prix** : soit le marché est cher sous ces hypothèses,
    soit le modèle rate encore quelque chose — probablement l'immatériel passé
    en charges. Ce n'est pas tranché. La partie robuste est le **classement**
    entre titres : quand le taux bouge d'un point, seuls 4 à 7 % des verdicts
    relatifs changent. Un tableau de bord mono-titre n'a pas de classement, il
    ne peut donc pas transformer ce niveau en verdict.

    Ce qu'il affiche en revanche, parce que c'est ce que le modèle sait dire :
    un prix **avec sa fourchette**, le taux qui l'a produit, la part du prix qui
    vient de la perpétuité, et la croissance que le cours actuel suppose.
    """
    name = "Valorisation (flux de trésorerie actualisés)"
    weight = cfg.w_mm

    def _empty(headline: str, explanation: str, details=None) -> Pillar:
        return Pillar(
            key="valuation", name=name, score=0.0, weight=weight,
            available=False, headline=headline, verdict="NEUTRE",
            explanation=explanation, details=details or {"scores_verdict": False},
        )

    if fv is None:
        # Le module n'est pas accessible : on le dit, avec le remède, plutôt
        # que de retomber silencieusement sur un modèle que l'algorithme a
        # abandonné.
        return _empty("module absent", fair_value_bridge.unavailable_message(cfg))

    def _num(key):
        raw = fv.get(key)
        try:
            out = float(raw)                       # type: ignore[arg-type]
        except (TypeError, ValueError):
            return float("nan")
        return out if math.isfinite(out) else float("nan")

    # ── Le DCF a refusé, mais le multiple a répondu ───────────────────── #
    # C'est le cas pour lequel le second avis existe, et c'est exactement
    # celui où ce pilier sortait en avance : il renvoyait « non valorisée »
    # alors que le multiple avait un prix. L'amont avait trouvé le même
    # défaut dans son propre code — le multiple ne tournait qu'après un DCF
    # réussi, donc jamais sur les titres qui le justifient.
    #
    # Mesuré sur NextEra : DCF refusé pour dette nette supérieure à la valeur
    # actualisée, multiple à 56,79 ±13,2 % avec un R² ajusté de 0,66 sur
    # 27 pairs.
    if not fv.get("ok") and fv.get("multiple_ok"):
        m_fair = _num("multiple_fair_value")
        m_low, m_high = _num("multiple_low"), _num("multiple_high")
        m_band_module = _num("multiple_band_pct")
        m_band = _half_width_pct(m_fair, m_low, m_high)
        if not math.isfinite(m_band):
            m_band = m_band_module
        m_r2 = _num("multiple_adj_r2")
        m_peers = int(_num("multiple_n_peers") or 0)
        currency = str(fv.get("currency") or "")
        refus = str(fv.get("reason") or "")
        if math.isfinite(m_fair):
            headline = (f"{m_fair:,.2f}".replace(",", " ")
                        + (f" ({m_low:,.2f} – {m_high:,.2f})".replace(",", " ")
                           if math.isfinite(m_low) and math.isfinite(m_high) else ""))
            explanation = (
                f"Le flux de trésorerie actualisé refuse ce titre : {refus}. "
                f"Le multiple EV/EBIT de son secteur, lui, répond "
                f"{m_fair:,.2f} {currency}".replace(",", " ")
            )
            if math.isfinite(m_band):
                explanation += f" ±{m_band:.0f} %"
            explanation += (
                f", avec un R² ajusté de {m_r2:.2f} sur {m_peers} pairs. "
                "C'est précisément le cas pour lequel ce second avis existe — "
                "les sociétés dont la dette nette dépasse la valeur actualisée "
                "de l'entreprise, foncières et services aux collectivités en "
                "tête, relèvent de l'actif net ou des comparables, pas d'un "
                "flux actualisé.\n\nÀ lire avec sa limite : ce prix répond à "
                "« combien le marché paie-t-il une société comme celle-ci », "
                "pas à « combien vaut-elle ». Si le marché entier est cher, ce "
                "chiffre l'est aussi. Le modèle se valide par un-contre-tous à "
                "chaque appel et refuse s'il ne bat pas la médiane de son "
                "secteur ; quatre secteurs passent aujourd'hui."
            )
            return Pillar(
                key="valuation", name=name, score=0.0, weight=weight,
                available=False, headline=headline, verdict="NEUTRE",
                explanation=explanation,
                details={
                    "scores_verdict": False, "source": "multiple sectoriel",
                    "dcf_reason": refus, "currency": currency,
                    "multiple_fair_value": m_fair, "multiple_low": m_low,
                    "multiple_high": m_high, "multiple_band_pct": m_band,
                    "multiple_band_pct_module": m_band_module,
                    "multiple_adj_r2": m_r2, "multiple_n_peers": m_peers,
                },
            )

    if not fv.get("ok"):
        reason = str(fv.get("reason") or "non valorisée")
        # « no growth estimate » n'est presque jamais une propriété de la
        # société : c'est le symptôme du quota de cotation épuisé. Le module
        # lit la croissance dans les colonnes de tendance du panel, que le
        # fournisseur ne renvoie plus une fois le seuil atteint. Mesuré ici :
        # le MÊME titre a été valorisé puis refusé pour ce motif à trois appels
        # d'intervalle, le temps que le quota tombe.
        if "no growth estimate" in reason.lower():
            return _empty(
                "quota épuisé",
                "La croissance n'a pas pu être estimée : le panel ne porte ni "
                "tendance pluriannuelle ni variation d'un exercice à l'autre. "
                "C'est presque toujours le quota du fournisseur de données qui "
                "est épuisé, et non une propriété de la société — le même titre "
                "se valorise normalement une fois le quota reconstitué. "
                "Réessayez plus tard, ou lancez d'abord « --mode orders » côté "
                "algorithme : il remplit le cache des fondamentaux, que ce "
                "tableau de bord relit ensuite sans rien retélécharger.",
                {"scores_verdict": False, "reason": reason,
                 "mode": fv.get("mode"), "likely_quota": True},
            )

        traduction = {
            "no EBIT": (
                "Pas de résultat d'exploitation : un établissement financier "
                "n'en a pas au sens industriel, et un flux de trésorerie "
                "disponible à la firme n'a pas de sens pour lui. Les banques "
                "et les foncières relèvent d'une autre méthode — actif net "
                "réévalué plutôt que flux actualisés."
            ),
        }
        explanation = traduction.get(reason, f"Titre non valorisable : {reason}.")
        if "net debt" in reason.lower():
            explanation += (
                " La dette nette dépasse la valeur actualisée de l'entreprise : "
                "le module refuse de renvoyer un prix négatif. Cela frappe "
                "surtout les foncières."
            )
        motif_multiple = str(fv.get("multiple_reason") or "")
        if motif_multiple:
            explanation += (
                f" Le second avis par multiple sectoriel n'a pas pu prendre le "
                f"relais non plus : {motif_multiple}."
            )
        return _empty(
            "non valorisée",
            explanation,
            {"scores_verdict": False, "reason": reason, "mode": fv.get("mode"),
             "multiple_reason": motif_multiple or None},
        )

    fair = _num("fair_value")
    low, high = _num("low"), _num("high")
    band_module = _num("band_pct")
    band = _half_width_pct(fair, low, high)
    if not math.isfinite(band):
        band = band_module
    # Le taux à AFFICHER est le taux EXIGÉ, pas le coût moyen du capital. En
    # mode exigé, le module pose `cost_of_equity = required_return` puis en
    # déduit un WACC qui y mêle le coût de la dette : mesuré au même taux
    # exigé, Shell ressort à 9,04 % de WACC et Microsoft à 10,68 %, l'écart
    # venant de leur dette et non d'une décision. Afficher le WACC sous le
    # libellé « taux exigé » laisserait croire que le seuil change d'un titre
    # à l'autre. Le WACC reste dans le détail, puisque c'est lui qui actualise.
    rate = _num("cost_of_equity")
    wacc = _num("wacc")
    if not math.isfinite(rate):
        rate = wacc
    growth = _num("growth")
    terminal = _num("terminal_share")
    implied = _num("implied_growth")
    gap = _num("growth_gap_pts")
    upside = _num("upside_pct")
    mode = str(fv.get("mode") or "")
    currency = str(fv.get("currency") or "")

    # ── La fourchette, jamais le point seul ────────────────────────────── #
    if math.isfinite(low) and math.isfinite(high):
        headline = f"{fair:,.2f} ({low:,.2f} – {high:,.2f})".replace(",", " ")
    else:
        headline = f"{fair:,.2f}".replace(",", " ")

    if mode == "required":
        if fv.get("rate_source") == "configuration":
            origine = "que vous avez fixé"
        elif fv.get("premium_source") == "implied":
            origine = ("taux sans risque plus la prime de risque IMPLICITE du "
                       "marché, celle qui égalise la valeur agrégée du modèle "
                       "et la capitalisation agrégée de l'univers")
        elif fv.get("premium_source") == "historical":
            origine = ("taux sans risque plus la prime HISTORIQUE — la prime "
                       "implicite n'a pas pu être résolue, et l'historique "
                       "sous-estime chaque valeur")
        else:
            origine = "suggéré par l'algorithme"
        amorce = (
            f"Au taux de rendement exigé de {rate * 100:.2f} % ({origine}), la "
            "valeur ressort à "
        )
        regime = (
            " Le taux étant une décision et non une estimation, son erreur sort "
            "du calcul : il ne reste que l'incertitude sur la croissance, d'où "
            "une fourchette d'environ 5 %."
        )
    else:
        # Le mode estimé ne devrait pas se produire : il est 15 à 30 % large et
        # télécharge le panel entier d'un univers. S'il est là, c'est que le
        # taux n'a pas pu être résolu.
        amorce = (
            f"ATTENTION — mode « taux estimé » : au coût du capital estimé de "
            f"{rate * 100:.2f} %, la valeur ressort à "
        )
        regime = (
            " Ce mode n'est pas celui que le tableau de bord doit utiliser : sa "
            "fourchette fait 15 à 30 % PAR CONSTRUCTION, contre environ 5 % en "
            "mode exigé, et il télécharge le panel entier d'un univers. Le taux "
            "exigé n'a pas pu être résolu — fixez TAURUS_REQUIRED_RETURN."
        )

    explanation = amorce + f"{fair:,.2f} {currency}".replace(",", " ")
    if math.isfinite(band):
        explanation += f", soit ±{band:.1f} % autour de ce centre."
    explanation += regime

    if math.isfinite(wacc) and math.isfinite(rate) and abs(wacc - rate) > 1e-9:
        explanation += (
            f" Le flux est actualisé à {wacc * 100:.2f} %, le taux exigé mêlé "
            "au coût de la dette de la société — c'est pourquoi deux sociétés "
            "au même seuil n'ont pas le même taux d'actualisation."
        )
    if math.isfinite(growth):
        source = str(fv.get("growth_source") or "mesurée")
        explanation += (
            f" La croissance retenue est de {growth * 100:.1f} % par an "
            f"({source}), avec un réinvestissement DÉDUIT d'elle par "
            "g = ROIC × réinvestissement : une société ne croît pas sans payer "
            "ce que la croissance coûte."
        )
    if math.isfinite(implied) and math.isfinite(gap):
        sens = "au-delà de" if gap > 0 else "en deçà de"
        explanation += (
            f" Le cours actuel suppose {implied * 100:.1f} % de croissance, soit "
            f"{abs(gap):.1f} points {sens} celle retenue."
        )
    if math.isfinite(terminal):
        explanation += (
            f" Attention : {terminal * 100:.0f} % de ce prix vient de la valeur "
            "terminale. Le prix est donc majoritairement une hypothèse sur la "
            "perpétuité, pas une mesure des dix prochaines années."
        )
    explanation += (
        " Cet écart se lit comme un RANG, pas comme un verdict : au taux exigé, "
        "presque tout ressort surévalué — c'est mécanique, pas un signal de "
        "vente. « La moins chère des sept » tient, parce que l'hypothèse de "
        "taux est partagée et s'annule dans la comparaison ; « surévaluée de "
        "40 % » ne tient pas. Ce pilier ne rend donc pas de verdict et son "
        "poids est reporté sur l'alpha et le momentum."
    )

    # ── Second avis : le multiple sectoriel ───────────────────────────── #
    mult_fair = _num("multiple_fair_value")
    if math.isfinite(mult_fair):
        mult_band = _num("multiple_band_pct")
        explanation += (
            f" Second avis — le multiple EV/EBIT du secteur donne "
            f"{mult_fair:,.2f}".replace(",", " ")
        )
        if math.isfinite(mult_band):
            explanation += f" ±{mult_band:.0f} %"
        explanation += (
            f" (R² ajusté {_num('multiple_adj_r2'):.2f} sur "
            f"{int(_num('multiple_n_peers') or 0)} pairs). "
        )
        if math.isfinite(fair) and fair > 0:
            ecart = mult_fair / fair
            if ecart > 1.5 or ecart < 1 / 1.5:
                explanation += (
                    f"Les deux méthodes divergent d'un facteur {max(ecart, 1/ecart):.1f} : "
                    "c'est en soi l'information. Le flux actualisé part des "
                    "flux de l'entreprise, le multiple de ce que le marché "
                    "paie des sociétés comparables."
                )
            else:
                explanation += "Les deux méthodes concordent, ce qui est un vrai signal."

    details = {
        "scores_verdict": False,
        "mode": mode,
        "multiple_fair_value": mult_fair,
        "multiple_low": _num("multiple_low"),
        "multiple_high": _num("multiple_high"),
        "multiple_band_pct": _num("multiple_band_pct"),
        "multiple_adj_r2": _num("multiple_adj_r2"),
        "multiple_n_peers": _num("multiple_n_peers"),
        "multiple_reason": fv.get("multiple_reason"),
        "fair_value": fair,
        "low": low,
        "high": high,
        "band_pct": band,
        "band_pct_module": band_module,
        "upside_pct": upside,
        "wacc": wacc,
        "cost_of_equity": rate,
        "growth": growth,
        "growth_source": fv.get("growth_source"),
        "terminal_share": terminal,
        "implied_growth": implied,
        "growth_gap_pts": gap,
        "beta_source": fv.get("beta_source"),
        "region": fv.get("region"),
        "rate_source": fv.get("rate_source"),
        "premium_source": fv.get("premium_source"),
        "equity_premium": fv.get("equity_premium"),
        "band_note": str(fv.get("band_note") or ""),
        "notes": [str(n) for n in (fv.get("notes") or [])],
        "currency": currency,
    }
    if credit is not None:
        details.update({
            "interest_coverage": credit.interest_coverage,
            "prob_default": credit.prob_default,
            "credit_risk": credit.credit_risk,
            "credit_reason": credit.credit_reason,
        })
    # Le revenu résiduel de l'algorithme précédent reste calculé : c'est une
    # seconde lecture, sur une base de capital et non sur des flux, et leur
    # désaccord est en soi une information.
    if value is not None and value.eligible:
        details["residual_income_divergence_pct"] = value.divergence_pct
        details["residual_income_metric"] = value.metric

    return Pillar(
        key="valuation", name=name, score=0.0, weight=weight,
        available=False,            # informatif : il ne pèse pas sur le verdict
        headline=headline, verdict="NEUTRE",
        explanation=explanation, details=details,
    )


def _build_momentum_pillar(
    result: Optional[MomentumResult], cfg: ValuationConfig,
) -> Pillar:
    if result is None:
        return Pillar(
            key="momentum", name="Momentum 12-1 ajusté de la volatilité",
            score=0.0, weight=cfg.w_momentum, available=False, headline="n/d",
            verdict="NEUTRE",
            explanation=(
                "Historique insuffisant : le momentum 12-1 exige au moins "
                f"{cfg.momentum_months + cfg.momentum_skip + 1} mois de cours."
            ),
        )

    score = _normalise(result.excess_sharpe, cfg.momentum_scale, cfg)

    if math.isfinite(result.excess_sharpe):
        comparison = (
            "au-dessus" if result.excess_sharpe > 0 else "en dessous"
        )
        explanation = (
            f"Sur les 12 mois arrêtés il y a un mois, le titre progresse de "
            f"{result.raw * 100:+.1f} % pour une volatilité de "
            f"{result.volatility * 100:.0f} %, soit un momentum ajusté du risque "
            f"de {result.sharpe:.2f} — {comparison} du marché ({result.market_sharpe:.2f}). "
            "Le mois le plus récent est écarté pour neutraliser le retournement "
            "de court terme."
        )
    else:
        explanation = (
            f"Le titre progresse de {result.raw * 100:+.1f} % sur la fenêtre "
            "12-1, mais la comparaison au marché n'a pas pu être établie."
        )

    if result.crash_regime:
        explanation += (
            " Attention : la volatilité du marché signale un régime de krach de "
            "momentum, où ce signal s'inverse brutalement — son poids est réduit."
        )

    return Pillar(
        key="momentum",
        name="Momentum 12-1 ajusté de la volatilité",
        score=score,
        weight=cfg.w_momentum,
        available=True,
        headline=f"{result.raw * 100:+.1f} %",
        verdict=_pillar_verdict(score),
        explanation=explanation,
        details={
            "raw": result.raw,
            "volatility": result.volatility,
            "sharpe": result.sharpe,
            "market_raw": result.market_raw,
            "market_sharpe": result.market_sharpe,
            "excess_sharpe": result.excess_sharpe,
            "crash_regime": result.crash_regime,
            "window": f"{result.window_start} → {result.window_end}",
        },
    )


# --------------------------------------------------------------------------- #
#  Agrégation                                                                  #
# --------------------------------------------------------------------------- #

def _combine(pillars: List[Pillar], crash_regime: bool, cfg: ValuationConfig) -> float:
    """Score composite pondéré, renormalisé sur les piliers disponibles.

    Si un pilier manque (fondamentaux introuvables, historique trop court), son
    poids est redistribué sur les autres plutôt que compté comme un zéro : un
    signal absent n'est pas un signal neutre.
    """
    weights = {pillar.key: pillar.weight for pillar in pillars}

    if crash_regime and cfg.momentum_crash_dampen:
        # Comme dans l'algorithme de production : la moitié du poids du
        # momentum bascule sur l'alpha en régime de krach.
        transfer = weights.get("momentum", 0.0) * 0.5
        weights["momentum"] = weights.get("momentum", 0.0) - transfer
        weights["alpha"] = weights.get("alpha", 0.0) + transfer

    available = [p for p in pillars if p.available]
    total_weight = sum(weights[p.key] for p in available)
    if total_weight <= 0:
        return 0.0

    return float(sum(p.score * weights[p.key] for p in available) / total_weight)


def _verdict_from_score(score: float, cfg: ValuationConfig) -> tuple[str, str]:
    """Traduit le score composite en verdict et en libellé nuancé."""
    if score >= cfg.verdict_strong_threshold:
        return VERDICT_UNDERVALUED, "Fortement sous-évaluée"
    if score >= cfg.verdict_threshold:
        return VERDICT_UNDERVALUED, "Sous-évaluée"
    if score <= -cfg.verdict_strong_threshold:
        return VERDICT_OVERVALUED, "Fortement sur-évaluée"
    if score <= -cfg.verdict_threshold:
        return VERDICT_OVERVALUED, "Sur-évaluée"
    return VERDICT_FAIR, "Au juste prix"


def _confidence(pillars: List[Pillar], alpha: Optional[AlphaResult],
                warnings: List[str], cfg: ValuationConfig) -> float:
    """Indice de fiabilité du verdict, entre 0 et 1.

    Agrège la couverture des piliers, la longueur de l'historique de
    régression et le nombre d'alertes sur la qualité des données.
    """
    available = [p for p in pillars if p.available]
    coverage = sum(p.weight for p in available) / max(
        sum(p.weight for p in pillars), 1e-9
    )

    history = 1.0
    if alpha is not None:
        # Plein crédit à partir de cfg.lookback_months mois de régression.
        history = min(alpha.n_obs / cfg.lookback_months, 1.0)
    else:
        history = 0.4

    penalty = min(len(warnings) * 0.08, 0.30)
    return float(np.clip(0.55 * coverage + 0.45 * history - penalty, 0.0, 1.0))


def _short_name(pillar: Pillar) -> str:
    """Nom du pilier ramené à sa partie utile, pour une énumération."""
    return pillar.name.split("(")[0].strip().lower()


def _summary(analysis_ticker: str, verdict: str, label: str, score: float,
             upside: float, pillars: List[Pillar]) -> str:
    """Phrase de synthèse affichée en tête du dashboard."""
    available = [p for p in pillars if p.available]
    leaning_under = [p for p in available if p.verdict == VERDICT_UNDERVALUED]
    leaning_over = [p for p in available if p.verdict == VERDICT_OVERVALUED]

    if verdict == VERDICT_FAIR:
        opening = (
            f"{analysis_ticker} ressort au juste prix : le score composite de "
            f"{score:+.2f} reste dans la zone neutre."
        )
    else:
        sense = "décote" if verdict == VERDICT_UNDERVALUED else "surcote"
        opening = (
            f"{analysis_ticker} ressort {label.lower()} : score composite de "
            f"{score:+.2f}, soit une {sense} par rapport à la valeur que "
            "le modèle Taurus justifie."
        )

    # L'écart au juste prix N'ENTRE PAS dans le résumé comme un « potentiel ».
    #
    # Deux raisons, mesurées. D'abord le libellé était périmé : la juste valeur
    # ne vient plus de Modigliani-Miller mais d'un flux de trésorerie actualisé.
    # Ensuite et surtout, le mettre là en faisait un VERDICT, alors que le
    # pilier qui le produit n'en rend pas : au taux exigé presque tout ressort
    # surévalué, mécaniquement. Live Nation l'a montré — verdict « sous-évaluée »
    # (alpha +28,4 %/an, momentum 1,43 contre 0,73) juste à côté d'un
    # « potentiel de −83 % », deux phrases qui se contredisent dans la même
    # carte alors qu'elles répondent à deux questions différentes.
    #
    # L'écart reste affiché sur la carte, étiqueté comme un rang, avec le taux
    # qui l'a produit. Il n'a pas sa place dans la phrase qui porte le verdict.

    # Le désaccord entre piliers est l'information la plus utile : c'est lui
    # qui explique un score composite modéré, et c'est à l'analyste de le
    # trancher. Un pilier plus optimiste que le verdict d'ensemble n'est pas
    # « en sens inverse » pour autant — seule une opposition franche entre
    # sous-évaluation et surévaluation mérite ce terme.
    if leaning_under and leaning_over:
        opening += (
            f" Les piliers divergent : {', '.join(_short_name(p) for p in leaning_under)} "
            f"vers la sous-évaluation, {', '.join(_short_name(p) for p in leaning_over)} "
            "vers la surévaluation."
        )
    elif verdict == VERDICT_FAIR and (leaning_under or leaning_over):
        leaning = leaning_under or leaning_over
        direction = "la sous-évaluation" if leaning_under else "la surévaluation"
        plural = "s" if len(leaning) > 1 else ""
        opening += (
            f" Le{plural} pilier{plural} {', '.join(_short_name(p) for p in leaning)} "
            f"penche{'nt' if plural else ''} vers {direction}, sans entraîner les "
            "autres : le verdict d'ensemble reste au juste prix."
        )
    elif verdict != VERDICT_FAIR:
        agreeing = leaning_under if verdict == VERDICT_UNDERVALUED else leaning_over
        neutral = [p for p in available if p.verdict == "NEUTRE"]
        if agreeing:
            opening += f" Piliers concordants : {', '.join(_short_name(p) for p in agreeing)}."
        if neutral:
            opening += f" Sans opinion : {', '.join(_short_name(p) for p in neutral)}."

    return opening


# --------------------------------------------------------------------------- #
#  Point d'entrée                                                              #
# --------------------------------------------------------------------------- #

def normalise_ticker(ticker: str) -> str:
    """Valide et normalise un ticker saisi par l'utilisateur."""
    candidate = (ticker or "").strip().upper()
    if not candidate:
        raise InvalidTickerError("Aucun ticker fourni.")
    if not TICKER_PATTERN.match(candidate):
        raise InvalidTickerError(
            f"« {ticker} » n'est pas un ticker valide : attendu 1 à 10 "
            "caractères alphanumériques (par exemple AAPL, MSFT, BRK-B)."
        )
    return candidate


# --------------------------------------------------------------------------- #
#  Pilier Modigliani-Miller : rapprochement des devises                        #
# --------------------------------------------------------------------------- #

def _valuation_pillar(
    accounting,
    quote,
    history,
    price: float,
    quote_currency: str,
    monthly_prices: pd.Series,
    alpha_result: Optional[AlphaResult],
    risk_free: float,
    calibration: dict,
    erp: float,
    extra: float,
    premium_detail: Dict[str, float],
    subunit_factor: float,
    cfg: ValuationConfig,
) -> tuple[float, float, Optional[IntrinsicValue], Optional[CreditResult], List[str]]:
    """Valeur intrinsèque et solidité du bilan, dans la devise des comptes.

    Deux pièges spécifiques aux titres étrangers :

      • Les comptes et la cotation ne sont pas toujours dans la même devise.
        ASML publie en euros et cote en dollars à New York : comparer
        directement ses fondamentaux à sa capitalisation mesurerait la parité
        EUR/USD, pas une décote.

      • Un certificat de dépôt américain ne vaut pas une action. Un ADR Toyota
        représente dix actions ordinaires, or SEC EDGAR publie le nombre
        d'ACTIONS ORDINAIRES. Reconstituer la capitalisation par « actions ×
        cours » la multiplierait par dix. On interroge donc un fournisseur qui
        connaît le titre coté, et la reconstitution n'intervient qu'à défaut,
        avec un avertissement.

    Renvoie (capitalisation dans la devise de COTATION — celle que
    l'utilisateur voit à côté du cours —, capitalisation dans la devise des
    comptes, valeur intrinsèque, écran de crédit, messages).
    """
    notes: List[str] = []
    accounting_currency = (accounting.currency or quote_currency).upper()

    # ── Capitalisation, dans la devise des comptes ─────────────────────── #
    market_cap = float("nan")
    market_cap_currency = accounting_currency

    if quote is not None and math.isfinite(quote.market_cap):
        market_cap = quote.market_cap
        market_cap_currency = (quote.currency or quote_currency).upper()
    else:
        shares = accounting.shares_outstanding
        if math.isfinite(shares) and shares > 0 and math.isfinite(price):
            market_cap = shares * price
            market_cap_currency = quote_currency
            if accounting_currency != quote_currency:
                notes.append(
                    "Capitalisation reconstituée à partir du nombre d'actions "
                    "publié à la SEC et du cours. S'il s'agit d'un certificat "
                    "de dépôt (ADR) représentant plusieurs actions ordinaires, "
                    "elle est surestimée d'autant et la juste valeur est à "
                    "lire avec prudence."
                )
        else:
            notes.append(
                "Capitalisation boursière indisponible : la valeur intrinsèque "
                "n'a pas pu être estimée."
            )
            return float("nan"), float("nan"), None, None, notes

    # ── Vérification croisée : capitalisation contre actions × cours ───── #
    # Trois erreurs se ressemblent de l'extérieur et se détectent par la même
    # mesure : une devise mal étiquetée (un cours en pence lu comme des
    # livres), un certificat de dépôt dont le ratio n'est pas 1 (un ADR Toyota
    # représente dix actions ordinaires), et un nombre d'actions portant sur
    # une autre ligne de cotation. Toutes déplacent le rapport entre la
    # capitalisation publiée et le produit actions × cours.
    #
    # On ne corrige pas : on ne sait pas laquelle des deux sources a tort. On
    # le dit, parce qu'un écart d'un facteur dix sur la capitalisation déplace
    # la divergence de valorisation d'autant.
    _shares = accounting.shares_outstanding
    if (math.isfinite(market_cap) and market_cap > 0
            and math.isfinite(_shares) and _shares > 0 and math.isfinite(price)):
        _price_in_cap_currency = price
        if quote_currency != market_cap_currency:
            _rate = fx_provider.latest_rate(quote_currency, market_cap_currency, cfg)
            _price_in_cap_currency = (
                price * _rate if _rate is not None else float("nan")
            )
        if math.isfinite(_price_in_cap_currency) and _price_in_cap_currency > 0:
            _ratio = (_shares * _price_in_cap_currency) / market_cap
            if _ratio > 3.0 or _ratio < 1.0 / 3.0:
                notes.append(
                    f"Capitalisation publiée ({_format_amount(market_cap)} "
                    f"{market_cap_currency}) et produit actions × cours "
                    f"({_format_amount(_shares * _price_in_cap_currency)} "
                    f"{market_cap_currency}) diffèrent d'un facteur "
                    f"{max(_ratio, 1.0 / _ratio):.1f}. Causes usuelles : un "
                    "certificat de dépôt représentant plusieurs actions "
                    "ordinaires, une devise de cotation mal étiquetée, ou un "
                    "nombre d'actions portant sur une autre ligne. La "
                    "valorisation utilise la capitalisation publiée ; elle est "
                    "à lire avec prudence."
                )

    # Capitalisation telle qu'elle sera AFFICHÉE, dans la devise de cotation :
    # la montrer en euros sous un symbole dollar induirait en erreur.
    display_cap = market_cap
    if market_cap_currency != quote_currency:
        display_rate = fx_provider.latest_rate(market_cap_currency, quote_currency, cfg)
        display_cap = market_cap * display_rate if display_rate is not None else float("nan")

    # Conversion vers la devise des comptes, pour l'écran Modigliani-Miller.
    if market_cap_currency != accounting_currency:
        rate = fx_provider.latest_rate(market_cap_currency, accounting_currency, cfg)
        if rate is None:
            notes.append(
                f"Comptes en {accounting_currency}, capitalisation en "
                f"{market_cap_currency}, et taux de change indisponible : "
                "la valeur intrinsèque n'a pas pu être estimée."
            )
            return display_cap, float("nan"), None, None, notes
        market_cap = market_cap * rate

    if not math.isfinite(market_cap) or market_cap <= 0:
        notes.append(
            "Capitalisation boursière inexploitable : la valeur intrinsèque "
            "n'a pas pu être estimée."
        )
        return display_cap, float("nan"), None, None, notes

    # ── Volatilité des capitaux propres, pour le modèle de Merton ──────── #
    recent = monthly_prices.pct_change(fill_method=None).dropna().tail(cfg.lookback_months)
    equity_vol = float(recent.std() * np.sqrt(12)) if len(recent) >= 12 else 0.30

    # Le bêta vient de la régression Fama-French : même titre, même fenêtre,
    # donc un bêta cohérent avec l'alpha affiché à côté.
    levered_beta = (
        alpha_result.betas.get("Mkt-RF", float("nan"))
        if alpha_result is not None else float("nan")
    )

    # Le nombre d'actions ramène la valeur intrinsèque à un prix. Il doit
    # correspondre au titre COTÉ : on le déduit de la capitalisation et du
    # cours, tous deux relatifs au même titre, plutôt que du chiffre SEC qui
    # porte sur les actions ordinaires — un ADR Toyota représente dix actions.
    implied_shares = float("nan")
    if math.isfinite(price) and price > 0:
        price_in_accounting = price
        if quote_currency != accounting_currency:
            rate = fx_provider.latest_rate(quote_currency, accounting_currency, cfg)
            price_in_accounting = price * rate if rate is not None else float("nan")
        if math.isfinite(price_in_accounting) and price_in_accounting > 0:
            implied_shares = market_cap / price_in_accounting

    fundamentals_row = accounting.to_dict()

    # ── Écran de crédit : fragilité du bilan, et bêta d'actif ──────────── #
    credit = credit_screen(fundamentals_row, market_cap, equity_vol, levered_beta, cfg)
    if credit is not None:
        notes.extend(credit.notes)
        if credit.credit_risk:
            notes.append("Risque de crédit : " + credit.credit_reason)

    # ── Valeur intrinsèque par le revenu résiduel ──────────────────────── #
    beta_asset = credit.unlevered_beta if credit is not None else float("nan")
    value = intrinsic_value(
        accounting, market_cap, beta_asset, risk_free, calibration,
        implied_shares, cfg, erp=erp, extra_premium=extra,
        premium_detail=premium_detail,
    )
    notes.extend(value.notes)

    return display_cap, market_cap, value, credit, notes


def _no_prices_message(symbol: str, failures: Dict[str, str]) -> str:
    """Explique pourquoi aucune source de cours n'a répondu.

    Renvoyer « vérifiez le ticker » quand le ticker est correct envoie
    l'utilisateur corriger une saisie qui n'a rien à se reprocher. Une place
    locale n'est couverte que par Yahoo et Financial Modeling Prep : quand
    Yahoo est au quota et qu'aucune clé n'est configurée, le ticker n'y est
    pour rien et le dire évite une recherche inutile.
    """
    suffix = regions_provider.suffix_of(symbol)
    has_fmp_key = bool(os.environ.get("FMP_API_KEY", "").strip())

    if suffix:
        message = (
            f"« {symbol} » désigne une cotation sur une place locale. Seuls "
            "Yahoo Finance et Financial Modeling Prep couvrent ces places, et "
            "aucun des deux n'a répondu."
        )
        if not has_fmp_key:
            message += (
                " Aucune clé Financial Modeling Prep n'est configurée, et "
                "Yahoo limite le débit par adresse IP."
            )
        message += (
            " Deux issues : saisir la cotation américaine de la société "
            "lorsqu'elle existe — ASML, SAP, TM, TSM, SHEL se cherchent ainsi, "
            "sans suffixe — ou configurer une clé Financial Modeling Prep. "
            "Le bouton « Diagnostic des sources » indique l'état de chaque "
            "fournisseur."
        )
        return message

    if failures and all(reason == "aucune donnée exploitable"
                        for reason in failures.values()):
        return (
            f"Aucune source ne connaît « {symbol} ». Vérifiez l'orthographe du "
            "ticker ; une place locale s'écrit avec son suffixe, par exemple "
            "MC.PA, 7203.T ou 0700.HK."
        )

    return (
        f"Aucune donnée de marché trouvée pour « {symbol} ». Les fournisseurs "
        "gratuits limitent le débit des requêtes : réessayez dans quelques "
        "minutes, ou consultez le « Diagnostic des sources » pour savoir "
        "lequel fait défaut."
    )


def _pillar_weights(pillars: List[Pillar], crash_regime: bool,
                    cfg: ValuationConfig) -> Dict[str, float]:
    """Poids effectifs des piliers, amortissement de krach compris."""
    weights = {p.key: p.weight for p in pillars}
    if crash_regime and cfg.momentum_crash_dampen:
        transfer = weights.get("momentum", 0.0) * 0.5
        weights["momentum"] = weights.get("momentum", 0.0) - transfer
        weights["alpha"] = weights.get("alpha", 0.0) + transfer
    return weights


def analyze(ticker: str, cfg: ValuationConfig = DEFAULT_CONFIG) -> Analysis:
    """Analyse complète d'un titre : les trois piliers, puis le verdict.

    Fonctionne sur une cotation américaine (« AAPL », « ASML ») comme sur une
    place locale (« MC.PA », « 7203.T », « 0700.HK »). Trois différences de
    traitement en découlent :

      • la régression utilise le jeu de facteurs Fama-French de la RÉGION du
        titre, et non systématiquement celui des États-Unis ;
      • les facteurs internationaux étant libellés en dollars, un titre coté
        dans une autre devise est converti avant la régression ;
      • l'écran Modigliani-Miller ramène fondamentaux et capitalisation dans
        une même devise — ASML publie en euros et cote en dollars.

    Raises
    ------
    InvalidTickerError : ticker mal formé.
    TickerError        : aucune donnée de marché disponible.
    """
    started = time.perf_counter()
    symbol = normalise_ticker(ticker)
    warnings: List[str] = []
    sources: Dict[str, str] = {}

    # ── 1. Cours ───────────────────────────────────────────────────────── #
    price_failures: Dict[str, str] = {}
    history = prices_provider.get_monthly_prices(symbol, cfg, failures=price_failures)
    if history is None:
        raise TickerError(_no_prices_message(symbol, price_failures))
    sources["prix"] = history.source

    # Londres cote en pence, pas en livres : sans cette normalisation la
    # capitalisation serait divisée par cent.
    quote_currency, subunit_factor = fx_provider.normalise_currency(history.currency)
    price = history.last_price * subunit_factor
    monthly_prices = history.monthly * subunit_factor

    # ── 2. Fondamentaux, capitalisation et secteur ─────────────────────── #
    accounting = fundamentals_provider.get_fundamentals(symbol, cfg)
    quote = quotes_provider.get_quote(symbol, cfg)

    # ── Rendement total ────────────────────────────────────────────────── #
    # Quand la source de cours ne réintègre pas les dividendes, ils sont
    # reconstitués depuis les comptes SEC EDGAR déjà téléchargés. Le biais
    # corrigé atteint 0,9 point de t-stat sur une valeur de rendement et peut
    # inverser le signe de son alpha.
    performance_prices = monthly_prices
    if not history.total_return:
        rebuilt = None
        if accounting is not None:
            rebuilt = reconstruct_total_return(
                monthly_prices,
                accounting.dividends_per_share,
                currency_matches=(accounting.currency or quote_currency).upper()
                                 == quote_currency,
            )
        if rebuilt is not None:
            performance_prices = rebuilt.prices
            sources["dividendes"] = "SEC EDGAR (reconstitués)"
            warnings.extend(rebuilt.notes)
            warnings.append(
                f"Les cours de {history.source} excluent les dividendes ; ils "
                f"ont été reconstitués depuis les comptes SEC EDGAR "
                f"({rebuilt.quarters_used} trimestres, rendement médian de "
                f"{rebuilt.annual_yield * 100:.1f} % par an). La SEC date un "
                "dividende par la fin de la période comptable où il est "
                "déclaré, pas par son détachement : l'alpha et le momentum sont "
                "corrigés en niveau, pas au mois près."
            )
        else:
            warnings.append(
                f"Les cours proviennent de {history.source}, qui ne réintègre "
                "pas les dividendes, et les comptes SEC EDGAR n'en donnent pas "
                "assez pour les reconstituer : l'alpha et le momentum sont "
                "sous-estimés à hauteur du rendement du dividende."
            )

    company_name, sector = symbol, "Unknown"
    accounting_currency = quote_currency
    country = ""

    if accounting is not None:
        sources["fondamentaux"] = accounting.source
        company_name = accounting.company_name or symbol
        sector = accounting.sector
        accounting_currency = (accounting.currency or quote_currency).upper()
        country = accounting.country
        warnings.extend(accounting.warnings)
    else:
        warnings.append(
            "Fondamentaux comptables introuvables : le pilier Modigliani-Miller "
            "est neutralisé et son poids reporté sur les deux autres. Hors des "
            "sociétés déposant auprès de la SEC, une clé Financial Modeling "
            "Prep est nécessaire."
        )

    # Secteur : le code SIC déposé à la SEC d'abord, le fournisseur de cotation
    # seulement en secours. Les deux se trompent, mais pas de la même façon —
    # le SIC, figé sur la nomenclature de 1987, range l'équipement de
    # semi-conducteurs dans les machines industrielles (corrigé dans
    # `sectors.py`), tandis que les taxonomies commerciales dérivent
    # franchement : Nasdaq classe Altria, cigarettier, en « Health Care ».
    # Le SIC est déposé légalement, stable et auditable, et la table de
    # correspondance est sous notre contrôle ; c'est donc lui qui prime.
    # Le secteur pilote le taux de destruction en faillite du modèle
    # Modigliani-Miller — 35 % pour la santé contre 20 % pour la consommation
    # de base — l'erreur n'est donc pas cosmétique.
    if quote is not None:
        sources["capitalisation"] = quote.source
        if sector in ("", "Unknown") and quote.sector != "Unknown":
            sector = quote.sector
        # Hors du périmètre SEC — une cotation locale, par exemple — le nom
        # vient du fournisseur de cotation, faute de quoi la carte afficherait
        # « MC.PA » en guise de raison sociale.
        if company_name in ("", symbol) and quote.company_name:
            company_name = quote.company_name

    # ── 3. Région et facteurs Fama-French ──────────────────────────────── #
    guess = regions_provider.detect_region(symbol, country, accounting_currency)
    factor_frame = factors_provider.get_ff5_factors(guess.region, cfg)

    if factor_frame is None:
        warnings.append(
            "Facteurs Fama-French indisponibles : l'alpha et la comparaison de "
            "momentum au marché n'ont pas pu être calculés."
        )
        alpha_result = None
        momentum_result = None
    else:
        sources["facteurs"] = factors_provider.factor_label(guess.region)
        if guess.evidence == "devise" and not guess.confident:
            warnings.append(
                f"Région déduite de la seule devise de publication "
                f"({accounting_currency}) : {guess.label}. Si le siège est "
                "ailleurs, le jeu de facteurs retenu n'est pas le bon."
            )

        # Les facteurs internationaux de Kenneth French sont libellés en
        # dollars. Un titre coté en euros ou en yens doit l'être aussi, sans
        # quoi son alpha absorberait la variation de sa devise.
        regression_prices = performance_prices
        if quote_currency != "USD":
            converted = fx_provider.convert_series(
                performance_prices, quote_currency, "USD", cfg,
            )
            if converted is not None and len(converted) >= cfg.hard_min_obs:
                regression_prices = converted
                sources["change"] = "Banque centrale européenne"
            else:
                warnings.append(
                    f"Conversion {quote_currency} → USD impossible : la "
                    "régression compare des rendements en "
                    f"{quote_currency} à des facteurs en dollars, et l'alpha "
                    "absorbe la variation de change."
                )

        stock_returns = regression_prices.pct_change(fill_method=None).dropna()
        alpha_result = compute_alpha(stock_returns, factor_frame, cfg)
        momentum_result = compute_momentum(
            regression_prices, factors_provider.market_returns(factor_frame), cfg,
        )

    # ── 4. Valeur intrinsèque et solidité du bilan ─────────────────────── #
    intrinsic: Optional[IntrinsicValue] = None
    credit: Optional[CreditResult] = None

    # Le taux sans risque est MESURÉ sur la dernière observation du facteur RF,
    # et non supposé. La moyenne de la fenêtre serait fausse : elle recouvre la
    # décennie de taux nuls (1,38 % annualisé contre 3,72 % aujourd'hui).
    risk_free = cfg.risk_free_rate_annual
    if factor_frame is not None and "RF" in getattr(factor_frame, "columns", []):
        rf_series = factor_frame["RF"].dropna()
        if len(rf_series):
            risk_free = float(rf_series.iloc[-1]) * 12.0
            sources["taux sans risque"] = "facteur RF de Kenneth French"

    # ── Coût du capital à cinq facteurs ────────────────────────────────── #
    # La prime forfaitaire de 5 % et le facteur unique sont remplacés par la
    # prime de marché longue de la RÉGION, plus les charges du titre sur les
    # quatre autres facteurs tarifés. Omettre ces primes est un biais de
    # variable omise qui passe dans chaque valeur intrinsèque.
    premia = long_run_premia(cfg)
    erp = market_premium(guess.region, premia, cfg)
    loadings = dict(alpha_result.betas) if alpha_result is not None else {}
    extra, premium_detail = factor_premium(loadings, guess.region, premia)
    if premia.empty:
        warnings.append(
            "Primes longues de facteurs indisponibles : le coût du capital "
            "retombe sur une prime forfaitaire et un facteur unique."
        )
    elif loadings:
        sources["primes de facteurs"] = "Kenneth French (historique complet)"
        warnings.append(
            "Les charges factorielles SMB/HML/RMW/CMA sont celles de CE titre, "
            "là où l'algorithme les mutualise par secteur : une régression sur "
            f"{cfg.lookback_months} mois donne cinq charges chacune bruitée. "
            "Le coût du capital en hérite, à hauteur de quelques dizaines de "
            "points de base."
        )

    calibration = load_calibration(cfg)
    if not calibration:
        warnings.append(
            "Archive de calibration introuvable : le pilier de valorisation "
            "est indisponible."
        )

    # La capitalisation vient du titre coté : elle est connue même sans
    # comptes, ce qui est le cas d'une cotation locale hors périmètre SEC.
    # `_valuation_pillar` l'affinera si les fondamentaux sont disponibles.
    market_cap = quote.market_cap if quote is not None else float("nan")

    if accounting is not None:
        market_cap, _accounting_cap, intrinsic, credit, value_notes = _valuation_pillar(
            accounting, quote, history, price, quote_currency,
            monthly_prices, alpha_result, risk_free, calibration,
            erp, extra, premium_detail, subunit_factor, cfg,
        )
        warnings.extend(value_notes)

    # ── 4bis. Juste valeur par `taurus.fair_value` ─────────────────────── #
    # Composant discrétionnaire de l'algorithme, écrit pour ce tableau de bord :
    # rien dans Taurus ne l'importe, aucune quantité d'ordre ne le lit, et
    # l'appeler n'écrit aucun fichier que la stratégie relira. On l'IMPORTE au
    # lieu de le recopier : le modèle de valorisation a changé trois fois en
    # cinq semaines, et chaque copie affichait entre deux reports un modèle déjà
    # abandonné en amont.
    #
    # Le prix et la capitalisation lui sont passés parce qu'on les a déjà :
    # l'endpoint de cotation du fournisseur est throttlé bien avant ses états
    # financiers, et sans eux il n'y a ni écart au prix ni croissance implicite.
    #
    # Le prix est transmis dans l'unité PRINCIPALE, comme partout ailleurs
    # ici ; la passerelle le dé-normalise, puisque le module attend désormais
    # l'unité de cotation, et renormalise les prix qu'il renvoie. Une seule
    # frontière d'unité, chez elle.
    #
    # Le contrat a été inversé en amont le 14 décembre 2026 (d18d96e). Mesuré
    # avant correction : Shell ressortait à +16 073 % d'écart au lieu de
    # +61,7 %, parce que le tableau de bord envoyait encore l'unité
    # principale à un module qui venait de passer à l'unité de cotation.
    fv = fair_value_bridge.estimate(
        symbol, region=guess.region, currency=quote_currency,
        price=price, market_cap=market_cap,
        subunit_factor=subunit_factor, cfg=cfg,
    )
    if fv is None:
        warnings.append(fair_value_bridge.unavailable_message(cfg))
    else:
        for note in (fv.get("notes") or []):
            warnings.append(str(note))
        # `band_note` n'est pas une remarque : il est non vide exactement quand
        # le calcul est parti en mode « taux estimé », dont la fourchette fait
        # 15 à 30 % par construction et qui télécharge un univers entier. C'est
        # une erreur de configuration du tableau de bord.
        # La prime implicite retire PAR CONSTRUCTION toute capacité à dire que
        # le marché entier est cher : elle est résolue pour que la valeur
        # agrégée du modèle égale la capitalisation agrégée de l'univers. Ce
        # qui survit est la position RELATIVE, ce dont un sélectionneur de
        # titres a besoin. Une vue sur le niveau de l'indice est une autre
        # question, à laquelle ce chiffre ne répond plus.
        prime = str(fv.get("premium_source") or "")
        if prime == "implied":
            warnings.append(
                "Le taux exigé repose sur la prime de risque IMPLICITE — celle "
                "que le marché price aujourd'hui, résolue pour que la valeur "
                "agrégée du modèle égale la capitalisation agrégée de "
                "l'univers. Conséquence à connaître : ce calibrage retire par "
                "construction toute capacité à dire que le marché dans son "
                "ensemble est cher ou bon marché. Ce qui reste exploitable est "
                "la position de ce titre PAR RAPPORT aux autres."
            )
        elif prime == "historical":
            warnings.append(
                "Repli sur la prime de risque HISTORIQUE : la prime implicite "
                "n'a pas pu être résolue. L'historique vaut environ le double "
                "de l'implicite (6,8 % contre 3,4 % mesurés en amont), et elle "
                "SOUS-ESTIME donc chaque valeur — à 6,8 % le modèle valorise "
                "l'indice à 0,64× sa capitalisation. Le prix affiché est un "
                "plancher, pas une estimation."
            )
        note_taux = str(fv.get("rate_note") or "").strip()
        if note_taux:
            warnings.append("Taux exigé : " + note_taux)

        band_note = str(fv.get("band_note") or "").strip()
        if band_note:
            warnings.append(
                "Erreur de configuration : aucun taux de rendement exigé n'a "
                "été transmis, le calcul est donc parti en mode « taux estimé ». "
                "La fourchette qui s'affiche fait 15 à 30 % par construction et "
                "n'est pas comparable à celle du mode exigé (~5 %). "
                "Fixez TAURUS_REQUIRED_RETURN. Message du module : " + band_note
            )
        if fv.get("ok"):
            sources["juste valeur"] = (
                f"taurus.fair_value ({fv.get('region') or '?'}, "
                f"{fv.get('rate_source') or '?'})"
            )

    # ── 5. Piliers, score composite, verdict ───────────────────────────── #
    pillars = [
        _build_alpha_pillar(alpha_result, cfg),
        _build_valuation_pillar(fv, intrinsic, credit, cfg),
        _build_momentum_pillar(momentum_result, cfg),
    ]

    crash_regime = bool(momentum_result and momentum_result.crash_regime)
    composite = _combine(pillars, crash_regime, cfg)
    verdict, label = _verdict_from_score(composite, cfg)

    # ── Juste valeur et fourchette ─────────────────────────────────────── #
    # Il y a désormais un prix, parce que `taurus.fair_value` en produit un
    # depuis l'EBIT et non depuis la valeur comptable. Mais jamais un nombre
    # nu : la fourchette l'accompagne toujours, et le taux qui l'a produit est
    # affiché à côté, jamais en réglage caché.
    #
    # La « zone d'achat » reste sans objet, et c'est délibéré. Elle traduisait
    # le seuil du VERDICT en cours ; or le pilier de valorisation ne rend pas de
    # verdict (son niveau absolu n'est pas tranché), et l'alpha comme le
    # momentum mesurent des RENDEMENTS, invariants au cours du jour. Nommer le
    # bas de la fourchette « zone d'achat » en ferait un déclencheur, ce que le
    # modèle ne soutient pas.
    fair_value = float("nan")
    fair_low = float("nan")
    fair_high = float("nan")
    fair_band = float("nan")
    valuation_mode = ""
    rate_used = float("nan")
    upside = float("nan")
    if fv is not None and not fv.get("ok") and fv.get("multiple_ok"):
        # Le DCF refuse, le multiple répond : c'est lui qui porte le prix.
        def _as_float(key):
            try:
                out = float(fv.get(key))           # type: ignore[arg-type]
            except (TypeError, ValueError):
                return float("nan")
            return out if math.isfinite(out) else float("nan")

        fair_value = _as_float("multiple_fair_value")
        fair_low, fair_high = _as_float("multiple_low"), _as_float("multiple_high")
        fair_band = _half_width_pct(fair_value, fair_low, fair_high)
        if not math.isfinite(fair_band):
            fair_band = _as_float("multiple_band_pct")
        valuation_mode = "multiple"
        if math.isfinite(fair_value) and math.isfinite(price) and price > 0:
            upside = (fair_value / price - 1.0) * 100.0
    elif fv is not None and fv.get("ok"):
        def _as_float(key):
            try:
                out = float(fv.get(key))           # type: ignore[arg-type]
            except (TypeError, ValueError):
                return float("nan")
            return out if math.isfinite(out) else float("nan")

        fair_value = _as_float("fair_value")
        fair_low, fair_high = _as_float("low"), _as_float("high")
        fair_band = _half_width_pct(fair_value, fair_low, fair_high)
        if not math.isfinite(fair_band):
            fair_band = _as_float("band_pct")
        valuation_mode = str(fv.get("mode") or "")
        # Le taux EXIGÉ, pas le WACC : voir `_build_valuation_pillar`.
        rate_used = _as_float("cost_of_equity")
        if not math.isfinite(rate_used):
            rate_used = _as_float("wacc")
        upside = _as_float("upside_pct")
        if not math.isfinite(upside) and math.isfinite(fair_value) \
                and math.isfinite(price) and price > 0:
            upside = (fair_value / price - 1.0) * 100.0

    buy_below_price = float("nan")
    sell_above_price = float("nan")
    buy_reason = "fourchette_affichee"

    # Le pilier de valorisation ne score pas (voir `_build_valuation_pillar`) :
    # sans facteurs Fama-French, l'alpha et le momentum tombent aussi, et il ne
    # reste RIEN pour rendre un verdict. Mieux vaut le dire que publier « au
    # juste prix » sans la moindre mesure derrière.
    if not [p for p in pillars if p.available]:
        detail = " ".join(w for w in warnings if "Fama-French" in w) or ""
        raise TickerError(
            f"Aucun pilier d'analyse n'a pu être calculé pour « {symbol} ». "
            + (detail or "L'alpha et le momentum exigent les facteurs "
                         "Fama-French, et le pilier de valorisation ne rend "
                         "pas de verdict à lui seul.")
        )

    return Analysis(
        ticker=symbol,
        company_name=company_name,
        sector=sector,
        currency=quote_currency,
        region=guess.region,
        region_label=guess.label,
        verdict=verdict,
        verdict_label=label,
        composite_score=composite,
        confidence=_confidence(pillars, alpha_result, warnings, cfg),
        summary=_summary(symbol, verdict, label, composite, upside, pillars),
        price=price,
        fair_value=fair_value,
        upside_pct=upside,
        market_cap=market_cap,
        buy_below=buy_below_price,
        sell_above=sell_above_price,
        buy_below_reason=buy_reason,
        fair_value_low=fair_low,
        fair_value_high=fair_high,
        fair_value_band_pct=fair_band,
        valuation_mode=valuation_mode,
        required_return_used=rate_used,
        pillars=pillars,
        warnings=warnings,
        data_sources=sources,
        computed_at=pd.Timestamp.now("UTC").strftime("%Y-%m-%d %H:%M UTC"),
        elapsed_seconds=round(time.perf_counter() - started, 2),
        alpha=alpha_result,
        valuation=intrinsic,
        credit=credit,
        momentum=momentum_result,
    )
