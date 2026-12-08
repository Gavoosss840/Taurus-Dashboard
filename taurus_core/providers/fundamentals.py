"""
Taurus Dashboard – Fondamentaux comptables.

Source primaire : SEC EDGAR (XBRL companyfacts).  Gratuite, sans clé, et
alimentée directement par les dépôts 10-Q/10-K — donc à jour dans le quart
d'heure suivant la publication des résultats.  Financial Modeling Prep prend
le relais lorsqu'une clé est fournie et qu'EDGAR ne couvre pas le titre
(sociétés non cotées aux États-Unis, notamment).

Point de vigilance : EDGAR mélange dans un même tableau les valeurs
trimestrielles (10-Q) et annuelles (10-K).  Le modèle Modigliani-Miller
raisonne en flux ANNUELS (bouclier fiscal = τ × intérêts annuels ; couverture
des intérêts = EBIT annuel / intérêts annuels).  Prendre naïvement « la valeur
la plus récente » donnerait donc tantôt un trimestre, tantôt un exercice — un
facteur 4 d'écart selon le calendrier de publication.  Ce module reconstruit
explicitement des flux sur 12 mois glissants (TTM).
"""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import pandas as pd

from .. import cache
from ..config import DEFAULT_CONFIG, ValuationConfig
from . import http
from .sectors import sector_from_sic

logger = logging.getLogger(__name__)

SEC_BASE = "https://www.sec.gov"
EDGAR_BASE = "https://data.sec.gov"
FMP_BASE = "https://financialmodelingprep.com/api/v3"

NAN = float("nan")


@dataclass
class Fundamentals:
    """Fondamentaux normalisés, dans les unités attendues par le modèle MM."""

    ticker: str
    company_name: str = ""
    sector: str = "Unknown"
    source: str = ""
    # Devise de publication des comptes. ASML dépose auprès de la SEC mais
    # publie en euros tout en cotant en dollars à New York : comparer ses
    # fondamentaux à sa capitalisation sans conversion mesurerait la parité
    # EUR/USD, pas une décote.
    currency: str = "USD"
    # Pays du déposant, quand SEC EDGAR le renseigne : sert à choisir le jeu
    # de facteurs Fama-French régional.
    country: str = ""

    # Bilan (valeurs instantanées, dernier arrêté connu)
    total_debt: float = NAN
    total_equity: float = NAN
    total_assets: float = NAN
    cash: float = NAN
    shares_outstanding: float = NAN

    # Compte de résultat et flux de trésorerie (12 mois glissants)
    ebit: float = NAN
    interest_expense: float = NAN
    revenue: float = NAN
    net_income: float = NAN
    fcf: float = NAN
    tax_rate: float = 0.21

    # ── Base de capital du modèle de revenu résiduel ──────────────────── #
    # Les capitaux propres COMMUNS excluent les intérêts minoritaires : c'est
    # le dénominateur correct d'un rendement sur capitaux propres communs.
    equity_common: float = NAN
    equity_common_prev: float = NAN      # arrêté précédent, pour la moyenne
    equity_common_avg: float = NAN
    net_income_common: float = NAN
    # Rendement sur capitaux propres MOYENS : le numérateur couvre l'exercice,
    # le dénominateur doit le couvrir aussi — cela compte pour qui rachète ses
    # actions.
    roe: float = NAN
    # Taux d'imposition effectif mesuré, avec repli statutaire par domicile.
    # Le taux américain de 21 % appliqué partout sous-estimait l'impôt de 4 à
    # 7 points hors des États-Unis (médiane mesurée côté algo : 25,3 %).
    effective_tax_rate: float = NAN
    tax_rate_source: str = ""
    equity_negative: bool = False

    # Dividendes trimestriels par action, indexés en fin de période.  Ils
    # proviennent du même fichier `companyfacts` que le reste : les extraire
    # ici ne coûte aucun appel réseau supplémentaire, et ils permettent de
    # reconstituer un rendement TOTAL quand la source de cours n'en fournit
    # qu'un rendement en capital.
    dividends_per_share: Optional["pd.Series"] = None
    # Croissance annuelle composée du chiffre d'affaires sur les derniers
    # exercices. Elle remplace une croissance perpétuelle uniforme, qui
    # sous-valorisait mécaniquement toute société croissant plus vite.
    revenue_cagr: float = NAN
    revenue_years: int = 0

    # Traçabilité
    fiscal_period_end: str = ""
    warnings: List[str] = field(default_factory=list)

    @property
    def invested_capital(self) -> float:
        """Dette + capitaux propres − trésorerie.

        Inchangé par un rachat d'actions, quel qu'en soit le financement : sur
        trésorerie, capitaux propres −X et trésorerie −X ; sur dette, +X et −X.
        C'est la propriété qui a motivé ce dénominateur côté algo — le
        rendement de Home Depot passe de 122 % sur capitaux propres à 20,8 %
        sur capital investi, celui de Boeing de 164 % à 11,8 %, et McDonald's,
        Lowe's et Starbucks, à capitaux propres NÉGATIFS et donc sans ROE,
        reviennent à 19-25 %.
        """
        if math.isnan(self.total_equity):
            return NAN
        debt = 0.0 if math.isnan(self.total_debt) else self.total_debt
        cash = 0.0 if math.isnan(self.cash) else self.cash
        return debt + self.total_equity - cash

    @property
    def roic(self) -> float:
        """Rendement après impôt du capital investi."""
        ic = self.invested_capital
        tax = self.effective_tax_rate
        if math.isnan(tax):
            tax = self.tax_rate
        if math.isnan(ic) or ic <= 0 or math.isnan(self.ebit) or math.isnan(tax):
            return NAN
        return self.ebit * (1.0 - tax) / ic

    @property
    def net_debt(self) -> float:
        if math.isnan(self.total_debt):
            return NAN
        cash = 0.0 if math.isnan(self.cash) else self.cash
        return self.total_debt - cash

    def missing_fields(self) -> List[str]:
        """Champs indispensables au modèle MM qui restent indéterminés."""
        required = {
            "total_debt": self.total_debt,
            "total_equity": self.total_equity,
            "ebit": self.ebit,
            "cash": self.cash,
        }
        return [name for name, value in required.items()
                if value is None or (isinstance(value, float) and math.isnan(value))]

    def to_dict(self) -> Dict:
        """Ligne compatible avec `capital_structure.mm_valuation`."""
        return {
            "total_debt": self.total_debt,
            "total_equity": self.total_equity,
            "total_assets": self.total_assets,
            "cash": self.cash,
            "ebit": self.ebit,
            "interest_expense": self.interest_expense,
            "tax_rate": self.tax_rate,
            "fcf": self.fcf,
            "sector": self.sector,
            "revenue_cagr": self.revenue_cagr,
            "revenue_years": self.revenue_years,
        }


# --------------------------------------------------------------------------- #
#  SEC EDGAR : correspondance ticker → CIK                                     #
# --------------------------------------------------------------------------- #

_CIK_MAP: Optional[Dict[str, str]] = None


def _cik_map(cfg: ValuationConfig) -> Dict[str, str]:
    """Table ticker → CIK (mémoire + cache disque : ~10 000 entrées)."""
    global _CIK_MAP
    if _CIK_MAP is not None:
        return _CIK_MAP

    def _fetch() -> Optional[Dict[str, str]]:
        data = http.get_json(
            f"{SEC_BASE}/files/company_tickers.json",
            headers={"User-Agent": http.sec_user_agent()},
        )
        if not isinstance(data, dict):
            return None
        return {
            str(entry["ticker"]).upper(): str(entry["cik_str"]).zfill(10)
            for entry in data.values()
            if entry.get("ticker") and entry.get("cik_str") is not None
        }

    _CIK_MAP = cache.memoize("sec_cik_map_v1", _fetch, cfg) or {}
    return _CIK_MAP


def ticker_to_cik(ticker: str, cfg: ValuationConfig = DEFAULT_CONFIG) -> Optional[str]:
    return _cik_map(cfg).get(ticker.upper().strip())


# --------------------------------------------------------------------------- #
#  SEC EDGAR : extraction XBRL                                                 #
# --------------------------------------------------------------------------- #

# Unités XBRL qui ne sont pas des montants monétaires.
_NON_MONETARY_UNITS = {"shares", "pure", "Year", "Store", "Rate", "Y", "D"}


def reporting_currency(us_gaap: dict) -> str:
    """Devise dans laquelle l'entreprise publie ses comptes.

    SEC EDGAR indexe chaque fait par son unité : « USD » pour un déposant
    américain, « EUR » pour ASML, « JPY » pour Sony. Lire USD en dur — ce que
    faisait ce module — renvoyait des comptes vides pour tout émetteur privé
    étranger, alors même que ses chiffres étaient là.

    On retient l'unité monétaire la plus employée dans la taxonomie.
    """
    from collections import Counter

    tally: Counter = Counter()
    for concept in us_gaap.values():
        for unit, entries in ((concept.get("units") or {})).items():
            if unit in _NON_MONETARY_UNITS or "/" in unit:
                continue
            if len(unit) == 3 and unit.isalpha():
                tally[unit.upper()] += len(entries or [])

    if not tally:
        return "USD"
    return tally.most_common(1)[0][0]


def _money_facts(us_gaap: dict, concept: str, currency: str = "USD") -> List[dict]:
    """Faits monétaires d'un concept, dédupliqués sur la période déclarée.

    Une même période est souvent republiée (10-K reprenant un trimestre,
    amendement 10-K/A…).  On conserve le dépôt le plus récent, qui porte les
    chiffres retraités.
    """
    units = (us_gaap.get(concept) or {}).get("units") or {}
    raw = units.get(currency) or []
    if not raw and currency != "USD":
        # Un émetteur étranger publie parfois quelques agrégats en dollars.
        raw = units.get("USD") or []

    best: Dict[tuple, dict] = {}
    for fact in raw:
        if fact.get("val") is None or not fact.get("end"):
            continue
        key = (fact.get("start"), fact["end"])
        previous = best.get(key)
        if previous is None or str(fact.get("filed", "")) >= str(previous.get("filed", "")):
            best[key] = fact
    return sorted(best.values(), key=lambda f: f["end"], reverse=True)


# Une valeur de bilan publiée il y a plus de ~7 mois signale soit un déposant
# en retard, soit un concept comptable abandonné par l'entreprise.
_STALE_DAYS = 210

# Tolérance de fraîcheur entre concepts : deux concepts dont les arrêtés sont
# séparés de moins d'un trimestre décrivent la même situation comptable.
_FRESHNESS_WINDOW_DAYS = 100


def _days_between(earlier: str, later: str) -> Optional[int]:
    from datetime import date

    try:
        y1, m1, d1 = (int(part) for part in str(earlier).split("-"))
        y2, m2, d2 = (int(part) for part in str(later).split("-"))
        return (date(y2, m2, d2) - date(y1, m1, d1)).days
    except (ValueError, TypeError):
        return None


def _pick_freshest(candidates: List[tuple[int, dict]]) -> Optional[dict]:
    """Choisit un fait parmi des candidats (rang de priorité, fait).

    La fraîcheur prime sur la priorité : les entreprises changent de concept
    XBRL au fil des ans et continuent parfois d'exposer l'ancien, figé sur sa
    dernière valeur.  Coca-Cola a ainsi cessé d'alimenter `LongTermDebt` en
    2024 au profit de `LongTermDebtAndCapitalLeaseObligations` ; NextEra a
    abandonné `Revenues` en 2013.  Suivre l'ordre de priorité d'abord
    renverrait dans les deux cas un chiffre périmé de plusieurs années.

    À fraîcheur comparable (moins d'un trimestre d'écart), c'est la priorité
    qui tranche — elle encode la définition comptable la plus pertinente.
    """
    if not candidates:
        return None
    newest = max(str(fact["end"]) for _, fact in candidates)
    fresh = [
        (rank, fact) for rank, fact in candidates
        if (gap := _days_between(str(fact["end"]), newest)) is not None
        and gap <= _FRESHNESS_WINDOW_DAYS
    ]
    if not fresh:
        fresh = candidates
    return min(fresh, key=lambda item: item[0])[1]


def _latest_instant(
    us_gaap: dict, *concepts: str, currency: str = "USD",
) -> tuple[float, str]:
    """Dernière valeur de bilan (fait instantané : pas de date de début).

    Renvoie (valeur, date_de_cloture).
    """
    candidates: List[tuple[int, dict]] = []
    for rank, concept in enumerate(concepts):
        instants = [f for f in _money_facts(us_gaap, concept, currency)
                    if not f.get("start")]
        if instants:
            candidates.append((rank, instants[0]))

    chosen = _pick_freshest(candidates)
    if chosen is None:
        return NAN, ""
    return float(chosen["val"]), str(chosen["end"])


def _instant_a_year_earlier(
    us_gaap: dict, *concepts: str, currency: str = "USD",
) -> float:
    """Valeur de bilan de l'arrêté le plus proche d'un an avant le dernier.

    Le rendement sur capitaux propres se calcule sur les capitaux propres
    MOYENS : le numérateur couvre douze mois, le dénominateur doit les couvrir
    aussi. Prendre les capitaux propres de clôture surestime le rendement
    d'une société qui a racheté ses actions pendant l'exercice, et le
    sous-estime d'une société qui a émis.

    On retient l'arrêté dont l'écart à « il y a un an » est le plus faible, à
    un trimestre près : une société publiant au trimestre a l'arrêté exact,
    une société publiant au semestre ou à l'année a le plus proche.
    """
    chosen_concept = None
    for concept in concepts:
        if [f for f in _money_facts(us_gaap, concept, currency) if not f.get("start")]:
            chosen_concept = concept
            break
    if chosen_concept is None:
        return NAN

    instants = [f for f in _money_facts(us_gaap, chosen_concept, currency)
                if not f.get("start")]
    if len(instants) < 2:
        return NAN

    latest_end = str(instants[0]["end"])
    best, best_gap = None, None
    for fact in instants[1:]:
        gap = _days_between(str(fact["end"]), latest_end)
        if gap is None or gap <= 0:
            continue
        distance = abs(gap - 365)
        if distance > 100:          # plus d'un trimestre d'écart : pas un an
            continue
        if best_gap is None or distance < best_gap:
            best, best_gap = fact, distance
    return float(best["val"]) if best is not None else NAN


def _duration_days(fact: dict) -> Optional[int]:
    return _days_between(str(fact.get("start") or ""), str(fact.get("end") or ""))


def _ttm_from_facts(facts: List[dict]) -> Optional[tuple[float, str]]:
    """Reconstruit un flux sur 12 mois glissants à partir des faits d'un concept.

    Stratégie, du plus fiable au moins fiable :
      1. somme des 4 derniers trimestres consécutifs et disjoints ;
      2. à défaut, dernier exercice annuel complet ;
      3. à défaut, dernière période cumulée (YTD) annualisée.
    """
    quarters = [f for f in facts if (d := _duration_days(f)) and 80 <= d <= 100]
    annuals = [f for f in facts if (d := _duration_days(f)) and 350 <= d <= 380]

    # 1. Quatre trimestres consécutifs, sans chevauchement.
    if len(quarters) >= 4:
        selected, cursor = [], None
        for fact in quarters:               # déjà triés du plus récent au plus ancien
            if cursor is not None and str(fact["end"]) >= cursor:
                continue                    # chevauche la période déjà retenue
            selected.append(fact)
            cursor = str(fact["start"])
            if len(selected) == 4:
                break
        if len(selected) == 4:
            span = _days_between(str(selected[-1]["start"]), str(selected[0]["end"]))
            if span and 330 <= span <= 400:  # les 4 trimestres couvrent bien un an
                total = sum(float(f["val"]) for f in selected)
                return total, str(selected[0]["end"])

    # 2. Dernier exercice annuel.
    if annuals:
        return float(annuals[0]["val"]), str(annuals[0]["end"])

    # 3. Dernière période cumulée, ramenée à 12 mois.
    ytd = [f for f in facts if (d := _duration_days(f)) and d >= 150]
    if ytd:
        days = _duration_days(ytd[0]) or 365
        return float(ytd[0]["val"]) * 365.0 / days, str(ytd[0]["end"])

    return None


def _ttm(us_gaap: dict, *concepts: str, currency: str = "USD") -> tuple[float, str]:
    """Flux sur 12 mois glissants, en privilégiant le concept le plus à jour.

    Renvoie (valeur, date_de_fin_de_periode).
    """
    candidates: List[tuple[int, dict]] = []
    computed: Dict[int, tuple[float, str]] = {}

    for rank, concept in enumerate(concepts):
        facts = [f for f in _money_facts(us_gaap, concept, currency)
                 if f.get("start")]
        if not facts:
            continue
        result = _ttm_from_facts(facts)
        if result is None:
            continue
        computed[rank] = result
        candidates.append((rank, {"end": result[1], "val": result[0]}))

    chosen = _pick_freshest(candidates)
    if chosen is None:
        return NAN, ""
    for rank, (value, end) in computed.items():
        if end == str(chosen["end"]) and value == float(chosen["val"]):
            return value, end
    return float(chosen["val"]), str(chosen["end"])


def _shares_outstanding(facts: dict) -> float:
    """Actions en circulation : espace de noms `dei` d'abord, puis us-gaap."""
    for namespace, concept in (
        ("dei", "EntityCommonStockSharesOutstanding"),
        ("us-gaap", "CommonStockSharesOutstanding"),
        ("dei", "EntityCommonStockSharesOutstandingBasic"),
    ):
        units = ((facts.get("facts", {}).get(namespace, {}).get(concept) or {})
                 .get("units") or {})
        entries = units.get("shares") or []
        valid = [e for e in entries if e.get("val")]
        if valid:
            valid.sort(key=lambda e: str(e.get("end", "")), reverse=True)
            return float(valid[0]["val"])

    # Repli : nombre moyen d'actions dilué du compte de résultat.
    units = ((facts.get("facts", {}).get("us-gaap", {})
              .get("WeightedAverageNumberOfDilutedSharesOutstanding") or {}).get("units") or {})
    entries = [e for e in (units.get("shares") or []) if e.get("val")]
    if entries:
        entries.sort(key=lambda e: str(e.get("end", "")), reverse=True)
        return float(entries[0]["val"])
    return NAN


# --------------------------------------------------------------------------- #
#  Taux d'imposition statutaire, par domicile                                  #
# --------------------------------------------------------------------------- #
# Repli lorsque le taux effectif n'est pas calculable. Les dix-neuf premiers
# domiciles sont repris à l'identique de `taurus/data.py` (`_STATUTORY_TAX`)
# pour que le dashboard et l'algo donnent le même chiffre sur un même titre ;
# les suivants couvrent les places que seul le dashboard interroge. Ce sont des
# taux d'affiche, pas des taux effectifs — ils ne servent que de repli.
_STATUTORY_TAX: Dict[str, float] = {
    "US": 0.21, "FR": 0.25, "GB": 0.25, "DE": 0.30, "IT": 0.28, "ES": 0.25,
    "NL": 0.258, "BE": 0.25, "PT": 0.21, "IE": 0.125, "FI": 0.20, "AT": 0.23,
    "GR": 0.22, "JP": 0.30, "CH": 0.15, "SE": 0.206, "DK": 0.22, "NO": 0.22,
    "PL": 0.19,
    # Places couvertes par le dashboard seul.
    "HK": 0.165, "SG": 0.17, "CN": 0.25, "TW": 0.20, "KR": 0.24, "AU": 0.30,
    "CA": 0.265, "SA": 0.20, "IN": 0.25, "BR": 0.34, "MX": 0.30, "ZA": 0.27,
    "IL": 0.23, "NZ": 0.28, "TR": 0.25, "ID": 0.22, "TH": 0.20, "MY": 0.24,
}

# Suffixe Yahoo → domicile fiscal. Les dix-neuf premiers sont ceux de l'algo.
_SUFFIX_DOMICILE: Dict[str, str] = {
    "": "US", ".PA": "FR", ".L": "GB", ".DE": "DE", ".MI": "IT", ".MC": "ES",
    ".AS": "NL", ".BR": "BE", ".LS": "PT", ".IR": "IE", ".HE": "FI",
    ".VI": "AT", ".AT": "GR", ".T": "JP", ".SW": "CH", ".ST": "SE",
    ".CO": "DK", ".OL": "NO", ".WA": "PL",
    # Places couvertes par le dashboard seul.
    ".HK": "HK", ".SI": "SG", ".SS": "CN", ".SZ": "CN", ".TW": "TW",
    ".TWO": "TW", ".KS": "KR", ".KQ": "KR", ".AX": "AU", ".TO": "CA",
    ".V": "CA", ".SR": "SA", ".NS": "IN", ".BO": "IN", ".SA": "BR",
    ".MX": "MX", ".JO": "ZA", ".TA": "IL", ".NZ": "NZ", ".IS": "TR",
    ".JK": "ID", ".BK": "TH", ".KL": "MY", ".F": "DE", ".BE": "DE",
    ".MU": "DE", ".SG": "DE", ".HM": "DE", ".DU": "DE",
}


# Devise de publication → domicile, pour un déposant étranger coté aux
# États-Unis : ASML cote à New York sans suffixe et publie en euros. La devise
# est non ambiguë, contrairement au code à deux lettres d'EDGAR (voir
# `tax_domicile`). Elle ne départage évidemment pas deux pays d'une même zone
# monétaire — un déposant en euros est traité au taux français — ce qui reste
# plus juste que les 21 % américains.
_CURRENCY_DOMICILE: Dict[str, str] = {
    "EUR": "FR", "GBP": "GB", "GBp": "GB", "CHF": "CH", "SEK": "SE",
    "DKK": "DK", "NOK": "NO", "PLN": "PL", "JPY": "JP", "HKD": "HK",
    "CNY": "CN", "TWD": "TW", "KRW": "KR", "SGD": "SG", "AUD": "AU",
    "CAD": "CA", "SAR": "SA", "INR": "IN", "BRL": "BR", "MXN": "MX",
    "ZAR": "ZA", "ILS": "IL", "NZD": "NZ", "TRY": "TR", "IDR": "ID",
    "THB": "TH", "MYR": "MY",
}


def tax_domicile(ticker: str, currency: str = "") -> str:
    """Domicile fiscal, du signal le plus fiable au moins fiable.

    1. le suffixe Yahoo, qui désigne la place de cotation sans ambiguïté ;
    2. à défaut de suffixe, la devise de PUBLICATION des comptes, pour un
       déposant étranger coté aux États-Unis ;
    3. à défaut, les États-Unis.

    Le champ `country` d'EDGAR n'est PAS utilisé, et c'est volontaire : pour un
    déposant domestique il contient un code d'ÉTAT américain, qui collisionne
    avec des codes pays. Mesuré : Apple renvoie « CA » (Californie, lue comme
    le Canada) et McDonald's « IL » (Illinois, lu comme Israël) — Apple se
    retrouvait imposée à 26,5 % et McDonald's à 23 %.
    """
    symbol = (ticker or "").upper().strip()
    if "." in symbol:
        _base, _, suffix = symbol.partition(".")
        return _SUFFIX_DOMICILE.get("." + suffix, "US")
    code = (currency or "").strip()
    if code.upper() != "USD":
        return _CURRENCY_DOMICILE.get(code, _CURRENCY_DOMICILE.get(code.upper(), "US"))
    return "US"


def statutory_tax_rate(ticker: str, currency: str = "", default: float = 0.25) -> float:
    """Taux d'affiche du domicile, ou `default` si le domicile est inconnu."""
    return _STATUTORY_TAX.get(tax_domicile(ticker, currency), default)


# --------------------------------------------------------------------------- #
#  Croissance historique                                                       #
# --------------------------------------------------------------------------- #
# Fenêtre d'observation : assez longue pour lisser un cycle, assez courte pour
# décrire l'entreprise d'aujourd'hui. Apple publie dix-neuf exercices, dont les
# premiers décrivent une société qui n'existe plus.
GROWTH_WINDOW_YEARS = 8
MIN_GROWTH_YEARS = 4


def annual_series(book: dict, concepts: List[str], currency: str = "USD") -> Dict[str, float]:
    """Valeurs annuelles d'un agrégat, par année de clôture.

    Seules les périodes d'environ un exercice sont retenues ; le dépôt le plus
    récent l'emporte pour une même année, afin de prendre les chiffres
    retraités.
    """
    best: Dict[str, tuple] = {}
    for concept in concepts:
        entries = ((book.get(concept) or {}).get("units") or {}).get(currency) or []
        for fact in entries:
            if fact.get("val") is None or not fact.get("start") or not fact.get("end"):
                continue
            span = _days_between(str(fact["start"]), str(fact["end"]))
            if span is None or not (350 <= span <= 380):
                continue
            year = str(fact["end"])[:4]
            filed = str(fact.get("filed", ""))
            if year not in best or filed >= best[year][1]:
                best[year] = (float(fact["val"]), filed)
    return {year: value for year, (value, _) in best.items()}


def revenue_growth(book: dict, currency: str = "USD") -> tuple[float, int]:
    """Croissance annuelle composée du chiffre d'affaires, et années observées.

    Le chiffre d'affaires est préféré au résultat : ses marges fluctuent moins
    d'un exercice à l'autre, et une marge exceptionnelle ne se confond pas avec
    une trajectoire de croissance.

    Les extrémités sont lissées sur deux exercices : un exercice de départ
    déprimé ou un exercice d'arrivée exceptionnel décalerait le taux de
    plusieurs points.
    """
    annual = annual_series(book, _USGAAP_CONCEPTS["revenue"], currency)
    if len(annual) < MIN_GROWTH_YEARS:
        annual = annual_series(book, _IFRS_CONCEPTS["revenue"], currency)
    if len(annual) < MIN_GROWTH_YEARS:
        return NAN, 0

    years = sorted(annual)[-GROWTH_WINDOW_YEARS:]
    values = [annual[y] for y in years]
    if any(v <= 0 for v in values):
        return NAN, 0

    start = sum(values[:2]) / 2.0
    end = sum(values[-2:]) / 2.0
    span = (int(years[-1]) + int(years[-2])) / 2.0 - (int(years[0]) + int(years[1])) / 2.0
    if span <= 0 or start <= 0:
        return NAN, 0

    return float((end / start) ** (1.0 / span) - 1.0), len(years)


# --------------------------------------------------------------------------- #
#  Dividendes par action                                                       #
# --------------------------------------------------------------------------- #
# Les concepts de dividende par action, par ordre de préférence.  Coca-Cola a
# cessé d'alimenter « Declared » en 2018 au profit de « CashPaid » : la
# sélection par fraîcheur (_pick_freshest) évite de renvoyer un chiffre figé.
_DPS_CONCEPTS = (
    "CommonStockDividendsPerShareDeclared",
    "CommonStockDividendsPerShareCashPaid",
    "CommonStockDividendsPerShareDeclaredButUnpaid",
    "DividendsPayableAmountPerShare",
)

# En dessous de ce nombre de trimestres, la série est trop lacunaire pour
# reconstituer un rendement total crédible.
MIN_DIVIDEND_QUARTERS = 8


def _dividend_facts(book: dict, concept: str, unit: str, span: tuple[int, int]) -> Dict[tuple, dict]:
    """Faits de dividende d'une durée donnée, dédupliqués sur la période."""
    entries = ((book.get(concept) or {}).get("units") or {}).get(unit) or []
    best: Dict[tuple, dict] = {}
    for fact in entries:
        if fact.get("val") is None or not fact.get("start") or not fact.get("end"):
            continue
        length = _days_between(str(fact["start"]), str(fact["end"]))
        if length is None or not (span[0] <= length <= span[1]):
            continue
        key = (fact["start"], fact["end"])
        previous = best.get(key)
        if previous is None or str(fact.get("filed", "")) >= str(previous.get("filed", "")):
            best[key] = fact
    return best


def _complete_fourth_quarter(
    quarters: Dict[tuple, dict], annuals: Dict[tuple, dict],
) -> List[dict]:
    """Reconstitue le quatrième trimestre, que le rapport annuel absorbe.

    Une société publie trois trimestres dans ses 10-Q puis son exercice entier
    dans son 10-K : le quatrième versement n'a donc pas de période de 90 jours
    propre. Il manquait un dividende sur quatre, soit un quart du rendement.

    Le résidu « annuel − somme des trois trimestres » le restitue, à condition
    qu'il soit positif et du même ordre que les trois autres — au-delà, le
    rapprochement des périodes est douteux et on renonce.
    """
    completed = list(quarters.values())

    for (start, end), annual in annuals.items():
        inside = [
            fact for (q_start, q_end), fact in quarters.items()
            if start <= q_start and q_end <= end
        ]
        if len(inside) != 3:
            continue

        paid = sum(float(f["val"]) for f in inside)
        residual = float(annual["val"]) - paid
        average = paid / 3.0
        if residual <= 0 or average <= 0:
            continue
        if not (0.3 * average <= residual <= 3.0 * average):
            continue

        completed.append({
            "start": max(f["end"] for f in inside),
            "end": end,
            "val": residual,
            "filed": annual.get("filed", ""),
        })

    return completed


def _quarterly_dividends(
    book: dict, currency: str = "USD",
) -> Optional["pd.Series"]:
    """Dividendes trimestriels par action, indexés en fin de mois.

    Seules les périodes d'environ un trimestre sont retenues : les cumuls
    depuis le début d'exercice feraient double emploi avec les trimestres
    qu'ils recouvrent. Le quatrième trimestre, absorbé par le rapport annuel,
    est reconstitué par différence.
    """
    unit = f"{currency}/shares"
    candidates: List[tuple[int, dict]] = []
    harvested: Dict[int, List[dict]] = {}

    for rank, concept in enumerate(_DPS_CONCEPTS):
        quarters = _dividend_facts(book, concept, unit, (80, 100))
        if not quarters:
            continue
        annuals = _dividend_facts(book, concept, unit, (350, 380))
        facts = _complete_fourth_quarter(quarters, annuals)

        harvested[rank] = facts
        candidates.append((rank, max(facts, key=lambda f: str(f["end"]))))

    chosen = _pick_freshest(candidates)
    if chosen is None:
        return None

    for rank, facts in harvested.items():
        if any(f["end"] == chosen["end"] and f["val"] == chosen["val"] for f in facts):
            series = pd.Series(
                {pd.Timestamp(f["end"]): float(f["val"]) for f in facts}
            ).sort_index()
            series.index = series.index.to_period("M").to_timestamp("M")
            series = series[~series.index.duplicated(keep="last")]
            return series if len(series) >= MIN_DIVIDEND_QUARTERS else None
    return None


# --------------------------------------------------------------------------- #
#  Concepts comptables, par taxonomie                                          #
# --------------------------------------------------------------------------- #
# Les déposants américains publient en US-GAAP ; les émetteurs privés étrangers
# (formulaire 20-F) publient le plus souvent en IFRS, avec des noms de concepts
# entièrement différents. Ne connaître que l'US-GAAP privait le dashboard de
# SAP, TSMC, Shell, Unilever et de la plupart des grandes capitalisations
# européennes et asiatiques cotées à New York.
#
# Chaque entrée est une liste de synonymes par ordre de préférence ; la
# sélection retient malgré tout le concept le plus RÉCENT (voir _pick_freshest).

_USGAAP_CONCEPTS: Dict[str, List[str]] = {
    "debt_aggregate": [
        "LongTermDebtAndCapitalLeaseObligationsIncludingCurrentMaturities",
        "DebtLongtermAndShorttermCombinedAmount",
        "DebtAndCapitalLeaseObligations",
    ],
    "debt_noncurrent": [
        "LongTermDebtNoncurrent",
        "LongTermDebtAndCapitalLeaseObligationsNoncurrent",
        "LongTermDebtAndCapitalLeaseObligations",
        "LongTermDebt",
    ],
    "debt_current": [
        "LongTermDebtCurrent",
        "LongTermDebtAndCapitalLeaseObligationsCurrent",
        "DebtCurrent",
        "ShortTermBorrowings",
        "OtherShortTermBorrowings",
    ],
    "equity": [
        "StockholdersEquity",
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
    ],
    # Capitaux propres COMMUNS : hors intérêts minoritaires, et hors capital
    # préférentiel. `StockholdersEquity` les exclut déjà en US-GAAP ; la
    # variante « Including…NoncontrollingInterest » ne sert que de dernier
    # recours, et elle gonfle alors le dénominateur du ROE.
    "equity_common": [
        "StockholdersEquity",
        "CommonStockholdersEquity",
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
    ],
    # Résultat attribuable aux actionnaires ORDINAIRES : c'est le numérateur
    # qui correspond au dénominateur ci-dessus.
    "net_income_common": [
        "NetIncomeLossAvailableToCommonStockholdersBasic",
        "NetIncomeLoss",
        "ProfitLoss",
    ],
    "assets": ["Assets"],
    "cash": [
        "CashAndCashEquivalentsAtCarryingValue",
        "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
        "CashAndCashEquivalentsAtCarryingValueIncludingDiscontinuedOperations",
    ],
    "ebit": [
        "OperatingIncomeLoss",
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
    ],
    "interest": [
        "InterestExpense",
        "InterestExpenseDebt",
        "InterestExpenseNonoperating",
        "InterestAndDebtExpense",
        "InterestExpenseBorrowings",
        "InterestIncomeExpenseNet",
    ],
    "revenue": [
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
    ],
    "net_income": ["NetIncomeLoss", "ProfitLoss"],
    "operating_cf": [
        "NetCashProvidedByUsedInOperatingActivities",
        "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
    ],
    "capex": [
        "PaymentsToAcquirePropertyPlantAndEquipment",
        "PaymentsToAcquireProductiveAssets",
        "CapitalExpendituresIncurredButNotYetPaid",
    ],
    "tax_expense": ["IncomeTaxExpenseBenefit"],
    "pretax": [
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
    ],
}

_IFRS_CONCEPTS: Dict[str, List[str]] = {
    # `Borrowings` est l'agrégat propre quand il existe (Shell, Unilever) ;
    # `FinancialLiabilities` prend le relais chez les déposants qui ne le
    # publient pas (SAP), au prix d'un périmètre un peu plus large.
    "debt_aggregate": ["Borrowings", "FinancialLiabilities"],
    "debt_noncurrent": [
        "LongtermBorrowings",
        "NoncurrentPortionOfNoncurrentBorrowings",
        "NoncurrentFinancialLiabilities",
    ],
    "debt_current": [
        "ShorttermBorrowings",
        "CurrentPortionOfLongtermBorrowings",
        "CurrentFinancialLiabilities",
    ],
    "equity": ["Equity", "EquityAttributableToOwnersOfParent"],
    "equity_common": ["EquityAttributableToOwnersOfParent", "Equity"],
    "net_income_common": [
        "ProfitLossAttributableToOwnersOfParent",
        "ProfitLoss",
    ],
    "assets": ["Assets"],
    "cash": ["CashAndCashEquivalents"],
    "ebit": ["ProfitLossFromOperatingActivities", "OperatingProfitLoss"],
    "interest": [
        "FinanceCosts",
        "InterestExpense",
        "InterestExpenseOnBorrowings",
        "FinanceCostsPaidClassifiedAsOperatingActivities",
    ],
    "revenue": ["Revenue", "RevenueFromContractsWithCustomers"],
    "net_income": ["ProfitLoss", "ProfitLossAttributableToOwnersOfParent"],
    "operating_cf": ["CashFlowsFromUsedInOperatingActivities"],
    "capex": [
        "PurchaseOfPropertyPlantAndEquipmentClassifiedAsInvestingActivities",
        "PurchaseOfPropertyPlantAndEquipmentIntangibleAssetsOtherThanGoodwillInvestmentPropertyAndOtherNoncurrentAssets",
    ],
    "tax_expense": ["IncomeTaxExpenseContinuingOperations"],
    "pretax": ["ProfitLossBeforeTax"],
}

# Ordre d'essai : la taxonomie la plus fournie l'emporte (Toyota publie les
# deux, l'US-GAAP étant chez lui la plus complète).
_TAXONOMIES = (
    ("us-gaap", _USGAAP_CONCEPTS),
    ("ifrs-full", _IFRS_CONCEPTS),
)


def _select_taxonomy(facts: dict) -> tuple[str, Dict[str, List[str]], dict]:
    """Retient la taxonomie la mieux renseignée pour ce déposant.

    Renvoie (nom, carte des concepts, dictionnaire des faits).
    """
    available = facts.get("facts") or {}
    best_name, best_map, best_facts, best_size = "", {}, {}, 0
    for name, concept_map in _TAXONOMIES:
        block = available.get(name) or {}
        if len(block) > best_size:
            best_name, best_map, best_facts, best_size = name, concept_map, block, len(block)
    return best_name, best_map, best_facts


def _finalise_equity_return(result: "Fundamentals") -> None:
    """Capitaux propres communs moyens, et le rendement qui en découle.

    Commun aux deux sources, pour qu'un titre lu chez EDGAR et un titre lu
    chez FMP soient valorisés sur la même définition.

    Des capitaux propres négatifs ou nuls ne rendent pas le rendement
    imprécis : ils le rendent dépourvu de sens. Il reste donc indéfini, à
    charge pour l'appelant de le traiter — le modèle de revenu résiduel
    basculera sur le capital investi, qui reste défini dans ce cas.
    """
    e0, e1 = result.equity_common, result.equity_common_prev
    if math.isnan(e0):
        e0 = result.total_equity
    if not math.isnan(e0) and not math.isnan(e1):
        average = (e0 + e1) / 2.0
    else:
        average = e0
    result.equity_common_avg = average

    income = result.net_income_common
    if math.isnan(income):
        income = result.net_income

    if not math.isnan(income) and not math.isnan(average) and average > 0:
        result.roe = float(income / average)
    else:
        result.roe = NAN
    result.equity_negative = bool(not math.isnan(average) and average <= 0)


def _from_edgar(ticker: str, cfg: ValuationConfig) -> Optional[Fundamentals]:
    cik = ticker_to_cik(ticker, cfg)
    if not cik:
        return None

    headers = {"User-Agent": http.sec_user_agent()}

    facts = http.get_json(f"{EDGAR_BASE}/api/xbrl/companyfacts/CIK{cik}.json", headers=headers)
    if not isinstance(facts, dict):
        return None

    taxonomy, concepts, book = _select_taxonomy(facts)
    if not book:
        return None

    result = Fundamentals(ticker=ticker, source="SEC EDGAR")
    result.company_name = str(facts.get("entityName") or "").strip()
    result.currency = reporting_currency(book)
    if taxonomy == "ifrs-full":
        result.source = "SEC EDGAR (IFRS)"

    money = result.currency

    def instant(key: str) -> tuple[float, str]:
        return _latest_instant(book, *concepts.get(key, ()), currency=money)

    def ttm(key: str) -> tuple[float, str]:
        return _ttm(book, *concepts.get(key, ()), currency=money)

    # ── Métadonnées : nom lisible et secteur (via le code SIC) ──────────── #
    meta = http.get_json(f"{EDGAR_BASE}/submissions/CIK{cik}.json", headers=headers)
    if isinstance(meta, dict):
        result.company_name = str(meta.get("name") or result.company_name).strip()
        result.sector = sector_from_sic(meta.get("sic"))
        addresses = meta.get("addresses") or {}
        address = addresses.get("business") or addresses.get("mailing") or {}
        result.country = str(address.get("stateOrCountryDescription") or "").strip()

    # ── Bilan : dette totale = part long terme + part courante ─────────── #
    # Certains déposants publient directement l'agrégat toutes échéances
    # confondues ; on le retient quand il est aussi frais que le détail.
    aggregate, aggregate_end = instant("debt_aggregate")
    long_term, long_term_end = instant("debt_noncurrent")
    short_term, _ = instant("debt_current")

    detail_total = NAN
    if not (math.isnan(long_term) and math.isnan(short_term)):
        detail_total = (0.0 if math.isnan(long_term) else long_term) + \
                       (0.0 if math.isnan(short_term) else short_term)

    if math.isnan(detail_total):
        result.total_debt, period_end = aggregate, aggregate_end
    elif math.isnan(aggregate):
        result.total_debt, period_end = detail_total, long_term_end
    else:
        # Les deux existent : on suit le plus récent des deux arrêtés.
        gap = _days_between(str(long_term_end), str(aggregate_end))
        if gap is not None and gap > _FRESHNESS_WINDOW_DAYS:
            result.total_debt, period_end = aggregate, aggregate_end
        else:
            result.total_debt, period_end = detail_total, long_term_end

    result.fiscal_period_end = period_end

    result.total_equity, _ = instant("equity")
    # Base de capital du modèle de revenu résiduel.
    result.equity_common, _ = instant("equity_common")
    result.equity_common_prev = _instant_a_year_earlier(
        book, *concepts.get("equity_common", ()), currency=money,
    )
    result.total_assets, _ = instant("assets")
    result.cash, _ = instant("cash")
    result.shares_outstanding = _shares_outstanding(facts)
    result.dividends_per_share = _quarterly_dividends(book, money)
    result.revenue_cagr, result.revenue_years = revenue_growth(book, money)

    # ── Flux 12 mois glissants ─────────────────────────────────────────── #
    result.ebit, ebit_end = ttm("ebit")
    if ebit_end and not result.fiscal_period_end:
        result.fiscal_period_end = ebit_end

    interest, _ = ttm("interest")
    result.interest_expense = abs(interest) if not math.isnan(interest) else NAN

    result.revenue, _ = ttm("revenue")
    result.net_income, _ = ttm("net_income")
    result.net_income_common, _ = ttm("net_income_common")

    # Flux de trésorerie disponible = flux opérationnel − investissements.
    operating_cf, _ = ttm("operating_cf")
    capex, _ = ttm("capex")
    if not math.isnan(operating_cf):
        result.fcf = operating_cf - (0.0 if math.isnan(capex) else abs(capex))
    else:
        result.fcf = result.net_income

    # Taux d'imposition retenu pour le bouclier fiscal.  La théorie MM
    # raisonne sur le taux MARGINAL ; le taux effectif ne s'y substitue que
    # lorsqu'il reste plausible.  Un exercice à 0 % (crédits d'impôt des
    # énergéticiens renouvelables) ou à 60 % (redressement exceptionnel)
    # reflète un accident comptable, pas la fiscalité structurelle de la dette
    # — on retombe alors sur le taux statutaire.
    # Il est MESURÉ, avec repli sur le taux d'affiche du domicile et non sur
    # les 21 % américains : le taux américain appliqué partout sous-estimait
    # l'impôt de 4 à 7 points hors des États-Unis (mesure de l'algo sur 41
    # titres dans 7 pays — médiane 25,3 %, US 21,1 %, Espagne 21,5 %, Japon
    # 24,5 %, Royaume-Uni 25,6 %, Allemagne 27,2 %, France 27,8 %, Italie
    # 30,0 %).
    #
    # Il est BORNÉ, non rejeté : un exercice déficitaire peut déclarer un
    # CRÉDIT d'impôt (Telefónica à −26 %), et un taux négatif rendrait le
    # bouclier fiscal négatif, ce qui ne peut pas arriver. Bornes [5 %, 45 %],
    # identiques à celles de l'algo — l'ancien filtre [10 %, 40 %] rejetait
    # purement et simplement les cas hors bande au profit d'un taux fixe.
    tax_expense, _ = ttm("tax_expense")
    pretax, _ = ttm("pretax")
    if not math.isnan(tax_expense) and not math.isnan(pretax) and pretax > 0:
        result.effective_tax_rate = float(min(max(tax_expense / pretax, 0.05), 0.45))
        result.tax_rate_source = "effectif"
    else:
        result.effective_tax_rate = statutory_tax_rate(
            ticker, result.currency, cfg.default_tax_rate_fallback,
        )
        result.tax_rate_source = "statutaire"
    result.tax_rate = result.effective_tax_rate

    # ── Rendement sur capitaux propres communs moyens ──────────────────── #
    _finalise_equity_return(result)

    # ── Contrôle de fraîcheur ──────────────────────────────────────────── #
    if result.fiscal_period_end:
        from datetime import date
        today = date.today().isoformat()
        age = _days_between(result.fiscal_period_end, today)
        if age is not None and age > _STALE_DAYS:
            result.warnings.append(
                f"Dernier bilan disponible au {result.fiscal_period_end} "
                f"({age} jours) : les fondamentaux peuvent être périmés."
            )

    return result


# --------------------------------------------------------------------------- #
#  Financial Modeling Prep (repli / titres hors SEC)                           #
# --------------------------------------------------------------------------- #

def _from_fmp(ticker: str, cfg: ValuationConfig) -> Optional[Fundamentals]:
    api_key = os.environ.get("FMP_API_KEY", "").strip()
    if not api_key:
        return None

    key = {"apikey": api_key}
    balance = http.get_json(f"{FMP_BASE}/balance-sheet-statement/{ticker}",
                            params={**key, "period": "quarter", "limit": 1})
    income = http.get_json(f"{FMP_BASE}/income-statement/{ticker}",
                           params={**key, "period": "annual", "limit": 1})
    cash_flow = http.get_json(f"{FMP_BASE}/cash-flow-statement/{ticker}",
                              params={**key, "period": "annual", "limit": 1})
    profile = http.get_json(f"{FMP_BASE}/profile/{ticker}", params=key)

    if not isinstance(balance, list) or not balance:
        return None

    result = Fundamentals(ticker=ticker, source="Financial Modeling Prep")
    sheet = balance[0]
    result.total_debt = float(sheet.get("totalDebt") or NAN)
    result.total_equity = float(sheet.get("totalStockholdersEquity") or NAN)
    # FMP n'expose pas les capitaux propres de l'arrêté précédent sur ce
    # point d'entrée : la moyenne retombe donc sur la clôture, ce qui
    # surestime le rendement d'une société ayant racheté ses actions pendant
    # l'exercice. Le champ reste NaN pour que l'écart soit lisible.
    result.equity_common = float(sheet.get("totalStockholdersEquity") or NAN)
    result.total_assets = float(sheet.get("totalAssets") or NAN)
    result.cash = float(sheet.get("cashAndCashEquivalents") or NAN)
    result.fiscal_period_end = str(sheet.get("date") or "")

    if isinstance(income, list) and income:
        statement = income[0]
        result.ebit = float(statement.get("operatingIncome") or NAN)
        result.interest_expense = abs(float(statement.get("interestExpense") or 0.0)) or NAN
        result.revenue = float(statement.get("revenue") or NAN)
        result.net_income = float(statement.get("netIncome") or NAN)
        result.net_income_common = result.net_income
        pretax = float(statement.get("incomeBeforeTax") or 0.0)
        tax_expense = float(statement.get("incomeTaxExpense") or 0.0)
        if pretax > 0:
            result.effective_tax_rate = float(min(max(tax_expense / pretax, 0.05), 0.45))
            result.tax_rate_source = "effectif"
        else:
            result.effective_tax_rate = statutory_tax_rate(
                ticker, result.currency, cfg.default_tax_rate_fallback,
            )
            result.tax_rate_source = "statutaire"

    if isinstance(cash_flow, list) and cash_flow:
        flow = cash_flow[0]
        result.fcf = float(flow.get("freeCashFlow") or NAN)

    if isinstance(profile, list) and profile:
        info = profile[0]
        result.company_name = str(info.get("companyName") or "").strip()
        result.sector = str(info.get("sector") or "Unknown") or "Unknown"
        result.currency = str(info.get("currency") or "USD").upper()
        result.country = str(info.get("country") or "").strip()

    # Le domicile n'est connu qu'après le profil : si le repli statutaire a
    # servi, il est recalculé maintenant que le pays est renseigné.
    if result.tax_rate_source == "statutaire":
        result.effective_tax_rate = statutory_tax_rate(
            ticker, result.currency, cfg.default_tax_rate_fallback,
        )
    if math.isnan(result.effective_tax_rate):
        result.effective_tax_rate = cfg.default_tax_rate_fallback
        result.tax_rate_source = "statutaire"
    result.tax_rate = result.effective_tax_rate

    _finalise_equity_return(result)
    return result


# --------------------------------------------------------------------------- #
#  API publique                                                                #
# --------------------------------------------------------------------------- #

def get_fundamentals(
    ticker: str,
    cfg: ValuationConfig = DEFAULT_CONFIG,
) -> Optional[Fundamentals]:
    """Fondamentaux normalisés du titre, ou None si aucune source ne répond."""
    ticker = ticker.upper().strip()
    # v3 : l'objet stocké porte les champs du modèle de revenu résiduel
    # (capitaux propres communs, résultat attribuable, taux effectif) et une
    # nouvelle règle de taux d'imposition. Une entrée v2 servirait un objet
    # sans ces champs — et, pendant la fenêtre de cache, le taux calculé par
    # l'ancienne règle.
    cache_key = f"fundamentals_v3_{ticker}"
    cached = cache.load(cache_key, cfg)
    if cached is not None:
        return cached

    for name, provider in (("edgar", _from_edgar), ("fmp", _from_fmp)):
        try:
            result = provider(ticker, cfg)
        except Exception as exc:
            logger.debug("Fondamentaux %s en erreur pour %s : %s", name, ticker, exc)
            continue
        if result is not None and not result.missing_fields():
            logger.info("Fondamentaux de %s via %s.", ticker, result.source)
            cache.save(cache_key, result, cfg)
            return result
        if result is not None:
            # Source partielle : on garde la main pour essayer la suivante,
            # mais on la conserve comme repli si aucune n'est complète.
            logger.info(
                "Fondamentaux de %s incomplets via %s (manque : %s).",
                ticker, result.source, ", ".join(result.missing_fields()),
            )
            result.warnings.append(
                "Données incomplètes : " + ", ".join(result.missing_fields())
            )
            cache.save(cache_key, result, cfg)
            return result

    # ── Repli sur une version antérieure du cache ──────────────────────── #
    # Une clé de cache ne doit pas décider de ce que le dashboard sait. La clé
    # est passée en v3 parce que la forme stockée a changé ; si la récupération
    # échoue maintenant — quota Yahoo épuisé, EDGAR indisponible — l'ancienne
    # entrée vaut mieux que rien. Elle n'est PAS réécrite sous la clé courante :
    # cela figerait une forme obsolète.
    stale, used = cache.load_superseded(
        tuple(f"fundamentals_{v}_{ticker}" for v in ("v2", "v1")), cfg,
    )
    if stale is not None:
        logger.warning(
            "Aucune source de fondamentaux n'a répondu pour %s : repli sur "
            "l'entrée de cache %s, antérieure au dernier correctif.",
            ticker, used,
        )
        note = (
            "Fondamentaux servis par une entrée de cache ANTÉRIEURE au dernier "
            "correctif : aucune source n'a répondu à l'instant. Les champs "
            "ajoutés depuis sont absents, et le taux d'imposition peut venir de "
            "l'ancienne règle. Relancez avec « rafraîchir » plus tard."
        )
        try:
            if note not in stale.warnings:
                stale.warnings.append(note)
        except Exception:
            pass
        return stale

    logger.warning("Aucun fondamental trouvé pour %s.", ticker)
    return None
