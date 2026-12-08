"""
Taurus Dashboard – Coût du capital à cinq facteurs.

Porté de `taurus/valuation.py` (`long_run_premia`, `sector_factor_loadings`),
qui a remplacé en décembre 2026 la prime de risque forfaitaire de 5 % et le
facteur unique.

Le problème corrigé est un biais de variable omise, au sens littéral : si les
rendements sont engendrés par cinq facteurs et que le risque n'est tarifé que
sur l'un d'eux, les primes omises biaisent le coût du capital — et ce biais
passe dans chaque valeur intrinsèque, donc dans chaque prix cible.

    r = taux sans risque
      + bêta de marché × prime de marché de la RÉGION
      + Σ (charge du titre sur SMB, HML, RMW, CMA) × prime longue du facteur

Pourquoi l'historique COMPLET et non la fenêtre de régression
-------------------------------------------------------------
Une prime de facteur estimée sur trois ans et demi est du bruit. HML a été
largement négatif sur 2016-2026 : une moyenne de fenêtre ABAISSERAIT donc le
coût du capital des titres « value » — un artefact d'échantillon présenté comme
une prime de risque. Les primes sont lues sur tout l'historique disponible du
fichier de Kenneth French.

Pourquoi des primes rétrécies entre régions
-------------------------------------------
Sur ses 36 ans propres, la prime de marché japonaise ressort à +2,25 % avec une
erreur-type de 3,13 %, soit t = 0,72. Utilisée brute, elle actualiserait les
actions japonaises à peine au-dessus du taux sans risque, gonflerait chaque
valeur intrinsèque japonaise et ferait paraître tout le marché bon marché.
Chaque estimation régionale est donc tirée vers la moyenne commune en
proportion de sa propre variance d'estimation :

    w = τ² / (τ² + σ²),    prime = w × régionale + (1 − w) × commune

le même mécanisme que le rétrécissement de Blume déjà appliqué aux bêtas. τ²,
la dispersion entre régions, est lui-même estimé sur cinq observations : c'est
une correction raisonnable, pas une correction exacte.

Écart assumé avec l'algorithme
------------------------------
L'algo mutualise les charges factorielles par SECTEUR, parce qu'une régression
sur 42 mois donne à un titre cinq charges chacune trop bruitée pour tarifer du
risque. Le dashboard ne voit qu'un titre : il utilise donc les charges de CE
titre, issues de la même régression que l'alpha affiché à côté. Elles sont plus
bruitées que les charges sectorielles de l'algo, et bornées à ±3 comme chez lui
— au-delà, c'est un échec d'estimation et non une exposition qu'une entreprise
réelle porte. L'écart est signalé à l'utilisateur plutôt que masqué.
"""

from __future__ import annotations

import logging
import math
from typing import Dict, Optional

import numpy as np
import pandas as pd

from .config import DEFAULT_CONFIG, ValuationConfig
from . import cache
from .providers import factors as factors_provider

logger = logging.getLogger(__name__)

# Le marché est traité à part : il garde son chemin existant — dé-leviérisé
# puis re-leviérisé sur la dette propre de la société — pour que le levier
# entre par le bilan de l'entreprise et non par une charge mutualisée.
FF5_PRICED = ("SMB", "HML", "RMW", "CMA")

# Dix ans de données au minimum : en dessous, la moyenne n'est pas une prime.
MIN_MONTHS = 120

# Une charge au-delà de ±3 sur un facteur tarifé est un échec d'estimation.
LOADING_CLIP = 3.0

# Bornes du coût du capital. En dehors, le prix cible est un artefact du taux
# plutôt qu'un énoncé sur l'entreprise : à 1 % toute activité vaut un multiple
# de son capital, à 40 % aucune ne vaut sa valeur comptable. On borne plutôt
# que de rejeter, pour que le titre garde un prix, et le taux est rapporté
# afin qu'un taux borné reste visible.
RATE_BOUNDS = (0.03, 0.30)


def long_run_premia(cfg: ValuationConfig = DEFAULT_CONFIG) -> pd.DataFrame:
    """Prime longue annualisée par facteur et par région, rétrécie entre régions.

    Renvoie une table indexée par région, une colonne par facteur, plus des
    colonnes `<facteur>_t` portant le t-statistique de la moyenne régionale
    BRUTE — pour qu'une prime non significative reste identifiable après
    rétrécissement.

    Renvoie une table vide si aucune région n'est téléchargeable : la prime
    forfaitaire reste alors en usage, ce qui est le comportement d'avant.
    """
    def _compute() -> pd.DataFrame:
        raw: Dict[str, Dict[str, float]] = {}
        stderr: Dict[str, Dict[str, float]] = {}

        for region in factors_provider.FACTOR_FILES:
            frame = factors_provider.get_ff5_factors(region, cfg)
            if frame is None or frame.empty:
                continue
            raw[region], stderr[region] = {}, {}
            for column in ("Mkt-RF",) + FF5_PRICED:
                if column not in frame.columns:
                    continue
                series = frame[column].dropna()
                if len(series) < MIN_MONTHS:
                    continue
                years = len(series) / 12.0
                raw[region][column] = float(series.mean() * 12.0)
                stderr[region][column] = float(
                    series.std() * math.sqrt(12.0) / math.sqrt(years)
                )
            if not raw[region]:
                del raw[region]
                del stderr[region]

        if not raw:
            logger.warning(
                "Primes longues : aucune région téléchargée — la prime de "
                "risque forfaitaire reste en usage."
            )
            return pd.DataFrame()

        rows: Dict[str, Dict[str, float]] = {}
        for region in raw:
            row: Dict[str, float] = {}
            for column in ("Mkt-RF",) + FF5_PRICED:
                if column not in raw[region]:
                    continue
                values = [raw[r][column] for r in raw if column in raw[r]]
                pooled = float(np.mean(values))
                tau2 = float(np.var(values, ddof=1)) if len(values) > 1 else 0.0
                se2 = stderr[region][column] ** 2
                weight = tau2 / (tau2 + se2) if (tau2 + se2) > 0 else 0.0
                row[column] = weight * raw[region][column] + (1.0 - weight) * pooled
                row[f"{column}_t"] = (
                    raw[region][column] / stderr[region][column]
                    if stderr[region][column] > 0 else float("nan")
                )
            rows[region] = row

        out = pd.DataFrame(rows).T
        if "Mkt-RF" in out.columns:
            logger.info(
                "Primes longues (rétrécies, annualisées) : %s",
                "  ".join(f"{r} mkt={out.loc[r, 'Mkt-RF']:.2%}" for r in out.index),
            )
        return out

    def _produce():
        table = _compute()
        # `memoize` ne mémorise jamais None : renvoyer None sur un échec évite
        # de figer une table vide pendant douze heures, après quoi la prime
        # forfaitaire resterait en usage sans raison.
        return table if not table.empty else None

    result = cache.memoize("ff5_long_run_premia_v1", _produce, cfg)
    return result if result is not None else pd.DataFrame()


def market_premium(
    region: str,
    premia: Optional[pd.DataFrame],
    cfg: ValuationConfig = DEFAULT_CONFIG,
) -> float:
    """Prime de marché de la région, ou la prime forfaitaire à défaut."""
    if premia is None or premia.empty or region not in premia.index:
        return cfg.equity_risk_premium
    value = premia.loc[region].get("Mkt-RF", float("nan"))
    if not (isinstance(value, float) and math.isfinite(value)) or value <= 0:
        # Une prime de marché nulle ou négative actualiserait au taux sans
        # risque : c'est un échec d'estimation, pas une mesure.
        return cfg.equity_risk_premium
    return float(value)


def extra_premium(
    loadings: Optional[Dict[str, float]],
    region: str,
    premia: Optional[pd.DataFrame],
) -> tuple[float, Dict[str, float]]:
    """Somme des charges du titre sur SMB/HML/RMW/CMA × leurs primes longues.

    Renvoie (supplément annuel, détail par facteur). Le supplément vaut zéro
    lorsque les charges ou les primes manquent, auquel cas le coût du capital
    retrouve exactement le chemin à facteur unique.
    """
    if not loadings or premia is None or premia.empty or region not in premia.index:
        return 0.0, {}

    row = premia.loc[region]
    detail: Dict[str, float] = {}
    total = 0.0
    for factor in FF5_PRICED:
        loading = loadings.get(factor, float("nan"))
        prime = row.get(factor, float("nan"))
        if not (isinstance(loading, float) and math.isfinite(loading)):
            continue
        if not (isinstance(prime, float) and math.isfinite(prime)):
            continue
        bounded = float(np.clip(loading, -LOADING_CLIP, LOADING_CLIP))
        contribution = bounded * float(prime)
        detail[factor] = contribution
        total += contribution
    return float(total), detail


def clip_rate(rate: float) -> float:
    """Borne le coût du capital, sans rejeter le titre."""
    if not (isinstance(rate, float) and math.isfinite(rate)):
        return rate
    return float(np.clip(rate, *RATE_BOUNDS))
