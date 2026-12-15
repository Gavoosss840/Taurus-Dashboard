"""
Taurus Dashboard – Configuration du moteur de valorisation.

Les hyper-paramètres proviennent directement de `taurus/config.py` du dépôt
Trading-strategy-Taurus (TaurusConfig) : ils sont reproduits ici à l'identique
afin que le verdict du dashboard soit cohérent avec ce que l'algorithme de
production calculerait pour ce même titre.

Différence de périmètre : l'algo Taurus est un long/short cross-sectionnel
(il classe ~500 titres les uns par rapport aux autres).  Le dashboard répond à
une question mono-titre ("cette société est-elle sous-évaluée ?"), il s'appuie
donc sur les *seuils absolus* déjà présents dans l'algo :

  • Modigliani-Miller : leverage_gap_threshold = 25 %  → sous/sur-évaluation
  • Alpha FF5         : |t| > valeur critique de Student à 5 %  → significatif
  • Momentum 12-1     : comparé au momentum du marché (facteur Mkt de FF5)
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "") or default)
    except (TypeError, ValueError):
        return default


@dataclass
class ValuationConfig:
    """Paramètres du moteur de valorisation mono-titre."""

    # ------------------------------------------------------------------ #
    #  Modèle factoriel Fama-French 5 facteurs                            #
    # ------------------------------------------------------------------ #
    # 42 mois, aligné sur `TaurusConfig.lookback_months` de l'algo, qui l'a
    # ramenée de 60 à 48 en novembre 2026 puis à 42 en décembre. Une fenêtre
    # longue exige un historique complet et écarte les titres plus jeunes ;
    # l'algo a re-mesuré le compromis avec `min_obs` à 75 % de la fenêtre.
    lookback_months: int = 42          # fenêtre de régression roulante
    min_obs: int = 31                  # seuil « confortable » d'observations
    hard_min_obs: int = 24             # en dessous : régression refusée
    alpha_tstat_threshold: float = 2.0 # repli si le t critique est indisponible

    # ------------------------------------------------------------------ #
    #  Structure du capital (écran Modigliani-Miller)                     #
    # ------------------------------------------------------------------ #
    # Seuil de divergence du pilier de valorisation (revenu résiduel), et non
    # plus de l'écart MM : l'écart MM était toujours ≤ 0 par construction.
    leverage_gap_threshold: float = 0.25   # 25 % d'écart → signal
    min_interest_coverage: float = 1.5     # EBIT / intérêts en dessous → fragile
    max_prob_default: float = 0.20         # probabilité de défaut Merton au-delà → fragile
    industry_distress_costs: bool = True   # coûts de faillite sectoriels
    variable_credit_spread: bool = True    # spread fonction du levier
    return_df: float = 5.0                 # degrés de liberté Student-t (Merton)
    default_tax_rate: float = 0.21         # taux d'IS par défaut (US)

    # ------------------------------------------------------------------ #
    #  Valorisation : revenu résiduel (Ohlson / Penman)                   #
    # ------------------------------------------------------------------ #
    # L'écran Modigliani-Miller ne pouvait pas valoriser une entreprise : la
    # valeur non endettée y est déduite du cours (VU = capitalisation + dette
    # nette − bouclier fiscal), si bien que l'écart se réduit algébriquement à
    # −(détresse + agence)/capitalisation, donc toujours ≤ 0. Mesuré sur le
    # S&P 500 par l'algo : 0 fois sur 482, et l'écart va de −0,00 % à −1,32 %.
    #
    # Le pilier de valorisation estime désormais la valeur des capitaux propres
    # SANS prendre le cours en entrée, donc il peut diverger du marché dans les
    # deux sens — et c'est ce qui donne un prix cible exploitable :
    #
    #     V = B + B × (R0 − r) × q / (1 − q),     q = φ / (1 + r)
    #
    # B la base de capital, R0 le rendement courant, r son coût, φ la
    # persistance mesurée de l'excédent. Comme φ < 1 < 1 + r, la série
    # converge en forme fermée : aucun horizon à choisir.
    equity_risk_premium: float = 0.05      # prime de risque actions
    default_unlevered_beta: float = 1.0    # si le bêta n'est pas estimable
    # Un rendement sur capital hors de cette bande signale un dénominateur
    # effondré : le chiffre est un artefact, pas une mesure.
    return_winsor: tuple = (-0.50, 1.00)
    # Fichier de calibration : la PROCÉDURE est figée, les NOMBRES sont
    # réestimés par trimestre dans l'algo et archivés avec leur date.
    calibration_file: str = "valuation_2026Q4.json"

    # Conservé pour l'écran de crédit MM (bouclier fiscal, détresse, Merton),
    # qui reste affiché comme une alerte de solidité de bilan.
    default_tax_rate_fallback: float = 0.25

    # ------------------------------------------------------------------ #
    #  Momentum (Jegadeesh & Titman 12-1, ajusté de la volatilité)        #
    # ------------------------------------------------------------------ #
    momentum_months: int = 12
    momentum_skip: int = 1
    vol_adjust_momentum: bool = True       # momentum « Sharpe » (Barroso 2015)
    momentum_crash_dampen: bool = True     # amortir en régime de krach

    # ------------------------------------------------------------------ #
    #  Combinaison des signaux (poids identiques à TaurusConfig)          #
    # ------------------------------------------------------------------ #
    w_alpha: float = 0.40
    w_mm: float = 0.30
    w_momentum: float = 0.30

    # Bornes de chaque score élémentaire : ±2 signifie « deux fois le seuil
    # de déclenchement de l'algo ».  Au-delà l'information est saturée, ce qui
    # empêche une valeur aberrante (t-stat de 40 sur un titre au prix figé)
    # de dominer le score composite.
    score_clip: float = 2.0

    # Seuils du verdict, exprimés sur le score composite.
    verdict_threshold: float = 0.50        # au-delà : sous/sur-évaluée
    verdict_strong_threshold: float = 1.00 # au-delà : fortement

    # Échelle de normalisation du momentum : écart de momentum-Sharpe
    # (titre − marché) considéré comme « un cran complet » de signal.
    momentum_scale: float = 0.50

    # ------------------------------------------------------------------ #
    #  Taux et divers                                                     #
    # ------------------------------------------------------------------ #
    risk_free_rate_annual: float = 0.045

    # ------------------------------------------------------------------ #
    #  Cache disque                                                       #
    # ------------------------------------------------------------------ #
    # Chemin du dépôt Trading-strategy-Taurus, pour importer
    # `taurus.fair_value`. Vide = la passerelle cherche un dossier voisin, puis
    # un paquet `taurus` déjà installé.
    taurus_path: str = field(default_factory=lambda: os.environ.get("TAURUS_PATH", ""))

    # Taux de rendement exigé, OBLIGATOIRE côté tableau de bord.
    #
    # L'omettre sélectionne silencieusement le mode « taux estimé », dont la
    # fourchette fait 15 à 30 % PAR CONSTRUCTION et qui télécharge le panel
    # entier d'un univers pour construire un pool sectoriel de bêtas. En mode
    # exigé la fourchette tombe vers 5 % et aucun pool n'est construit : sept
    # titres en vingt et une secondes.
    #
    # Laissé à None, la passerelle résout le taux que l'amont suggère — taux
    # sans risque plus prime de marché de long terme, mesuré à 10,8-11,1 % pour
    # les États-Unis. Elle ne transmet donc JAMAIS d'appel sans taux.
    #
    # Le contrepoids à connaître : ce taux ignore le risque propre à la société,
    # une compagnie des eaux et un fabricant de semi-conducteurs reçoivent le
    # même seuil. Pour comparer des titres c'est un avantage, l'hypothèse
    # partagée s'annule ; pour un verdict absolu sur un titre isolé c'est une
    # simplification qu'il faut connaître.
    required_return: float | None = field(
        default_factory=lambda: (
            float(os.environ["TAURUS_REQUIRED_RETURN"])
            if os.environ.get("TAURUS_REQUIRED_RETURN") else None
        )
    )

    # Second avis par le multiple sectoriel EV/EBIT.
    #   "on_failure" — seulement quand le flux actualisé refuse le titre.
    #                  C'est là qu'il sert, et il coûte un panel de pairs.
    #   "always"     — aussi comme contre-expertise. Sur American Tower, le
    #                  DCF répond 57 par action contre 190 de cours et 214 au
    #                  multiple : un désaccord d'un facteur 3,7 dont le DCF
    #                  seul ne donne aucun signe.
    #   "never"      — jamais.
    second_opinion: str = field(
        default_factory=lambda: os.environ.get("TAURUS_SECOND_OPINION", "on_failure")
    )

    cache_dir: str = field(default_factory=lambda: os.environ.get("TAURUS_CACHE_DIR", ".cache"))
    cache_ttl_hours: float = field(default_factory=lambda: _env_float("TAURUS_CACHE_TTL_HOURS", 12.0))

    # ------------------------------------------------------------------ #
    #  Propriétés utilitaires                                             #
    # ------------------------------------------------------------------ #
    @property
    def history_months_needed(self) -> int:
        """Nombre de mois d'historique à télécharger pour tout calculer."""
        return max(
            self.lookback_months,
            self.momentum_months + self.momentum_skip,
        ) + 2   # marge pour le calcul des rendements et l'alignement mensuel


DEFAULT_CONFIG = ValuationConfig()
