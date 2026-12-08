# Méthodologie

Ce document justifie les choix du moteur de valorisation et expose ses limites.
Il s'adresse à quelqu'un qui doit décider s'il peut faire confiance à un
verdict du dashboard.

---

## 1. Du cross-sectionnel à l'absolu

L'algorithme de production (`Trading-strategy-Taurus`) construit un portefeuille
long/short : il régresse ~500 titres, les classe, achète les 25 premiers et
vend les 25 derniers. Tous ses signaux sont **relatifs** — z-scores,
quantiles, terciles — et un titre isolé n'a pas de rang.

Le dashboard s'appuie donc sur les **seuils absolus déjà présents** dans
l'algorithme, plutôt que d'inventer une calibration :

| Pilier | Seuil, et son origine dans l'algorithme |
|---|---|
| Alpha | valeur critique de Student à 5 % bilatéral, `df = n_obs − K` (`factors.py`) |
| Structure du capital | `leverage_gap_threshold = 0,25` (`config.py`) |
| Momentum | comparaison au marché, au lieu des terciles de l'univers |

Chaque pilier rend `score = signal / seuil`, borné à ± 2.

**Pourquoi borner ?** Sans bornage, un titre au cours figé (suspension,
cotation répétée) produit une erreur-type quasi nulle et un *t* de plusieurs
dizaines : ce seul pilier emporterait le verdict. Le bornage à ± 2 signifie
« deux fois le seuil de déclenchement, au-delà l'information est saturée ».

**Pourquoi redistribuer le poids d'un pilier absent ?** Compter un pilier
indisponible comme un score de zéro le ferait voter « au juste prix ». Or
l'absence de données n'est pas une opinion. Le poids est donc réparti sur les
piliers disponibles, et l'indice de fiabilité affiché baisse en conséquence.

---

## 2. Modigliani-Miller retiré, le revenu résiduel à sa place

### 2.1 Pourquoi MM ne pouvait pas valoriser

L'algorithme de production calculait la valeur de la firme non endettée depuis
la capitalisation :

```
V_U = capitalisation + dette nette − VA(bouclier fiscal)
V_L = V_U + VA(bouclier fiscal) − VA(détresse) − VA(agence)
```

Le bouclier fiscal s'annule entre les deux lignes et la capitalisation
disparaît, laissant

```
divergence = −(VA détresse + VA agence) / capitalisation
```

vérifié sur le code à 1,4·10⁻¹⁴. Les deux termes survivants sont positifs par
construction : **l'écart est toujours ≤ 0**. Sur le S&P 500, « sous-évaluée »
n'est jamais sortie — 0 fois sur 482 — et l'écart va de −0,00 % à −1,32 %.
Retirer complètement l'écran de la sélection déplace le Sharpe de 0,00 sur les
quatre univers de l'algo.

Le dashboard avait contourné le problème en estimant V_U depuis les
fondamentaux, par valeur actuelle ajustée. Cette estimation fonctionnait, mais
elle reposait sur une perpétuité à deux étages dont la croissance de départ est
l'hypothèse la plus structurante, et une perpétuité de NOPAT n'a rien à dire
d'une banque, d'une foncière, ni d'une société à capitaux propres négatifs.

### 2.2 Ce que MM garde : un écran de crédit

Non pas « cette entreprise est mal valorisée » — il prend le cours en entrée —
mais « ce bilan est fragile », à partir de trois lectures indépendantes :

1. la couverture des intérêts (EBIT / charge d'intérêts, seuil 1,5×) ;
2. une perte d'exploitation chez une société endettée ;
3. la probabilité de défaut de Merton (loi de Student, ν = 5, seuil 20 %).

Les deux premières ne s'appliquent pas aux prêteurs : la charge d'intérêts
d'une banque est le coût de sa matière première. Mesuré en direct : JPM 0,76×,
BAC 0,51×, GS 0,33×, WFC 0,77× — le test condamnerait le secteur entier.
Assureurs et foncières portent un levier structurellement élevé pour des
raisons du même ordre ; ces secteurs sont screenés sur la seule probabilité de
défaut.

### 2.3 Le revenu résiduel (Ohlson / Penman)

```
V = B + B × (R0 − r) × q / (1 − q),      q = φ / (1 + r)
```

B la base de capital, R0 le rendement courant, r son coût, φ la persistance
mesurée de l'excédent par secteur. Comme φ < 1 < 1 + r, la série converge en
forme fermée : **aucun horizon à choisir**, et un seul paramètre non mesuré.

La base de capital est assignée par les données, pas par un manuel, sur la
persistance mesurée par secteur :

- **ROIC** = EBIT × (1 − taux effectif) / capital investi (D + E − C),
  actualisé au coût du capital non endetté. Insensible aux rachats d'actions —
  un rachat sur trésorerie déplace E de −X et C de −X. Mesuré côté algo : le
  rendement de Home Depot passe de 122 % sur capitaux propres à 20,8 % sur
  capital investi, celui de Boeing de 164 % à 11,8 %, et McDonald's, Lowe's et
  Starbucks, à capitaux propres négatifs et donc sans ROE, reviennent à
  19-25 %. La dispersion transversale tombe de 57,8 points à 19,7 : deux tiers
  de l'écart du ROE était du bruit de structure financière.
- **ROE** = résultat attribuable aux actionnaires ordinaires / capitaux propres
  communs moyens, actualisé au coût des fonds propres avec levier. Conservé là
  où les données le disent, les prêteurs inclus — le capital investi n'est pas
  défini pour une banque.
- **Les services publics n'obtiennent ni l'un ni l'autre** : φ = −0,21 avec
  R² = 0,065 sur le ROE, R² = 0,147 sur le ROIC. Un rendement régulé est fixé
  par le régulateur, donc les écarts transversaux ne persistent pas.

La calibration est produite par l'algo (`taurus/valuation.py --mode calibrate`)
et **lue** par le dashboard : elle exige un panel de plusieurs centaines de
sociétés, qu'une analyse mono-titre n'a pas. La procédure est figée, les
nombres sont réestimés par trimestre et archivés avec leur date.

Les secteurs de la calibration viennent de yfinance, ceux du dashboard du code
SIC en nomenclature GICS. Sans la table de correspondance de
`residual_income.calibration_key`, **aucun** titre du dashboard ne serait
valorisé ; un test vérifie que les onze secteurs GICS y trouvent leur
équivalent.

### 2.4 Ce pilier ne rend pas de verdict, et c'est mesuré

La base de capital comptable **exclut les incorporels** : R&D, marques,
certifications et réseaux de distribution sont passés en charges, pas
capitalisés. Ils manquent donc au capital de précisément les sociétés qui se
traitent à des multiples élevés, et tout modèle ancré sur le livre les déclare
massivement surévaluées.

Ce n'est pas un défaut de réglage. Avec la persistance mesurée (φ de 0,51 à
0,965) et 15 % de rendement sur le capital, le modèle plafonne vers 1,06 à
1,56 fois la base de capital, et n'atteint 2,4 fois qu'à φ = 0,965 avec 25 % de
rendement. Le marché paie 1,87 fois les fonds propres en médiane sur le CAC 40,
et 8,63 fois pour Safran, 7,57 pour Hermès, 7,02 pour L'Oréal, 5,64 pour
Schneider. Justifier ne serait-ce que la médiane à 15 % de rendement exigerait
φ = 1,004 — au-delà de 1 la série diverge, donc ce n'est atteignable à aucune
valeur de paramètre.

La preuve est dans l'asymétrie : sur dix positions du CAC 40 de l'algo, les
cinq VENTES obtiennent un prix cible sous le cours — ce qu'une vente veut — et
les cinq ACHATS sont supprimés comme étant du mauvais côté. Un modèle à biais
de niveau systématique ne produit des cibles valides que d'un côté.

L'algo s'en sert donc par **classement**, qui est stable, pour sélectionner des
titres — jamais pour fixer un niveau de prix. Un dashboard mono-titre n'a pas
de classement : le pilier est donc affiché pour ce qu'il mesure réellement — le
rendement sur capital contre son coût — **avec un score nul et son poids de
30 % reporté sur l'alpha et le momentum**.

Portage vérifié contre l'algorithme de production sur dix titres : AAPL
−90,1 % contre −90,3 %, JPM −54,3 % contre −55,0 %, XOM −58,0 % contre −58,8 %.
Les écarts résiduels viennent du bêta, estimé par secteur côté algo et sur le
seul titre côté dashboard.

### 2.5 Coût du capital : cinq facteurs tarifés, pas un

La prime forfaitaire de 5 % et le facteur unique ont été remplacés en décembre
2026, côté algo puis ici :

```
r = taux sans risque
  + bêta de marché × prime de marché de la RÉGION
  + Σ (charge sur SMB, HML, RMW, CMA) × prime longue du facteur
```

Le défaut corrigé est un **biais de variable omise** au sens littéral : si les
rendements sont engendrés par cinq facteurs et que le risque n'est tarifé que
sur l'un d'eux, les primes omises biaisent le coût du capital — et ce biais
passe dans chaque valeur intrinsèque, donc dans chaque prix cible.

Les primes sont lues sur **tout l'historique** du fichier de Kenneth French, et
non sur la fenêtre de régression : une prime estimée sur trois ans et demi est
du bruit, et HML a été largement négatif sur 2016-2026 — une moyenne de fenêtre
aurait donc ABAISSÉ le coût du capital des titres « value », artefact
d'échantillon présenté comme une prime de risque.

Elles sont **rétrécies entre régions** par leur propre variance d'estimation,
w = τ²/(τ² + σ²), le même mécanisme que le rétrécissement de Blume des bêtas.
Mesuré sur les cinq régions du dashboard :

| Région | Mkt-RF | SMB | HML | RMW | CMA | t de la moyenne brute (Mkt) |
|---|---|---|---|---|---|---|
| Amérique du Nord | 6,79 % | 1,44 % | 4,13 % | 2,89 % | 2,67 % | 3,71 |
| Europe | 6,20 % | 0,28 % | 4,70 % | 3,40 % | 2,20 % | 2,19 |
| Japon | 4,82 % | 0,51 % | 5,18 % | 1,34 % | 2,21 % | **0,72** |
| Asie-Pac. hors Japon | 6,65 % | −0,60 % | 6,45 % | 3,37 % | 2,66 % | 2,31 |
| Émergents | 6,77 % | 1,03 % | 7,00 % | 2,73 % | 2,61 % | 2,37 |

Le Japon est le cas qui justifie le dispositif : sa prime brute est à t = 0,72.
Utilisée telle quelle, elle actualiserait les actions japonaises à peine
au-dessus du taux sans risque et ferait paraître tout le marché bon marché. Le
t-statistique de la moyenne brute reste exposé pour que la faiblesse de
l'estimation demeure lisible après rétrécissement.

Le taux est **borné à [3 %, 30 %]**, et le fait qu'il l'ait été est rapporté :
en dehors, le prix cible est un artefact du taux plutôt qu'un énoncé sur
l'entreprise. Borné plutôt que rejeté, pour que le titre garde un prix.

Effet mesuré : MSFT ressort à 9,39 % avec un supplément de −2,12 % (charge HML
négative, donc un titre de croissance paie moins cher son capital), JPM à
19,92 % avec +3,98 %.

**Écart assumé** : l'algo mutualise les charges factorielles par SECTEUR,
parce qu'une régression sur 42 mois donne à un titre cinq charges chacune trop
bruitée pour tarifer du risque. Le dashboard n'a qu'un titre et utilise donc
les charges de ce titre, bornées à ±3 comme chez lui. C'est signalé dans les
avertissements de l'analyse.

### 2.5 Écart assumé : le bêta d'actif

Même logique pour le bêta de marché. L'algo l'estime par SECTEUR, en
mutualisant les observations de toutes les sociétés du secteur puis en
dé-leviérisant par le D/E médian. Le
dashboard ne voit qu'un titre : il dé-leviérise le bêta Fama-French de ce titre
par son propre D/E. Le résultat est plus bruité et porte l'histoire de levier
de cette société — quelques dizaines de points de base sur le coût du capital,
donc quelques pourcents sur la valeur. C'est inhérent à une analyse mono-titre.


## 3. Paramètres exogènes et sensibilité

Trois paramètres ne sont pas estimés sur les données du titre :

| Paramètre | Valeur | Justification |
|---|---|---|
| Taux sans risque | 4,5 % | valeur de `TaurusConfig.risk_free_rate_annual` |
| Prime de risque actions | 5,0 % | moyenne longue période, marché américain |
| Croissance perpétuelle | 2,5 % | ordre de grandeur de la croissance nominale de long terme |

La valorisation par perpétuité y est **très sensible**. Plutôt que de livrer un
chiffre unique faussement précis, le pilier affiche une grille de neuf
scénarios : `r_U` à ± 1 point, `g` entre 1,5 % et 3,5 %. L'écart entre les
coins de la grille dépasse couramment un facteur deux — c'est l'ordre de
grandeur de l'incertitude réelle du modèle, et il doit être lu avant toute
décision.

Le plafond `g ≤ r_U − 2 points` empêche la perpétuité de diverger.

---

## 4. Choix de mise en œuvre

### Alpha : erreur-type robuste à l'hétéroscédasticité

L'erreur-type de l'intercept suit la correction HC1 de White. Les rendements
boursiers sont hétéroscédastiques : l'erreur-type MCO classique sous-estime
l'incertitude en période volatile et ferait passer pour significatif un alpha
qui ne l'est pas.

HC1 n'est pas systématiquement plus grande que l'erreur-type classique — elle
peut être plus faible lorsque les observations volatiles ont un faible levier.
Sa vertu est d'être **consistante** sous hétéroscédasticité. Le test vérifie
donc l'exactitude de la formule, pas une inégalité.

### Alpha : degrés de liberté

La valeur critique utilise `df = n_obs − K`, les degrés de liberté résiduels de
la régression. L'algorithme de production employait auparavant
`min(df_résiduel, ν = 5)`, ce qui portait le seuil à 2,57 et étouffait des
signaux légitimes ; son audit quantitatif a corrigé ce point, repris ici. Des
rendements à queues épaisses ne changent pas la loi de référence de la
statistique *t*.

### Alpha : allonger la fenêtre n'est pas la solution

Un alpha non significatif appelle naturellement la question « faudrait-il plus
de mois ? ». L'arithmétique est sans appel : le *t* croît comme la racine du
nombre d'observations, donc passer d'un *t* de 1,17 au seuil de 2,00 exige de
multiplier la fenêtre par (2,00 / 1,17)² ≈ 2,9 — soit environ 175 mois, près
de quinze ans.

Ce n'est pas le bon remède. Sur quinze ans, l'alpha d'une société n'est pas
constant : modèle d'affaires, position concurrentielle et direction changent.
On estimerait avec précision une moyenne qui ne décrit plus l'entreprise
d'aujourd'hui. La fenêtre de 60 mois de l'algorithme est ce compromis-là, et
le dashboard le conserve.

**Échantillonner plus finement ne sert à rien non plus.** Passer au rendement
quotidien multiplierait par vingt le nombre d'observations sans améliorer la
précision de l'alpha : l'erreur-type d'une moyenne de rendements dépend de la
DURÉE CALENDAIRE observée, pas du nombre de points à l'intérieur (Merton,
1980). Les données quotidiennes améliorent l'estimation de la volatilité et du
bêta, jamais celle du rendement espéré.

Reste une voie légitime : réduire la variance résiduelle en expliquant mieux
les rendements. Faire passer le R² de 49 % à 65 % relèverait le *t* de 1,17 à
1,41 — une amélioration réelle, insuffisante à elle seule.

La conclusion utile n'est donc pas « il manque des données » mais « l'effet est
faible au regard du bruit ». Le moteur en tient compte sans rien masquer : le
score du pilier vaut *t* / seuil, soit 0,58 dans cet exemple. Le pilier compte
pour une fraction de son poids au lieu d'être compté comme acquis ou rejeté,
et sa formulation distingue explicitement trois cas — significatif, penchant
sans être démontré, indiscernable du bruit.

### Alpha : pas d'imputation des mois manquants

Un rendement manquant remplacé par 0 % est presque parfaitement expliqué par
le facteur de marché : il réduit artificiellement la variance résiduelle et
gonfle le *t* de l'alpha. Les mois manquants sont écartés, jamais comblés.

### Momentum : fenêtres strictement comparables

Le momentum du titre, `P[fin] / P[début] − 1`, couvre **onze** rendements
mensuels pour douze relevés de cours — la convention de Jegadeesh & Titman,
reprise de l'algorithme. Le momentum du marché doit couvrir exactement ces
mois-là.

Deux écarts ont été corrigés par rapport à une transposition naïve :

1. **Décalage d'un mois.** Indexer le marché sur les douze relevés de cours lui
   donnait douze rendements contre onze au titre.
2. **Retard de publication.** Les facteurs de Kenneth French paraissent avec un
   à deux mois de décalage. Lorsque le marché s'arrête plus tôt, les deux
   mesures sont recalculées sur les seuls mois communs.

### Momentum : plancher de volatilité

Une volatilité annualisée inférieure à 0,5 % n'est pas crédible pour une
action : elle trahit un cours figé. Sans plancher, diviser le momentum par une
volatilité de 10⁻¹⁷ produit un score de l'ordre de 10¹⁶ qui saturerait le
verdict à lui seul. Sous ce plancher, la comparaison au marché bascule sur les
rendements bruts des deux côtés — comparer un ratio rendement/risque du titre
à un rendement brut du marché n'aurait aucun sens dimensionnel.

### Fondamentaux : reconstruction des flux sur douze mois

SEC EDGAR mélange dans un même tableau les valeurs trimestrielles (10-Q) et
annuelles (10-K). Le modèle raisonne en flux **annuels**. Prendre « la valeur
la plus récente » donnerait tantôt un trimestre, tantôt un exercice — un
facteur quatre selon le calendrier de publication.

Le moteur additionne donc quatre trimestres consécutifs et disjoints, en
écartant les périodes cumulées qui les chevauchent ; à défaut, il retient le
dernier exercice ; en dernier recours, il annualise la dernière période
cumulée.

### Fondamentaux : fraîcheur avant priorité

Les entreprises changent de concept XBRL au fil des ans et continuent parfois
d'exposer l'ancien, figé sur sa dernière valeur. Coca-Cola a cessé d'alimenter
`LongTermDebt` en 2024 au profit de `LongTermDebtAndCapitalLeaseObligations` ;
NextEra a abandonné `Revenues` en 2013. Suivre l'ordre de priorité des concepts
renverrait dans les deux cas un chiffre périmé de plusieurs années.

Le moteur retient donc le concept le plus **frais**, la priorité ne tranchant
qu'entre concepts d'arrêtés proches (moins d'un trimestre d'écart).

### Fondamentaux : taux d'imposition

La théorie Modigliani-Miller raisonne sur le taux **marginal**. Le taux effectif
ne s'y substitue que lorsqu'il reste plausible — entre 10 % et 40 %. Un exercice
à 0 % (crédits d'impôt des énergéticiens renouvelables) ou à 60 %
(redressement) reflète un accident comptable, pas la fiscalité structurelle de
la dette ; le taux statutaire reprend alors la main.

### Fondamentaux : capitaux propres négatifs

Les sociétés qui rachètent massivement leurs actions affichent des capitaux
propres comptables négatifs. Diviser la dette par ces capitaux propres
produirait un levier de l'ordre de la dette en valeur absolue, donc des coûts
d'agence délirants et un signal de survalorisation mécanique. La
capitalisation boursière sert alors d'assiette, et le ratio est plafonné à 10.

### Capitalisation boursière

Elle est reconstruite comme `actions en circulation × dernier cours`, plutôt
que reprise d'un fournisseur : deux chiffres frais valent mieux qu'une
capitalisation publiée qui peut dater de plusieurs semaines.

---

## 5. Titres étrangers

### Facteurs régionaux

Kenneth French publie cinq jeux de facteurs : Amérique du Nord, Europe, Japon,
Asie-Pacifique hors Japon, marchés émergents. Le moteur retient celui de la
région du **siège**, pas de la place de cotation : un certificat de dépôt
européen coté à New York reste exposé au risque européen, et les facteurs
européens de Kenneth French, libellés en dollars comme lui, en sont bien la
référence.

La région se déduit de trois signaux, du plus fiable au moins fiable : le
suffixe de place du ticker, le pays déclaré à la SEC, la devise de
publication. Le dashboard affiche lequel a tranché — une région devinée sur la
seule devise se trompe sur les groupes étrangers tenant leurs comptes en
dollars, Shell en étant l'exemple.

Le jeu américain historique remonte à 1963, contre 1990 pour les jeux
internationaux : la fenêtre de régression de 60 mois reste pleine dans tous
les cas.

### Deux conversions, pour deux raisons distinctes

Les facteurs internationaux sont libellés en dollars. Un titre coté en euros
ou en yens est donc **converti en dollars avant la régression**, faute de quoi
son alpha absorberait la variation de sa devise.

L'écran Modigliani-Miller, lui, rapproche des fondamentaux d'une
capitalisation : les deux doivent être dans une **même devise**, et c'est
celle des comptes qui est retenue. ASML publie en euros et cote en dollars ;
le rapprochement direct donnerait une divergence d'environ 16 %, qui n'est que
la parité EUR/USD. La capitalisation reste affichée dans la devise de
cotation, celle du cours qu'elle accompagne.

Les taux viennent de la Banque centrale européenne (30 devises). Une paire non
couverte — le dollar de Taïwan, par exemple — neutralise le pilier plutôt que
de supposer la parité : comparer une capitalisation en dollars à des comptes
en TWD représenterait un facteur trente, silencieusement.

### Une perpétuité à taux unique sous-valorise la croissance

Le modèle actualisait le résultat d'exploitation net d'impôt en une perpétuité
croissant à 2,5 % — le même taux pour toutes les sociétés. Toute entreprise
dont le marché attend davantage ressortait donc mécaniquement sur-évaluée.

Alphabet en était l'illustration : juste valeur de 121 $ contre un cours de
345 $, soit une décote affichée de 65 %, et une « zone d'achat » à 107 $ —
69 % sous le marché, donc inexploitable. En inversant le modèle, le cours
supposait une croissance perpétuelle de 7,06 %, quand le taux retenu était de
2,5 %. Le verdict ne mesurait pas une survalorisation ; il mesurait l'écart
entre la croissance réelle de l'entreprise et une hypothèse uniforme.

La valorisation se fait désormais en **deux étages** :

```
V_U = Σ  NOPAT_t / (1 + r_U)^t   +   NOPAT_N · (1 + g∞) / (r_U − g∞) / (1 + r_U)^N
     t=1..N
```

où la croissance décroît linéairement de `g₁` — propre à la société — vers
`g∞ = 2,5 %` sur dix ans. La convergence progressive évite la marche
d'escalier d'un passage brutal d'un régime à l'autre et reflète l'érosion
observée des avantages concurrentiels.

`g₁` est estimée sur la croissance annuelle composée du **chiffre d'affaires**
des huit derniers exercices, lus dans les dépôts SEC. Le chiffre d'affaires est
préféré au résultat : ses marges fluctuent moins, donc une marge exceptionnelle
ne se confond pas avec une trajectoire de croissance. Les deux extrémités sont
lissées sur deux exercices, faute de quoi un exercice de départ déprimé ou
d'arrivée exceptionnel décalerait le taux de plusieurs points.

Elle est plafonnée à 15 % — aucune société ne croît à 20 % pendant dix ans —
mais **pas** par le taux d'actualisation. La contrainte `g < r` ne porte que
sur la perpétuité terminale, dont la valeur divergerait sinon ; sur un étage
fini, une croissance supérieure au taux d'actualisation est le cas normal d'une
société en expansion. L'y plafonner ramenait Alphabet de 16,7 % à 9,3 % et
annulait l'essentiel de la correction.

| Titre | Divergence avant | Après | Juste valeur |
|---|---|---|---|
| Alphabet | −65,1 % | −41,8 % | 121 $ → 202 $ |
| Microsoft | −53,4 % | −23,5 % | — |
| Merck | +26,9 % | +63,4 % | — |

### La croissance implicite du cours

Le modèle s'inverse : à quelle croissance de départ le cours actuel
correspond-il ? La valeur croissant strictement avec ce taux, une dichotomie
converge sûrement, là où le modèle à deux étages n'a pas d'inverse analytique.

| Titre | Croissance réalisée | Impliquée par le cours |
|---|---|---|
| Nvidia | 15,0 % (plafonnée) | 51,9 % |
| Apple | 7,4 % | 30,8 % |
| Alphabet | 15,0 % (plafonnée) | 28,9 % |
| Coca-Cola | 4,8 % | 12,3 % |
| Johnson & Johnson | 2,1 % | 0,0 % |
| Merck | 8,0 % | −2,1 % |

C'est le chiffre le plus utile du modèle. Plutôt que « sur-évaluée de 42 % »,
il dit « le marché price 29 % de croissance quand l'entreprise en a réalisé
15 ». L'écart de valorisation devient une hypothèse discutable, et non un
verdict à prendre ou à laisser.

### Capitalisation d'un certificat de dépôt

Le calcul naturel, actions en circulation × dernier cours, est faux pour un
ADR. Un certificat Toyota représente dix actions ordinaires, or SEC EDGAR
publie le nombre d'**ordinaires**. Le produit surestime la capitalisation d'un
facteur dix : Toyota ressortirait à 2 500 milliards de dollars au lieu de 250,
et l'écran le déclarerait massivement sur-évalué sans que rien ne le signale.

Le rapport ADR / action ordinaire n'est publié nulle part de façon
exploitable. La capitalisation est donc demandée à un fournisseur qui connaît
le titre coté ; la reconstitution n'intervient qu'à défaut, accompagnée d'un
avertissement. Le nombre d'actions servant à ramener la juste valeur à un prix
est lui-même déduit de la capitalisation et du cours, tous deux relatifs au
même titre.

### Deux taxonomies comptables

Les déposants américains publient en US-GAAP ; les émetteurs privés étrangers
publient le plus souvent en IFRS, avec des noms de concepts entièrement
différents — `ProfitLossFromOperatingActivities` au lieu de
`OperatingIncomeLoss`, `Borrowings` au lieu de `LongTermDebtNoncurrent`. Ne
connaître que l'US-GAAP privait le dashboard de SAP, TSMC, Shell, Unilever et
de la plupart des grandes capitalisations européennes et asiatiques cotées à
New York. Le moteur retient la taxonomie la mieux renseignée pour chaque
déposant.

### Sous-unités de cotation

Londres cote en pence et non en livres, Tel-Aviv en agorot. Le suffixe de
devise du fournisseur le signale (« GBp »), et l'ignorer diviserait la
capitalisation par cent.

---

## 6. Reconstitution du rendement total

Lorsque la source de cours ne réintègre pas les dividendes, le moteur les
reprend dans le fichier `companyfacts` de SEC EDGAR déjà téléchargé pour les
fondamentaux :

```
rendement total du mois t = (P_t + D_t) / P_{t-1} − 1
```

Correction mesurée sur le t-stat de l'alpha :

| Titre | Rendement reconstitué | *t* avant | *t* après | Écart |
|---|---|---|---|---|
| Altria | 8,1 % | −0,64 | **+0,30** | +0,94 |
| Verizon | 6,2 % | −1,59 | −0,85 | +0,74 |
| AT&T | 6,2 % | −1,15 | −0,53 | +0,62 |
| Coca-Cola | 3,0 % | −0,24 | +0,13 | +0,36 |
| Merck | 3,2 % | +0,22 | +0,54 | +0,33 |
| Apple | 0,5 % | +0,73 | +0,80 | +0,07 |

Altria change de signe : son alpha mesuré était négatif par pure omission des
dividendes.

### Le quatrième trimestre

Une société publie trois trimestres dans ses 10-Q puis l'exercice entier dans
son 10-K : le quatrième versement n'a donc pas de période de 90 jours propre.
La couverture plafonnait à 15 trimestres sur 20, soit un quart du rendement
perdu. Le résidu « annuel − somme des trois trimestres » le restitue, sous
réserve qu'il soit positif et du même ordre que les trois autres. La couverture
passe à 20 sur 20, et la correction de Verizon de +0,56 à +0,74.

### Trois garde-fous

**Divisions d'actions.** Les cours sont ajustés des divisions, les dividendes
par action déclarés à la SEC ne le sont pas : une division dans la fenêtre
décale le rapport D/P d'un facteur entier sur sa partie ancienne. Le rendement
de chaque période est donc ramené dans une bande de 0,4 à 2,5 fois sa médiane.
Un artefact de division en sort, une hausse ordinaire du dividende non.

**Couverture.** En dessous de huit trimestres dans la fenêtre, la
reconstitution est abandonnée et l'avertissement conservé — c'est le cas
d'ExxonMobil, qui ne publie que deux périodes trimestrielles, et de
Caterpillar.

**Devise.** Pour un certificat de dépôt, les dividendes sont libellés dans la
devise des comptes et le rapport au titre coté est inconnu : la reconstitution
est refusée plutôt que devinée.

### Ce que la reconstitution ne fait pas

EDGAR date un dividende par la fin de la période comptable où il est déclaré,
pas par sa date de détachement ; le décalage peut atteindre un trimestre. Sur
la moyenne de soixante mois que mesure l'alpha, c'est du second ordre, mais
cette série ne permet pas de dater un flux au mois près.

Le cours affiché et la capitalisation restent sur la base des cours : seuls la
régression et le momentum travaillent sur l'indice de rendement total, un
indice n'étant pas un prix de marché.

---

## 7. Ni juste valeur ni zone d'achat

Le dashboard n'en affiche plus, et c'est délibéré.

Le seul pilier qui estimait un niveau de prix était la valorisation. Depuis le
passage au revenu résiduel, son niveau est dominé par l'absence des
incorporels dans la base de capital comptable (§ 2.4). L'algorithme de
production a mesuré la conséquence sur le CAC 40 à 1 M€ de NAV :

| Titre | Cours d'entrée | Prix cible | Écart |
|---|---|---|---|
| Schneider | 236,05 | 51,42 | −78 % |
| Safran | 313,30 | 54,61 | −83 % |
| L'Oréal | 443,80 | 102,14 | −77 % |

Un take-profit d'achat sous son propre stop fermerait la position à perte à la
seconde où il s'exécute. L'algo a donc cessé d'émettre un prix cible que ce
modèle ne peut pas soutenir, et affiche la raison à la place — une colonne
« Sans prix cible » dans sa feuille d'ordres. Le dashboard suit : **un prix
cible fabriqué est pire que pas de prix cible**.

L'alpha et le momentum ne fixent pas de niveau non plus : ils mesurent des
RENDEMENTS sur quarante-huit et douze mois, invariants au cours du jour. Il
n'existe donc aucun cours auquel le verdict basculerait, et prétendre le
contraire reviendrait à inventer une zone d'achat. Le champ
`buy_below_reason` vaut désormais toujours `modele_sans_niveau`.

Ce qui s'affiche à la place : le **rendement sur capital contre son coût**, et
l'excédent entre les deux. C'est ce que le pilier mesure réellement.

Retrouver un niveau de prix exigerait soit de capitaliser les incorporels dans
la base de capital, soit d'ancrer le prix cible sur autre chose que la valeur
intrinsèque.


## 7bis. Une clé de cache ne décide pas de ce que le dashboard sait

Quand un correctif change la forme des données stockées, la clé de cache est
versionnée pour qu'une entrée périmée ne soit pas resservie. Mais si la
récupération échoue ensuite — quota Yahoo épuisé, EDGAR indisponible —
l'utilisateur perd un pilier que l'ancienne entrée aurait servi : c'est alors le
bump de clé, et non le marché, qui décide.

Les fondamentaux et les cours retombent donc sur la version antérieure du cache
**après** l'échec de la récupération, jamais avant. Le repli est signalé dans
les avertissements de l'analyse, et l'entrée n'est pas réécrite sous la clé
courante — cela figerait une forme obsolète.

## 7ter. Vérification croisée de la capitalisation

Trois erreurs se ressemblent de l'extérieur et se détectent par la même
mesure : une devise de cotation mal étiquetée, un certificat de dépôt dont le
ratio n'est pas 1, et un nombre d'actions portant sur une autre ligne. Toutes
déplacent le rapport entre la capitalisation publiée et le produit
actions × cours.

Au-delà d'un facteur trois, l'écart est signalé. On ne corrige pas : on ne sait
pas laquelle des deux sources a tort. Mesuré en direct sur Toyota — facteur
11,1, un ADR valant dix actions ordinaires — tandis qu'Apple et Compass Group
passent sans alerte.

Cas qui n'en est pas un, pour mémoire : Yahoo sert `CPG.L` en dollars, cours et
capitalisation compris (36,50 USD et 62,15 Md USD, soit environ 49 Md£), là où
les autres lignes londoniennes sortent en pence. Les deux chiffres sont
cohérents entre eux et le dashboard lit la devise à la même source que le
cours : il n'y a rien à corriger.

## 8. Diagnostic des sources

Le moteur enchaîne des fournisseurs de repli, ce qui le rend robuste et opaque
à la fois : l'utilisateur voit « prix : Nasdaq Data » sans savoir pourquoi
Yahoo a été écarté. Or quota atteint, ticker inconnu, réseau coupé et clé
absente produisent le même repli et appellent des réponses opposées.

`GET /api/diagnostics` interroge chaque source et rapporte son code de retour,
sa latence, le nombre de tentatives et ce qu'il faut en conclure. Le module ne
diagnostique rien de lui-même : il rend visible ce qui, sinon, se perd dans les
journaux du serveur.

Trois états, pas deux. Une clé facultative non configurée n'est pas une panne,
et l'afficher en rouge enverrait chercher un problème inexistant.

Le message d'échec d'une analyse suit le même principe. « Aucune donnée pour
MC.PA, vérifiez le ticker » envoie corriger une saisie correcte : les places
locales ne sont couvertes que par Yahoo et Financial Modeling Prep, et quand
le premier est au quota sans que le second soit configuré, le ticker n'y est
pour rien. Trois causes, trois messages : place locale sans fournisseur,
ticker qu'aucune source ne connaît, fournisseurs injoignables.

### Deux refus déterministes, pris pour des quotas

Yahoo répondait HTTP 429 à chaque requête, ce qui désigne un quota de débit.
La mesure a montré autre chose : la même requête, au même instant, passe ou
échoue selon la seule chaîne de **User-Agent**. Celle par défaut de nombreux
scripts — « Macintosh; Intel Mac OS X 10_15_7 … Chrome/124.0.0.0 » — est
refusée systématiquement ; une autre passe. Le code 429 décrivait donc un
filtrage, pas une saturation.

La conséquence était lourde : Yahoo est le seul fournisseur couvrant les
places locales et le seul à remonter au-delà de quelques années. Tout basculait
sur Nasdaq Data, limité aux cotations américaines et sans dividendes — d'où
la reconstitution décrite en section 6, qui reste utile mais n'est plus la
seule issue.

Un second refus, de même nature, touchait le jeton Yahoo : `getcrumb` renvoie
du texte brut et répondait 406 « Not Acceptable » à une session réclamant du
JSON. Sans jeton, les points d'entrée `quoteSummary` et `quote` restent
inaccessibles, et avec eux la raison sociale, le secteur et la capitalisation
des titres hors périmètre SEC.

La leçon vaut au-delà de ces deux cas : un code d'erreur HTTP nomme une
catégorie, pas une cause. Le diagnostic rapporte le code, mais c'est la mesure
comparative — faire varier un seul paramètre à la fois — qui a tranché.

### Ce que la mesure a écarté

Face au 429, la tentation était d'insister. La mesure l'a écarté avant que la
cause réelle ne soit connue : six tentatives espacées sur soixante secondes —
0, 2, 4, 8, 16 puis 30 — échouaient toutes, sur trois titres. Le nombre de
tentatives est donc resté à deux, et c'est heureux : le refus tenait au
User-Agent, et aucune patience n'en serait venue à bout.

Reste un vrai quota, lui, au-delà d'un certain volume de requêtes. Il se
traite par le cache — douze heures par défaut — et, le cas échéant, par une
clé Financial Modeling Prep.

---

## 9. Limites connues

- **Sociétés déficitaires.** Une perpétuité de flux négatifs n'a pas de sens :
  le pilier Modigliani-Miller est neutralisé lorsque l'EBIT sur douze mois est
  négatif, et son poids redistribué.
- **Valeurs de croissance.** Un modèle sans prime de croissance les sous-valorise
  structurellement. Un verdict « sur-évaluée » sur une telle valeur dit que le
  marché anticipe mieux que la perpétuité, pas nécessairement qu'il a tort.
- **Sociétés financières.** Le cadre Modigliani-Miller convient mal aux banques
  et aux assureurs, dont la dette est un intrant d'exploitation et non un choix
  de structure de capital.
- **Couverture géographique.** SEC EDGAR référence les déposants américains et
  les émetteurs privés étrangers déposant un 20-F. Une société sans lien avec
  la SEC — LVMH, Nestlé, la cotation locale de Toyota — n'a de fondamentaux
  que si une clé Financial Modeling Prep est fournie ; à défaut, le pilier
  Modigliani-Miller est neutralisé et son poids reporté sur les deux autres.
- **Dividendes.** C'est le trou de données qui compte le plus. Un cours non
  réajusté mesure un rendement en capital, inférieur au rendement total du
  montant du dividende, et le t-stat de l'alpha s'en trouve décalé :

  | Titre | Rendement | Décalage du *t* | *t* mesuré → corrigé |
  |---|---|---|---|
  | Alphabet | 0,4 % | +0,04 | 1,17 → 1,21 |
  | Johnson & Johnson | 3,0 % | +0,35 | 0,14 → 0,50 |
  | Verizon | 6,3 % | +0,67 | −1,59 → −0,93 |
  | Altria | 7,5 % | +0,81 | −0,64 → +0,16 |

  Le biais va toujours dans le même sens et croît avec le rendement : il
  pénalise systématiquement les valeurs de rendement, et peut inverser le
  signe de leur alpha. `PriceHistory.total_return` n'est donc vrai que
  lorsqu'une source réintègre démontrablement les dividendes — la série
  `adjClose` de Financial Modeling Prep, la série `adjclose` de Yahoo. Dès
  qu'un fournisseur retombe sur le cours brut, ou n'en dit rien, le drapeau
  passe à faux.

  Le moteur ne se contente alors pas d'avertir : il **reconstitue** le
  rendement total depuis les dividendes par action des comptes SEC EDGAR, que
  la même requête `companyfacts` a déjà rapportés — donc sans appel réseau
  supplémentaire. Voir la section 7.
- **Un seul titre à la fois.** Le dashboard ne reconstitue pas le classement
  cross-sectionnel de la stratégie ; il ne dit pas si un titre est plus
  attrayant qu'un autre, seulement s'il s'écarte de sa juste valeur théorique.
