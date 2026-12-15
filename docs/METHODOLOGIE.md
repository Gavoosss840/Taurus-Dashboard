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

## 2. Valorisation : `taurus.fair_value`, importé et non recopié

### 2.1 Pourquoi importer

Le modèle de valorisation de l'algorithme a changé **trois fois en cinq
semaines** : valeur actuelle ajustée (APV), puis revenu résiduel (Ohlson /
Penman), puis flux de trésorerie actualisés. Chaque copie a dû être reportée
ici, et entre deux reports le tableau de bord affichait un modèle que
l'algorithme avait déjà abandonné.

L'amont a donc écrit `taurus.fair_value`, un composant **discrétionnaire**
destiné à ce tableau de bord : rien dans Taurus ne l'importe, aucune quantité
d'ordre ne le lit, et l'appeler n'écrit aucun fichier que la stratégie relira.
Voir `docs/FAIR_VALUE.md` du dépôt Trading-strategy-Taurus.

Le tableau de bord l'**appelle** plutôt que de le copier : une seule
implémentation, celle qui est mesurée en amont, et plus de décalage. Le prix de
ce choix est une **dépendance optionnelle** : sans le dépôt voisin ou la
variable `TAURUS_PATH`, le pilier indique ce qui manque et comment le fournir —
il ne fabrique pas de prix de son côté.

La passerelle (`taurus_core/fair_value_bridge.py`) cherche dans l'ordre
`TAURUS_PATH`, un dossier voisin `Trading-strategy-Taurus`, puis un paquet
`taurus` déjà installé.

### 2.2 Le taux exigé est obligatoire, et l'unité du prix a changé de sens

*Le mode.* Omettre `required_return` sélectionne **silencieusement** le mode
« taux estimé » : fourchette de 15 à 30 % par construction, et téléchargement
du panel entier d'un univers. En mode exigé la fourchette tombe vers 5 %. La
passerelle résout donc toujours un taux, et traite un `band_note` non vide
comme une **erreur de configuration**.

*L'unité du prix, et son inversion.* Jusqu'au 14 décembre 2026 le module
calculait sa juste valeur dans l'unité **principale** de la devise de
publication, alors que sa documentation demandait un prix en unité de
cotation. Signalé en amont, mesuré, et **le contrat a été inversé** (d18d96e) :
le prix se passe désormais dans l'unité de **cotation**, et les prix renvoyés
reviennent dans cette même unité.

Le tableau de bord manipule l'unité principale partout ailleurs. La passerelle
dé-normalise donc avant l'appel et renormalise après : **une seule frontière
d'unité**, chez elle. Mesuré sur Shell au moment de la bascule, avant
correction :

| prix transmis | écart renvoyé |
|---|---|
| en livres (ce qu'on envoyait encore) | **+16 073 %** |
| en pence (nouveau contrat) | **+61,7 %** |

Vérifié après correction, de bout en bout : Shell 35,09 GBP contre une juste
valeur de 63,66 GBP (63,66 – 69,15), +81,4 % ; Apple inchangée à 136,56
(127,12 – 146,66), −58,3 % ; JPMorgan refusée avec le bon motif.

C'est la deuxième fois que cette unité casse, dans les deux sens. Les tests de
la passerelle couvrent maintenant l'aller-retour explicitement.

### 2.3 Les deux modes, et la différence est tout le sujet

| | taux exigé donné | taux estimé (défaut) |
|---|---|---|
| Nature du taux | **votre décision** | estimation par titre |
| Erreur du taux | sort du calcul | reste dedans |
| Demi-largeur | **±3 à 8 %** | **±15 à 30 %** |
| Question posée | « est-ce que ça passe mon seuil ? » | « combien ça vaut ? » |

Le défaut est le mode **estimé**, et sa fourchette large est la vérité sur la
question « combien ça vaut » : un point de taux déplace la valeur de 15 à
20 %, et un point *est* l'erreur d'estimation ordinaire — la prime de risque
américaine porte un écart-type de 1,94 point sur 63 ans de données.

Pour passer en mode « taux exigé » : `TAURUS_REQUIRED_RETURN=0.09`. Le taux
suggéré par l'amont est le taux sans risque plus la prime de marché de long
terme de la région, soit **10,79 % pour les États-Unis** — mais à ce taux
**tout ressort surévalué**, de −17 % à −55 % sur AAPL, MSFT, KO, JNJ, XOM, PG
et NVDA. C'est mécanique : plus le taux exigé est haut, plus tout paraît cher.

### 2.3bis Le taux affiché est le taux EXIGÉ, pas le WACC

En mode exigé, le module pose `cost_of_equity = required_return`, puis en déduit
un coût moyen du capital qui y mêle le coût de la dette de la société. Mesuré au
même taux exigé :

| | taux exigé | WACC effectif |
|---|---|---|
| Shell (très endettée) | ~11 % | **9,04 %** |
| Microsoft (peu endettée) | ~11 % | **10,68 %** |

L'écart vient de leur dette, pas d'une décision. Afficher le WACC sous le
libellé « taux exigé » laisserait croire que le seuil change d'un titre à
l'autre. La carte montre donc le **taux exigé** ; le WACC figure dans le détail
du pilier, puisque c'est lui qui actualise effectivement.

### 2.3ter Le second avis : multiple EV/EBIT sectoriel

L'amont a ajouté un second estimateur, et a mesuré que l'argument qui plaidait
pour — une fourchette observée plutôt que postulée — **se retourne** à
l'échelle de l'indice : R² de 0,042 sur tout le S&P 500 et fourchette de
±66 %, soit huit à dix fois celle du flux actualisé.

Rien n'est codé en dur : le modèle se valide par un-contre-tous à chaque appel
et refuse s'il ne bat pas la médiane de son secteur d'au moins un dixième.
Quatre secteurs passent — collectivités (±12 % hors échantillon), immobilier
(±34 %), technologie, santé. Les services financiers sortent à ±296 % sur un
R² ajusté négatif : ni le DCF ni le multiple ne sait valoriser une banque.

Il coûte le téléchargement d'un panel de pairs, que le mode « taux exigé »
évite justement. Le tableau de bord ne le paie donc que **sur refus du flux
actualisé** (`second_opinion = "on_failure"`, le défaut), ce qui est là où il
sert : NextEra et CBRE sont refusés par le DCF et valorisés par le multiple.

`TAURUS_SECOND_OPINION=always` le demande aussi en contre-expertise, et ça a
son intérêt : sur American Tower le DCF répond 57 par action contre 190 de
cours et 214 au multiple — **un désaccord d'un facteur 3,7 dont le DCF seul ne
donne aucun signe**. Quand les deux concordent, c'est un vrai signal ; quand
ils divergent, l'écart est lui-même l'information, et le pilier le dit.

Les pairs viennent d'un univers de l'algorithme, choisi sur la région — et
seulement pour ça. Une région sans équivalent n'obtient pas de second avis :
des pairs d'un autre continent vaudraient moins que pas de second avis.

### 2.4 Les quatre limites, affichées et non masquées

1. **La valeur terminale fait 55 à 70 % de la réponse** (mesuré 43 % sur
   AAPL). Le prix est donc majoritairement une hypothèse sur la perpétuité, pas
   une mesure des dix prochaines années. `terminal_share` est affiché dans le
   détail du pilier.
2. **La croissance est plafonnée** à `min(15 %, ROIC)` : on ne croît pas
   au-delà de ce que rapporte le capital qui le finance. Quand le plafond mord,
   le module émet une note et la fourchette devient asymétrique.
3. **Les expositions SMB/HML/RMW/CMA sont omises** pour un titre isolé :
   estimer quatre bêtas sur 42 mois d'une seule action est du bruit, et le
   poolage sectoriel de la stratégie n'est pas disponible dans ce contexte. Une
   note le signale à chaque appel en mode estimé.
4. **Le bêta vient du secteur, réendetté sur la dette propre**, puis rétréci
   par Blume. Une régression sur 40 mois d'un seul titre est du bruit : mesuré
   sur le S&P 500, KO sortait à 0,12 (t = 0,60, R² = 0,01) et XOM à **−0,48**.
   `beta_source` trace la chaîne entière.

### 2.5 Un rang, pas un verdict

Mesurée sur le S&P 500, la juste valeur médiane du modèle ressort autour de
**0,58× le prix**. Soit le marché est cher sous ces hypothèses, soit le modèle
rate encore quelque chose — probablement l'immatériel passé en charges. **Ce
n'est pas tranché.**

Au taux exigé, **presque tout ressort surévalué** — de −17 % à −55 % sur AAPL,
MSFT, KO, JNJ, XOM, PG et NVDA. C'est mécanique : plus le taux exigé est haut,
plus tout paraît cher. Ce n'est **pas un signal de vente**.

La partie robuste est le **classement** entre titres : quand le taux bouge d'un
point, seuls 4 à 7 % des verdicts relatifs changent, parce que l'hypothèse de
taux est partagée et s'annule dans la comparaison. « La moins chère des sept »
tient ; « surévaluée de 40 % » veut dire « surévaluée de 40 % *si* ce taux est
le bon », et deux points de moins changent la réponse.

Un tableau de bord mono-titre n'a pas de classement, il ne peut donc pas
transformer ce niveau en verdict. Le pilier garde un score nul et son poids de
30 % est reporté sur l'alpha et le momentum ; le verdict d'ensemble repose sur
ces deux-là, et l'écart affiché est étiqueté comme un rang.

Le taux est affiché **à côté** du prix, jamais en réglage caché : « surévaluée
de 40 % » veut dire « surévaluée de 40 % *si* ce taux est le bon ».

### 2.6 Ce que le modèle refuse de valoriser

- **Les banques** : `ok: false, reason: "no EBIT"`. Un établissement financier
  n'a pas de résultat d'exploitation au sens industriel, et un flux de
  trésorerie disponible à la firme n'a pas de sens pour lui. Comme les
  foncières, il relève de l'actif net réévalué.
- **Valeur négative** : quand la dette nette dépasse la valeur actualisée de
  l'entreprise, le module renvoie le motif plutôt qu'un prix négatif.
- **« no growth estimate »** : ce motif n'est presque jamais une propriété de
  la société, c'est le symptôme du **quota de cotation épuisé**. Mesuré ici :
  le même titre a été valorisé puis refusé pour ce motif à trois appels
  d'intervalle, le temps que le quota tombe. Le tableau de bord le nomme comme
  tel et conseille de lancer `--mode orders` côté algorithme d'abord, ce qui
  remplit le cache des fondamentaux que le tableau de bord relit ensuite.
- **Un suffixe inconnu** : la devise, l'unité de cotation et la région se
  déduisent du suffixe du ticker — 39 places, cinq régions de primes
  (US 6,77 %, Europe 6,20 %, Asie-Pacifique hors Japon 6,65 %, Émergents
  6,76 %, Japon 4,82 %). Un suffixe non reconnu retombe sur le dollar et la
  région américaine, avec une note : une mauvaise devise est un mauvais prix.
  Le tableau de bord ne force plus aucun univers.
- **Le taux sans risque reste celui des bons du Trésor américain**, quelle que
  soit la région : les fichiers internationaux de Kenneth French n'en portent
  pas d'autre. Il plafonne la croissance perpétuelle, donc pour une société
  japonaise ou suisse il faudrait le taux local. Une note le signale hors
  États-Unis — vérifié sur Shell : « risk-free is the US T-bill (4.32%) ».
- **Une croissance plafonnée rend la fourchette asymétrique** et plus étroite
  **sans être plus sûre**. Mesuré sur Shell : croissance ramenée de −11,1 % à
  0,0 %, et `low` confondu avec le centre à 61,65.

### 2.7 Vérification de bout en bout, mesurée

Première vérification, en mode estimé (avant le passage au mode exigé
obligatoire) — Microsoft, à travers `analyze()` :

| | |
|---|---|
| Cours | 439,91 USD |
| Juste valeur | **315,76** (262,74 – 361,06), ±15,6 % |
| Taux | 10,52 % (coût du capital estimé) |
| Écart au juste prix | −28,2 % |
| Part venant de la perpétuité | **55,6 %** |
| Croissance retenue | 15,0 %, **plafonnée** depuis 21,9 % |
| Croissance implicite du cours | 25,5 %, soit +3,7 points |

Les quatre limites se sont manifestées d'elles-mêmes sur ce seul titre :

- la valeur terminale fait 55,6 % du prix — dans la bande documentée ;
- le plafond de croissance a mordu, avec la note qui l'accompagne :
  « growth capped from 21.9% to 15.0% (cannot exceed ROIC 28.6%, nor 15%) » ;
- l'omission des charges SMB/HML/RMW/CMA est signalée ;
- la base de capital constante est signalée comme biais prudent.

Seconde vérification, après le passage au **mode exigé** et la correction de
l'unité de prix :

| | Shell (`SHEL.L`) | Microsoft (`MSFT`) |
|---|---|---|
| Cours | 36,25 GBP | 439,91 USD |
| Juste valeur | 63,32 (63,32 – 68,75) | 309,35 (290,68 – 309,35) |
| Demi-largeur | **±4,3 %** | **±3,0 %** |
| Mode | required | required |
| Taux exigé | 11 % (suggéré) | 11 % (suggéré) |
| Écart | **+74,7 %** | **−29,7 %** |
| Région | Europe (du suffixe) | US |
| `band_note` | vide ✓ | vide ✓ |
| Part perpétuité | 42 % | 55 % |

Shell à +74,7 % confirme la correction d'unité : avec le prix en pence le même
appel renvoyait −98,4 %. Les fourchettes de 3 à 4,3 % confirment le mode exigé,
contre 7,1 % mesurés en mode estimé sur Apple. Les deux notes attendues sont
présentes sur Shell — bon du Trésor américain comme taux sans risque hors
États-Unis, et croissance plafonnée de −11,1 % à 0,0 %, ce qui rend la
fourchette asymétrique (`low` confondu avec le centre) **plus étroite sans être
plus sûre**.

JPMorgan, lors d'une exécution antérieure, a déclenché la branche « quota » :
`likely_quota: True`, après que le journal de l'amont ait annoncé
« Only 30% of names resolved and no usable earlier cache ». C'est le
comportement voulu — et une réserve à connaître : pour une banque, ce motif
peut masquer le vrai motif « pas d'EBIT », le module vérifiant la croissance
avant le résultat d'exploitation. Avec un quota disponible, une banque ressort
bien en « no EBIT ».

### 2.8 Modigliani-Miller : écran de crédit seulement

Sa valeur non endettée était déduite du cours, si bien que son écart se
réduisait à −(détresse + agence)/capitalisation, donc toujours négatif : sur le
S&P 500, « sous-évaluée » n'est jamais sortie, 0 fois sur 482. Il subsiste
comme **écran de crédit** — couverture des intérêts, perte d'exploitation chez
une société endettée, probabilité de défaut de Merton — les deux premières
lectures ne s'appliquant pas aux prêteurs, dont la charge d'intérêts est le
coût de la matière première.

Le revenu résiduel calculé dans le tableau de bord est conservé comme **seconde
lecture** : il part d'une base de capital et non de flux, et son désaccord avec
le flux actualisé est en soi une information. Il n'entre pas dans le verdict.

### 2.9 Le premier appel, et le quota

Le module construit un pool sectoriel de bêtas — prix et fondamentaux de
l'univers entier — au premier appel ; les suivants sont gratuits. La première
analyse d'une session télécharge donc le panel du S&P 500.

Conséquence pratique : si vous rééquilibrez, lancez `--mode orders` **avant**
d'ouvrir le tableau de bord. Vous et lui puisez dans le même quota de
cotation ; dans cet ordre, la feuille d'ordres sort d'abord et remplit le cache
que le tableau de bord relit ensuite sans rien retélécharger.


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

## 7. Une juste valeur, mais pas de zone d'achat

Il y a désormais un prix, et avec sa fourchette : `taurus.fair_value` le
produit depuis l'EBIT et non depuis la valeur comptable, ce qui lève la limite
qui privait le tableau de bord de tout niveau de prix.

Il n'y a toujours **pas de zone d'achat**, et c'est délibéré. Elle traduisait
le seuil du *verdict* en cours ; or le pilier de valorisation ne rend pas de
verdict (§ 2.4), et l'alpha comme le momentum mesurent des RENDEMENTS,
invariants au cours du jour. Nommer le bas de la fourchette « zone d'achat » en
ferait un déclencheur que le modèle ne soutient pas. Le champ
`buy_below_reason` vaut `fourchette_affichee`.

Ce qui s'affiche sur la carte : le cours, la **juste valeur avec sa
fourchette**, l'écart au juste prix, et le **taux qui a produit ce prix** —
quatre chiffres dont aucun ne se lit sans les trois autres.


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
