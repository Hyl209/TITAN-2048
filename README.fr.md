[English](README.md) · [简体中文](README.zh-CN.md) · [日本語](README.ja.md) · [한국어](README.ko.md) · [Русский](README.ru.md) · [Español](README.es.md) · [Deutsch](README.de.md) · **Français** · [Português](README.pt-BR.md)

# TITAN-2048

**Un moteur de 2048 en Rust sans aucune dépendance, et une IA qui a appris seule à atteindre 8192.**

Pas de rand, pas de serde, pas de clap, pas de rayon. Tout le plateau tient dans un `u64`, la table de 65536 entrées est générée à la compilation, un réseau de valeur 6-tuple apprend depuis zéro, et la liste des raccourcis essayés — et ratés — est documentée.

```
1024 / 2048 / 4096 : 100% / 100% / 100%
8192               : 48.4%  (128 parties / 4 graines / ±4.4%)
16384              : 0%     <- c'est ici que l'histoire commence
```

| | |
|---|---|
| Langage | Rust 2021, **zéro dépendance tierce** |
| Moteur | Bitboard 4 bits par case + tables de lignes à la compilation |
| Recherche | expectimax, profondeur 3 avec approfondissement adaptatif, table de transposition 2^21 |
| Modèle | Réseau 6-tuple, **68 747 264** paramètres, 275 Mo |
| Entraînement | TD(0) afterstate + deep-policy, 12,4 M de parties en auto-jeu |
| Évaluation | 128 parties / 4 graines (une seule graine vous ment) |
| Dépendances | **0** |

## Pourquoi regarder

**1. Le moteur est de l'arithmétique binaire pure.** Le plateau entier dans un `u64`, 4 bits par case pour le log2 de la tuile. Les déplacements de ligne sont précalculés à la compilation : à droite, inversion des nibbles + table + inversion inverse ; haut/bas, transposition de la matrice de nibbles + déplacement latéral + transposition inverse. Un coup coûte quelques opérations binaires et quatre lectures mémoire.

**2. L'IA a appris seule.** La fonction de valeur est la somme de 29 tables :

```
V(board) = sum(25 tables 4-tuple) + sum(4 tables 6-tuple)

4-tuple : lignes / colonnes / blocs 2x2 / diagonales / formes L   65 536 entrées chacune
6-tuple : blocs 3x2                                             16 777 216 entrées chacune
```

Tout est appris par TD depuis une initialisation aléatoire : aucune règle écrite à la main du type « garder la plus grosse tuile dans un coin ».

**3. Nous avons essayé tous les raccourcis et documenté les échecs.** 13 résultats négatifs mesurés en fin de fichier. Cette section en dit plus sur les limites de l'approche que le reste du README.

## Architecture

```
                 plateau u64 (16 x 4bit)
                        |
                        v
        +-----------------------------------+
        |  ROW_LEFT[65536]  compilation      |----> nouveau plateau + score
        +-----------------------------------+
                        |
                        v
        +-----------------------------------+
        |  expectimax                       |
        |  max  <->  chance                 |   profondeur 3 (+1 si vides <= 2)
        |  TT 2^21 table directe             |
        +-----------------------------------+
                        | feuille
                        v
        +-----------------------------------+
        |  réseau 6-tuple   29 tables        |   68,7 M paramètres
        |  TD(0) afterstate  12,4 M parties  |
        +-----------------------------------+
```

## Démarrage rapide

```bash
cargo build --release

# jouer soi-même (w/a/s/d + Entrée)
./target/release/game2048 play

# regarder l'IA
./target/release/game2048 watch --net ntuple6j.bin.best --depth 3 --delay 30

# benchmark (charge faible ; sur machine libre --threads 16 --tt-bits 21)
./target/release/game2048 bench --games 32 --depth 3 --adaptive \
    --net ntuple6j.bin.best --threads 6 --tt-bits 19

# exporter une partie en HTML autonome
./target/release/game2048 replay --depth 3 --net ntuple6j.bin.best \
    --seed 2024 --out replay.html
```

> Les poids (262 Mo) ne sont pas dans le dépôt. Prenez-les dans la Release ou réentraînez avec les commandes ci-dessous.

## Entraînement

Quatre approches, de la plus naïve à celle qui marche :

| # | Méthode | Échelle | 8192 |
|---|---|---|---|
| 1 | 12 caractéristiques manuelles + CEM (stratégie d'évolution) | — | 0% |
| 2 | Réseau 4-tuple + TD | 25 tables / 11 M parties | 41% |
| 3 | Réseau 6-tuple + TD | 4 tables / 10 M parties | 44% |
| 4 | **+ deep-policy** (la recherche choisit le coup dans les positions critiques) | 6-tuple / +2,4 M parties | **48.4%** |

```bash
# entraînement 6-tuple (16 threads, pleine charge)
./target/release/game2048 learn --threads 16 --rounds 120 --games 1250 \
    --alpha 0.006 --net ntuple6j.bin.best --out ntuple6n.bin \
    --start-prob 0.35 --pool-min-tile 2048 --deep-policy
```

L'entraîneur implémente lui-même : **workers persistants + synchronisation par blocs** (275 Mo par réseau, le cloner à chaque tour n'est pas envisageable), **chemin chaud en pointeurs bruts avec réutilisation de la valeur**, **pool de curriculum profond** (plateaux avec tuile 2048+ collectés par expectimax à un pas) et **sélection de checkpoint par recherche**.

## Méthodologie d'évaluation (cette section compte plus que les chiffres)

La variance de 2048 trompe. Mêmes poids, graines différentes :

| graine | parties | atteint 8192 |
|---|---:|---:|
| seed 1 | 32 | 66% |
| seed 2 | 32 | 47% |
| seed 3 | 32 | 47% |
| seed 4 | 32 | 34% |
| **total** | **128** | **48.4% ± 4.4%** |

Sur 16 parties l'erreur est d'environ ±12 points. Tout « on a gagné 5 points » à cet échantillon est du bruit. Toutes les conclusions reposent sur **128 parties / 4 graines**.

## Le mur : 32 Go de RAM

Le 7-tuple est la seule voie restante avec du potentiel, mais il lui faut 64 Go :

- un réseau avec 7-tuple = 2,3 Go (deux tables de 1 Go) ;
- 16 threads d'entraînement × 2,3 Go ≈ 37 Go ;
- cette machine a 32 Go, donc seulement 5 threads (18 Go, ~2400 parties/s) ;
- à cette vitesse, 30 M de parties demandent 5 h et plus, et après 6,4 M de parties l'évaluation gloutonne restait bloquée à 5 000.

**Le projet est bloqué par la mémoire, pas par la méthode.**

## Épitaphe : 13 impasses mesurées

C'est la carte pour ceux qui viendront — nous sommes tombés dans chacun de ces pièges.

1. **Approfondir la recherche n'aide pas** : profondeur 4 égale profondeur 3 (44% vs 48%) pour 30 fois le coût.
2. **Plus d'entraînement n'aide pas** : pic à 2,4 M parties, ensuite -6 à -15 points (vérifié quatre fois).
3. **Le vrai expert iteration s'effondre** : les valeurs de recherche comme cible TD gonflent V via l'opérateur max ; le score glouton tombe de 60 000 à 14 000.
4. **Le réseau cible (Double-DQN) n'apporte rien.**
5. **L'ensemble n'apporte rien** : snapshots 31%, deux graines 38%.
6. **Le démarrage à chaud du 7-tuple entre en conflit** : ajouter une table de 2 Go fait chuter le score glouton de 68 000 à 40 000–54 000.
7. **Le 7-tuple depuis zéro est trop lent** : 940 000 parties, score glouton bloqué à 5 000.
8. **L'échantillonnage Monte-Carlo de chance est pire** : profondeur 4 avec 4 échantillons donne 44% et est 3 fois plus lent.
9. **L'extension 6-tuple (à chaud) entre en conflit** : +134 Mo seulement font tomber le score glouton à 31 000.
10. **L'extension 6-tuple (depuis zéro) stagne** : 6,4 M parties, score glouton 5 000–7 500.
11. **Le n-step TD ne tient pas la référence** : 48 000–51 500 contre 68 000.
12. **Le curriculum à tuiles hautes (4096+) dégrade autant.**
13. **Le protocole d'évaluation lui-même** : 16 parties ±12 points, 64 parties ±8, il en faut 128.

Un seul mécanisme derrière tout ça : **le point fixe de TD(0) sur un réseau somme-de-tables est fragile**. V est la somme de toutes les tables, donc tout changement de paramétrage, de cible ou de taux d'apprentissage l'écarte de l'équilibre. C'est pourquoi étendre le réseau ne marche que depuis zéro — et ce chemin exige 64 Go de RAM et des centaines de millions de parties.

## Feuille de route

- [x] Moteur bitboard + tables à la compilation (18 tests unitaires)
- [x] expectimax + profondeur adaptative + table de transposition
- [x] Caractéristiques linéaires + CEM (0% à 8192)
- [x] 4-tuple / 6-tuple + TD (41% -> 44%)
- [x] entraînement deep-policy (48.4%)
- [x] implémentation 7-tuple (`--n7`)
- [ ] entraînement 7-tuple depuis zéro (nécessite 64 Go / 100–200 M parties)
- [ ] 16384

## Licence

Faites-en ce que vous voulez.

---

*TITAN-2048 — un u64, 29 tables et beaucoup d'expériences ratées.*
