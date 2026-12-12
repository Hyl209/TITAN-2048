[English](README.md) · [简体中文](README.zh-CN.md) · [日本語](README.ja.md) · [한국어](README.ko.md) · [Русский](README.ru.md) · [Español](README.es.md) · **Deutsch** · [Français](README.fr.md) · [Português](README.pt-BR.md)

# TITAN-2048

**Eine 2048-Engine in Rust ohne jede Abhängigkeit — und eine KI, die sich selbst bis 8192 beigebracht hat.**

Kein rand, kein serde, kein clap, kein rayon. Das ganze Brett passt in ein `u64`, die 65536-Einträge-Tabelle entsteht zur Compile-Zeit, ein 6-tuple-Wertnetz lernt von Null, und die Kette der probierten und gescheiterten Abkürzungen ist dokumentiert.

```
1024 / 2048 / 4096 : 100% / 100% / 100%
8192               : 48.4%  (128 Spiele / 4 Seeds / ±4.4%)
16384              : 0%     <- hier beginnt die Geschichte
```

| | |
|---|---|
| Sprache | Rust 2021, **null Fremdabhängigkeiten** |
| Engine | 4 Bit pro Zelle Bitboard + Compile-Zeit-Zeilentabellen |
| Suche | expectimax, Tiefe 3 mit adaptiver Vertiefung, 2^21 direkt abgebildete Transpositionstabelle |
| Modell | 6-tuple-Netz, **68.747.264** Parameter, 275 MB |
| Training | TD(0) afterstate + deep-policy, 12,4 Mio. Selbstspiel-Partien |
| Bewertung | 128 Spiele / 4 Seeds (ein einzelner Seed belügt dich) |
| Abhängigkeiten | **0** |

## Warum ansehen

**1. Die Engine ist reine Bit-Arithmetik.** Das Brett liegt in einem `u64`, 4 Bit pro Zelle für den log2-Wert. Zeilenzüge werden zur Compile-Zeit tabelliert: rechts = Nibble-Umkehr + Lookup + Rückumkehr, hoch/runter = Nibble-Matrix transponieren + seitwärts + zurück. Ein Zug kostet ein paar Bit-Operationen und vier Speicherzugriffe.

**2. Die KI hat es sich selbst beigebracht.** Die Wertfunktion ist die Summe von 29 Tabellen:

```
V(board) = sum(25 4-tuple-Tabellen) + sum(4 6-tuple-Tabellen)

4-tuple : Zeilen / Spalten / 2x2-Blöcke / Diagonalen / L-Formen   je 65.536 Einträge
6-tuple : 3x2-Blöcke                                            je 16.777.216 Einträge
```

Alles per TD aus zufälliger Initialisierung gelernt — im Code steht keine einzige handgeschriebene Regel wie „größte Kachel in die Ecke".

**3. Wir haben jede Abkürzung probiert und die Fehlschläge dokumentiert.** 13 gemessene Negativergebnisse stehen am Ende. Dieser Abschnitt sagt mehr über die Grenzen des Ansatzes als der Rest des README.

## Architektur

```
                 u64-Brett (16 x 4bit)
                        |
                        v
        +-----------------------------------+
        |  ROW_LEFT[65536]  Compile-Zeit     |----> neues Brett + Punkte
        +-----------------------------------+
                        |
                        v
        +-----------------------------------+
        |  expectimax                       |
        |  max  <->  chance                 |   Tiefe 3 (+1 wenn leer <= 2)
        |  TT 2^21 direkt abgebildet         |
        +-----------------------------------+
                        | Blatt
                        v
        +-----------------------------------+
        |  6-tuple-Netz   29 Tabellen        |   68,7 Mio. Parameter
        |  TD(0) afterstate  12,4 Mio. Spiele|
        +-----------------------------------+
```

## Schnellstart

```bash
cargo build --release

# selbst spielen (w/a/s/d + Enter)
./target/release/game2048 play

# der KI zusehen
./target/release/game2048 watch --net ntuple6j.bin.best --depth 3 --delay 30

# Benchmark (geringe Last; auf freier Maschine --threads 16 --tt-bits 21)
./target/release/game2048 bench --games 32 --depth 3 --adaptive \
    --net ntuple6j.bin.best --threads 6 --tt-bits 19

# eine Partie als eigenständiges HTML-Replay exportieren
./target/release/game2048 replay --depth 3 --net ntuple6j.bin.best \
    --seed 2024 --out replay.html
```

> Die Gewichte (262 MB) liegen nicht im Repo. Lade sie aus dem Release oder trainiere mit den Befehlen unten neu.

## Training

Vier Ansätze, vom naiven bis zum funktionierenden:

| # | Methode | Umfang | 8192 |
|---|---|---|---|
| 1 | 12 handgebaute Merkmale + CEM (Evolutionsstrategie) | — | 0% |
| 2 | 4-tuple-Netz + TD | 25 Tabellen / 11 Mio. Spiele | 41% |
| 3 | 6-tuple-Netz + TD | 4 Tabellen / 10 Mio. Spiele | 44% |
| 4 | **+ deep-policy** (Suche wählt den Zug in kritischen Stellungen) | 6-tuple / +2,4 Mio. Spiele | **48.4%** |

```bash
# 6-tuple-Training (16 Threads, Volllast)
./target/release/game2048 learn --threads 16 --rounds 120 --games 1250 \
    --alpha 0.006 --net ntuple6j.bin.best --out ntuple6n.bin \
    --start-prob 0.35 --pool-min-tile 2048 --deep-policy
```

Der Trainer implementiert selbst: **persistente Worker + blockweise Gewichtssynchronisation** (275 MB pro Netz, jede Runde klonen ist keine Option), **Hot-Path mit Rohzeigern und Wert-Wiederverwendung**, **tiefer Curriculum-Pool** (Bretter mit 2048+ Kachel, gesammelt per Ein-Schritt-expectimax) und **Checkpoint-Auswahl per Suche**.

## Bewertungsmethodik (dieser Abschnitt zählt mehr als die Zahlen)

Die Varianz von 2048 täuscht. Gleiche Gewichte, verschiedene Seeds:

| Seed | Spiele | 8192 erreicht |
|---|---:|---:|
| seed 1 | 32 | 66% |
| seed 2 | 32 | 47% |
| seed 3 | 32 | 47% |
| seed 4 | 32 | 34% |
| **gesamt** | **128** | **48.4% ± 4.4%** |

Bei 16 Spielen liegt der Fehler bei ±12 Punkten. Jedes „wir haben 5 Punkte zugelegt" ist bei dieser Stichprobe Rauschen. Alle Schlussfolgerungen hier beruhen auf **128 Spielen / 4 Seeds**.

## Epitaph: 13 gemessene Sackgassen

Das ist die Karte für alle, die danach kommen — wir sind in jede dieser Fallen getreten.

1. **Tiefere Suche hilft nicht**: Tiefe 4 entspricht Tiefe 3 (44% vs 48%) bei 30-fachem Aufwand.
2. **Mehr Training hilft nicht**: Peak bei 2,4 Mio. Spielen, danach minus 6–15 Punkte (viermal verifiziert).
3. **Echtes expert iteration kollabiert**: Suchwerte als TD-Target treiben V über den max-Operator hoch, der gierige Score fällt von 60.000 auf 14.000.
4. **Target-Netz (Double-DQN) bringt nichts.**
5. **Ensembling bringt nichts**: Snapshots 31%, zwei Seeds 38%.
6. **7-tuple-Warmstart kollidiert**: eine 2-GB-Tabelle senkt den gierigen Score von 68.000 auf 40.000–54.000.
7. **7-tuple von Null ist zu langsam**: 940.000 Spiele, gieriger Score hängt bei 5.000.
8. **Monte-Carlo-chance-Sampling ist schlechter**: Tiefe 4 mit 4 Samples ergibt 44% und ist dreimal langsamer.
9. **6-tuple-Erweiterung (Warmstart) kollidiert**: schon +134 MB drücken den gierigen Score auf 31.000.
10. **6-tuple-Erweiterung (von Null) stagniert**: 6,4 Mio. Spiele, gieriger Score 5.000–7.500.
11. **n-step TD hält die Baseline nicht**: 48.000–51.500 gegen 68.000.
12. **Curriculum mit hohen Kacheln (4096+) degradiert genauso.**
13. **Das Bewertungsprotokoll selbst**: 16 Spiele ±12 Punkte, 64 Spiele ±8, nötig sind 128.

Dahinter steckt ein Mechanismus: **der Fixpunkt von TD(0) auf einem Summen-Tabellennetz ist fragil**. V ist die Summe aller Tabellen, also bringt jede Änderung an Parametrisierung, Target oder Lernrate sie aus dem Gleichgewicht. Deshalb funktioniert Erweiterung nur von Null — und dieser Weg braucht 64 GB RAM und hunderte Millionen Spiele.

## Die Wand: 32 GB RAM

7-tuple ist der einzige verbleibende Weg mit Potenzial, braucht aber 64 GB:

- ein Netz mit 7-tuple belegt 2,3 GB (zwei Tabellen à 1 GB);
- 16 Trainingsthreads × 2,3 GB ≈ 37 GB;
- diese Maschine hat 32 GB, also liefen nur 5 Threads (18 GB, ~2400 Spiele/s);
- bei diesem Tempo dauern 30 Mio. Spiele über 5 Stunden, und selbst nach 6,4 Mio. Spielen von Null hing der gierige Score bei 5.000.

**Blockiert wird das Projekt durch den Speicher, nicht durch die Methode.**

## Roadmap

- [x] Bitboard-Engine + Compile-Zeit-Tabellen (18 Unit-Tests)
- [x] expectimax + adaptive Tiefe + Transpositionstabelle
- [x] Lineare Merkmale + CEM (0% bei 8192)
- [x] 4-tuple / 6-tuple + TD (41% -> 44%)
- [x] deep-policy-Training (48.4%)
- [x] 7-tuple-Implementierung (`--n7`)
- [ ] 7-tuple-Training von Null (braucht 64 GB / 100–200 Mio. Spiele)
- [ ] 16384

## Lizenz

Mach damit, was du willst.

---

*TITAN-2048 — ein u64, 29 Tabellen und viele gescheiterte Experimente.*