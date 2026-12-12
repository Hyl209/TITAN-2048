**English** · [简体中文](README.zh-CN.md) · [日本語](README.ja.md) · [한국어](README.ko.md) · [Русский](README.ru.md) · [Español](README.es.md) · [Deutsch](README.de.md) · [Français](README.fr.md) · [Português](README.pt-BR.md)

# TITAN-2048

**A zero-dependency 2048 engine in Rust, and an AI that taught itself to reach 8192.**

No rand, no serde, no clap, no rayon. One `u64` holds the whole board, a 65536-entry lookup table is generated at compile time, a 6-tuple value network is learned from scratch, and a chain of evidence shows every shortcut we tried and failed.

```
1024 / 2048 / 4096 : 100% / 100% / 100%
8192               : 48.4%  (128 games / 4 seeds / ±4.4%)
16384              : 0%     <- this is where the story begins
```

| | |
|---|---|
| Language | Rust 2021, **zero third-party dependencies** |
| Engine | 4 bit per cell bitboard + compile-time row tables (one move = 4 lookups + bit ops) |
| Search | expectimax, depth 3 with adaptive deepening, 2^21 direct-mapped transposition table |
| Model | 6-tuple network, **68,747,264** parameters, 275 MB |
| Training | TD(0) afterstate + deep-policy, 12.4M self-play games |
| Evaluation | 128 games / 4 seeds (a single seed will lie to you — see below) |
| Dependencies | **0** |

## Why look at this

**1. The engine is pure bit twiddling.** The whole board fits in one `u64`, 4 bits per cell holding the log2 tile value. Row moves are precomputed at compile time: moving right is nibble-reverse + lookup + reverse, moving up/down is a nibble matrix transpose + left/right + transpose back. One move costs a handful of bit ops and four memory reads.

**2. The AI taught itself.** The value function is a sum of 29 lookup tables:

```
V(board) = sum(25 x 4-tuple tables) + sum(4 x 6-tuple tables)

4-tuple : rows / columns / 2x2 blocks / diagonals / L-shapes   65,536 entries each
6-tuple : 3x2 blocks                                          16,777,216 entries each
```

All of it learned by TD from random initialisation — there is not a single hand-written rule like "keep the largest tile in a corner" anywhere in the code.

**3. We tried every shortcut and documented the failures.** 13 measured negative results live at the bottom of this file. That section says more about the boundaries of this approach than the rest of the README.

## Architecture

```
                 u64 board (16 x 4bit)
                        |
                        v
        +-----------------------------------+
        |  ROW_LEFT[65536]  compile-time    |----> new board + score
        +-----------------------------------+
                        |
                        v
        +-----------------------------------+
        |  expectimax                       |
        |  max  <->  chance                 |   depth 3 (+1 when empties <= 2)
        |  TT 2^21 direct-mapped            |
        +-----------------------------------+
                        | leaf
                        v
        +-----------------------------------+
        |  6-tuple network   29 tables      |   68.7M params
        |  TD(0) afterstate  12.4M games    |
        +-----------------------------------+
```

## Quick start

```bash
cargo build --release

# play it yourself (w/a/s/d + Enter)
./target/release/game2048 play

# watch the AI
./target/release/game2048 watch --net ntuple6j.bin.best --depth 3 --delay 30

# benchmark (low load; use --threads 16 --tt-bits 21 on an idle machine)
./target/release/game2048 bench --games 32 --depth 3 --adaptive \
    --net ntuple6j.bin.best --threads 6 --tt-bits 19

# export a full game as a self-contained HTML replay
./target/release/game2048 replay --depth 3 --net ntuple6j.bin.best \
    --seed 2024 --out replay.html
```

> Model weights (262 MB) are not in the repo. Grab them from the Release page, or retrain with the commands below.

## Training

Four approaches, from naive to working:

| # | Method | Scale | 8192 |
|---|---|---|---|
| 1 | 12 hand-made features + CEM (evolution strategy) | — | 0% |
| 2 | 4-tuple network + TD | 25 tables / 11M games | 41% |
| 3 | 6-tuple network + TD | 4 tables / 10M games | 44% |
| 4 | **+ deep-policy** (search-guided actions on critical positions) | 6-tuple / +2.4M games | **48.4%** |

```bash
# 6-tuple training (16 threads, full load)
./target/release/game2048 learn --threads 16 --rounds 120 --games 1250 \
    --alpha 0.006 --net ntuple6j.bin.best --out ntuple6n.bin \
    --start-prob 0.35 --pool-min-tile 2048 --deep-policy
```

The trainer implements its own **persistent workers + block-wise weight sync** (275 MB per network, cloning it every round is not an option), **raw-pointer hot path with value reuse**, a **deep curriculum pool** (boards with a 2048+ tile collected by one-step expectimax), and **search-based checkpoint selection**.

## Evaluation methodology (this section matters more than the numbers)

2048 has enough variance to fool you. Same weights, different seeds:

| seed | games | reached 8192 |
|---|---:|---:|
| seed 1 | 32 | 66% |
| seed 2 | 32 | 47% |
| seed 3 | 32 | 47% |
| seed 4 | 32 | 34% |
| **merged** | **128** | **48.4% ± 4.4%** |

16 games carry roughly ±12 points of error. Any claim of "we gained 5 points" is noise at that sample size. Every result in this repo uses **128 games / 4 seeds**.

## Epitaph: 13 measured dead ends

This is the map for whoever comes next — we walked into every one of these.

1. **Deeper search does not help**: depth 4 equals depth 3 (44% vs 48%) at 30x the cost.
2. **More training does not help**: the peak is at 2.4M games; every further run loses 6-15 points (verified four times).
3. **Real expert iteration collapses**: using search values as TD targets pushes V up through the max operator; greedy score drops from 60k to 14k.
4. **Target network (Double-DQN style) does nothing.**
5. **Ensembling does nothing**: snapshot ensemble 31%, two-seed ensemble 38%.
6. **7-tuple warm start conflicts**: adding a 2 GB table drops greedy from 68,000 to 40,000-54,000.
7. **7-tuple from scratch is too slow**: 940k games and greedy is still stuck at 5,000.
8. **Monte-Carlo chance sampling is worse**: depth 4 with 4 samples scores 44% and is 3x slower.
9. **6-tuple table extension (warm start) conflicts**: only +134 MB still knocks greedy down to 31,000.
10. **6-tuple table extension (from scratch) stalls**: 6.4M games, greedy 5,000-7,500.
11. **n-step TD cannot hold the baseline**: 48,000-51,500 vs the 68,000 baseline.
12. **High-tile curriculum (4096+) degrades just the same.**
13. **The evaluation protocol itself**: 16 games ±12 points, 64 games ±8 points — you need 128.

They all share one mechanism: **the fixed point of TD(0) on a sum-of-tables network is fragile**. V is the sum of every table, so any change to the parameterisation, the target, or the learning rate pushes it off the equilibrium. That is why extending the network only works from scratch — and that path needs 64 GB of RAM and hundreds of millions of games.

## The wall we hit: 32 GB of RAM

7-tuple is the only remaining path with upside, but it needs 64 GB:

- one 7-tuple network is 2.3 GB (two 1 GB tables);
- 16 training threads x 2.3 GB is about 37 GB;
- this machine has 32 GB, so we could only run 5 threads (18 GB, ~2400 games/s);
- at that speed 30M games take 5+ hours, and even 6.4M games from scratch left the greedy score stuck at 5,000.

**The project is blocked by memory, not by method.**

## Roadmap

- [x] Bitboard engine + compile-time lookup tables (18 unit tests)
- [x] expectimax + adaptive depth + transposition table
- [x] Linear features + CEM (0% at 8192)
- [x] 4-tuple / 6-tuple + TD (41% -> 44%)
- [x] deep-policy training (48.4%)
- [x] 7-tuple implementation (`--n7`)
- [ ] 7-tuple training from scratch (needs 64 GB / 100-200M games)
- [ ] 16384

## License

Do whatever you want. Have fun.

---

*TITAN-2048 — one u64, 29 lookup tables, and a lot of failed experiments.*