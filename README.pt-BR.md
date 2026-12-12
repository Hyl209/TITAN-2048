[English](README.md) · [简体中文](README.zh-CN.md) · [日本語](README.ja.md) · [한국어](README.ko.md) · [Русский](README.ru.md) · [Español](README.es.md) · [Deutsch](README.de.md) · [Français](README.fr.md) · **Português (BR)**

# TITAN-2048

**Um motor de 2048 em Rust sem nenhuma dependência, e uma IA que aprendeu sozinha a chegar a 8192.**

Sem rand, sem serde, sem clap, sem rayon. O tabuleiro inteiro cabe em um `u64`, a tabela de 65536 entradas é gerada em tempo de compilação, uma rede de valor 6-tuple aprende do zero, e a lista de atalhos tentados — e fracassados — está documentada.

```
1024 / 2048 / 4096 : 100% / 100% / 100%
8192               : 48.4%  (128 partidas / 4 sementes / ±4.4%)
16384              : 0%     <- é aqui que a história começa
```

| | |
|---|---|
| Linguagem | Rust 2021, **zero dependências de terceiros** |
| Motor | Bitboard de 4 bits por célula + tabelas de linha em tempo de compilação |
| Busca | expectimax, profundidade 3 com aprofundamento adaptativo, tabela de transposição 2^21 |
| Modelo | Rede 6-tuple, **68.747.264** parâmetros, 275 MB |
| Treino | TD(0) afterstate + deep-policy, 12,4 M de partidas de auto-jogo |
| Avaliação | 128 partidas / 4 sementes (uma semente só mente para você) |
| Dependências | **0** |

## Por que olhar

**1. O motor é aritmética de bits pura.** O tabuleiro inteiro em um `u64`, 4 bits por célula com o log2 da peça. Os movimentos de linha são pré-calculados na compilação: para a direita é inversão de nibbles + tabela + inversão de volta; para cima/baixo é transposição da matriz de nibbles + movimento lateral + transposição inversa. Um movimento custa algumas operações de bits e quatro leituras de memória.

**2. A IA aprendeu sozinha.** A função de valor é a soma de 29 tabelas:

```
V(board) = sum(25 tabelas 4-tuple) + sum(4 tabelas 6-tuple)

4-tuple : linhas / colunas / blocos 2x2 / diagonais / formas L   65.536 entradas cada
6-tuple : blocos 3x2                                            16.777.216 entradas cada
```

Tudo aprendido por TD a partir de inicialização aleatória: não existe uma única regra escrita à mão do tipo "mantenha a peça maior no canto".

**3. Testamos todos os atalhos e documentamos os fracassos.** 13 resultados negativos medidos no fim do arquivo. Essa seção diz mais sobre os limites da abordagem do que o resto do README.

## Arquitetura

```
                 tabuleiro u64 (16 x 4bit)
                        |
                        v
        +-----------------------------------+
        |  ROW_LEFT[65536]  compilação       |----> novo tabuleiro + pontos
        +-----------------------------------+
                        |
                        v
        +-----------------------------------+
        |  expectimax                       |
        |  max  <->  chance                 |   profundidade 3 (+1 se vazias <= 2)
        |  TT 2^21 mapeamento direto         |
        +-----------------------------------+
                        | folha
                        v
        +-----------------------------------+
        |  rede 6-tuple   29 tabelas         |   68,7 M parâmetros
        |  TD(0) afterstate  12,4 M partidas |
        +-----------------------------------+
```

## Início rápido

```bash
cargo build --release

# jogar (w/a/s/d + Enter)
./target/release/game2048 play

# ver a IA jogar
./target/release/game2048 watch --net ntuple6j.bin.best --depth 3 --delay 30

# benchmark (carga baixa; em máquina livre --threads 16 --tt-bits 21)
./target/release/game2048 bench --games 32 --depth 3 --adaptive \
    --net ntuple6j.bin.best --threads 6 --tt-bits 19

# exportar uma partida como HTML autocontido
./target/release/game2048 replay --depth 3 --net ntuple6j.bin.best \
    --seed 2024 --out replay.html
```

> Os pesos (262 MB) não estão no repositório. Baixe do Release ou retreine com os comandos abaixo.

## Treino

Quatro abordagens, da mais ingênua à que funciona:

| # | Método | Escala | 8192 |
|---|---|---|---|
| 1 | 12 características manuais + CEM (estratégia evolutiva) | — | 0% |
| 2 | Rede 4-tuple + TD | 25 tabelas / 11 M partidas | 41% |
| 3 | Rede 6-tuple + TD | 4 tabelas / 10 M partidas | 44% |
| 4 | **+ deep-policy** (a busca escolhe o movimento em posições críticas) | 6-tuple / +2,4 M partidas | **48.4%** |

```bash
# treino 6-tuple (16 threads, carga total)
./target/release/game2048 learn --threads 16 --rounds 120 --games 1250 \
    --alpha 0.006 --net ntuple6j.bin.best --out ntuple6n.bin \
    --start-prob 0.35 --pool-min-tile 2048 --deep-policy
```

O treinador implementa: **workers persistentes + sincronização em blocos** (275 MB por rede, clonar a cada rodada não é opção), **caminho quente com ponteiros crus e reuso do valor**, **pool de currículo profundo** (tabuleiros com peça 2048+ coletados por expectimax de um passo) e **seleção de checkpoint por busca**.

## Metodologia de avaliação (esta seção vale mais que os números)

A variância de 2048 engana. Mesmos pesos, sementes diferentes:

| semente | partidas | chegou a 8192 |
|---|---:|---:|
| seed 1 | 32 | 66% |
| seed 2 | 32 | 47% |
| seed 3 | 32 | 47% |
| seed 4 | 32 | 34% |
| **total** | **128** | **48.4% ± 4.4%** |

Com 16 partidas o erro é de cerca de ±12 pontos. Qualquer "ganhamos 5 pontos" nessa amostra é ruído. Todas as conclusões usam **128 partidas / 4 sementes**.

## O muro: 32 GB de RAM

O 7-tuple é o único caminho restante com potencial, mas ele precisa de 64 GB:

- uma rede com 7-tuple = 2,3 GB (duas tabelas de 1 GB);
- 16 threads de treino × 2,3 GB ≈ 37 GB;
- esta máquina tem 32 GB, então só 5 threads (18 GB, ~2400 partidas/s);
- nessa velocidade, 30 M de partidas levam 5 h ou mais, e depois de 6,4 M de partidas a avaliação gulosa continuava travada em 5 000.

**O projeto está bloqueado pela memória, não pelo método.**

## Epitáfio: 13 becos sem saída medidos

Este é o mapa para quem vier depois — passamos por todas essas armadilhas.

1. **Aprofundar a busca não ajuda**: profundidade 4 equivale a 3 (44% vs 48%) com 30 vezes o custo.
2. **Treinar mais não ajuda**: pico em 2,4 M partidas; depois perde 6–15 pontos (verificado quatro vezes).
3. **O expert iteration real colapsa**: valores de busca como alvo TD inflam V pelo operador max; a pontuação gulosa cai de 60 000 para 14 000.
4. **Rede-alvo (Double-DQN) não traz nada.**
5. **Ensemble não traz nada**: snapshots 31%, duas sementes 38%.
6. **O warm start do 7-tuple conflita**: adicionar uma tabela de 2 GB derruba a gulosa de 68 000 para 40 000–54 000.
7. **7-tuple do zero é lento demais**: 940 mil partidas e a gulosa presa em 5 000.
8. **Amostragem Monte-Carlo de chance é pior**: profundidade 4 com 4 amostras dá 44% e é 3 vezes mais lento.
9. **Extensão 6-tuple (warm start) conflita**: só +134 MB derrubam a gulosa para 31 000.
10. **Extensão 6-tuple (do zero) estagna**: 6,4 M partidas, gulosa 5 000–7 500.
11. **n-step TD não sustenta a linha de base**: 48 000–51 500 contra 68 000.
12. **Currículo de peças altas (4096+) degrada igual.**
13. **O próprio protocolo de avaliação**: 16 partidas ±12 pontos, 64 partidas ±8, são necessárias 128.

Há um único mecanismo por trás: **o ponto fixo do TD(0) numa rede soma-de-tabelas é frágil**. V é a soma de todas as tabelas, então qualquer mudança de parametrização, alvo ou taxa de aprendizado a tira do equilíbrio. Por isso estender a rede só funciona do zero — e esse caminho exige 64 GB de RAM e centenas de milhões de partidas.

## Roadmap

- [x] Motor bitboard + tabelas em compilação (18 testes unitários)
- [x] expectimax + profundidade adaptativa + tabela de transposição
- [x] Características lineares + CEM (0% em 8192)
- [x] 4-tuple / 6-tuple + TD (41% -> 44%)
- [x] treino deep-policy (48.4%)
- [x] implementação 7-tuple (`--n7`)
- [ ] treino 7-tuple do zero (precisa de 64 GB / 100–200 M partidas)
- [ ] 16384

## Licença

Faça o que quiser.

---

*TITAN-2048 — um u64, 29 tabelas e muito experimento que falhou.*
