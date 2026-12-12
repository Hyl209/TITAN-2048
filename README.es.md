[English](README.md) · [简体中文](README.zh-CN.md) · [日本語](README.ja.md) · [한국어](README.ko.md) · [Русский](README.ru.md) · **Español** · [Deutsch](README.de.md) · [Français](README.fr.md) · [Português](README.pt-BR.md)

# TITAN-2048

**Un motor de 2048 en Rust sin dependencias, y una IA que aprendió sola a llegar a 8192.**

Sin rand, sin serde, sin clap, sin rayon. Todo el tablero cabe en un `u64`, la tabla de 65536 entradas se genera en tiempo de compilación, una red de valor 6-tuple aprende desde cero, y quedó registrada la cadena de atajos que probamos y fallaron.

```
1024 / 2048 / 4096 : 100% / 100% / 100%
8192               : 48.4%  (128 partidas / 4 semillas / ±4.4%)
16384              : 0%     <- aquí empieza la historia
```

| | |
|---|---|
| Lenguaje | Rust 2021, **cero dependencias de terceros** |
| Motor | Bitboard de 4 bits por celda + tablas de fila en tiempo de compilación |
| Búsqueda | expectimax, profundidad 3 con profundización adaptativa, tabla de transposición 2^21 |
| Modelo | Red 6-tuple, **68.747.264** parámetros, 275 MB |
| Entrenamiento | TD(0) afterstate + deep-policy, 12,4 M de partidas de autojuego |
| Evaluación | 128 partidas / 4 semillas (una sola semilla te miente) |
| Dependencias | **0** |

## Por qué mirarlo

**1. El motor es pura aritmética de bits.** El tablero entero en un `u64`, 4 bits por celda con el log2 de la ficha. Los movimientos de fila se precalculan en compilación: derecha es inversión de nibbles + tabla + reversión; arriba/abajo es transposición de la matriz de nibbles + movimiento lateral + transposición inversa. Un movimiento cuesta unas pocas operaciones de bits y cuatro lecturas de memoria.

**2. La IA aprendió sola.** La función de valor es la suma de 29 tablas:

```
V(board) = sum(25 tablas 4-tuple) + sum(4 tablas 6-tuple)

4-tuple : filas / columnas / bloques 2x2 / diagonales / formas L   65.536 entradas c/u
6-tuple : bloques 3x2                                             16.777.216 entradas c/u
```

Todo aprendido por TD desde inicialización aleatoria: no hay ni una sola regla escrita a mano del tipo «mantén la ficha mayor en la esquina».

**3. Probamos todos los atajos y documentamos los fallos.** 13 resultados negativos medidos al final del archivo. Esa sección dice más sobre los límites del enfoque que el resto del README.

## Arquitectura

```
                 tablero u64 (16 x 4bit)
                        |
                        v
        +-----------------------------------+
        |  ROW_LEFT[65536]  compilación      |----> tablero nuevo + puntos
        +-----------------------------------+
                        |
                        v
        +-----------------------------------+
        |  expectimax                       |
        |  max  <->  chance                 |   profundidad 3 (+1 si vacías <= 2)
        |  TT 2^21 mapeo directo             |
        +-----------------------------------+
                        | hoja
                        v
        +-----------------------------------+
        |  red 6-tuple   29 tablas           |   68,7 M parámetros
        |  TD(0) afterstate  12,4 M partidas |
        +-----------------------------------+
```

## Inicio rápido

```bash
cargo build --release

# jugar (w/a/s/d + Enter)
./target/release/game2048 play

# ver jugar a la IA
./target/release/game2048 watch --net ntuple6j.bin.best --depth 3 --delay 30

# benchmark (carga baja; en máquina libre --threads 16 --tt-bits 21)
./target/release/game2048 bench --games 32 --depth 3 --adaptive \
    --net ntuple6j.bin.best --threads 6 --tt-bits 19

# exportar una partida como HTML autocontenido
./target/release/game2048 replay --depth 3 --net ntuple6j.bin.best \
    --seed 2024 --out replay.html
```

> Los pesos (262 MB) no están en el repositorio. Descárgalos del Release o reentrena con los comandos de abajo.

## Entrenamiento

Cuatro enfoques, del ingenuo al que funciona:

| # | Método | Escala | 8192 |
|---|---|---|---|
| 1 | 12 características manuales + CEM (estrategia evolutiva) | — | 0% |
| 2 | Red 4-tuple + TD | 25 tablas / 11 M partidas | 41% |
| 3 | Red 6-tuple + TD | 4 tablas / 10 M partidas | 44% |
| 4 | **+ deep-policy** (la búsqueda elige jugada en posiciones críticas) | 6-tuple / +2,4 M partidas | **48.4%** |

```bash
# entrenamiento 6-tuple (16 hilos, carga completa)
./target/release/game2048 learn --threads 16 --rounds 120 --games 1250 \
    --alpha 0.006 --net ntuple6j.bin.best --out ntuple6n.bin \
    --start-prob 0.35 --pool-min-tile 2048 --deep-policy
```

El entrenador implementa: **workers persistentes + sincronización por bloques** (275 MB por red, clonarla cada ronda no es opción), **ruta caliente con punteros crudos y reutilización del valor**, **piscina de currículo profundo** (tableros con ficha 2048+ recolectados con expectimax de un paso) y **selección de checkpoint por búsqueda**.

## Metodología de evaluación (esta sección importa más que las cifras)

La varianza de 2048 engaña. Mismos pesos, distintas semillas:

| semilla | partidas | llegó a 8192 |
|---|---:|---:|
| seed 1 | 32 | 66% |
| seed 2 | 32 | 47% |
| seed 3 | 32 | 47% |
| seed 4 | 32 | 34% |
| **total** | **128** | **48.4% ± 4.4%** |

Con 16 partidas el error es de ±12 puntos. Cualquier «mejoramos 5 puntos» con esa muestra es ruido. Todas las conclusiones usan **128 partidas / 4 semillas**.

## Epitafio: 13 callejones sin salida medidos

Este es el mapa para quien venga después: pasamos por todos.

1. **Profundizar la búsqueda no ayuda**: profundidad 4 equivale a 3 (44% vs 48%) con 30 veces el costo.
2. **Entrenar más no ayuda**: el pico está en 2,4 M partidas; después se pierden 6–15 puntos (verificado cuatro veces).
3. **El expert iteration real colapsa**: usar valores de búsqueda como target TD infla V por el operador max; la puntuación codiciosa cae de 60.000 a 14.000.
4. **La red objetivo (Double-DQN) no aporta nada.**
5. **El ensamblado no aporta nada**: snapshots 31%, dos semillas 38%.
6. **El arranque en caliente de 7-tuple choca**: añadir una tabla de 2 GB baja la codiciosa de 68.000 a 40.000–54.000.
7. **7-tuple desde cero es demasiado lento**: 940 mil partidas y la codiciosa sigue en 5.000.
8. **El muestreo Monte-Carlo de chance es peor**: profundidad 4 con 4 muestras da 44% y es 3 veces más lento.
9. **Extender 6-tuple (arranque en caliente) choca**: solo +134 MB baja la codiciosa a 31.000.
10. **Extender 6-tuple (desde cero) se estanca**: 6,4 M partidas, codiciosa 5.000–7.500.
11. **n-step TD no sostiene la línea base**: 48.000–51.500 frente a 68.000.
12. **El currículo de fichas altas (4096+) degrada igual.**
13. **El propio protocolo de evaluación**: 16 partidas ±12 puntos, 64 partidas ±8, hacen falta 128.

Todos comparten un mecanismo: **el punto fijo de TD(0) sobre una red suma-de-tablas es frágil**. V es la suma de todas las tablas, así que cualquier cambio de parametrización, target o tasa de aprendizaje la saca del equilibrio. Por eso extender la red solo funciona desde cero, y ese camino necesita 64 GB de RAM y cientos de millones de partidas.

## El muro que encontramos: 32 GB de RAM

7-tuple es el único camino restante con potencial, pero necesita 64 GB:

- una red con 7-tuple son 2,3 GB (dos tablas de 1 GB);
- 16 hilos de entrenamiento × 2,3 GB ≈ 37 GB;
- esta máquina tiene 32 GB, así que solo se podían usar 5 hilos (18 GB, ~2400 partidas/s);
- a esa velocidad, 30 M de partidas llevan más de 5 h, y tras 6,4 M de partidas desde cero la puntuación codiciosa seguía clavada en 5.000.

**El proyecto está bloqueado por la memoria, no por el método.**

## Hoja de ruta

- [x] Motor bitboard + tablas en compilación (18 pruebas unitarias)
- [x] expectimax + profundidad adaptativa + tabla de transposición
- [x] Características lineales + CEM (0% en 8192)
- [x] 4-tuple / 6-tuple + TD (41% -> 44%)
- [x] entrenamiento deep-policy (48.4%)
- [x] implementación 7-tuple (`--n7`)
- [ ] entrenamiento 7-tuple desde cero (requiere 64 GB / 100–200 M partidas)
- [ ] 16384

## Licencia

Haz lo que quieras.

---

*TITAN-2048 — un u64, 29 tablas y muchos experimentos fallidos.*