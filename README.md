# MCTS-NC: Monte Carlo Tree Search na GPU w Pythonie (`numba.cuda`)

Implementacja MCTS dla gry Connect 4 w dwóch wersjach:

* **CPU** — referencyjna, sekwencyjna (jeden rdzeń, `numba.njit`),
* **GPU** — zrównoleglona w `numba.cuda` w dwóch wariantach:
  `block` (root + leaf parallelization) i `shared` (tree + leaf parallelization z virtual loss).

Obie wersje kompilują **ten sam kod** gry i kroków MCTS (Selection z UCB1, Expansion,
Simulation, Backpropagation), więc porównanie mierzy wyłącznie efekt zrównoleglenia.
Projekt porównuje wydajność (przyspieszenie) oraz siłę gry przy stałej liczbie symulacji
i przy stałym limicie czasu na ruch.

## Spis treści

1. [Szybki start](#szybki-start)
2. [Struktura repozytorium](#struktura-repozytorium)
3. [Jak to działa](#jak-to-działa)
4. [Benchmarki](#benchmarki)
5. [Klaster Ares (Slurm)](#klaster-ares-slurm)
6. [Wyniki na V100 (Ares)](#wyniki-na-v100-ares)
7. [Wyniki lokalne (GTX 1660 Ti)](#wyniki-lokalne-gtx-1660-ti)
8. [Realizacja planu](#realizacja-planu)

## Szybki start

Wymagania: Python ≥ 3.10, karta NVIDIA ze sterownikiem obsługującym CUDA 12
(do samego CPU i symulatora GPU — nie jest potrzebna).

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Na Linuksie: `.venv/bin/python` zamiast `.venv\Scripts\python`.

`numba-cuda[cu12]` instaluje z PyPI kompilator NVVM i biblioteki CUDA 12, więc nie trzeba
instalować CUDA Toolkit. Wersja CUDA 12 jest celowa: CUDA 13 nie obsługuje już kart Volta
(Tesla V100 na Ares).

```powershell
.venv\Scripts\python -m pytest tests -m "not slow"
```

```powershell
.venv\Scripts\python scripts\play.py --p1 gpu:shared:512x64 --p2 cpu --time 0.5
```

```powershell
.venv\Scripts\python scripts\play.py --p1 human --p2 gpu:shared:512x64 --time 1.0
```

Bez GPU kod kerneli można uruchomić w symulatorze CUDA (bardzo wolno, tylko do testów):
ustaw `NUMBA_ENABLE_CUDASIM=1` przed uruchomieniem Pythona. Test `tests/test_mcts.py::test_kernels_under_cuda_simulator`
(znacznik `slow`) robi to automatycznie.

### Opis silników w skryptach

| Opis | Znaczenie |
|---|---|
| `cpu` | sekwencyjny MCTS na jednym rdzeniu CPU |
| `gpu:block:BxT` | B bloków = B niezależnych drzew; w każdej iteracji T symulacji z liścia |
| `gpu:shared:BxT` | jedno drzewo współdzielone przez B bloków (atomics + virtual loss); T symulacji z liścia |
| `gpu:...:BxT:thread` | jak wyżej, ale Selection wykonuje jeden wątek (wersja bez optymalizacji warpem) |
| `random` | gracz losowy |

`gpu:block:1xT` to czysta *leaf parallelization*, `gpu:block:Bx1` — czysta *root parallelization*.

## Struktura repozytorium

```
mcts_nc/
  game.py       Connect 4 na płaskich tablicach int8 (fabryka prymitywów CPU/GPU) + GameState
  tree.py       płaskie drzewo MCTS i kroki Selection/Expansion/Backprop (fabryka CPU/GPU)
  mcts_cpu.py   referencyjny MCTS na CPU (numba.njit), tryby: liczba symulacji / czas
  mcts_gpu.py   kernele CUDA (warianty block i shared, selekcja warpem) + klasa MCTSGPU
  players.py    gracze (MCTS, losowy, człowiek), rozgrywka, serie meczów, przedział Wilsona
  common.py     SearchResult, wybór ruchu (najwięcej wizyt)
scripts/
  bench_scaling.py      skalowalność GPU po siatce blocks x threads (tryb czasowy)
  bench_simulations.py  stała liczba symulacji: czas i przyspieszenie względem CPU
  bench_matches.py      serie partii A vs B przy limicie czasu lub liczbie symulacji
  plot_results.py       wykresy PNG z plików CSV
  play.py               pojedyncza partia z podglądem (także człowiek vs komputer)
slurm/                  skrypty dla klastra Ares (instalacja, testy, benchmarki)
tests/                  testy poprawności (pytest)
results/                wyniki pomiarów (CSV, environment.json, plots/)
```

## Jak to działa

### Stan gry

Plansza to `int8[42]` (indeks `wiersz*7 + kolumna`, wiersz 0 na dole), wysokości kolumn
to `int8[7]`, gracz na ruchu to 1 lub 2. Po każdym ruchu sprawdzane są tylko linie przechodzące
przez nowo położony żeton (cztery kierunki). Prymitywy (`play`, `rollout`, …) są zwykłymi
funkcjami Pythona kompilowanymi przez fabrykę `build_game(jit, uniform)` raz przez
`numba.njit`, a raz przez `cuda.jit(device=True)`. Na GPU generatorem liczb losowych jest
`xoroshiro128p` (osobny stan dla każdego wątku).

### Płaskie drzewo

Drzewo to trzy tablice (20 B na węzeł): `first_child` (`int32`), `visits` i `score` (`int64`;
`score` to podwojona suma nagród: wygrana = 2, remis = 1, liczby całkowite są dokładne i dają się
dodawać atomowo). Liczniki muszą być 64-bitowe, bo wspólne drzewo na V100 przekracza
2³¹ symulacji na ruch już przy limicie ok. 1 s (zob. [błąd przepełnienia](#przepełnienie-liczników-int32)). Dzieci węzła zajmują ciągły blok, po jednym dla każdego legalnego ruchu,
w kolejności kolumn, więc ruch prowadzący do dziecka wynika z jego pozycji i nie jest zapisywany.
Stanu planszy w węzłach nie ma: Selection odtwarza go, wykonując ruchy od korzenia,
a ścieżkę zapisuje w buforze, po którym idzie Backpropagation.

Expansion tworzy naraz wszystkie dzieci liścia i schodzi do losowego z nich. Selection wybiera
dziecko według UCB1 (`c = √2`), a nieodwiedzone dzieci mają pierwszeństwo. Ruch końcowy to
dziecko korzenia z największą liczbą wizyt.

### Wariant GPU `block`: root + leaf parallelization

Każdy blok CUDA buduje własne drzewo (tablice `[blok, węzeł]` w pamięci globalnej). Jedna
iteracja bloku przebiega tak:

1. warp 0 wykonuje Selection i Expansion, a stan liścia trafia do pamięci współdzielonej;
2. każdy z T wątków wykonuje jedną symulację z tego liścia (lokalna kopia planszy);
3. wyniki są sumowane redukcją w pamięci współdzielonej;
4. warp 0 wykonuje Backpropagation (T wizyt naraz).

Po wyszukiwaniu statystyki dzieci korzeni są sumowane po wszystkich drzewach.

### Wariant GPU `shared`: tree + leaf parallelization

Wszystkie bloki pracują na jednym drzewie. Schodząc w dół, blok dodaje atomowo T wizyt do
każdego węzła ścieżki (*virtual loss*): do czasu powrotu wyników węzeł wygląda na przegrany,
więc inne bloki wybierają inne ścieżki. Rozwinięcie liścia jest rezerwowane przez
`atomic.cas(first_child, -1 → -2)`, a dzieci alokuje atomowy licznik węzłów. Blok, który
trafi na liść rozwijany właśnie przez inny blok, symuluje z niego bez czekania (żadnych
blokad wirujących). Pola struktury drzewa czytane są atomowo, bo L1 nie jest spójny między
multiprocesorami. Korzeń jest rozwijany przed startem kernela.

### Optymalizacja: Selection i Backpropagation wykonywane przez cały warp

W wersji jednowątkowej wątek 0 ocenia dzieci węzła po kolei, a każdy odczyt z pamięci
globalnej to osobne oczekiwanie. W wersji warpowej wątek `lane < 7` ocenia dziecko w kolumnie
`lane` (odczyty idą równolegle), a argmax UCB1 jest liczony przez `shfl_down_sync`. Remisy
rozstrzyga niższa kolumna, więc drzewo jest **identyczne bit w bit** z wersją jednowątkową,
co sprawdza test `test_warp_selection_matches_thread_selection`. Backpropagation: wątek
`lane` aktualizuje węzeł `path[lane]`. Na V100 daje to 1,10–1,18× więcej symulacji na sekundę
w wariancie `block` i 1,48–1,66× w `shared`, gdzie odczyty są atomowe.

### Limit czasu na ruch

Drzewo zostaje w VRAM przez całe wyszukiwanie. Host uruchamia kernel w paczkach `n_iters`
iteracji i po każdej mierzy czas (`cuda.synchronize`). Rozmiar kolejnej paczki dobiera tak,
by trwała ok. `launch_time` (domyślnie 20 ms) i nie przekroczyła pozostałego czasu. Mierzony
czas obejmuje wszystko: kopię stanu na GPU, reset drzewa, kernele i zebranie statystyk.
Kompilacja JIT odbywa się wcześniej (`warmup()`). CPU działa analogicznie, w paczkach
iteracji kompilowanej pętli. Na V100 przekroczenie limitu wynosi średnio 0,27 ms, maksymalnie kilka ms.

### Definicje pomiarowe

* **symulacja** = jeden playout (losowa rozgrywka z liścia); gdy liść jest stanem końcowym,
  wynik jest znany i nie trzeba rozgrywać, ale nadal liczy się T symulacji;
* GPU zaokrągla budżet symulacji w górę do wielokrotności `B·T`;
* **przyspieszenie** = (symulacje/s GPU) / (symulacje/s CPU) przy tym samym budżecie N
  (`bench_simulations.py` podaje też stosunek czasów);
* **siła gry** = wynik gracza A (wygrana 1, remis ½) z 95% przedziałem Wilsona; partie
  z naprzemiennym rozpoczynaniem, opcjonalnie z losowych otwarć 2-ruchowych.

## Benchmarki

Wyniki trafiają do `results/<tag>/` (`--tag`, domyślnie `$MCTS_RESULTS_TAG` albo `local`):

```powershell
.venv\Scripts\python scripts\bench_scaling.py --tag moj_pomiar --time 0.3
```

```powershell
.venv\Scripts\python scripts\bench_simulations.py --tag moj_pomiar --sims 10000 100000 1000000
```

```powershell
.venv\Scripts\python scripts\bench_matches.py --tag moj_pomiar --a gpu:shared:512x64 --b cpu --time-limits 0.1 0.5 1.0 --games 20 --openings 10
```

```powershell
.venv\Scripts\python scripts\plot_results.py --tag moj_pomiar
```

Każdy skrypt ma `--help`. Pliki CSV są dopisywane (kolejne uruchomienia z tym samym tagiem
dokładają wiersze).

## Klaster Ares (Slurm)

1. Sklonuj repozytorium na Ares i zainstaluj środowisko (węzeł logowania). Wirtualne
   środowisko trafia do `$SCRATCH/mcts-nc-venv`. Domyślny moduł to
   `python/3.12.3-gcccore-13.3.0`, bo moduł `python` bez wersji to stary Python. Inny
   moduł ustawisz przez `PY_MODULE` (lista: `module spider python`):

   ```bash
   bash slurm/setup_ares.sh
   ```

2. Wyślij zadania z konta GPU grantu (`hpc-grants` pokazuje nazwę; konta GPU mają przyrostek
   `-gpu`, dla grantu przedmiotu: `plgar2026-gpu`):

   ```bash
   sbatch -A <grant>-gpu slurm/run_tests.sbatch
   sbatch -A <grant>-gpu slurm/bench_throughput.sbatch
   sbatch -A <grant>-gpu slurm/bench_matches.sbatch
   ```

   Mecze można sparametryzować, np.
   `sbatch -A <grant>-gpu --export=ALL,GPU_A=gpu:shared:1024x32,GAMES=60 slurm/bench_matches.sbatch`.

3. Logi: `slurm/logs/`, wyniki: `results/ares_plgrid-gpu-v100_<job id>/` (CSV + `plots/`).

Skrypty zakładają partycję `plgrid-gpu-v100`, jedną kartę (`--gres=gpu:1`) i nie ładują
modułu CUDA, bo biblioteki CUDA 12 pochodzą z `numba-cuda[cu12]`, a z węzła potrzebny jest
tylko sterownik. Na innym GPU wystarczy zmienić `--partition`.

## Wyniki na V100 (Ares)

Węzeł `ag0001` partycji `plgrid-gpu-v100`: Tesla V100-SXM2-32GB (80 SM, CC 7.0), CPU Intel
Xeon Gold 6242 @ 2,80 GHz (wersja CPU używa jednego rdzenia), Python 3.12.3, numba 0.68.1.
Wyniki końcowe pochodzą z poprawionego kodu (liczniki `int64`, commit `cafdb6d`):

| katalog `results/…` | zadanie | czas | zawartość |
|---|---|---|---|
| `ares_plgrid-gpu-v100_22052606` | `bench_throughput.sbatch` | 11 min | `scaling.csv`, `simulations.csv`, wykresy |
| `ares_plgrid-gpu-v100_22052607` | `bench_matches.sbatch` | 1 h 51 min | `matches.csv`, `games.csv`, wykresy |
| `ares_plgrid-gpu-v100_22052527` | pierwszy przebieg przepustowości (`int32`) | 11 min | zgodny z powtórką |
| `ares_plgrid-gpu-v100_22052528` | pierwsze mecze (`int32`) | 1 h 52 min | **błędne** wyniki `shared`, zob. [niżej](#przepełnienie-liczników-int32) |

### Przepustowość i przyspieszenie

* **CPU (1 rdzeń):** 0,35–0,56 mln symulacji/s. Im większe N, tym wolniej, bo rośnie drzewo.
* **GPU, tryb czasowy 0,3 s** (`plots/scaling_heatmap_*.png`, siatka B·T ≤ 2¹⁹, stąd puste pole
  2048×512): maksymalnie **575 mln/s** w wariancie `block` (2048×256) i **824 mln/s**
  w wariancie `shared` (1024×512).
* **Przyspieszenie przy stałej liczbie symulacji N** (`plots/simulations_speedup.png`,
  stosunek symulacji/s; 4 pozycje × 3 powtórzenia):

  | GPU | rodzaj zrównoleglenia | N = 10⁵ | N = 10⁶ | N = 10⁷ |
  |---|---|---|---|---|
  | `block` 1×256 | leaf | 7× | 10× | 11× |
  | `block` 1024×1 | root | 29× | 36× | 33× |
  | `shared` 256×32 | tree + leaf | 135× | 266× | 298× |
  | `block` 256×128 | root + leaf | 246× | 762× | 1013× |
  | `block` 1024×128 | root + leaf | 282× | 1024× | 1492× |
  | `shared` 512×128 | tree + leaf | 275× | 1069× | 1503× |
  | `shared` 1024×256 | tree + leaf | 505× | 1226× | **1647×** |

  Stosunek czasów jest przy N ≥ 10⁶ niższy o kilka procent (np. 1553× zamiast 1647×), bo GPU
  zaokrągla budżet w górę do wielokrotności B·T. Przy N = 10⁴ czas GPU to ok. 1 ms niezależnie
  od konfiguracji (reset drzewa, uruchomienie kerneli, transfery), więc stosunek czasów wynosi
  tylko 13–24×.
* **Tempo rozbudowy drzewa** (`plots/scaling_tree_iterations.png`): pojedyncze drzewo wariantu
  `block` rośnie o 14–16 tys. iteracji/s (ok. 65 µs na iterację), a przy 2048 blokach,
  które konkurują o pamięć, już tylko 2–4 tys. Drzewo CPU rośnie o 0,35–0,56 mln iteracji/s
  (ok. 2–3 µs na iterację). Wspólne drzewo `shared` rośnie liniowo z liczbą bloków:
  dogania CPU przy ok. 25 blokach, a maksymalnie osiąga 11,3 mln iteracji/s (1024×8).
* **Selection i Backpropagation warpem** (`plots/selection_warp_speedup.png`) dają
  1,10–1,18× więcej symulacji/s w wariancie `block` (średnio 1,15×) i 1,48–1,66× w `shared`
  (średnio 1,54×).
* **Długość paczki kernela** (`plots/launch_time.png`): przy 2 ms przepustowość spada
  o 5–6% względem 20 ms, a 50 ms zmienia ją o −1% / +2%. Domyślne 20 ms zostaje.
* **Dokładność limitu czasu:** w 592 wyszukiwaniach po 0,3 s przekroczenie wyniosło średnio
  0,27 ms (95. percentyl 0,43 ms, maksimum 2,7 ms). W meczach najdłuższy ruch GPU trwał
  1030 ms przy limicie 1 s.

### Siła gry

Serie po 40 partii z 20 losowych otwarć 2-ruchowych, każde rozgrywane dwa razy ze zmianą
kolorów (`plots/matches_score_time.png`, `plots/matches_playouts_per_move.png`):

| GPU (A) vs CPU | limit | W / R / P | wynik A | 95% CI | symulacje/ruch A | symulacje/ruch CPU |
|---|---|---|---|---|---|---|
| `shared` 512×64 | 0,1 s | 29 / 6 / 5 | **0,80** | [0,65; 0,90] | 131 mln | 84 tys. |
| `shared` 512×64 | 0,5 s | 29 / 7 / 4 | **0,81** | [0,67; 0,90] | 679 mln | 378 tys. |
| `shared` 512×64 | 1,0 s | 27 / 8 / 5 | **0,78** | [0,62; 0,88] | 1,35 mld | 736 tys. |
| `shared` 2048×32 | 0,1 s | 29 / 7 / 4 | **0,81** | [0,67; 0,90] | 98 mln | 80 tys. |
| `shared` 2048×32 | 0,5 s | 27 / 10 / 3 | **0,80** | [0,65; 0,90] | 497 mln | 364 tys. |
| `shared` 2048×32 | 1,0 s | 27 / 11 / 2 | **0,81** | [0,67; 0,90] | 1,01 mld | 721 tys. |
| `block` 256×128 | 0,1 s | 7 / 6 / 27 | 0,25 | [0,14; 0,40] | 112 mln | 87 tys. |
| `block` 256×128 | 0,5 s | 9 / 11 / 20 | 0,36 | [0,23; 0,52] | 572 mln | 399 tys. |
| `block` 256×128 | 1,0 s | 10 / 10 / 20 | 0,38 | [0,24; 0,53] | 1,17 mld | 796 tys. |

Kontrola poprawności: CPU (2000 symulacji/ruch) i `shared` 512×64 (20 000 symulacji/ruch)
wygrywają z graczem losowym 20 / 20 partii.

**Wnioski:**

* **Przy tym samym czasie wspólne drzewo wygrywa z CPU** (ok. 0,8 punktu na partię),
  a niezależne drzewa przegrywają (0,25–0,38), choć oba warianty GPU wykonują 1200–1800× więcej
  symulacji niż CPU. Decyduje liczba iteracji jednego drzewa. `shared` 512×64 w 0,1 s wykonuje
  ok. 2 mln iteracji (131 mln / 64 symulacje z liścia), ok. 24× więcej niż CPU. W wariancie
  `block` 256×128 każde z drzew ma tylko ok. 3,4 tys. iteracji, 25× mniej niż CPU, a sumowanie
  statystyk korzeni tego nie rekompensuje.
* **Wynik nie zależy istotnie od limitu czasu** w zakresie 0,1–1,0 s: różnice między limitami
  mieszczą się w przedziałach ufności. Dłuższy czas pomaga obu stronom w podobnej proporcji.
* **Przy równej liczbie symulacji wersja zrównoleglona jest słabsza:** przy 100 000 symulacji
  na ruch `shared` 512×64 przegrywa z CPU 0 / 0 / 40. GPU zaokrągla budżet do 131 072 symulacji
  (4 iteracje × 512 bloków × 64 wątki), czyli drzewo ma tylko ok. 2 tys. iteracji wobec 100 tys.
  na CPU. Ruch GPU trwa przy tym 1,5 ms, a ruch CPU 181 ms. Symulacje z tego samego liścia
  (leaf parallelization) i z równoległych ścieżek (virtual loss) są mniej warte niż kolejne
  iteracje sekwencyjnego MCTS, więc zysk z GPU widać dopiero przy stałym czasie.

### Przepełnienie liczników int32

Pierwsza seria meczów na V100 (`results/ares_plgrid-gpu-v100_22052528/`) wykazała błąd:
wspólne drzewo `shared` 512×64 wygrywało z CPU 88% punktów przy 0,1 s na ruch, ale tylko 24%
przy 1,0 s. Przy 1,0 s GPU robiło średnio 1,18 mld symulacji na ruch, a liczniki `visits`
i `score` były typu `int32`. `score` przechowuje podwojoną nagrodę, więc w najczęściej
odwiedzanym dziecku korzenia przekraczał 2³¹ ≈ 2,15 mld i przekręcał się na wartości ujemne:
q najlepszego ruchu spadało do −1 i silnik wybierał złe ruchy. Wariantu `block` to nie
dotyczyło, bo każde z 256 drzew dostawało tylko ok. 4,6 mln symulacji.

Poprawka: `visits` i `score` są teraz typu `int64` (20 B na węzeł zamiast 12 B), a domyślny
budżet pamięci drzewa wzrósł z 1 do 2 GB. Test `test_counters_do_not_overflow_on_long_search`
odtwarza błąd: w pozycji, w której GPU robi ponad 10⁹ symulacji/s, stara wersja po 2,5 s
zwraca q = −1, a poprawiona q ≈ 1. Po poprawce ta sama konfiguracja przy 1,0 s uzyskuje 0,78
zamiast 0,24. Pierwszy przebieg przepustowości (`…_22052527`) nie zbliżał się do progu
przepełnienia i zgadza się z powtórką w granicach kilku procent.

## Wyniki lokalne (GTX 1660 Ti)

Pomiary na laptopie (GTX 1660 Ti, 24 SM, CC 7.5; mobilny CPU AMD Ryzen, 1 rdzeń), katalog
`results/local_gtx1660ti/` (CSV i wykresy w `plots/`). Taktowanie laptopowej karty się zmienia,
więc pojedyncze liczby wahają się między przebiegami o kilkadziesiąt procent. Miarodajne są
pomiary z V100 (sekcja wyżej).

* **Przepustowość CPU:** ok. 0,6–1,0 mln symulacji/s.
* **Przepustowość GPU:** do ok. 210 mln/s (`block`) i 270 mln/s (`shared`) w trybie czasowym
  (`plots/scaling_heatmap_*.png`).
* **Przyspieszenie przy N = 10⁶ symulacji:** 7× dla czystej leaf parallelization (1×256),
  10× dla czystej root parallelization (512×1), 110–230× dla konfiguracji mieszanych
  (`plots/simulations_speedup.png`). Przy małych N dominuje stały narzut ok. 1 ms
  (reset drzewa, uruchomienia kerneli, transfery).
* **Siła gry zależy od tempa rozbudowy drzewa, nie od liczby symulacji**
  (`plots/scaling_tree_iterations.png`). Jedna iteracja na GPU trwa ok. 50 µs, a na CPU
  ok. 1,5 µs. Każde z niezależnych drzew wariantu `block` rośnie więc 30–300× wolniej niż
  drzewo CPU. Wspólne drzewo `shared` przy B ≥ ~40 blokach rośnie szybciej niż drzewo CPU
  (do ok. 4 mln iteracji/s).
* **Przegląd konfiguracji przy 0,1 s na ruch** (12 partii każda, `results/local_screening/`):

  | GPU (A) vs CPU | wynik A | 95% CI | symulacje/ruch A | symulacje/ruch CPU |
  |---|---|---|---|---|
  | `shared` 512×64 | 0,88 | [0,60; 0,97] | 78 mln | 150 tys. |
  | `shared` 128×128 | 0,88 | [0,60; 0,97] | 73 mln | 139 tys. |
  | `shared` 1024×8 | 0,83 | [0,55; 0,95] | 12 mln | 143 tys. |
  | `shared` 256×32 | 0,71 | [0,43; 0,89] | 35 mln | 150 tys. |
  | `block` 256×128 | 0,33 | [0,14; 0,61] | 62 mln | 155 tys. |

  Wspólne drzewo wygrywa z CPU. Niezależne drzewa przegrywają, mimo ok. 400× większej
  liczby symulacji. Przy 12 partiach przedziały są szerokie, dlatego seria na Ares ma po 40 partii.
* **Seria z limitem czasu** (10 partii każda, `matches.csv`): `shared` 512×64 vs CPU 0,85 /
  0,80 / 0,70 przy 0,1 / 0,5 / 1,0 s, `block` 256×128 vs CPU 0,40 / 0,10 / 0,30. Te mecze
  rozegrano jeszcze na kodzie z licznikami `int32`. Średnio 0,68 mld symulacji na ruch przy
  1,0 s to poniżej progu przepełnienia, ale pojedyncze ruchy w końcówkach mogły go przekroczyć,
  więc wynik `shared` przy 1,0 s jest niepewny. Wiążące są wyniki z V100.
* **Równa liczba symulacji (3000 na ruch, 40 partii):** GPU 1×1 gra z CPU na równi
  (`block` 0,41 [0,27; 0,57], `shared` 0,51 [0,36; 0,66]; oba przedziały obejmują 0,5),
  co potwierdza poprawność implementacji GPU.

## Realizacja planu

**Etap 1: fundamenty i wersja CPU**
- [x] struktura projektu w plikach `.py`, środowisko `numba-cuda` + `numpy`
- [x] Connect 4 na płaskich tablicach NumPy (typy proste)
- [x] MCTS CPU: UCB1, Expansion, Simulation, Backpropagation; tryb iteracji i `time_limit_sec`
- [x] testy: wzorcowa detekcja wygranej (2000 losowych partii), taktyka, MCTS vs gracz losowy, przepustowość

**Etap 2: GPU**
- [x] logika gry jako funkcje `@cuda.jit(device=True)` (ten sam kod co CPU, test zgodności)
- [x] drzewo jako płaskie tablice w pamięci globalnej GPU
- [x] leaf + root parallelization (`block`), `xoroshiro128p`, agregacja drzew
- [x] tree parallelization z `cuda.atomic` i virtual loss (`shared`)
- [x] limit czasu: kernele w paczkach, drzewo w VRAM, JIT warm-up przed pomiarem
- [x] testy GPU: taktyka, rachunek wizyt, limit czasu, vs gracz losowy, vs CPU, symulator

**Etap 3: optymalizacja i benchmarki**
- [x] dobór siatki (`bench_scaling.py`), długość paczki w trybie czasowym (`--launch-times`)
- [x] Selection i Backpropagation wykonywane warpem (mniej czekania na pamięć, identyczne drzewa)
- [x] skrypty Slurm dla Ares (V100) i wykresy
- [x] pełne serie na Ares (V100), wyniki i wnioski w sekcji [Wyniki na V100](#wyniki-na-v100-ares)
