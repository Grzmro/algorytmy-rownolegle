"""Tryb stałej liczby symulacji: czas wykonania i przyspieszenie GPU względem CPU.

Każdy silnik wykonuje wyszukiwanie z budżetem N symulacji na kilku pozycjach
(z powtórzeniami). GPU zaokrągla budżet w górę do wielokrotności B*T, dlatego
raportujemy dwa przyspieszenia:

* ``speedup_time``       = t_CPU(N) / t_GPU(N)      (czas dla tego samego budżetu),
* ``speedup_throughput`` = (sym./s GPU) / (sym./s CPU).

Wynik: ``results/<tag>/simulations.csv`` + podsumowanie na ekranie.

Przykład:
    python scripts/bench_simulations.py --sims 10000 100000 1000000 \
        --engines cpu gpu:block:256x128 gpu:shared:128x128
"""

import argparse
from collections import defaultdict

import numpy as np

from bench_common import CsvWriter, engine_fields, parse_engine, results_dir, test_positions, write_env

FIELDS = ["engine", "device", "variant", "blocks", "threads", "position", "sims_target", "repeat",
          "playouts", "elapsed", "playouts_per_s", "iterations", "nodes", "move"]

DEFAULT_ENGINES = ["cpu", "gpu:block:1x256", "gpu:block:512x1", "gpu:block:64x128",
                   "gpu:block:256x128", "gpu:shared:128x128"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engines", nargs="+", default=DEFAULT_ENGINES)
    ap.add_argument("--sims", nargs="+", type=int, default=[10_000, 100_000, 1_000_000])
    ap.add_argument("--positions", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out_dir = results_dir(args.tag)
    write_env(out_dir, {"script": "bench_simulations", "args": vars(args)})
    positions = test_positions(args.positions)
    path = out_dir / "simulations.csv"
    print(f"-> {path}")

    times = defaultdict(list)   # (engine, sims) -> [elapsed]
    rates = defaultdict(list)   # (engine, sims) -> [playouts/s]
    with CsvWriter(path, FIELDS) as csv_out:
        for spec in args.engines:
            engine = parse_engine(spec, seed=args.seed)
            engine.warmup()
            f = engine_fields(engine)
            for sims in args.sims:
                for pid, state in enumerate(positions):
                    for rep in range(args.repeats):
                        r = engine.search(state.board, state.heights, state.player, n_simulations=sims)
                        csv_out.write({**f, "position": pid, "sims_target": sims, "repeat": rep,
                                       "playouts": r.playouts, "elapsed": r.elapsed,
                                       "playouts_per_s": r.playouts_per_sec,
                                       "iterations": r.iterations, "nodes": r.nodes, "move": r.move})
                        times[(f["engine"], sims)].append(r.elapsed)
                        rates[(f["engine"], sims)].append(r.playouts_per_sec)
                print(f"{f['engine']:24s} N={sims:>10,d}  t={np.mean(times[(f['engine'], sims)]) * 1e3:9.2f} ms  "
                      f"{np.mean(rates[(f['engine'], sims)]) / 1e6:9.2f} M sym./s", flush=True)
            del engine

    engines = list(dict.fromkeys(k[0] for k in times))
    if "cpu" in engines:
        print("\nPrzyspieszenie względem CPU (czas | przepustowość):")
        print(f"{'silnik':24s}" + "".join(f"{s:>22,d}" for s in args.sims))
        for e in engines:
            if e == "cpu":
                continue
            cells = []
            for s in args.sims:
                st = np.mean(times[("cpu", s)]) / np.mean(times[(e, s)])
                sr = np.mean(rates[(e, s)]) / np.mean(rates[("cpu", s)])
                cells.append(f"{st:9.1f}x | {sr:8.1f}x")
            print(f"{e:24s}" + "".join(f"{c:>22s}" for c in cells))


if __name__ == "__main__":
    main()
