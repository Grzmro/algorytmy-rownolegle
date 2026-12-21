"""Skalowalność GPU względem konfiguracji siatki (blocks x threads) w trybie czasowym.

Dla każdego wariantu i każdej pary (B, T) wykonuje wyszukiwania z ustalonym
limitem czasu na kilku pozycjach i zapisuje przepustowość (symulacje/s,
iteracje/s) oraz rozmiar drzewa. Wynik: ``results/<tag>/scaling.csv``.

Przykład:
    python scripts/bench_scaling.py --variants block shared --time 0.3
"""

import argparse
import time

from bench_common import CsvWriter, engine_fields, parse_engine, results_dir, test_positions, write_env

FIELDS = ["variant", "selection", "blocks", "threads", "total_threads", "position", "time_limit", "elapsed",
          "playouts", "playouts_per_s", "iterations", "iterations_per_s", "iters_per_block",
          "nodes", "launches", "launch_time", "move"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", nargs="+", default=["block", "shared"])
    ap.add_argument("--selections", nargs="+", default=["warp"], choices=["warp", "thread"],
                    help="tryb Selection: cały warp albo jeden wątek")
    ap.add_argument("--launch-times", nargs="+", type=float, default=[0.02],
                    help="docelowy czas jednego uruchomienia kernela w trybie czasowym [s]")
    ap.add_argument("--blocks", nargs="+", type=int, default=[1, 4, 16, 32, 64, 128, 256, 512, 1024])
    ap.add_argument("--threads", nargs="+", type=int, default=[1, 8, 32, 64, 128, 256, 512])
    ap.add_argument("--max-total-threads", type=int, default=1 << 19,
                    help="pomiń konfiguracje z B*T powyżej tej wartości")
    ap.add_argument("--time", type=float, default=0.3, help="limit czasu na wyszukiwanie [s]")
    ap.add_argument("--positions", type=int, default=3)
    ap.add_argument("--mem-budget-mb", type=int, default=1024)
    ap.add_argument("--tag", default=None, help="podkatalog w results/")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out_dir = results_dir(args.tag)
    write_env(out_dir, {"script": "bench_scaling", "args": vars(args)})
    positions = test_positions(args.positions)
    path = out_dir / "scaling.csv"
    print(f"-> {path}")

    with CsvWriter(path, FIELDS) as csv_out:
        # dla T < 8 selekcja i tak jest jednowątkowa - nie dublujemy pomiarów
        configs = [(v, sel, lt, b, t) for v in args.variants for sel in args.selections
                   for lt in args.launch_times for b in args.blocks for t in args.threads
                   if b * t <= args.max_total_threads
                   and not (sel == "thread" and t < 8 and "warp" in args.selections)]
        for variant, selection, launch_time, blocks, threads in configs:
            t0 = time.perf_counter()
            engine = parse_engine(f"gpu:{variant}:{blocks}x{threads}:{selection}", seed=args.seed,
                                  mem_budget_mb=args.mem_budget_mb)
            engine.launch_time = launch_time
            engine.warmup()
            rates = []
            for pid, state in enumerate(positions):
                r = engine.search(state.board, state.heights, state.player, time_limit=args.time)
                f = engine_fields(engine)
                csv_out.write({
                    "variant": f["variant"], "selection": f["selection"],
                    "blocks": blocks, "threads": threads, "launch_time": launch_time,
                    "total_threads": blocks * threads, "position": pid,
                    "time_limit": args.time, "elapsed": r.elapsed, "playouts": r.playouts,
                    "playouts_per_s": r.playouts_per_sec, "iterations": r.iterations,
                    "iterations_per_s": r.iterations / r.elapsed,
                    "iters_per_block": r.extra["iters_per_block"], "nodes": r.nodes,
                    "launches": r.extra["launches"], "move": r.move,
                })
                rates.append(r.playouts_per_sec)
            del engine
            print(f"{variant:6s} {f['selection']:6s} lt={launch_time:<5g} B={blocks:5d} T={threads:4d}  "
                  f"{sum(rates) / len(rates) / 1e6:9.2f} M sym./s   ({time.perf_counter() - t0:.1f} s)",
                  flush=True)


if __name__ == "__main__":
    main()
