"""Serie partii A vs B przy stałym limicie czasu na ruch (lub stałej liczbie symulacji).

Dla każdego budżetu rozgrywa ``--games`` partii z naprzemiennym rozpoczynaniem
i zapisuje wynik (win-rate z 95% przedziałem Wilsona) oraz średnią liczbę
symulacji i czas na ruch każdego gracza.

Wyniki: ``results/<tag>/matches.csv`` (podsumowanie) i ``games.csv`` (partie).

Przykłady:
    python scripts/bench_matches.py --a gpu:shared:512x64 --b cpu --time-limits 0.1 0.5 1.0 --games 20
    python scripts/bench_matches.py --a gpu:shared:512x64 --b cpu --sims 100000 --games 20
    python scripts/bench_matches.py --a cpu --b random --sims 2000 --games 20
"""

import argparse
import itertools
import random
import time

import numpy as np

from bench_common import CsvWriter, parse_engine, results_dir, write_env
from mcts_nc.players import MCTSPlayer, RandomPlayer, play_match

MATCH_FIELDS = ["budget_type", "budget", "player_a", "player_b", "games", "wins_a", "draws", "wins_b",
                "score_a", "ci_low", "ci_high", "a_playouts_per_move", "b_playouts_per_move",
                "a_ms_per_move", "b_ms_per_move", "a_max_ms", "b_max_ms", "wall_s"]
GAME_FIELDS = ["budget_type", "budget", "player_a", "player_b", "game", "a_first", "outcome",
               "n_moves", "moves"]


def make_player(spec, budget_type, budget, seed):
    if spec == "random":
        return RandomPlayer(seed=seed)
    engine = parse_engine(spec, seed=seed)
    engine.warmup()
    kwargs = {"time_limit": budget} if budget_type == "time" else {"n_simulations": int(budget)}
    return MCTSPlayer(engine, name=engine.label, **kwargs)


def per_move(player):
    hist = getattr(player, "history", None)
    if not hist:
        return float("nan"), float("nan"), float("nan")
    return (float(np.mean([r.playouts for r in hist])),
            float(np.mean([r.elapsed for r in hist]) * 1e3),
            float(np.max([r.elapsed for r in hist]) * 1e3))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", default="gpu:shared:512x64", help="gracz A (cpu, gpu:..., random)")
    ap.add_argument("--b", default="cpu", help="gracz B")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--time-limits", nargs="+", type=float, help="limity czasu na ruch [s]")
    group.add_argument("--sims", nargs="+", type=int, help="liczby symulacji na ruch")
    ap.add_argument("--games", type=int, default=20, help="partii na budżet (parzyście: zamiana stron)")
    ap.add_argument("--openings", type=int, default=0,
                    help="liczba losowych otwarć 2-ruchowych (każde grane z obu stron); 0 = pusta plansza")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.sims:
        budgets = [("sims", s) for s in args.sims]
    else:
        budgets = [("time", t) for t in (args.time_limits or [0.1, 0.5, 1.0])]

    openings = None
    if args.openings > 0:
        all_openings = [list(p) for p in itertools.product(range(7), repeat=2)]
        openings = random.Random(args.seed).sample(all_openings, min(args.openings, len(all_openings)))

    out_dir = results_dir(args.tag)
    write_env(out_dir, {"script": "bench_matches", "args": vars(args)})
    print(f"-> {out_dir / 'matches.csv'}")

    with CsvWriter(out_dir / "matches.csv", MATCH_FIELDS) as m_out, \
            CsvWriter(out_dir / "games.csv", GAME_FIELDS) as g_out:
        for budget_type, budget in budgets:
            pa = make_player(args.a, budget_type, budget, seed=args.seed + 1)
            pb = make_player(args.b, budget_type, budget, seed=args.seed + 2)
            if pa.name == pb.name:
                pa.name, pb.name = pa.name + "_A", pb.name + "_B"
            t0 = time.perf_counter()

            def progress(g, stats):
                print(f"  [{budget_type}={budget}] partia {g + 1}/{args.games}: {stats}", flush=True)

            stats = play_match(pa, pb, args.games, openings=openings, callback=progress)
            wall = time.perf_counter() - t0
            a_po, a_ms, a_max = per_move(pa)
            b_po, b_ms, b_max = per_move(pb)
            lo, hi = stats.wilson()
            m_out.write({"budget_type": budget_type, "budget": budget, "player_a": pa.name,
                         "player_b": pb.name, "games": stats.n, "wins_a": stats.wins_a,
                         "draws": stats.draws, "wins_b": stats.wins_b, "score_a": stats.score_a,
                         "ci_low": lo, "ci_high": hi, "a_playouts_per_move": a_po,
                         "b_playouts_per_move": b_po, "a_ms_per_move": a_ms, "b_ms_per_move": b_ms,
                         "a_max_ms": a_max, "b_max_ms": b_max, "wall_s": wall})
            for game in stats.games:
                g_out.write({"budget_type": budget_type, "budget": budget, "player_a": pa.name,
                             "player_b": pb.name, "n_moves": len(game["moves"]), **game})
            print(f"{budget_type}={budget}: {stats}")
            print(f"    A: {a_po:,.0f} sym./ruch, {a_ms:.1f} ms/ruch (max {a_max:.1f})   "
                  f"B: {b_po:,.0f} sym./ruch, {b_ms:.1f} ms/ruch (max {b_max:.1f})", flush=True)


if __name__ == "__main__":
    main()
