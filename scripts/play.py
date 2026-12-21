"""Pojedyncza partia z podglądem planszy (także człowiek vs komputer).

Przykłady:
    python scripts/play.py --p1 gpu:shared:512x64 --p2 cpu --time 0.5
    python scripts/play.py --p1 human --p2 gpu:shared:512x64 --time 1.0
    python scripts/play.py --p1 cpu --p2 random --sims 5000
"""

import argparse

from bench_common import parse_engine
from mcts_nc.players import HumanPlayer, MCTSPlayer, RandomPlayer, play_game


def make(spec, args, seed):
    if spec == "random":
        return RandomPlayer(seed=seed)
    if spec == "human":
        return HumanPlayer()
    engine = parse_engine(spec, seed=seed)
    engine.warmup()
    if args.sims:
        return MCTSPlayer(engine, n_simulations=args.sims)
    return MCTSPlayer(engine, time_limit=args.time)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--p1", default="gpu:shared:512x64", help="gracz X: cpu, gpu:..., random, human")
    ap.add_argument("--p2", default="cpu", help="gracz O")
    ap.add_argument("--time", type=float, default=0.5, help="limit czasu na ruch [s]")
    ap.add_argument("--sims", type=int, default=None, help="zamiast czasu: liczba symulacji na ruch")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    p1 = make(args.p1, args, args.seed + 1)
    p2 = make(args.p2, args, args.seed + 2)
    final = play_game(p1, p2, verbose=True)
    if final.winner == 0:
        print("Remis.")
    else:
        print(f"Wygrywa {'X' if final.winner == 1 else 'O'} ({(p1 if final.winner == 1 else p2).name}).")
    print("Ruchy:", "".join(map(str, final.history)))


if __name__ == "__main__":
    main()
