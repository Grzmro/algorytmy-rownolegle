"""Wykresy z wyników benchmarków (PNG do raportu).

Czyta pliki CSV z ``results/<tag>/`` (scaling.csv, simulations.csv,
matches.csv) i zapisuje wykresy do ``results/<tag>/plots/``. Brakujące pliki
są pomijane.

Przykład:
    python scripts/plot_results.py --tag ares
"""

import argparse
import csv
import math
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from bench_common import RESULTS  # noqa: E402

# Paleta kategoryczna (stała kolejność slotów) i rampa sekwencyjna (niebieska).
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUE_RAMP = ["#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be",
             "#1757ac", "#0f4a96", "#0e3d7e"]
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK_2,
    "axes.titlecolor": INK,
    "axes.titlesize": 11,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "legend.labelcolor": INK,
    "lines.linewidth": 2.0,
    "lines.markersize": 6,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
})


def read_csv(path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def pretty(label):
    """gpu_block_b256_t128 -> GPU block 256x128."""
    if label.startswith("gpu_"):
        parts = label.split("_")
        variant = parts[1]
        b = parts[2][1:]
        t = parts[3][1:]
        extra = " (wątek 0)" if label.endswith("_seq") else ""
        return f"GPU {variant} {b}x{t}{extra}"
    if label == "cpu":
        return "CPU (1 rdzeń)"
    return label


def ramp(n):
    """``n`` kroków rampy porządkowej (od jasnego do ciemnego)."""
    if n == 1:
        return [BLUE_RAMP[5]]
    idx = np.linspace(0, len(BLUE_RAMP) - 1, n).round().astype(int)
    return [BLUE_RAMP[i] for i in idx]


class EntityColors:
    """Kolor zależy od silnika (nie od pozycji na wykresie) - wspólny dla wszystkich wykresów."""

    def __init__(self, labels):
        def key(label):
            if label == "cpu":
                return (0, "", 0, 0)
            if label.startswith("gpu_"):
                p = label.split("_")
                return (1, p[1], int(p[2][1:]), int(p[3][1:]))
            return (2, label, 0, 0)

        # CPU ma stały slot 3 (turkus); silniki GPU dostają kolejne wolne sloty
        # gracz losowy jest tylko przeciwnikiem (nigdy nie jest rysowany jako seria)
        ordered = [lab for lab in sorted(set(labels), key=key) if lab not in ("cpu", "random")]
        free = [c for i, c in enumerate(SLOTS) if i != 2]
        self.map = {lab: free[i % len(free)] for i, lab in enumerate(ordered)}
        self.map["cpu"] = SLOTS[2]

    def __call__(self, label):
        return self.map.get(label, INK_2)


def log2_ticks(ax, values):
    values = sorted(set(int(v) for v in values))
    ax.set_xscale("log", base=2)
    ax.set_xticks(values)
    # 1024 -> "1k", 2048 -> "2k": pełne liczby zlewały się na osi logarytmicznej
    ax.set_xticklabels([f"{v // 1024}k" if v >= 1024 and v % 1024 == 0 else str(v) for v in values])
    ax.minorticks_off()


def save(fig, out_dir, name):
    path = out_dir / name
    fig.savefig(path)
    plt.close(fig)
    print("  ", path)


# --------------------------------------------------------------------------

def plot_scaling(rows, out_dir, cpu_rate=None, cpu_color=INK_2):
    """``cpu_rate`` - iteracje/s sekwencyjnego CPU (linia odniesienia), jeśli zmierzono."""
    if not rows:
        return
    plot_launch_time(rows, out_dir)
    # wykresy główne: tylko najczęstsza długość paczki (eksperyment --launch-times osobno)
    lts = [num(r.get("launch_time", 0.02)) for r in rows]
    main_lt = max(set(lts), key=lts.count)
    rows = [r for r, lt in zip(rows, lts) if lt == main_lt]
    agg = defaultdict(list)  # (variant, selection, B, T) -> [(playouts/s, tree iters/s)]
    for r in rows:
        key = (r["variant"], r.get("selection", "warp"), int(r["blocks"]), int(r["threads"]))
        elapsed = num(r["elapsed"])
        tree_iters = num(r["iters_per_block"]) if r["variant"] == "block" else num(r["iterations"])
        agg[key].append((num(r["playouts_per_s"]), tree_iters / elapsed))
    mean = {k: tuple(np.mean(v, axis=0)) for k, v in agg.items()}
    variants = sorted({k[0] for k in mean})
    main_sel = "warp" if any(k[1] == "warp" for k in mean) else "thread"

    def is_main(k):
        # dla T < 8 selekcja jest zawsze jednowątkowa - te punkty należą do serii głównej
        return k[1] == main_sel or k[3] < 8

    # 1) przepustowość vs liczba bloków, linia na każde T
    fig, axes = plt.subplots(1, len(variants), figsize=(6.2 * len(variants), 4.2), squeeze=False)
    for ax, variant in zip(axes[0], variants):
        keys = [k for k in mean if k[0] == variant and is_main(k)]
        threads = sorted({k[3] for k in keys})
        for color, t in zip(ramp(len(threads)), threads):
            pts = sorted((k[2], mean[k][0]) for k in keys if k[3] == t)
            xs, ys = zip(*pts)
            ax.plot(xs, np.array(ys) / 1e6, marker="o", color=color, label=f"T = {t}")
        log2_ticks(ax, [k[2] for k in keys])
        ax.set_yscale("log")
        ax.set_xlabel("liczba bloków B")
        ax.set_ylabel("mln symulacji / s")
        name = "root + leaf (osobne drzewa)" if variant == "block" else "tree + leaf (wspólne drzewo)"
        ax.set_title(f"Przepustowość GPU: {name}")
        ax.legend(title="wątki w bloku", fontsize=8, title_fontsize=8, loc="lower right")
    save(fig, out_dir, "scaling_throughput.png")

    # 2) mapy cieplne B x T
    for variant in variants:
        keys = [k for k in mean if k[0] == variant and is_main(k)]
        bs = sorted({k[2] for k in keys})
        ts = sorted({k[3] for k in keys})
        grid = np.full((len(ts), len(bs)), np.nan)
        for k in keys:
            grid[ts.index(k[3]), bs.index(k[2])] = mean[k][0] / 1e6
        fig, ax = plt.subplots(figsize=(1.0 + 0.8 * len(bs), 1.0 + 0.55 * len(ts)))
        from matplotlib.colors import LinearSegmentedColormap, LogNorm
        cmap = LinearSegmentedColormap.from_list("blue", ["#cce3fd"] + BLUE_RAMP)
        im = ax.imshow(grid, cmap=cmap, norm=LogNorm(vmin=np.nanmin(grid), vmax=np.nanmax(grid)),
                       aspect="auto", origin="lower")
        for i in range(len(ts)):
            for j in range(len(bs)):
                if not math.isnan(grid[i, j]):
                    v = grid[i, j]
                    dark = im.norm(v) > 0.3
                    txt = f"{v:.0f}" if v >= 10 else (f"{v:.1f}" if v >= 1 else f"{v:.2f}")
                    ax.text(j, i, txt, ha="center", va="center",
                            fontsize=8, color="#ffffff" if dark else INK)
        ax.set_xticks(range(len(bs)), [str(b) for b in bs])
        ax.set_yticks(range(len(ts)), [str(t) for t in ts])
        ax.grid(False)
        ax.set_xlabel("liczba bloków B")
        ax.set_ylabel("wątki w bloku T")
        ax.set_title(f"mln symulacji / s - wariant {variant}")
        fig.colorbar(im, ax=ax, shrink=0.85).outline.set_visible(False)
        save(fig, out_dir, f"scaling_heatmap_{variant}.png")

    # 3) tempo rozbudowy pojedynczego drzewa (iteracje / s) - to decyduje o sile gry
    fig, ax = plt.subplots(figsize=(7, 4.2))
    variant_color = {"block": SLOTS[0], "shared": SLOTS[1]}
    styles = ["-", "--", ":", "-."]
    all_b = []
    for variant in variants:
        keys = [k for k in mean if k[0] == variant and is_main(k) and k[3] >= 8]
        threads = sorted({k[3] for k in keys})
        chosen = [t for t in (32, 128) if t in threads] or threads[:2]
        for style, t in zip(styles, chosen):
            pts = sorted((k[2], mean[k][1]) for k in keys if k[3] == t)
            xs, ys = zip(*pts)
            all_b += xs
            name = "osobne drzewa (na drzewo)" if variant == "block" else "wspólne drzewo"
            ax.plot(xs, ys, marker="o", linestyle=style, color=variant_color.get(variant, INK_2),
                    label=f"{variant}: {name}, T = {t}")
    if cpu_rate:
        ax.axhline(cpu_rate, color=cpu_color, linewidth=2, linestyle=":",
                   label="CPU, 1 wątek (z simulations.csv)")
    if all_b:
        log2_ticks(ax, all_b)
    ax.set_yscale("log")
    ax.set_xlabel("liczba bloków B")
    ax.set_ylabel("iteracje MCTS w jednym drzewie / s")
    ax.set_title("Tempo rozbudowy drzewa")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    save(fig, out_dir, "scaling_tree_iterations.png")

    # 4) zysk z selekcji warpem (jeśli zmierzono oba tryby)
    pairs = [(k, (k[0], "thread", k[2], k[3])) for k in mean
             if k[1] == "warp" and (k[0], "thread", k[2], k[3]) in mean]
    if pairs:
        pairs.sort(key=lambda p: (p[0][0], p[0][2], p[0][3]))
        labels = [f"{k[0]}\n{k[2]}x{k[3]}" for k, _ in pairs]
        ratio = [mean[w][1] / mean[t][1] for w, t in pairs]
        fig, ax = plt.subplots(figsize=(max(5, 0.75 * len(pairs) + 1.5), 4))
        ax.bar(range(len(pairs)), ratio, color=SLOTS[0], width=0.6)
        ax.axhline(1.0, color=AXIS, linewidth=1)
        for i, v in enumerate(ratio):
            ax.text(i, v, f"{v:.2f}x", ha="center", va="bottom", fontsize=8, color=INK)
        ax.set_xticks(range(len(pairs)), labels, fontsize=8)
        ax.set_ylabel("iteracje/s: warp / wątek 0")
        ax.set_title("Przyspieszenie Selection/Backprop wykonywanych przez cały warp")
        ax.grid(axis="x", visible=False)
        save(fig, out_dir, "selection_warp_speedup.png")


def plot_launch_time(rows, out_dir):
    """Wpływ docelowej długości jednego uruchomienia kernela (tryb czasowy)."""
    groups = defaultdict(lambda: defaultdict(list))  # konfiguracja -> launch_time -> [(rate, overshoot)]
    for r in rows:
        if r.get("launch_time") in (None, ""):
            continue
        cfg = f"{r['variant']} {r['blocks']}x{r['threads']}"
        groups[cfg][num(r["launch_time"])].append(
            (num(r["playouts_per_s"]), (num(r["elapsed"]) - num(r["time_limit"])) * 1e3))
    groups = {k: v for k, v in groups.items() if len(v) > 1}
    if not groups:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for i, (cfg, by_lt) in enumerate(sorted(groups.items())):
        lts = sorted(by_lt)
        rate = [np.mean([x[0] for x in by_lt[lt]]) / 1e6 for lt in lts]
        over = [np.mean([x[1] for x in by_lt[lt]]) for lt in lts]
        color = SLOTS[i % len(SLOTS)]
        axes[0].plot(np.array(lts) * 1e3, rate, marker="o", color=color, label=cfg)
        axes[1].plot(np.array(lts) * 1e3, over, marker="o", color=color, label=cfg)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("docelowy czas jednego uruchomienia kernela [ms]")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("mln symulacji / s")
    axes[0].set_title("Przepustowość a długość paczki")
    axes[1].axhline(0, color=AXIS, linewidth=1)
    axes[1].set_ylabel("przekroczenie limitu czasu [ms]")
    axes[1].set_title("Dokładność limitu czasu a długość paczki")
    save(fig, out_dir, "launch_time.png")


def plot_simulations(rows, out_dir, colors):
    if not rows:
        return
    agg = defaultdict(lambda: {"t": [], "r": []})
    for r in rows:
        k = (r["engine"], int(r["sims_target"]))
        agg[k]["t"].append(num(r["elapsed"]))
        agg[k]["r"].append(num(r["playouts_per_s"]))
    engines = sorted({k[0] for k in agg}, key=lambda e: (e != "cpu", e))
    sims = sorted({k[1] for k in agg})

    fig, ax = plt.subplots(figsize=(7, 4.4))
    for e in engines:
        pts = [(s, np.mean(agg[(e, s)]["t"]) * 1e3) for s in sims if (e, s) in agg]
        xs, ys = zip(*pts)
        ax.plot(xs, ys, marker="o", color=colors(e), label=pretty(e))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("liczba symulacji na wyszukiwanie N")
    ax.set_ylabel("czas wyszukiwania [ms]")
    ax.set_title("Czas przy stałej liczbie symulacji")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    save(fig, out_dir, "simulations_time.png")

    if "cpu" not in engines:
        return
    fig, ax = plt.subplots(figsize=(7, 4.4))
    for e in engines:
        if e == "cpu":
            continue
        pts = [(s, np.mean(agg[(e, s)]["r"]) / np.mean(agg[("cpu", s)]["r"]))
               for s in sims if (e, s) in agg and ("cpu", s) in agg]
        if not pts:
            continue
        xs, ys = zip(*pts)
        ax.plot(xs, ys, marker="o", color=colors(e), label=pretty(e))
    ax.axhline(1.0, color=AXIS, linewidth=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("liczba symulacji na wyszukiwanie N")
    ax.set_ylabel("przyspieszenie (sym./s GPU / sym./s CPU)")
    ax.set_title("Przyspieszenie GPU względem sekwencyjnego CPU")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    save(fig, out_dir, "simulations_speedup.png")


def plot_matches(rows, out_dir, colors):
    if not rows:
        return
    for budget_type in sorted({r["budget_type"] for r in rows}):
        sub = [r for r in rows if r["budget_type"] == budget_type]
        xlabel = "limit czasu na ruch [s]" if budget_type == "time" else "symulacje na ruch"
        pairs = sorted({(r["player_a"], r["player_b"]) for r in sub})

        # serie o tym samym budżecie lekko rozsunięte w poziomie, żeby przedziały się nie zasłaniały
        at_x = defaultdict(list)
        for a, b in pairs:
            for r in sub:
                if (r["player_a"], r["player_b"]) == (a, b) and (a, b) not in at_x[num(r["budget"])]:
                    at_x[num(r["budget"])].append((a, b))

        def dodge(x, pair):
            k = len(at_x[x])
            return x * 10 ** ((at_x[x].index(pair) - (k - 1) / 2) * 0.03)

        fig, ax = plt.subplots(figsize=(7, 4.4))
        for a, b in pairs:
            pts = sorted((num(r["budget"]), num(r["score_a"]), num(r["ci_low"]), num(r["ci_high"]),
                          int(r["games"])) for r in sub if (r["player_a"], r["player_b"]) == (a, b))
            xs = np.array([dodge(p[0], (a, b)) for p in pts])
            ys = np.array([p[1] for p in pts])
            err = np.array([[p[1] - p[2] for p in pts], [p[3] - p[1] for p in pts]])
            # kolor = gracz A, kształt znacznika = przeciwnik
            marker = "s" if b == "random" else "o"
            ax.errorbar(xs, ys, yerr=err, marker=marker, capsize=4, color=colors(a),
                        label=f"{pretty(a)} vs {pretty(b)} (n = {pts[0][4]})")
        ax.axhline(0.5, color=AXIS, linewidth=1, linestyle="--")
        ax.set_xscale("log")
        budgets = sorted({num(r["budget"]) for r in sub})
        ax.set_xticks(budgets, [f"{b:g}" for b in budgets])
        ax.minorticks_off()
        ax.set_ylim(0, 1.02)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("wynik gracza A (wygrana = 1, remis = 0.5)")
        ax.set_title("Siła gry: wynik A z 95% przedziałem Wilsona")
        ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2 if len(pairs) > 3 else 1)
        save(fig, out_dir, f"matches_score_{budget_type}.png")

        if budget_type != "time":
            continue
        per_player = defaultdict(list)  # (player, budget) -> [playouts/move]
        for r in sub:
            per_player[(r["player_a"], num(r["budget"]))].append(num(r["a_playouts_per_move"]))
            per_player[(r["player_b"], num(r["budget"]))].append(num(r["b_playouts_per_move"]))
        players = sorted({k[0] for k in per_player}, key=lambda e: (e != "cpu", e))
        fig, ax = plt.subplots(figsize=(7, 4.4))
        for p in players:
            pts = sorted((k[1], np.nanmean(v)) for k, v in per_player.items() if k[0] == p)
            xs, ys = zip(*pts)
            if all(math.isnan(y) for y in ys):
                continue
            ax.plot(xs, ys, marker="o", color=colors(p), label=pretty(p))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(budgets, [f"{b:g}" for b in budgets])
        ax.minorticks_off()
        ax.set_xlabel(xlabel)
        ax.set_ylabel("średnia liczba symulacji na ruch")
        ax.set_title("Liczba symulacji wykonanych w limicie czasu (w partiach)")
        ax.legend(fontsize=8)
        save(fig, out_dir, "matches_playouts_per_move.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True, help="podkatalog w results/")
    args = ap.parse_args()

    src = RESULTS / args.tag
    out_dir = src / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    scaling = read_csv(src / "scaling.csv")
    sims = read_csv(src / "simulations.csv")
    matches = read_csv(src / "matches.csv")
    # osobne przypisanie kolorów dla wykresów wydajności i meczów (rozłączne zestawy wykresów),
    # żeby żadna z rodzin nie przekroczyła liczby slotów palety
    colors = EntityColors([r["engine"] for r in sims])
    match_colors = EntityColors([r["player_a"] for r in matches] + [r["player_b"] for r in matches])
    print(f"Wykresy -> {out_dir}")
    cpu_rows = [r for r in sims if r["engine"] == "cpu"]
    cpu_rate = None
    if cpu_rows:
        # iteracje/s CPU = symulacje/s (1 symulacja na iterację); bierzemy największe N
        n_max = max(int(r["sims_target"]) for r in cpu_rows)
        cpu_rate = float(np.mean([num(r["iterations"]) / num(r["elapsed"])
                                  for r in cpu_rows if int(r["sims_target"]) == n_max]))
    plot_scaling(scaling, out_dir, cpu_rate, colors("cpu"))
    plot_simulations(sims, out_dir, colors)
    plot_matches(matches, out_dir, match_colors)


if __name__ == "__main__":
    main()
