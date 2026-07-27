# -*- coding: utf-8 -*-
"""Contribution 1 figures — thesis-grade PNGs from the confusion graph.
Palette: validated reference instance (dataviz skill). Light mode (print)."""

import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(r"c:\Users\sms_7\Desktop\pdsr")
CDIR = ROOT / "reports" / "contribution1"
FDIR = CDIR / "figures"
FDIR.mkdir(exist_ok=True)

# validated palette roles (light mode)
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
BLUE = "#2a78d6"  # categorical slot 1 — shared-by-both-models / primary
ORANGE = "#eb6834"  # categorical slot 2 — single-model
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#eaf1fb", "#2a78d6", "#123c6b"])

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "text.color": INK,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
    }
)

graph = json.loads((CDIR / "confusion_graph.json").read_text(encoding="utf-8"))
pairs = [json.loads(l) for l in (CDIR / "confusion_pairs.jsonl").open(encoding="utf-8")]
vocab_ph = json.loads(
    (Path(__file__).parent / "vocab_phonemes.json").read_text(encoding="utf-8")
)

edges_flat = [
    (t, v, e) for t, vs in graph.items() for v, e in vs.items()
]

# ---------------------------------------------------------------- fig 1: network
top_edges = sorted(edges_flat, key=lambda x: -x[2]["weight"])[:30]
G = nx.DiGraph()
for t, v, e in top_edges:
    G.add_edge(t, v, weight=e["weight"], shared=bool(e["whisper"] and e["wav2vec2"]))

# lay out each connected component separately, then pack components on a grid
# so related words sit together instead of arrows crossing the whole canvas
components = [G.subgraph(c).copy() for c in nx.weakly_connected_components(G)]
components.sort(key=lambda g: -g.number_of_nodes())
pos = {}
cols_n = 3
cell_w, cell_h = 3.4, 2.6
TEMPLATES = {
    2: [(0.0, 0.2), (2.0, 1.3)],
    3: [(0.0, 0.1), (2.1, 0.4), (1.0, 1.5)],
}
for idx, comp in enumerate(components):
    nodes = list(comp.nodes)
    if len(nodes) in TEMPLATES:
        sub = dict(zip(nodes, TEMPLATES[len(nodes)]))
    else:
        raw = nx.kamada_kawai_layout(comp)
        # normalize into the cell, then push apart any near-coincident nodes
        xs = [xy[0] for xy in raw.values()]
        ys = [xy[1] for xy in raw.values()]
        spanx = max(max(xs) - min(xs), 1e-3)
        spany = max(max(ys) - min(ys), 1e-3)
        sub = {
            n: [2.2 * (x - min(xs)) / spanx, 1.6 * (y - min(ys)) / spany]
            for n, (x, y) in raw.items()
        }
        for _ in range(60):
            moved = False
            items = list(sub.items())
            for i in range(len(items)):
                for j in range(i + 1, len(items)):
                    (na, a), (nb, b) = items[i], items[j]
                    dx, dy = b[0] - a[0], b[1] - a[1]
                    d = (dx * dx + dy * dy) ** 0.5
                    if d < 0.55:
                        push = (0.55 - d) / 2 + 0.02
                        nxv, nyv = (dx / (d + 1e-6), dy / (d + 1e-6))
                        a[0] -= nxv * push
                        a[1] -= nyv * push
                        b[0] += nxv * push
                        b[1] += nyv * push
                        moved = True
            if not moved:
                break
        sub = {n: tuple(v) for n, v in sub.items()}
    ox, oy = (idx % cols_n) * cell_w, -(idx // cols_n) * cell_h
    for n, (x, y) in sub.items():
        pos[n] = (ox + 0.5 + x, oy + 0.3 + y)
fig, ax = plt.subplots(figsize=(12, 9.5), dpi=300)

for (u, v, d) in G.edges(data=True):
    color = BLUE if d["shared"] else ORANGE
    width = 0.6 + 0.55 * d["weight"]
    ax.annotate(
        "",
        xy=pos[v], xytext=pos[u],
        arrowprops=dict(
            arrowstyle="-|>", color=color, lw=width, alpha=0.75,
            shrinkA=16, shrinkB=16, mutation_scale=13,
        ),
    )

deg = {n: 0.0 for n in G.nodes}
for t, v, e in top_edges:
    deg[t] += e["weight"]
    deg[v] += 0.4 * e["weight"]
for n, (x, y) in pos.items():
    r = 0.035 + 0.006 * deg[n]
    ax.scatter([x], [y], s=1400 * r, color=SURFACE, edgecolors=INK2, linewidths=1.2, zorder=3)
    ax.text(x, y, n, ha="center", va="center", fontsize=9, color=INK, zorder=4)

ax.plot([], [], color=BLUE, lw=2.4, label="Confirmed by both models")
ax.plot([], [], color=ORANGE, lw=2.4, label="Single model")
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.005), ncols=2, frameon=False, fontsize=10
)
ax.set_title(
    "Speaker-specific confusion graph — 30 strongest edges (true word → heard as)\n"
    "Edge width = confusion weight from 1,190 train/dev errors, two zero-shot ASR systems",
    fontsize=12, loc="left", color=INK,
)
ax.set_axis_off()
fig.tight_layout()
fig.savefig(FDIR / "fig1_confusion_network.png", bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- fig 2: heatmap
strength = defaultdict(float)
for t, v, e in edges_flat:
    strength[t] += e["weight"]
rows = [w for w, _ in sorted(strength.items(), key=lambda kv: -kv[1])[:12]]
cols_set, cell = [], {}
for t in rows:
    for v, e in sorted(graph[t].items(), key=lambda kv: -kv[1]["weight"])[:3]:
        if v not in cols_set:
            cols_set.append(v)
        cell[(t, v)] = e["weight"]
cols = cols_set  # keep every row's targets — no truncation, no empty rows
M = np.array([[cell.get((t, v), 0.0) for v in cols] for t in rows])
keep = M.sum(axis=1) > 0
rows = [r for r, k in zip(rows, keep) if k]
M = M[keep]

fig, ax = plt.subplots(figsize=(10, 6.4), dpi=300)
im = ax.imshow(M, cmap=SEQ, aspect="auto", vmin=0)
ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right", fontsize=9)
ax.set_yticks(range(len(rows)), rows, fontsize=9)
ax.set_xlabel("heard as →", color=INK2)
ax.set_ylabel("true word", color=INK2)
vmax = M.max()
for i in range(len(rows)):
    for j in range(len(cols)):
        val = M[i, j]
        if val > 0:
            ax.text(
                j, i, f"{val:.1f}", ha="center", va="center", fontsize=7.5,
                color="#ffffff" if val > 0.55 * vmax else INK,
            )
cb = fig.colorbar(im, ax=ax, shrink=0.8, label="confusion weight")
cb.outline.set_visible(False)
ax.set_title(
    "Where this speaker's words go when misheard — 12 most-confused words",
    fontsize=12, loc="left",
)
fig.tight_layout()
fig.savefig(FDIR / "fig2_confusion_heatmap.png", bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- fig 3: distance hist
fig, ax = plt.subplots(figsize=(8.5, 5), dpi=300)
bins = np.linspace(0, 1.0, 21)
for model, color in (("whisper", BLUE), ("wav2vec2", ORANGE)):
    d = [p["dist_to_truth"] for p in pairs if p["model"] == model]
    ax.hist(
        d, bins=bins, histtype="step", lw=2, color=color,
        label=f"{model}  (n={len(d)}, median {np.median(d):.2f})",
    )
ax.axvline(0.5, color=INK2, lw=1, ls="--", alpha=0.6)
ax.text(0.495, ax.get_ylim()[1] * 0.55, "← phonetically close", fontsize=8.5,
        color=INK2, va="top", ha="right")
ax.set_xlabel("phoneme distance between error and true word (0 = identical sound)")
ax.set_ylabel("number of errors")
ax.legend(frameon=False, loc="upper left")
ax.set_title(
    "Errors are phonetically systematic, not random — distance of each error to the truth",
    fontsize=12, loc="left",
)
fig.tight_layout()
fig.savefig(FDIR / "fig3_distance_distribution.png", bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- fig 4: articulatory
per_word_err = defaultdict(int)
for p_ in pairs:
    per_word_err[p_["true"]] += 1
manner_words = defaultdict(list)
for w, info in vocab_ph.items():
    manner_words[info["initial_manner"]].append(w)
labels, rates = [], []
for manner, words in sorted(manner_words.items(), key=lambda kv: -len(kv[1])):
    total_slots = len(words) * 8  # 4 takes x 2 models scanned per word... approx: use actual
    errs = sum(per_word_err[w] for w in words)
    # actual attempts: count from pairs' denominators = words * (train+dev occurrences x2 models)
    labels.append(f"{manner}  ({len(words)} words)")
    rates.append(errs / len(words))

fig, ax = plt.subplots(figsize=(8.5, 5), dpi=300)
y = np.arange(len(labels))
bars = ax.barh(y, rates, height=0.62, color=BLUE, edgecolor=SURFACE, linewidth=2)
ax.set_yticks(y, labels, fontsize=9.5)
ax.invert_yaxis()
ax.set_xlabel("zero-shot errors per vocabulary word (train+dev, both models)")
for yi, r in zip(y, rates):
    ax.text(r + 0.06, yi, f"{r:.1f}", va="center", fontsize=9, color=INK)
ax.set_title(
    "Error rate by articulatory class of the word's first sound",
    fontsize=12, loc="left",
)
fig.tight_layout()
fig.savefig(FDIR / "fig4_articulatory_classes.png", bbox_inches="tight")
plt.close(fig)

print("figures written:")
for f in sorted(FDIR.glob("*.png")):
    print(f"  {f.name} ({f.stat().st_size // 1024} KB)")
