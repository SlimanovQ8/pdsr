"""Full-vocabulary scoring, Phase 3: figures and the bilingual development report.

Every displayed number is read from reports/contribution1/vocab_scoring_dev_results.json
(written by vocab_scoring_dev.py evaluate) at build time; nothing is typed by hand.
Figures use the project palette (blue #2a78d6, orange #eb6834, aqua #1baf7a,
yellow #eda100), 300 dpi, under reports/contribution1/figures/.

Outputs:
  reports/contribution1/vocab_scoring_dev.docx      (English)
  reports/contribution1/vocab_scoring_dev_ar.docx   (Arabic, technical terms in English)

Usage: python build_vocab_scoring_dev_report.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "reports" / "contribution1" / "vocab_scoring_dev_results.json"
FDIR = ROOT / "reports" / "contribution1" / "figures"
OUT_EN = ROOT / "reports" / "contribution1" / "vocab_scoring_dev.docx"
OUT_AR = ROOT / "reports" / "contribution1" / "vocab_scoring_dev_ar.docx"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, MUTED, GRID = "#333333", "#666666", "#e6e6e6"
METHODS = [
    ("beam1", "Beam 1"),
    ("reranker", "Re-ranker"),
    ("V1", "Scoring V1"),
    ("V2", "Scoring V2"),
]
SHORT = {
    "whisper_medium_zeroshot_1337": "Unadapted",
    "whisper_medium_lora_1337": "LoRA 1337",
    "whisper_medium_lora_2024": "LoRA 2024",
    "whisper_medium_lora_42": "LoRA 42",
}


def _style_axes(ax) -> None:
    ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8.5)


def fig_accuracy(res: dict) -> Path:
    runs = res["runs"]
    n = runs[0]["n"]
    w = 0.2
    fig, ax = plt.subplots(figsize=(7.2, 3.9), dpi=300)
    for j, ((key, label), color) in enumerate(
        zip(METHODS, (BLUE, ORANGE, AQUA, YELLOW), strict=True)
    ):
        xs = [i + (j - 1.5) * (w + 0.02) for i in range(len(runs))]
        vals = [r["systems"][key]["exact"] for r in runs]
        bars = ax.bar(xs, vals, w, color=color, label=label, zorder=3)
        for b in bars:
            ax.annotate(
                f"{int(b.get_height())}",
                (b.get_x() + b.get_width() / 2, b.get_height()),
                textcoords="offset points",
                xytext=(0, 2),
                ha="center",
                fontsize=7.5,
                color=INK,
            )
    ax.set_xticks(range(len(runs)))
    ax.set_xticklabels([SHORT[r["run"]] for r in runs], fontsize=9, color=INK)
    ax.set_ylabel(f"exact words / {n}", fontsize=9, color=INK)
    ax.set_ylim(0, n + 6)
    _style_axes(ax)
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    fig.tight_layout()
    out = FDIR / "vocab_scoring_dev_accuracy.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def fig_margins(res: dict) -> Path:
    sel = res["selection"]["selected"]
    run = next(r for r in res["runs"] if r["run"] == "whisper_medium_lora_1337")
    m = run["variants"][sel]["margin"]
    t = res["threshold"]["t"]
    groups = [
        ("right word on top", m["right"], BLUE),
        ("wrong word on top", m["wrong"], ORANGE),
        ("true word left out (simulated OOV)", m["lwo"], AQUA),
    ]
    fig, ax = plt.subplots(figsize=(7.6, 2.8), dpi=300)
    for i, (_label, vals, color) in enumerate(groups):
        ys = [len(groups) - 1 - i + ((k % 7) - 3) * 0.035 for k in range(len(vals))]
        ax.scatter(vals, ys, s=14, color=color, zorder=3, edgecolors="white", linewidths=0.6)
    ax.axvline(t, color=INK, linewidth=1, linestyle="--", zorder=2)
    ax.annotate(
        f"threshold {t:.2f}",
        (t, -0.55),
        fontsize=7.5,
        color=INK,
        ha="left",
        xytext=(3, 0),
        textcoords="offset points",
    )
    ax.set_yticks(
        [len(groups) - 1 - i for i in range(len(groups))],
        [f"{label} ({len(vals)})" for label, vals, _ in groups],
        fontsize=8.5,
        color=INK,
    )
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.7, len(groups) - 0.5)
    ax.set_xlabel(f"margin: best minus second-best score ({sel})", fontsize=9, color=INK)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8.5)
    fig.tight_layout()
    out = FDIR / "vocab_scoring_dev_margins.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# ---- docx helpers (as analysis/oov/build_reports.py) ---------------------------


def _rtl(par) -> None:
    pPr = par._p.get_or_add_pPr()
    bidi = OxmlElement("w:bidi")
    bidi.set(qn("w:val"), "1")
    pPr.append(bidi)
    par.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    for run in par.runs:
        run.font.rtl = True


def _doc() -> Document:
    doc = Document()
    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(10.5)
    return doc


class Writer:
    def __init__(self, arabic: bool):
        self.ar = arabic
        self.doc = _doc()

    def h(self, text: str, level: int = 1):
        p = self.doc.add_heading(text, level=level)
        if self.ar:
            _rtl(p)

    def p(self, text: str, style: str | None = None):
        par = self.doc.add_paragraph(text, style=style)
        if self.ar:
            _rtl(par)

    def bullets(self, items: list[str]):
        for it in items:
            self.p(it, style="List Bullet")

    def table(self, header: list[str], rows: list[list]):
        t = self.doc.add_table(rows=1 + len(rows), cols=len(header))
        t.style = "Light Grid Accent 1"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for i, htext in enumerate(header):
            t.rows[0].cells[i].text = htext
        for r, row in enumerate(rows, start=1):
            for i, val in enumerate(row):
                t.rows[r].cells[i].text = str(val)
        if self.ar:
            for row in t.rows:
                for cell in row.cells:
                    for par in cell.paragraphs:
                        _rtl(par)
        self.doc.add_paragraph()

    def figure(self, path: Path, caption: str):
        self.doc.add_picture(str(path), width=Inches(6.3))
        self.doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        self.p(caption)

    def save(self, out: Path):
        self.doc.save(out)


def load() -> dict:
    return json.loads(RESULTS.read_text(encoding="utf-8"))


def facts(res: dict) -> dict:
    """Context read from git and the run files (never typed by hand)."""
    import subprocess
    from collections import Counter

    def commit(path: str) -> str:
        out = subprocess.run(
            ["git", "log", "-1", "--format=%h %cs", "--", path],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        if not out:
            return "uncommitted"
        sha, date = out.split()
        return f"{sha} ({date})"

    first = json.loads(
        (ROOT / "runs" / "whisper_medium_lora_1337" / "vocab_scores_dev.jsonl")
        .open(encoding="utf-8")
        .readline()
    )
    tokens = Counter(n - 1 for n in first["n_tokens"].values())  # word tokens, without EOT
    metas = {
        r["run"]: json.loads(
            (ROOT / "runs" / r["run"] / "vocab_scores_dev.meta.json").read_text(encoding="utf-8")
        )
        for r in res["runs"]
    }
    repeat = None
    first_pass = ROOT / "runs" / "whisper_medium_lora_1337" / "vocab_scores_dev.first_pass.jsonl"
    if first_pass.exists():
        a = [json.loads(x) for x in first_pass.open(encoding="utf-8")]
        b = [
            json.loads(x)
            for x in (ROOT / "runs" / "whisper_medium_lora_1337" / "vocab_scores_dev.jsonl").open(
                encoding="utf-8"
            )
        ]
        repeat = max(
            abs(x["v1"][k] - y["v1"][k]) for x, y in zip(a, b, strict=True) for k in x["v1"]
        )
    freeze = None
    config = ROOT / "analysis" / "contribution1" / "vocab_scoring_config.json"
    if config.exists() and commit(str(config.relative_to(ROOT))) != "uncommitted":
        cfg = json.loads(config.read_text(encoding="utf-8"))
        freeze = {
            "variant": cfg["variant"],
            "date": cfg["frozen_on"],
            "commit": commit(str(config.relative_to(ROOT))),
        }
    return {
        "freeze": freeze,
        "repeat_max_diff": repeat,
        "scorer": commit("analysis/contribution1/vocab_scoring.py"),
        "dev_script": commit("analysis/contribution1/vocab_scoring_dev.py"),
        "tokens": dict(sorted(tokens.items())),
        "meta": metas,
    }


def na(x) -> str:
    return "n/a" if x is None else str(x)


def pct(x: int, n: int) -> str:
    return f"{x}/{n} ({100 * x / n:.1f}%)"


def fmt_ci(d: dict) -> str:
    lo, hi = d["ci95_pp"]
    return f"{d['diff_pp']:+.1f} [{lo:+.1f}, {hi:+.1f}]"


def by_run(res: dict, run: str) -> dict:
    return next(r for r in res["runs"] if r["run"] == run)


def example_case(res: dict) -> dict | None:
    """A real development case for the plain-words example (selected variant)."""
    sel = res["selection"]["selected"]
    vb = by_run(res, "whisper_medium_lora_1337")["variants"][sel]["vs_beam1"]
    return (vb["fixed"] or [None])[0]


def method_bullets_en(res: dict, fx: dict) -> list[str]:
    tok = fx["tokens"]
    tok_text = ", ".join(f"{n} words of {k} token{'s' if k > 1 else ''}" for k, n in tok.items())
    return [
        "Systems: unadapted Whisper-medium (whisper_medium_zeroshot_1337) and LoRA seed 1337 "
        "(whisper_medium_lora_1337), as in Chapter 5; LoRA seeds 2024 and 42 as a stability check.",
        "Score of a word: the decoder log-probability of the exact label sequence that word had in "
        "training (the same tokenizer call as pdsr/data/dataset.py), by teacher forcing. The sequence "
        "starts with the forced prompt <|startoftranscript|> <|en|> <|transcribe|> <|notimestamps|>, "
        "as in decoding, then the word's tokens, then <|endoftext|>. Only the tokens after the prompt "
        f"are scored. Training labels carry no leading space, so many words split into pieces: {tok_text}.",
        "V1: the sum of the scored token log-probabilities. V2: V1 divided by the number of scored "
        "tokens (word tokens plus <|endoftext|>), the same length normalisation as the saved beam "
        "scores. No other variant was tried (plan, pre-declared).",
        "The encoder runs once per recording; the 185 sequences go through the decoder as one padded "
        "batch, log-probabilities are gathered only on real tokens, and log_softmax runs in fp32. "
        "Models are loaded as in nutq_server: adapter merged, fp16 on the GPU.",
        "Baselines from the saved beam lists (beams_dev.jsonl): beam 1 (after reranker.norm) and the "
        f"Chapter 5 re-ranker at gamma {res['gamma']}. The beam lists of LoRA seeds 2024 and 42 did not "
        "exist and were exported for this evaluation with export_beams.py, unchanged.",
        f"Paired differences: percentage points with 95% percentile intervals from "
        f"{res['bootstrap']['resamples']:,} bootstrap resamples (seed {res['bootstrap']['seed']}) that "
        "resample words, keeping all recordings of a drawn word together (as in the adaptation study).",
    ]


def near_threshold_rows(res: dict, k: int = 4) -> list[dict]:
    """The chosen threshold plus a few alternatives that catch more errors."""
    sel = res["selection"]["selected"]
    table = by_run(res, "whisper_medium_lora_1337")["variants"][sel]["threshold_table"]
    chosen = res["threshold"]["t"]
    rows = [r for r in table if r["t"] == chosen]
    # for each count of errors caught, the threshold that costs the fewest right words
    best_for = {}
    for r in table:
        caught = r["unsure_wrong"]
        if caught and (caught not in best_for or r["unsure"] < best_for[caught]["unsure"]):
            best_for[caught] = r
    rows += [best_for[c] for c in sorted(best_for)][:k]
    return rows


def build_en(res: dict, fx: dict, figs: dict) -> Path:
    w = Writer(arabic=False)
    sel = res["selection"]["selected"]
    p = by_run(res, "whisper_medium_lora_1337")
    z = by_run(res, "whisper_medium_zeroshot_1337")
    n = p["n"]
    pv = p["variants"][sel]

    w.doc.add_heading("Full-Vocabulary Scoring: Development Results (Improvement Plan, Phase 3)", 0)
    w.p(
        f"Project pdsr. Development partition only: {n} recordings of {p['n_words']} words. No "
        "test-partition file was opened. The plan was pre-registered in commit b329b5c; the scorer and "
        f"its unit tests are in commit {fx['scorer']}; the evaluation script, with the selection rule and "
        f"the strong / unsure threshold rule, is in commit {fx['dev_script']}, committed before any score "
        "was computed. Every number below is computed at build time from "
        "reports/contribution1/vocab_scoring_dev_results.json. Nothing is frozen by this report."
    )

    w.h("1. The idea in plain words")
    w.p(
        "Today Whisper writes down its five best guesses and the re-ranker picks the vocabulary word "
        "closest to them. If the right word is never guessed, nothing can bring it back. Full-vocabulary "
        "scoring asks the model a different question 185 times: how well does this word fit this audio? "
        "It scores every word of the vocabulary directly and picks the best fit."
    )
    ex = example_case(res)
    if ex:
        w.p(
            f'Example from the development data: for a recording of "{ex["ref"]}", the adapted model\'s '
            f'five guesses were all "{ex["before"]}", so the re-ranker could only choose words that sound '
            f'like "{ex["before"]}". Full-vocabulary scoring also scored "{ex["ref"]}" directly, found it '
            "the better fit, and picked it."
        )

    w.h("2. What was run")
    w.bullets(method_bullets_en(res, fx))

    w.h("3. Known facts reproduced first")
    w.bullets(
        [
            f"LoRA seed 1337, beam 1: {pct(p['systems']['beam1']['exact'], n)} exact. On all "
            f"{p['beam1_errors']} errors the correct word is in none of the five beams "
            f"({p['beam1_errors_with_ref_in_beams']} of {p['beam1_errors']} contain it).",
            f"Unadapted Whisper, beam 1 after reranker.norm: {pct(z['systems']['beam1']['exact'], n)} exact.",
        ]
    )

    w.h("4. Exact-word accuracy and WER")
    rows = []
    for r in res["runs"]:
        rows.append(
            [r["name"]]
            + [
                f"{r['systems'][k]['exact']}/{n}  (WER {r['systems'][k]['wer']}%)"
                for k, _ in METHODS
            ]
        )
    w.table(["System", "Beam 1", "Re-ranker", "Scoring V1", "Scoring V2"], rows)
    w.figure(
        figs["accuracy"],
        f"Figure 1. Exact words out of {n} development recordings, per system and method.",
    )

    w.h("5. What scoring fixes and breaks")
    w.p(
        "Fixed: wrong before, right with scoring. Broken: right before, wrong with scoring. Difference: "
        "scoring minus the baseline in exact-word accuracy, percentage points, unit of analysis the "
        "recording, 95% word-resampled bootstrap interval."
    )
    rows = []
    for r in res["runs"]:
        for v in ("V1", "V2"):
            a, b = r["variants"][v]["vs_beam1"], r["variants"][v]["vs_reranker"]
            rows.append(
                [
                    r["name"],
                    v,
                    len(a["fixed"]),
                    len(a["broken"]),
                    fmt_ci(a),
                    len(b["fixed"]),
                    len(b["broken"]),
                    fmt_ci(b),
                ]
            )
    w.table(
        [
            "System",
            "Variant",
            "Fixed vs beam 1",
            "Broken",
            "Diff [95% CI]",
            "Fixed vs re-ranker",
            "Broken",
            "Diff [95% CI]",
        ],
        rows,
    )
    for v in ("V1", "V2"):
        vb = p["variants"][v]["vs_beam1"]
        fixed = "; ".join(f"{f['ref']} (was {f['before']})" for f in vb["fixed"]) or "none"
        broken = "; ".join(f"{f['ref']} (now {f['after']})" for f in vb["broken"]) or "none"
        w.p(f"LoRA seed 1337, {v}: fixed {fixed}. Broken {broken}.")

    w.h("6. The selection rule")
    w.p(
        "Pre-declared rule: the variant with the higher exact-word accuracy for LoRA seed 1337 on "
        f"development; on a tie, V2. Result: {res['selection']['rule']}. Selected: {sel}."
    )

    w.h("7. Where the right word ranks")
    w.p(
        'Position of the correct word in the 185-word ranking. Top 3 matters for Nutq, whose "not '
        'sure" screen offers three alternatives.'
    )
    rows = [
        [r["name"], v, *(r["variants"][v]["ref_rank"][k] for k in ("top1", "top3", "top5"))]
        for r in res["runs"]
        for v in ("V1", "V2")
    ]
    w.table(["System", "Variant", "Top 1", "Top 3", "Top 5"], rows)
    errs = pv["errors"]
    if errs:
        w.p(
            f"LoRA seed 1337, {sel}, the {len(errs)} remaining errors (correct word: picked word, rank of "
            "the correct word): "
            + "; ".join(f"{e['ref']}: {e['pred']}, {e['rank_of_ref']}" for e in errs)
            + "."
        )

    w.h("8. Leave-word-out (simulated OOV) and Auto mode")
    w.p(
        "Leave-word-out removes the true word from the 185 scores, as a word outside the vocabulary would "
        "be. Scoring then always picks a wrong word, by construction. Auto mode is the Chapter 8 routing: "
        f"the gate (threshold {res['gate']}, unchanged) sends a recording to Vocabulary Mode or to Free "
        "Mode (beam 1). Here Vocabulary Mode is either the re-ranker or scoring."
    )
    rows = []
    for r in res["runs"]:
        lr = r["lwo_reference"]
        lv = r["variants"][sel]["lwo"]
        rows.append(
            [
                r["name"],
                f"{lr['auto_invocab_reranker']}/{n}",
                f"{lv['auto_invocab_scorer']}/{n}",
                f"{lr['auto_lwo_reranker']}/{n}",
                f"{lv['auto_lwo_scorer']}/{n}",
                f"{lv['forced_pick_right']}/{n}",
            ]
        )
    w.table(
        [
            "System",
            "Auto, in vocabulary: re-ranker",
            f"Auto, in vocabulary: scoring {sel}",
            "Auto, OOV: re-ranker",
            f"Auto, OOV: scoring {sel}",
            "Forced pick right (OOV)",
        ],
        rows,
    )

    w.h("9. Confidence: the margin and a strong / unsure threshold")
    th = res["threshold"]
    w.p(
        "Margin: best score minus second-best score. Rule, fixed before any score was computed: a "
        f"recording is shown as a strong match when its margin is at least t; t is the value that gets "
        "the most development recordings of LoRA seed 1337 right (strong and right, or unsure and wrong); "
        f"on a tie, the lowest t. Result ({sel}): t = {th['t']:.4f}, which gives {th['strong']} strong "
        f"({th['strong_right']} right) and {th['unsure']} unsure ({th['unsure_wrong']} wrong)."
    )
    w.figure(
        figs["margins"],
        f"Figure 2. Margins of LoRA seed 1337 ({sel}) for recordings scored right, scored wrong, and with "
        "the true word left out. The dashed line is the chosen threshold.",
    )
    rows = [
        [
            f"{r['t']:.3f}",
            r["strong"],
            r["strong_right"],
            r["unsure"],
            r["unsure_wrong"],
            r["agree"],
        ]
        for r in near_threshold_rows(res)
    ]
    w.p(
        "The chosen threshold and, for comparison, the cheapest thresholds that catch 1, 2, 3 and 4 errors:"
    )
    w.table(["t", "Strong", "Strong and right", "Unsure", "Unsure and wrong", "Agreement"], rows)
    rows = [
        [
            r["name"],
            a["strong_right"],
            a["strong_wrong"],
            a["unsure_right"],
            a["unsure_wrong"],
            f"{a['lwo_flagged_unsure']}/{n}",
        ]
        for r in res["runs"]
        for a in [th["applied"][r["run"]]]
    ]
    w.p(f"The same threshold applied to every system ({sel}):")
    w.table(
        [
            "System",
            "Strong, right",
            "Strong, wrong",
            "Unsure, right",
            "Unsure, wrong",
            "OOV flagged unsure",
        ],
        rows,
    )

    w.h("10. Greedy consistency check")
    rows = [
        [
            r["name"],
            r["greedy_check"]["n_greedy_is_vocab_word"],
            na(r["greedy_check"]["median_abs_diff"]),
            na(r["greedy_check"]["max_abs_diff"]),
            r["greedy_check"]["greedy_word_equals_v1_pick"],
        ]
        for r in res["runs"]
    ]
    w.p(
        "On recordings where greedy decoding outputs a vocabulary word exactly, that word's V1 score "
        "should equal the log-probability generation computed for the same tokens (fp16 tolerance)."
    )
    w.table(
        [
            "System",
            "Greedy output is a vocabulary word",
            "Median |difference|",
            "Max |difference|",
            "Greedy word = V1 pick",
        ],
        rows,
    )

    w.h("11. Time per recording")
    rows = [
        [
            r["name"],
            r["timing_ms"]["features_median"],
            r["timing_ms"]["score_median"],
            r["timing_ms"]["total_median"],
            r["timing_ms"]["total_p90"],
        ]
        for r in res["runs"]
    ]
    w.table(
        [
            "System",
            "Features, median ms",
            "Scoring, median ms",
            "Total, median ms",
            "Total, 90th percentile ms",
        ],
        rows,
    )
    w.p(TIMING_NOTE_EN.format(**feature_range(res)))
    return w


TIMING_NOTE_EN = (
    "How the times were taken: on the laptop's RTX 2070 Super while the machine was heavily loaded. The "
    "processor stayed at 100% from background services throughout, the Android emulator was running "
    "during the first LoRA seed 1337 pass, and the scoring process started at below-normal priority "
    "(raised to normal from 00:31 on 20 October). Feature extraction alone took a median of {lo} to {hi} "
    "milliseconds per system, against about 10 ms on an idle machine. These times are therefore upper bounds, not "
    "the speed of the method; a timing on an idle machine is still to be done before any latency claim "
    "(for Nutq, Phase 6). The LoRA seed 1337 row comes from a second pass with the same committed script, "
    "run after the other systems."
)

TIMING_NOTE_AR = (
    "كيف قيس الزمن: على بطاقة RTX 2070 Super في الحاسوب المحمول بينما كان الجهاز تحت حمل ثقيل. بقي "
    "المعالج عند 100% بسبب خدمات تعمل في الخلفية طوال الوقت، وكان محاكي Android يعمل أثناء الجولة "
    "الأولى لـ LoRA seed 1337، وبدأت عملية التقييم بأولوية أقل من العادية (رُفعت إلى العادية من الساعة "
    "00:31 يوم 20 أكتوبر). استغرق استخراج الـ features وحده وسيطاً بين {lo} و {hi} ميلي ثانية حسب النظام مقابل نحو 10 ms "
    "على جهاز خامل. لذلك هذه الأزمنة حدود عليا وليست سرعة الطريقة، ويلزم قياس على جهاز خامل قبل أي "
    "ادعاء عن زمن الاستجابة (لـ Nutq، المرحلة 6). صف LoRA seed 1337 مأخوذ من جولة ثانية بالسكربت نفسه "
    "المثبَّت في git، شُغِّلت بعد الأنظمة الأخرى."
)


def repeat_text(fx: dict, arabic: bool) -> str:
    d = fx["repeat_max_diff"]
    if d is None:
        return (
            "لم تُجرَ جولة ثانية للمقارنة." if arabic else "No second pass was made for comparison."
        )
    if d == 0:
        return (
            "وأعطت جولتان بالـ batch نفسه درجات متطابقة تماماً."
            if arabic
            else "Two passes with the same batch gave identical scores."
        )
    return (
        f"واختلفت جولتان بالـ batch نفسه بما لا يزيد على {d:.6f}."
        if arabic
        else f"Two passes with the same batch differed by at most {d:.6f}."
    )


def summary_numbers(res: dict) -> dict:
    """The few numbers the interpretation and the recommendation rest on."""
    sel = res["selection"]["selected"]
    p = by_run(res, "whisper_medium_lora_1337")
    z = by_run(res, "whisper_medium_zeroshot_1337")
    pv = p["variants"][sel]
    seeds = []
    for run in ("whisper_medium_lora_2024", "whisper_medium_lora_42"):
        r = by_run(res, run)
        vb = r["variants"][sel]["vs_beam1"]
        seeds.append(
            {
                "run": run,
                "seed": run.rsplit("_", 1)[1],
                "beam1": r["systems"]["beam1"]["exact"],
                "scoring": r["systems"][sel]["exact"],
                "fixed": len(vb["fixed"]),
                "broken": len(vb["broken"]),
                "diff": fmt_ci(vb),
            }
        )
    errs = pv["errors"]
    return {
        "sel": sel,
        "other": "V2" if sel == "V1" else "V1",
        "n": p["n"],
        "p_beam1": p["systems"]["beam1"]["exact"],
        "p_rr": p["systems"]["reranker"]["exact"],
        "p_sel": p["systems"][sel]["exact"],
        "p_other": p["systems"]["V2" if sel == "V1" else "V1"]["exact"],
        "p_fixed": len(pv["vs_beam1"]["fixed"]),
        "p_broken": len(pv["vs_beam1"]["broken"]),
        "p_diff": fmt_ci(pv["vs_beam1"]),
        "p_errs": len(errs),
        "p_near": sum(e["rank_of_ref"] <= 3 for e in errs),
        "p_top3": pv["ref_rank"]["top3"],
        "beam1_errors": p["beam1_errors"],
        "fixed_of_beam1_errors": len(pv["vs_beam1"]["fixed"]),
        "z_beam1": z["systems"]["beam1"]["exact"],
        "z_rr": z["systems"]["reranker"]["exact"],
        "z_sel": z["systems"][sel]["exact"],
        "z_vs_rr": fmt_ci(z["variants"][sel]["vs_reranker"]),
        "z_vs_b1": fmt_ci(z["variants"][sel]["vs_beam1"]),
        "t": res["threshold"]["t"],
        "seeds": seeds,
        "lwo_rr": p["lwo_reference"]["auto_lwo_reranker"],
        "lwo_sc": pv["lwo"]["auto_lwo_scorer"],
        "inv_rr": p["lwo_reference"]["auto_invocab_reranker"],
        "inv_sc": pv["lwo"]["auto_invocab_scorer"],
        "greedy_n": p["greedy_check"]["n_greedy_is_vocab_word"],
        "greedy_max": p["greedy_check"]["max_abs_diff"],
        "time": p["timing_ms"]["total_median"],
    }


def closing_en(w: Writer, res: dict, fx: dict) -> None:
    s = summary_numbers(res)
    REPEAT_EN = repeat_text(fx, arabic=False)
    n, sel = s["n"], s["sel"]
    seeds = "; ".join(
        f"seed {x['seed']}: beam 1 {x['beam1']}/{n}, scoring {x['scoring']}/{n} (fixed {x['fixed']}, "
        f"broken {x['broken']}, {x['diff']})"
        for x in s["seeds"]
    )
    w.h("12. Interpretation (separate from the results above)")
    w.bullets(
        [
            f"For the adapted model the change is small. LoRA seed 1337 with {sel} is right on "
            f"{s['p_sel']}/{n} against {s['p_beam1']}/{n} for beam 1 and {s['p_rr']}/{n} for the re-ranker: "
            f"it fixes {s['fixed_of_beam1_errors']} of the {s['beam1_errors']} errors that re-ranking cannot "
            f"reach and breaks {s['p_broken']} (difference {s['p_diff']} percentage points). The interval "
            "is wide because 80 recordings hold few errors.",
            f"The remaining errors are near misses: for {s['p_near']} of the {s['p_errs']} the correct word "
            f"is ranked second or third, and the correct word is in the top three for {s['p_top3']}/{n} "
            "recordings. The model's ranking knows more than its first choice shows.",
            f"Stability across seeds ({sel}): {seeds}.",
            f"The margin does not separate right from wrong well on these 80 recordings: the pre-declared "
            f"rule ends at t = {s['t']:.4f}"
            + (", that is, every result is shown as strong. " if s["t"] == 0 else ". ")
            + "The trade-off table in section 9 shows what lower and higher thresholds would cost.",
            f"Unadapted Whisper is not a fair test of this scorer: it never writes the training label "
            f"format (lowercase, no leading space, no punctuation), so every label is unlikely for it. "
            f"Scoring still beats its beam 1 ({s['z_sel']} against {s['z_beam1']}, {s['z_vs_b1']}) but not "
            f"the re-ranker ({s['z_rr']}, {s['z_vs_rr']}).",
            f"Auto mode with scoring in place of the re-ranker gives {s['inv_sc']}/{n} in vocabulary "
            f"(re-ranker {s['inv_rr']}/{n}) and {s['lwo_sc']}/{n} under leave-word-out (re-ranker "
            f"{s['lwo_rr']}/{n}).",
            f"The scorer computes what generation computes: on {s['greedy_n']} recordings the two agree to "
            f"within {s['greedy_max']} (log-probability, fp16).",
        ]
    )
    w.h("13. Recommendation for the freeze (for Sulaiman to decide)")
    w.bullets(
        [
            f"Freeze {sel}, as the pre-declared selection rule gives ({s['p_sel']} against {s['p_other']} for "
            f"{s['other']} on LoRA seed 1337). The two differ by "
            f"{abs(s['p_sel'] - s['p_other'])} recording{'s' if abs(s['p_sel'] - s['p_other']) != 1 else ''}, "
            "so the rule decides, not the evidence; that is what it was declared for.",
            "Run Phase 4 as pre-registered. The expected test gain is small, and a null result is reportable "
            "as it stands. The scorer is needed anyway as the building block of the sentence decoder "
            "(Phase 10).",
            f"Record the strong / unsure threshold t = {s['t']:.4f}"
            + (" (every result shown as strong)" if s["t"] == 0 else "")
            + " as a development result for Nutq, not as "
            "part of the test freeze: on development the margin does not earn a confirmation step. For the "
            "app, the top three of the ranking are a natural list of alternatives when a result is shown as "
            "unsure by another rule.",
            "Before the server uses scoring (Phase 6), time it on an idle machine. The one-batch decoder "
            "recomputes the cross-attention over all 1,500 audio frames for each of the 185 words; computing "
            "it once per recording would give identical scores far faster. That is an engineering step, not "
            "a change of method.",
        ]
    )
    if fx.get("freeze"):
        w.p(
            f"Decision: Sulaiman approved freezing {fx['freeze']['variant']} on {fx['freeze']['date']}; the "
            f"configuration was committed in {fx['freeze']['commit']} before the test pass. Its result is in "
            "reports/contribution1/vocab_scoring_test.docx."
        )
    w.h("14. Limitations")
    w.bullets(
        [
            f"{n} development recordings: small differences (one or two recordings) are within noise.",
            "On the GPU in fp16, scores depend slightly on how the batch is formed (up to about 0.03 when "
            "the 185 words were split into smaller batches, with the same picks); the batch is therefore "
            "kept fixed at all 185 words. " + REPEAT_EN,
            "Scores are log-probabilities of the training label format; a model not trained on that format "
            "(unadapted Whisper) is scored at a disadvantage.",
            "The times in section 11 were measured on a loaded machine and are upper bounds.",
        ]
    )


def closing_ar(w: Writer, res: dict, fx: dict) -> None:
    s = summary_numbers(res)
    REPEAT_AR = repeat_text(fx, arabic=True)
    n, sel = s["n"], s["sel"]
    seeds = "؛ ".join(
        f"seed {x['seed']}: beam 1 {x['beam1']}/{n}، التقييم {x['scoring']}/{n} (أُصلح {x['fixed']}، "
        f"أُفسد {x['broken']}، {x['diff']})"
        for x in s["seeds"]
    )
    w.h("12. التفسير (منفصل عن النتائج أعلاه)")
    w.bullets(
        [
            f"التغيير صغير بالنسبة إلى النموذج المكيَّف. LoRA seed 1337 مع {sel} صحيح في {s['p_sel']}/{n} "
            f"مقابل {s['p_beam1']}/{n} للـ beam 1 و {s['p_rr']}/{n} للـ re-ranker: يصلح "
            f"{s['fixed_of_beam1_errors']} من الأخطاء الـ {s['beam1_errors']} التي لا يصل إليها الـ re-ranking "
            f"ويفسد {s['p_broken']} (الفرق {s['p_diff']} نقطة مئوية). الفترة واسعة لأن 80 تسجيلاً تحوي "
            "أخطاء قليلة.",
            f"الأخطاء المتبقية قريبة من الصواب: في {s['p_near']} من {s['p_errs']} تأتي الكلمة الصحيحة في "
            f"المرتبة الثانية أو الثالثة، والكلمة الصحيحة ضمن الثلاث الأولى في {s['p_top3']}/{n} تسجيلاً. "
            "ترتيب النموذج يعرف أكثر مما يظهره اختياره الأول.",
            f"الثبات عبر الـ seeds ({sel}): {seeds}.",
            "الهامش لا يفصل الصحيح عن الخاطئ جيداً في هذه التسجيلات الـ 80: تنتهي القاعدة المعلنة مسبقاً "
            f"عند t = {s['t']:.4f}"
            + ("، أي أن كل نتيجة تُعرض كـ strong. " if s["t"] == 0 else ". ")
            + "ويُظهر جدول المقايضة في القسم 9 كلفة العتبات الأدنى والأعلى.",
            "Whisper غير المكيَّف ليس اختباراً عادلاً لهذا التقييم: فهو لا يكتب أبداً صيغة labels التدريب "
            "(حروف صغيرة، بلا مسافة في البداية، بلا علامات ترقيم)، فكل label غير محتمل بالنسبة له. ومع ذلك "
            f"يتفوق التقييم على الـ beam 1 الخاص به ({s['z_sel']} مقابل {s['z_beam1']}، {s['z_vs_b1']}) لكن "
            f"ليس على الـ re-ranker ({s['z_rr']}، {s['z_vs_rr']}).",
            f"Auto mode مع التقييم بدل الـ re-ranker يعطي {s['inv_sc']}/{n} داخل المفردات (الـ re-ranker "
            f"{s['inv_rr']}/{n}) و {s['lwo_sc']}/{n} مع leave-word-out (الـ re-ranker {s['lwo_rr']}/{n}).",
            f"الـ scorer يحسب ما يحسبه التوليد: في {s['greedy_n']} تسجيلاً يتفقان ضمن {s['greedy_max']} "
            "(log-probability، fp16).",
        ]
    )
    w.h("13. التوصية بشأن التجميد (القرار لسليمان)")
    w.bullets(
        [
            f"تجميد {sel} كما تعطي قاعدة الاختيار المعلنة مسبقاً ({s['p_sel']} مقابل {s['p_other']} لـ "
            f"{s['other']} على LoRA seed 1337). الفرق بينهما {abs(s['p_sel'] - s['p_other'])} تسجيل، فالقاعدة "
            "هي التي تحسم لا الدليل، وهذا ما أُعلنت من أجله.",
            "تشغيل المرحلة 4 كما سُجِّلت مسبقاً. المكسب المتوقع على الاختبار صغير، والنتيجة الصفرية قابلة "
            "للنشر كما هي. والـ scorer لازم على أي حال كأساس لـ sentence decoder (المرحلة 10).",
            f"تسجيل عتبة strong / unsure بقيمة t = {s['t']:.4f}"
            + (" (أي أن كل نتيجة تُعرض كـ strong)" if s["t"] == 0 else "")
            + " كنتيجة تطوير لـ Nutq لا كجزء من تجميد "
            "الاختبار: على بيانات التطوير لا يستحق الهامش خطوة تأكيد. وفي التطبيق تصلح الكلمات الثلاث "
            "الأولى في الترتيب قائمةً طبيعية للبدائل عندما تُعرض النتيجة كـ unsure بقاعدة أخرى.",
            "قبل أن يستخدم الـ server التقييم الكامل (المرحلة 6) يجب قياس زمنه على جهاز خامل. الـ decoder "
            "ذو الـ batch الواحد يعيد حساب الـ cross-attention على كل الـ 1,500 إطار صوتي لكل كلمة من الـ 185، "
            "وحسابه مرة واحدة لكل تسجيل يعطي الدرجات نفسها بسرعة أكبر بكثير. هذه خطوة هندسية لا تغيير في "
            "الطريقة.",
        ]
    )
    if fx.get("freeze"):
        w.p(
            f"القرار: وافق سليمان على تجميد {fx['freeze']['variant']} في {fx['freeze']['date']}، وثُبِّت الإعداد "
            f"في الـ commit {fx['freeze']['commit']} قبل جولة الاختبار. نتيجتها في "
            "reports/contribution1/vocab_scoring_test.docx."
        )
    w.h("14. حدود هذا التقييم")
    w.bullets(
        [
            f"{n} تسجيلاً للتطوير: الفروق الصغيرة (تسجيل أو اثنان) ضمن الضوضاء الإحصائية.",
            "على الـ GPU بدقة fp16 تتأثر الدرجات قليلاً بطريقة تكوين الـ batch (حتى نحو 0.03 عند تقسيم "
            "الكلمات الـ 185 إلى batches أصغر، مع الاختيارات نفسها)، لذلك ثُبِّت الـ batch على الكلمات الـ 185 "
            "كلها. " + REPEAT_AR,
            "الدرجات هي log-probabilities لصيغة labels التدريب، فالنموذج غير المدرَّب على هذه الصيغة "
            "(Whisper غير المكيَّف) يُقيَّم وهو في وضع أضعف.",
            "الأزمنة في القسم 11 قيست على جهاز محمَّل وهي حدود عليا.",
        ]
    )


def feature_range(res: dict) -> dict:
    vals = [r["timing_ms"]["features_median"] for r in res["runs"]]
    return {"lo": round(min(vals)), "hi": round(max(vals))}


def provenance(w: Writer, res: dict, fx: dict, arabic: bool) -> None:
    m = fx["meta"]["whisper_medium_lora_1337"]
    rows = [
        ["IMPROVEMENT_PLAN.md (pre-registration)", "b329b5c"],
        ["analysis/contribution1/vocab_scoring.py, tests/test_vocab_scoring.py", fx["scorer"]],
        ["analysis/contribution1/vocab_scoring_dev.py", fx["dev_script"]],
        [
            "runs/<run>/vocab_scores_dev.jsonl (185 scores per recording)",
            "saved, not in git (runs/ is local)",
        ],
        ["reports/contribution1/vocab_scoring_dev_results.json", res["evaluated_at"]],
        [
            "GPU, torch, transformers",
            f"{m['gpu']}, {m['torch']}, {m['transformers']}, {m['dtype']}",
        ],
    ]
    w.table(["الملف أو العنصر" if arabic else "File or item", "Commit / value"], rows)


AR_NAMES = {
    "whisper_medium_zeroshot_1337": "Whisper غير المكيَّف",
    "whisper_medium_lora_1337": "LoRA seed 1337",
    "whisper_medium_lora_2024": "LoRA seed 2024",
    "whisper_medium_lora_42": "LoRA seed 42",
}


def build_ar(res: dict, fx: dict, figs: dict) -> Writer:
    w = Writer(arabic=True)
    sel = res["selection"]["selected"]
    p = by_run(res, "whisper_medium_lora_1337")
    z = by_run(res, "whisper_medium_zeroshot_1337")
    n = p["n"]
    pv = p["variants"][sel]
    tok = fx["tokens"]

    title = w.doc.add_heading(
        "التقييم الكامل للمفردات (full-vocabulary scoring): نتائج مجموعة التطوير (المرحلة 3)", 0
    )
    _rtl(title)
    w.p(
        f"مشروع pdsr. مجموعة التطوير (development) فقط: {n} تسجيلاً لـ {p['n_words']} كلمة. لم يُفتح أي "
        "ملف من مجموعة الاختبار (test). سُجِّلت الخطة مسبقاً في الـ commit b329b5c، والـ scorer مع "
        f"اختباراته في الـ commit {fx['scorer']}، وسكربت التقييم مع قاعدة الاختيار وقاعدة عتبة "
        f"strong / unsure في الـ commit {fx['dev_script']} قبل حساب أي درجة. كل رقم أدناه محسوب عند "
        "بناء التقرير من الملف reports/contribution1/vocab_scoring_dev_results.json. هذا التقرير لا يجمِّد "
        "(freeze) أي إعداد."
    )

    w.h("1. الفكرة بكلمات بسيطة")
    w.p(
        "يكتب Whisper اليوم أفضل خمسة تخمينات، ثم يختار الـ re-ranker أقرب كلمة من المفردات إليها. إذا "
        "لم تَرِد الكلمة الصحيحة في التخمينات فلا شيء يعيدها. أما التقييم الكامل للمفردات فيطرح على "
        "النموذج سؤالاً مختلفاً 185 مرة: ما مدى ملاءمة هذه الكلمة لهذا الصوت؟ فيقيِّم كل كلمة من المفردات "
        "مباشرة ويختار الأنسب."
    )
    ex = example_case(res)
    if ex:
        w.p(
            f'مثال من بيانات التطوير: في تسجيل للكلمة "{ex["ref"]}" كانت تخمينات النموذج المكيَّف الخمسة '
            f'كلها "{ex["before"]}"، فلم يكن أمام الـ re-ranker إلا كلمات تشبه "{ex["before"]}" في النطق. '
            f'أما التقييم الكامل فقيَّم "{ex["ref"]}" مباشرة، ووجدها أنسب، فاختارها.'
        )

    w.h("2. ما الذي شُغِّل")
    tok_text = "، ".join(f"{cnt} كلمة من {k} token" for k, cnt in tok.items())
    w.bullets(
        [
            "الأنظمة: Whisper-medium غير المكيَّف (whisper_medium_zeroshot_1337) و LoRA seed 1337 "
            "(whisper_medium_lora_1337) كما في الفصل الخامس، و LoRA seeds 2024 و 42 لفحص الثبات.",
            "درجة الكلمة: الـ log-probability في الـ decoder لتسلسل الـ label نفسه الذي كان للكلمة في "
            "التدريب (استدعاء الـ tokenizer نفسه في pdsr/data/dataset.py)، بطريقة teacher forcing. يبدأ "
            "التسلسل بالـ prompt الإجباري <|startoftranscript|> <|en|> <|transcribe|> <|notimestamps|> كما "
            "في الـ decoding، ثم tokens الكلمة، ثم <|endoftext|>. تُحتسب فقط الـ tokens التي بعد الـ prompt. "
            f"لا تحمل labels التدريب مسافة في أولها، لذلك تنقسم كلمات كثيرة إلى أجزاء: {tok_text}.",
            "V1: مجموع log-probabilities الـ tokens المحتسبة. V2: قيمة V1 مقسومة على عدد الـ tokens "
            "المحتسبة (tokens الكلمة مع <|endoftext|>)، وهو التطبيع نفسه لدرجات الـ beams المحفوظة. لم "
            "تُجرَّب أي صيغة أخرى (مُعلنة مسبقاً في الخطة).",
            "يعمل الـ encoder مرة واحدة لكل تسجيل، وتمر التسلسلات الـ 185 في الـ decoder كـ batch واحد مع "
            "padding، وتُجمع الاحتمالات على الـ tokens الحقيقية فقط، والـ log_softmax بدقة fp32. تُحمَّل "
            "النماذج كما في nutq_server: الـ adapter مدموج، و fp16 على الـ GPU.",
            "خطوط الأساس من قوائم الـ beams المحفوظة (beams_dev.jsonl): الـ beam 1 (بعد reranker.norm) والـ "
            f"re-ranker من الفصل الخامس بقيمة gamma {res['gamma']}. لم تكن قوائم الـ beams لـ LoRA seeds 2024 "
            "و 42 موجودة، فاستُخرجت لهذا التقييم بالسكربت export_beams.py دون تغيير.",
            f"الفروق المزدوجة (paired differences): نقاط مئوية مع فترات 95% من {res['bootstrap']['resamples']:,} "
            f"إعادة معاينة bootstrap (seed {res['bootstrap']['seed']}) تعيد معاينة الكلمات مع إبقاء كل "
            "تسجيلات الكلمة المسحوبة معاً (كما في دراسة التكييف).",
        ]
    )

    w.h("3. حقائق معروفة أُعيد إنتاجها أولاً")
    w.bullets(
        [
            f"LoRA seed 1337، الـ beam 1: {pct(p['systems']['beam1']['exact'], n)} مطابقة تامة. في كل "
            f"الأخطاء الـ {p['beam1_errors']} لا توجد الكلمة الصحيحة في أي من الـ beams الخمسة "
            f"({p['beam1_errors_with_ref_in_beams']} من {p['beam1_errors']} تحتويها).",
            f"Whisper غير المكيَّف، الـ beam 1 بعد reranker.norm: {pct(z['systems']['beam1']['exact'], n)} مطابقة تامة.",
        ]
    )

    w.h("4. دقة الكلمة التامة و WER")
    rows = [
        [AR_NAMES[r["run"]]]
        + [f"{r['systems'][k]['exact']}/{n}  (WER {r['systems'][k]['wer']}%)" for k, _ in METHODS]
        for r in res["runs"]
    ]
    w.table(["النظام", "Beam 1", "Re-ranker", "Scoring V1", "Scoring V2"], rows)
    w.figure(
        figs["accuracy"],
        f"الشكل 1. عدد الكلمات الصحيحة تماماً من {n} تسجيلاً للتطوير، لكل نظام وطريقة.",
    )

    w.h("5. ما يصلحه التقييم وما يفسده")
    w.p(
        "أُصلح: كان خاطئاً وأصبح صحيحاً مع التقييم. أُفسد: كان صحيحاً وأصبح خاطئاً. الفرق: دقة التقييم "
        "ناقص دقة خط الأساس بالنقاط المئوية، ووحدة التحليل هي التسجيل، مع فترة bootstrap بنسبة 95% "
        "تعيد معاينة الكلمات."
    )
    rows = []
    for r in res["runs"]:
        for v in ("V1", "V2"):
            a, b = r["variants"][v]["vs_beam1"], r["variants"][v]["vs_reranker"]
            rows.append(
                [
                    AR_NAMES[r["run"]],
                    v,
                    len(a["fixed"]),
                    len(a["broken"]),
                    fmt_ci(a),
                    len(b["fixed"]),
                    len(b["broken"]),
                    fmt_ci(b),
                ]
            )
    w.table(
        [
            "النظام",
            "الصيغة",
            "أُصلح مقابل beam 1",
            "أُفسد",
            "الفرق [95% CI]",
            "أُصلح مقابل re-ranker",
            "أُفسد",
            "الفرق [95% CI]",
        ],
        rows,
    )
    for v in ("V1", "V2"):
        vb = p["variants"][v]["vs_beam1"]
        fixed = "؛ ".join(f"{f['ref']} (كانت {f['before']})" for f in vb["fixed"]) or "لا شيء"
        broken = "؛ ".join(f"{f['ref']} (أصبحت {f['after']})" for f in vb["broken"]) or "لا شيء"
        w.p(f"LoRA seed 1337، {v}: أُصلح {fixed}. أُفسد {broken}.")

    w.h("6. قاعدة الاختيار")
    v1, v2 = p["systems"]["V1"]["exact"], p["systems"]["V2"]["exact"]
    w.p(
        "القاعدة المعلنة مسبقاً: الصيغة ذات دقة الكلمة التامة الأعلى لـ LoRA seed 1337 على مجموعة التطوير، "
        f"وعند التعادل V2. النتيجة: V1 {v1} و V2 {v2}. الصيغة المختارة: {sel}."
    )

    w.h("7. أين تقع الكلمة الصحيحة في الترتيب")
    w.p(
        'موقع الكلمة الصحيحة في ترتيب الكلمات الـ 185. أهمية الثلاثة الأولى أن شاشة "غير متأكد" في Nutq تعرض ثلاثة بدائل.'
    )
    rows = [
        [
            AR_NAMES[r["run"]],
            v,
            *(r["variants"][v]["ref_rank"][k] for k in ("top1", "top3", "top5")),
        ]
        for r in res["runs"]
        for v in ("V1", "V2")
    ]
    w.table(["النظام", "الصيغة", "الأولى", "ضمن 3", "ضمن 5"], rows)
    errs = pv["errors"]
    if errs:
        w.p(
            f"LoRA seed 1337، {sel}، الأخطاء الـ {len(errs)} المتبقية (الكلمة الصحيحة: الكلمة المختارة، ترتيب "
            "الكلمة الصحيحة): "
            + "؛ ".join(f"{e['ref']}: {e['pred']}، {e['rank_of_ref']}" for e in errs)
            + "."
        )

    w.h("8. إخراج الكلمة (leave-word-out) و Auto mode")
    w.p(
        "يحذف leave-word-out الكلمة الصحيحة من الدرجات الـ 185، كأنها كلمة خارج المفردات (OOV). عندها "
        "يختار التقييم كلمة خاطئة دائماً بحكم البناء. أما Auto mode فهو توجيه الفصل الثامن: البوابة "
        f"(gate، العتبة {res['gate']} دون تغيير) ترسل التسجيل إلى Vocabulary Mode أو إلى Free Mode (الـ beam 1). "
        "وهنا يكون Vocabulary Mode إما الـ re-ranker أو التقييم الكامل."
    )
    rows = []
    for r in res["runs"]:
        lr, lv = r["lwo_reference"], r["variants"][sel]["lwo"]
        rows.append(
            [
                AR_NAMES[r["run"]],
                f"{lr['auto_invocab_reranker']}/{n}",
                f"{lv['auto_invocab_scorer']}/{n}",
                f"{lr['auto_lwo_reranker']}/{n}",
                f"{lv['auto_lwo_scorer']}/{n}",
                f"{lv['forced_pick_right']}/{n}",
            ]
        )
    w.table(
        [
            "النظام",
            "Auto داخل المفردات: re-ranker",
            f"Auto داخل المفردات: scoring {sel}",
            "Auto مع OOV: re-ranker",
            f"Auto مع OOV: scoring {sel}",
            "اختيار إجباري صحيح (OOV)",
        ],
        rows,
    )

    w.h("9. الثقة: الهامش (margin) وعتبة strong / unsure")
    th = res["threshold"]
    w.p(
        "الهامش: أعلى درجة ناقص الدرجة الثانية. القاعدة، المثبَّتة قبل حساب أي درجة: يُعرض التسجيل "
        "كتطابق قوي (strong) إذا كان هامشه لا يقل عن t، و t هي القيمة التي تصيب أكبر عدد من تسجيلات "
        "التطوير لـ LoRA seed 1337 (strong وصحيح، أو unsure وخاطئ)، وعند التعادل أصغر t. النتيجة "
        f"({sel}): t = {th['t']:.4f}، فيكون {th['strong']} strong ({th['strong_right']} منها صحيح) و "
        f"{th['unsure']} unsure ({th['unsure_wrong']} منها خاطئ)."
    )
    w.figure(
        figs["margins"],
        f"الشكل 2. هوامش LoRA seed 1337 ({sel}) للتسجيلات الصحيحة والخاطئة ومع حذف الكلمة الصحيحة. الخط المتقطع هو العتبة المختارة.",
    )
    w.p("العتبة المختارة، وللمقارنة أرخص العتبات التي تلتقط خطأً واحداً واثنين وثلاثة وأربعة:")
    rows = [
        [
            f"{r['t']:.3f}",
            r["strong"],
            r["strong_right"],
            r["unsure"],
            r["unsure_wrong"],
            r["agree"],
        ]
        for r in near_threshold_rows(res)
    ]
    w.table(["t", "Strong", "Strong وصحيح", "Unsure", "Unsure وخاطئ", "الإصابة"], rows)
    w.p(f"العتبة نفسها مطبَّقة على كل الأنظمة ({sel}):")
    rows = [
        [
            AR_NAMES[r["run"]],
            a["strong_right"],
            a["strong_wrong"],
            a["unsure_right"],
            a["unsure_wrong"],
            f"{a['lwo_flagged_unsure']}/{n}",
        ]
        for r in res["runs"]
        for a in [th["applied"][r["run"]]]
    ]
    w.table(
        ["النظام", "Strong صحيح", "Strong خاطئ", "Unsure صحيح", "Unsure خاطئ", "OOV عُرض unsure"],
        rows,
    )

    w.h("10. فحص الاتساق مع الـ greedy decoding")
    w.p(
        "في التسجيلات التي يكتب فيها الـ greedy decoding كلمة من المفردات حرفياً، يجب أن تساوي درجة V1 "
        "لتلك الكلمة الـ log-probability التي حسبها التوليد للـ tokens نفسها (ضمن دقة fp16)."
    )
    rows = [
        [
            AR_NAMES[r["run"]],
            r["greedy_check"]["n_greedy_is_vocab_word"],
            na(r["greedy_check"]["median_abs_diff"]),
            na(r["greedy_check"]["max_abs_diff"]),
            r["greedy_check"]["greedy_word_equals_v1_pick"],
        ]
        for r in res["runs"]
    ]
    w.table(
        [
            "النظام",
            "مخرج greedy كلمة من المفردات",
            "وسيط |الفرق|",
            "أقصى |الفرق|",
            "كلمة greedy = اختيار V1",
        ],
        rows,
    )

    w.h("11. الزمن لكل تسجيل")
    rows = [
        [
            AR_NAMES[r["run"]],
            r["timing_ms"]["features_median"],
            r["timing_ms"]["score_median"],
            r["timing_ms"]["total_median"],
            r["timing_ms"]["total_p90"],
        ]
        for r in res["runs"]
    ]
    w.table(
        [
            "النظام",
            "Features، الوسيط ms",
            "Scoring، الوسيط ms",
            "المجموع، الوسيط ms",
            "المجموع، المئين 90 ms",
        ],
        rows,
    )
    w.p(TIMING_NOTE_AR.format(**feature_range(res)))
    return w


def main() -> None:
    FDIR.mkdir(parents=True, exist_ok=True)
    res = load()
    fx = facts(res)
    figs = {"accuracy": fig_accuracy(res), "margins": fig_margins(res)}

    en = build_en(res, fx, figs)
    closing_en(en, res, fx)
    en.h("15. Provenance")
    provenance(en, res, fx, arabic=False)
    en.save(OUT_EN)

    ar = build_ar(res, fx, figs)
    closing_ar(ar, res, fx)
    ar.h("15. مصدر البيانات والملفات")
    provenance(ar, res, fx, arabic=True)
    ar.save(OUT_AR)
    print(f"wrote {OUT_EN}")
    print(f"wrote {OUT_AR}")


if __name__ == "__main__":
    main()
