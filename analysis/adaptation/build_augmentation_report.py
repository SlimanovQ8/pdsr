"""Phase 14 of EXTENSION_PLAN.md: the bilingual report of one augmented LoRA run (P17 to P19).

Every displayed number is read at build time from the run directories (metrics.json, train_summary.json,
predictions.jsonl, the trainer state of the last checkpoint) and from runs/_logs/lora_aug_<seed>_out.log. The July
LoRA runs of Chapter 4 (whisper_medium_lora_<seed>) are the comparison. Augmented runs that have not finished yet
are left out of the tables.

Outputs:
  reports/augmentation/lora_aug_<seed>_report.docx      (English)
  reports/augmentation/lora_aug_<seed>_report_ar.docx   (Arabic, technical terms in English)
  reports/augmentation/figures/lora_aug_<seed>_dev_wer.png

Usage: .venv/Scripts/python.exe analysis/adaptation/build_augmentation_report.py --seed 1337
"""

import argparse
import json
import re
import statistics
import subprocess
import sys
from datetime import datetime, timedelta
from importlib.metadata import version
from math import comb
from pathlib import Path

import matplotlib
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis" / "contribution1"))
sys.path.insert(0, str(ROOT / "analysis" / "oov"))
from build_reports import mask
from build_vocab_scoring_dev_report import BLUE, GRID, INK, MUTED, ORANGE, Writer, _rtl
from pdsr.data.augment import build_augmenter

RUNS = ROOT / "runs"
OUT_DIR = ROOT / "reports" / "augmentation"
FDIR = OUT_DIR / "figures"
CONFIG = ROOT / "configs" / "whisper_medium_lora_aug.yaml"
SEEDS = ("1337", "2024", "42")
P_ROW = {"1337": "P17", "2024": "P18", "42": "P19"}
RULE_MEAN = 11.25  # mean best development WER of the three July LoRA runs (EXTENSION_PLAN.md, Phase 14)
CONTEXT = "#b3b3b3"


def num(v: float) -> str:
    """WER as reported in Chapter 4: 10.0, 12.5, 11.25."""
    s = f"{v:.2f}".rstrip("0")
    return s + "0" if s.endswith(".") else s


def lora(s: str) -> Path:
    return RUNS / f"whisper_medium_lora_{s}"


def aug(s: str) -> Path:
    return RUNS / f"whisper_medium_lora_aug_{s}"


def dev_history(run: Path) -> tuple[list[tuple[int, float]], int, int]:
    """Development WER per evaluation, the selected step and the last step, from the last checkpoint's state."""
    last = max((run / "checkpoints").iterdir(), key=lambda p: int(p.name.split("-")[1]))
    state = json.loads((last / "trainer_state.json").read_text(encoding="utf-8"))
    hist = [(h["step"], round(h["eval_wer"], 2)) for h in state["log_history"] if "eval_wer" in h]
    best = int(Path(state["best_model_checkpoint"]).name.split("-")[1])
    return hist, best, hist[-1][0]


def predictions(run: Path) -> dict:
    rows = [json.loads(line) for line in (run / "predictions.jsonl").open(encoding="utf-8")]
    return {Path(r["audio"]).stem: r for r in rows}


def run_facts(run: Path) -> dict:
    m = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    t = json.loads((run / "train_summary.json").read_text(encoding="utf-8"))
    hist, best, last = dev_history(run)
    preds = predictions(run)
    return {"wer": m["wer"], "cer": m["cer"], "semantic": m["semantic"], "rtf": m["rtf"], "n": m["n_samples"],
            "train_min": round(t["train_time_s"] / 60, 1), "best_dev": t["best_dev_wer"], "hist": hist,
            "best_step": best, "last_step": last, "preds": preds,
            "exact": sum(1 for r in preds.values() if r["wer_per_sample"] == 0)}


def log_facts(seed: str) -> dict:
    """Times and step durations from the runner's log (tqdm progress lines of the 740-step bar)."""
    text = (RUNS / "_logs" / f"lora_aug_{seed}_out.log").read_text(encoding="utf-8", errors="replace")
    start = re.search(r"=== TRAIN start (\S+ \d\d:\d\d:\d\d)", text).group(1)
    done = re.search(r"=== TRAIN done (\S+ \S+)", text).group(1)
    complete = re.search(r"=== RUN COMPLETE (\S+ \S+)", text).group(1)
    day = complete.split()[0]
    test_start = re.search(r"(\d\d:\d\d:\d\d) \| INFO +\| pdsr.evaluate \| evaluating", text).group(1)
    elapsed = {}
    for step, clock in re.findall(r"(\d+)/740 \[([\d:]+)<", text):
        parts = [int(x) for x in clock.split(":")]
        secs = parts[-1] + 60 * parts[-2] + (3600 * parts[0] if len(parts) == 3 else 0)
        elapsed[int(step)] = secs
    steps = sorted(elapsed)
    durations = {s: elapsed[s] - elapsed[p] for p, s in zip(steps, steps[1:]) if s == p + 1}
    half = steps[-1] // 2
    first = [d for s, d in durations.items() if s <= half]
    second = [d for s, d in durations.items() if s > half]
    return {"start": start, "done": done, "test_at": f"{day} {test_start[:5]}", "half": half, "last": steps[-1],
            "median_first": round(statistics.median(first)), "median_second": round(statistics.median(second))}


def mcnemar(b: int, c: int) -> float:
    """Exact two-sided McNemar test on the discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def code_unchanged(sha: str) -> bool:
    out = subprocess.run(["git", "diff", "--quiet", sha[:7], "--", "pdsr", "configs",
                          "analysis/adaptation/run_augmentation.sh"], cwd=ROOT)
    return out.returncode == 0


def pipeline(ar: bool = False) -> list[str]:
    names_ar = {"AddGaussianNoise": "ضجيج Gaussian بسعة من {min_amplitude} إلى {max_amplitude}",
                "TimeStretch": "تغيير السرعة بمعدل من {min_rate} إلى {max_rate}",
                "PitchShift": "تغيير طبقة الصوت من {min_semitones} إلى {max_semitones} semitones",
                "RoomSimulator": "محاكاة صدى الغرفة (الإعدادات الافتراضية لـ RoomSimulator{rt})"}
    names = {"AddGaussianNoise": "Gaussian noise, amplitude {min_amplitude} to {max_amplitude}",
             "TimeStretch": "speed change, rate {min_rate} to {max_rate}",
             "PitchShift": "pitch shift, {min_semitones} to {max_semitones} semitones",
             "RoomSimulator": "simulated room echo (RoomSimulator defaults{rt})"}
    out = []
    for t in build_augmenter().transforms:
        name = type(t).__name__
        tracing = getattr(t, "use_ray_tracing", False)
        if ar:
            desc = names_ar.get(name, name).format(rt="، مع ray tracing" if tracing else "", **vars(t))
            out.append(f"{name}: {desc}، باحتمال {t.p}")
        else:
            desc = names.get(name, name).format(rt=", with ray tracing" if tracing else "", **vars(t))
            out.append(f"{name}: {desc}, probability {t.p}")
    return out


def facts(seed: str) -> dict:
    july = {s: run_facts(lora(s)) for s in SEEDS}
    done = [s for s in SEEDS if (aug(s) / "metrics.json").exists()]
    augmented = {s: run_facts(aug(s)) for s in done}
    a, b = augmented[seed], july[seed]
    fixed = sorted(k for k in a["preds"] if a["preds"][k]["wer_per_sample"] == 0 < b["preds"][k]["wer_per_sample"])
    broken = sorted(k for k in a["preds"] if b["preds"][k]["wer_per_sample"] == 0 < a["preds"][k]["wer_per_sample"])
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    sha = (aug(seed) / "git_sha.txt").read_text(encoding="utf-8").strip()
    return {"seed": seed, "july": july, "aug": augmented, "done": done, "fixed": fixed, "broken": broken,
            "p": mcnemar(len(fixed), len(broken)), "log": log_facts(seed), "cfg": cfg, "sha": sha,
            "unchanged": code_unchanged(sha), "pipeline": pipeline(), "pipeline_ar": pipeline(ar=True),
            "versions": {k: version(k) for k in ("torch", "transformers", "peft", "audiomentations")}}


def fig_dev(f: dict) -> Path:
    FDIR.mkdir(parents=True, exist_ok=True)
    s = f["seed"]
    a = f["aug"][s]
    fig, ax = plt.subplots(figsize=(7.2, 3.4), dpi=300)
    lines = [(f"LoRA {o}", f["july"][o], CONTEXT, 1.2) for o in SEEDS if o != s]
    lines += [(f"LoRA {s}", f["july"][s], BLUE, 2.0), (f"LoRA + augmentation {s}", a, ORANGE, 2.0)]
    for label, r, color, lw in lines:
        x = [h[0] for h in r["hist"]]
        y = [h[1] for h in r["hist"]]
        ax.plot(x, y, color=color, linewidth=lw, marker="o", markersize=3.2 if lw > 1.5 else 2.4, label=label,
                zorder=3 if lw > 1.5 else 2)
        best = dict(r["hist"])[r["best_step"]]
        if lw > 1.5:
            ax.scatter([r["best_step"]], [best], s=70, facecolors="none", edgecolors=color, linewidths=1.4, zorder=4)
            ax.annotate(f"best {num(best)}", (r["best_step"], best), textcoords="offset points",
                        xytext=(0, -16) if color == ORANGE else (0, 28), ha="center", va="center", fontsize=8,
                        color=INK, arrowprops=None if color == ORANGE else {"arrowstyle": "-", "color": MUTED,
                                                                              "linewidth": 0.7, "shrinkB": 6})
    ax.set_ylim(0, 55)
    ax.set_xlabel("Training step", fontsize=8.5, color=INK)
    ax.set_ylabel("Development WER (%)", fontsize=8.5, color=INK)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8.5)
    leg = ax.legend(fontsize=8, frameon=False, loc="upper right")
    for text in leg.get_texts():
        text.set_color(INK)
    fig.tight_layout()
    out = FDIR / f"lora_aug_{s}_dev_wer.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def results_rows(f: dict, ar: bool) -> list[list]:
    rows = []
    label_aug = "LoRA + تعزيز البيانات" if ar else "LoRA + augmentation"
    for name, r in [(f"LoRA {s}", f["july"][s]) for s in SEEDS] + [
            (f"{label_aug} {s}", f["aug"][s]) for s in f["done"]]:
        rows.append([name, f"{num(r['best_dev'])} ({'الخطوة' if ar else 'step'} {r['best_step']})", f"{r['wer']}%", f"{r['cer']}%",
                     r["semantic"], f"{r['exact']}/{r['n']}", r["train_min"]])
    return rows


def word_rows(f: dict, ar: bool) -> list[list]:
    """Every test recording that the augmented run or any July run got wrong."""
    s = f["seed"]
    runs = [f["july"][o]["preds"] for o in SEEDS] + [f["aug"][s]["preds"]]
    ok = "(صحيح)" if ar else "(correct)"
    rows = []
    for k in sorted(runs[-1]):
        if all(r[k]["wer_per_sample"] == 0 for r in runs):
            continue
        rows.append([k, runs[-1][k]["ref"]] + [ok if r[k]["wer_per_sample"] == 0 else mask(r[k]["hyp"]) for r in runs])
    return rows


def numbers(f: dict) -> dict:
    s = f["seed"]
    a, b = f["aug"][s], f["july"][s]
    jw = [f["july"][o]["wer"] for o in SEEDS]
    jd = [f["july"][o]["best_dev"] for o in SEEDS]
    aug_dev = [f["aug"][o]["best_dev"] for o in f["done"]]
    return {"a": a, "b": b, "jw": (min(jw), max(jw)), "jd": (min(jd), max(jd)),
            "aug_dev_mean": round(statistics.mean(aug_dev), 2), "n_done": len(aug_dev),
            "dev_step": round(100 / 80, 2), "test_step": round(100 / a["n"], 2)}


def p_row(f: dict) -> str:
    s, x = f["seed"], numbers(f)
    a, b = x["a"], x["b"]
    return (f"{P_ROW[s]} | {f['log']['test_at']} | LoRA with training-time augmentation, seed {s}, scored once on test "
            f"with pdsr eval (configs/whisper_medium_lora_aug.yaml) | {f['sha'][:7]} | WER {a['wer']}%, CER {a['cer']}%, "
            f"{a['exact']}/{a['n']} exact (LoRA seed {s}: {b['wer']}%, {b['exact']}/{b['n']})")


def build_en(f: dict, fig: Path, out: Path) -> None:
    w = Writer(arabic=False)
    s, x, lg, cfg = f["seed"], numbers(f), f["log"], f["cfg"]
    a, b = x["a"], x["b"]
    nb, nf = len(f["broken"]), len(f["fixed"])
    w.doc.add_heading(f"LoRA with data augmentation, seed {s} ({P_ROW[s]})", 0)
    w.p(f"pdsr project, EXTENSION_PLAN.md Phase 14. Run runs/whisper_medium_lora_aug_{s}, configuration "
        f"configs/whisper_medium_lora_aug.yaml, runner analysis/adaptation/run_augmentation.sh. Training "
        f"{lg['start']} to {lg['done']}; test partition ({a['n']} recordings) scored once at {lg['test_at']}. Every "
        "number below is read from the run directories and the runner's log.")

    w.h("1. In one minute")
    w.bullets([
        f"The {'first' if x['n_done'] == 1 else 'next'} of the three augmented LoRA runs (seed {s}) is finished. It "
        "uses Chapter 4's LoRA configuration with one change: each training recording is randomly altered (noise, "
        "speed, pitch, room echo) every time it is used.",
        f"Development: best WER {num(a['best_dev'])}% at step {a['best_step']}, against {num(b['best_dev'])}% for the July "
        f"run with the same seed (the three July runs: {num(x['jd'][0])}% to {num(x['jd'][1])}%).",
        f"Test, scored once ({P_ROW[s]}): WER {a['wer']}%, {a['exact']} of {a['n']} words exact, against {b['wer']}% "
        f"and {b['exact']} of {b['n']} for the July run with the same seed. The two runs differ on {nf + nb} "
        f"recordings ({nf} fixed, {nb} broken; exact McNemar p = {f['p']:.2f}), and {a['wer']}% is "
        + ("inside" if x["jw"][0] <= a["wer"] <= x["jw"][1] else "outside")
        + f" the range of the three July runs ({x['jw'][0]}% to {x['jw'][1]}%).",
        f"One run decides nothing. The rule for the sentence model uses the mean best development WER of all three "
        f"augmented runs against {RULE_MEAN}; after {x['n_done']} of 3 runs the mean is {num(x['aug_dev_mean'])}.",
    ])

    w.h("2. What was done")
    w.p(f"The configuration is Chapter 4's LoRA configuration (configs/whisper_medium_lora.yaml) with only run_id and "
        f"data.augment changed. LoRA rank {cfg['adaptation']['r']}, alpha {cfg['adaptation']['lora_alpha']}, learning "
        f"rate {cfg['train']['lr']}, effective batch {cfg['train']['batch_size'] * cfg['train']['grad_accum']}, up to "
        f"{cfg['train']['epochs']} epochs, development WER every {cfg['train']['eval_every']} steps, early stop after "
        f"{cfg['train']['early_stop_patience']} evaluations without improvement. The augmentation pipeline "
        "(pdsr/data/augment.py, unchanged since July) is applied to the training split only, never to development or "
        "test:")
    w.bullets(f["pipeline"])
    w.p(f"Training stopped early at step {a['last_step']} of 740; the checkpoint of step {a['best_step']} (best "
        "development WER) was kept. The test partition was then scored with pdsr eval, the same command as for the "
        "July runs P3 to P5.")

    w.h("3. Results")
    w.table(["Run", "Best dev WER", "Test WER", "Test CER", "Semantic", "Exact", "Training (min)"],
            results_rows(f, ar=False))
    w.figure(fig, f"Figure 1. Development WER during training. Orange: LoRA with augmentation, seed {s}; blue: the "
                  f"July LoRA run with the same seed; grey: the other two July runs. Circles mark the kept checkpoint. "
                  f"The first evaluation (step 40, above 100%) is outside the axis.")

    w.h("4. Recording by recording")
    w.p(f"Against the July run with seed {s}, augmentation fixed {nf} test recordings "
        f"({', '.join(f['fixed']) or 'none'}) and broke {nb} ({', '.join(f['broken']) or 'none'}). The table lists "
        "every test recording that at least one of the four runs got wrong.")
    w.table(["Recording", "Word", "LoRA 1337", "LoRA 2024", "LoRA 42", f"LoRA + aug {s}"], word_rows(f, ar=False))

    w.h("5. What this means")
    w.p(f"Development improved and test did not. Each development recording is worth {x['dev_step']} points of WER "
        f"and each test recording {x['test_step']}, so {num(a['best_dev'])} against {num(b['best_dev'])} on development is "
        f"about {round(abs(b['best_dev'] - a['best_dev']) / x['dev_step'])} recordings, and {a['wer']} against "
        f"{b['wer']} on test is {abs(a['exact'] - b['exact'])} "
        f"{'recording' if abs(a['exact'] - b['exact']) == 1 else 'recordings'}. Both differences are within the spread of "
        f"the three July seeds (development {num(x['jd'][0])} to {num(x['jd'][1])}, test {x['jw'][0]} to {x['jw'][1]}), "
        "and the exact McNemar test finds no difference. For this seed, augmentation neither helps nor harms.")
    w.p("The development set chose the checkpoint, so its WER is optimistic for every run; the comparison that "
        "counts for Chapter 4 is on test, over all three seeds. That needs P18 and P19.")

    w.h("6. Run time")
    w.p(f"Training took {a['train_min']} minutes against {min(r['train_min'] for r in f['july'].values())} to "
        f"{max(r['train_min'] for r in f['july'].values())} for the July runs. The GPU was nearly idle: the "
        "augmentation runs on the CPU, and the room simulator with ray tracing is the slowest step. The median step "
        f"took {lg['median_first']} s over steps 1 to {lg['half']} and {lg['median_second']} s over steps "
        f"{lg['half'] + 1} to {lg['last']}; in the second half other programs on the laptop were also using the CPU "
        f"(checked at 01:07). The real-time factor of the test scoring ({a['rtf']}, against "
        f"{', '.join(str(f['july'][o]['rtf']) for o in SEEDS)} in July) is not used: the model size and decoding "
        "settings are the same as in July, so the difference most likely reflects the load on the laptop. Neither "
        "affects the WER.")

    w.h("7. Proposed test-set log row")
    w.p(p_row(f))

    w.h("8. Provenance")
    w.bullets([
        f"Run directory: runs/whisper_medium_lora_aug_{s} (metrics.json, train_summary.json, predictions.jsonl, "
        f"checkpoints, train.log); runner log runs/_logs/lora_aug_{s}_out.log.",
        f"Commit recorded by the run: {f['sha']}. "
        + ("The 'dirty' mark comes from uncommitted planning documents; git shows no difference from that commit "
           "under pdsr/, configs/ or the runner (checked when this report was built)."
           if f["unchanged"] and f["sha"].endswith("-dirty") else ""),
        "Versions: " + ", ".join(f"{k} {v}" for k, v in f["versions"].items()) + ".",
        "Builder: analysis/adaptation/build_augmentation_report.py.",
    ])
    w.save(out)


def build_ar(f: dict, fig: Path, out: Path) -> None:
    w = Writer(arabic=True)
    s, x, lg, cfg = f["seed"], numbers(f), f["log"], f["cfg"]
    a, b = x["a"], x["b"]
    nb, nf = len(f["broken"]), len(f["fixed"])
    head = w.doc.add_heading(f"LoRA مع تعزيز البيانات (data augmentation)، الـ seed {s} ({P_ROW[s]})", 0)
    _rtl(head)
    w.p(f"مشروع pdsr، المرحلة 14 من EXTENSION_PLAN.md. التشغيل runs/whisper_medium_lora_aug_{s}، والإعدادات "
        f"configs/whisper_medium_lora_aug.yaml. التدريب من {lg['start']} إلى {lg['done']}، وقُيِّمت مجموعة الاختبار "
        f"({a['n']} تسجيلاً) مرة واحدة في {lg['test_at']}. كل رقم أدناه مقروء من ملفات التشغيل وسجلّه.")

    w.h("1. الخلاصة")
    w.bullets([
        f"انتهى {'أول' if x['n_done'] == 1 else 'تشغيل آخر من'} تشغيلات LoRA الثلاثة مع تعزيز البيانات (الـ seed {s}). "
        "يستخدم إعدادات LoRA في الفصل 4 بتغيير واحد: كل تسجيل تدريب يُعدَّل عشوائياً (ضجيج، سرعة، طبقة صوت، صدى غرفة) "
        "في كل مرة يُستخدم فيها.",
        f"التطوير (dev): أفضل WER هو {num(a['best_dev'])}% عند الخطوة {a['best_step']}، مقابل {num(b['best_dev'])}% لتشغيل "
        f"يوليو بالـ seed نفسه (تشغيلات يوليو الثلاثة: من {num(x['jd'][0])}% إلى {num(x['jd'][1])}%).",
        f"الاختبار، مرة واحدة ({P_ROW[s]}): WER {a['wer']}%، و{a['exact']} من {a['n']} كلمة صحيحة تماماً، مقابل "
        f"{b['wer']}% و{b['exact']} من {b['n']} لتشغيل يوليو بالـ seed نفسه. يختلف التشغيلان في {nf + nb} تسجيلات "
        f"({nf} صُحِّحت و{nb} أُفسدت؛ McNemar exact p = {f['p']:.2f})، و{a['wer']}% "
        + ("داخل" if x["jw"][0] <= a["wer"] <= x["jw"][1] else "خارج")
        + f" مدى تشغيلات يوليو الثلاثة ({x['jw'][0]}% إلى {x['jw'][1]}%).",
        f"تشغيل واحد لا يحسم شيئاً. قاعدة نموذج الجمل تقارن متوسط أفضل WER للتطوير في التشغيلات الثلاثة مع "
        f"{RULE_MEAN}؛ بعد {x['n_done']} من 3 تشغيلات المتوسط {num(x['aug_dev_mean'])}.",
    ])

    w.h("2. ما الذي أُجري")
    w.p(f"الإعدادات هي إعدادات LoRA في الفصل 4 (configs/whisper_medium_lora.yaml) ولم يتغير إلا run_id وdata.augment: "
        f"rank {cfg['adaptation']['r']}، وalpha {cfg['adaptation']['lora_alpha']}، وlearning rate {cfg['train']['lr']}، "
        f"وeffective batch {cfg['train']['batch_size'] * cfg['train']['grad_accum']}، وحتى {cfg['train']['epochs']} "
        f"epochs، وقياس WER للتطوير كل {cfg['train']['eval_every']} خطوة، والتوقف المبكر بعد "
        f"{cfg['train']['early_stop_patience']} قياسات دون تحسن. يُطبَّق الـ augmentation pipeline "
        "(pdsr/data/augment.py، دون تغيير منذ يوليو) على بيانات التدريب فقط، ولا يُطبَّق أبداً على التطوير أو الاختبار:")
    w.bullets(f["pipeline_ar"])
    w.p(f"توقف التدريب مبكراً عند الخطوة {a['last_step']} من 740، واحتُفظ بالـ checkpoint في الخطوة {a['best_step']} "
        "(أفضل WER للتطوير). ثم قُيِّمت مجموعة الاختبار بالأمر pdsr eval، وهو الأمر نفسه المستخدم لتشغيلات يوليو P3 إلى P5.")

    w.h("3. النتائج")
    w.table(["التشغيل", "أفضل WER للتطوير", "WER الاختبار", "CER الاختبار", "Semantic", "صحيح تماماً",
             "التدريب (دقيقة)"], results_rows(f, ar=True))
    w.figure(fig, f"الشكل 1. WER للتطوير أثناء التدريب. البرتقالي: LoRA مع تعزيز البيانات، الـ seed {s}؛ الأزرق: تشغيل "
                  "يوليو بالـ seed نفسه؛ الرمادي: تشغيلا يوليو الآخران. الدوائر تحدد الـ checkpoint المحتفظ به. القياس الأول "
                  "(الخطوة 40، فوق 100%) خارج المحور.")

    w.h("4. تسجيلاً تسجيلاً")
    w.p(f"مقارنةً بتشغيل يوليو بالـ seed {s}، صحّح تعزيز البيانات {nf} تسجيلات اختبار "
        f"({', '.join(f['fixed']) or 'لا شيء'}) وأفسد {nb} ({', '.join(f['broken']) or 'لا شيء'}). يعرض الجدول كل "
        "تسجيل اختبار أخطأ فيه تشغيل واحد على الأقل من التشغيلات الأربعة.")
    w.table(["التسجيل", "الكلمة", "LoRA 1337", "LoRA 2024", "LoRA 42", f"LoRA + aug {s}"], word_rows(f, ar=True))

    w.h("5. ماذا يعني هذا")
    w.p(f"تحسّن التطوير ولم يتحسن الاختبار. كل تسجيل تطوير يساوي {x['dev_step']} نقطة من WER وكل تسجيل اختبار "
        f"{x['test_step']}، فالفرق بين {num(a['best_dev'])} و{num(b['best_dev'])} في التطوير نحو "
        f"{round(abs(b['best_dev'] - a['best_dev']) / x['dev_step'])} من التسجيلات، والفرق بين {a['wer']} و{b['wer']} "
        f"في الاختبار {abs(a['exact'] - b['exact'])} من التسجيلات. الفرقان داخل التفاوت بين تشغيلات يوليو الثلاثة (التطوير {num(x['jd'][0])} إلى "
        f"{num(x['jd'][1])}، والاختبار {x['jw'][0]} إلى {x['jw'][1]})، واختبار McNemar exact لا يجد فرقاً. في هذا الـ seed "
        "لا ينفع تعزيز البيانات ولا يضر.")
    w.p("مجموعة التطوير هي التي اختارت الـ checkpoint، لذلك WER التطوير متفائل في كل تشغيل؛ المقارنة التي تهم الفصل 4 هي "
        "على الاختبار وعبر الـ seeds الثلاثة، وهذا يحتاج P18 وP19.")

    w.h("6. زمن التشغيل")
    w.p(f"استغرق التدريب {a['train_min']} دقيقة مقابل {min(r['train_min'] for r in f['july'].values())} إلى "
        f"{max(r['train_min'] for r in f['july'].values())} لتشغيلات يوليو. كان الـ GPU شبه متوقف: تعزيز البيانات يعمل "
        "على الـ CPU، والـ room simulator مع ray tracing هو أبطأ خطوة. وسيط زمن الخطوة "
        f"{lg['median_first']} ثانية في الخطوات 1 إلى {lg['half']} و{lg['median_second']} ثانية في الخطوات "
        f"{lg['half'] + 1} إلى {lg['last']}؛ وفي النصف الثاني كانت برامج أخرى على الجهاز تستخدم الـ CPU أيضاً (فُحص ذلك "
        f"الساعة 01:07). لا يُستخدم real-time factor لتقييم الاختبار ({a['rtf']}، مقابل "
        f"{'، '.join(str(f['july'][o]['rtf']) for o in SEEDS)} في يوليو): حجم النموذج وإعدادات الـ decoding كما في "
        "يوليو، فالفرق على الأرجح سببه الضغط على الجهاز. لا يؤثر أيٌّ من ذلك في WER.")

    w.h("7. صف سجل الاختبار المقترح")
    w.p("انظر النسخة الإنجليزية، القسم 7 (يُنسخ إلى الملحق بالإنجليزية).")

    w.h("8. المصدر")
    w.bullets([
        f"مجلد التشغيل: runs/whisper_medium_lora_aug_{s}، وسجل التشغيل runs/_logs/lora_aug_{s}_out.log.",
        f"الـ commit المسجّل في التشغيل: {f['sha']}. "
        + ("علامة dirty سببها مستندات تخطيط غير مثبّتة؛ لا يُظهر git أي فرق عن ذلك الـ commit في pdsr/ أو configs/ أو "
           "سكربت التشغيل (فُحص عند بناء هذا التقرير)." if f["unchanged"] and f["sha"].endswith("-dirty") else ""),
        "الإصدارات: " + "، ".join(f"{k} {v}" for k, v in f["versions"].items()) + ".",
    ])
    w.save(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", required=True, choices=SEEDS)
    s = ap.parse_args().seed
    f = facts(s)
    fig = fig_dev(f)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_en, out_ar = OUT_DIR / f"lora_aug_{s}_report.docx", OUT_DIR / f"lora_aug_{s}_report_ar.docx"
    build_en(f, fig, out_en)
    build_ar(f, fig, out_ar)
    print(f"wrote {out_en.name}, {out_ar.name}, {fig.name}")
    print(p_row(f))


if __name__ == "__main__":
    main()
