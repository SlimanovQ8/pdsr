"""Phase 14 of EXTENSION_PLAN.md: the bilingual report across the three augmented LoRA runs (P17 to P19).

No new test-set contact: reads the saved test predictions, metrics and training summaries of the augmented runs
(whisper_medium_lora_aug_<seed>) and of the July LoRA runs of Chapter 4 (whisper_medium_lora_<seed>). The comparison
is the one declared in Phase 14 before the runs: exact-word accuracy and WER against LoRA with the same seed, as a
paired difference with a word-resampled bootstrap interval, computed as in analysis/adaptation/seed_analysis.py (L9).

Outputs:
  reports/augmentation/lora_aug_summary_report.docx      (English)
  reports/augmentation/lora_aug_summary_report_ar.docx   (Arabic, technical terms in English)
  reports/augmentation/figures/lora_aug_summary.png

Usage: .venv/Scripts/python.exe analysis/adaptation/build_augmentation_summary.py
"""

import statistics
import sys
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_augmentation_report import (CONTEXT, FDIR, OUT_DIR, P_ROW, RESTART_NOTE, RULE_MEAN, SEEDS, aug, lora,
                                       mcnemar, num, pipeline, plt, run_facts)
from build_vocab_scoring_dev_report import GRID, INK, MUTED, ORANGE, Writer, _rtl

BOOT_SEED = 20261014  # the seed of the L9 bootstrap, reused so the interval is computed exactly as there
N_BOOT = 10000


def facts() -> dict:
    july = {s: run_facts(lora(s)) for s in SEEDS}
    augmented = {s: run_facts(aug(s)) for s in SEEDS}
    keys = sorted(july[SEEDS[0]]["preds"])
    assert all(sorted(r["preds"]) == keys for r in [*july.values(), *augmented.values()])
    # One reference word per recording and no insertions, so WER is 100 minus exact-word accuracy.
    assert all(r["preds"][k]["wer_per_sample"] <= 100 for r in [*july.values(), *augmented.values()] for k in keys)

    def exact(runs: dict) -> np.ndarray:  # seeds x recordings
        return np.array([[runs[s]["preds"][k]["wer_per_sample"] == 0 for k in keys] for s in SEEDS])

    ej, ea = exact(july), exact(augmented)
    diff = ea.mean(0) - ej.mean(0)
    word_of = [k.rsplit("_s", 1)[0] for k in keys]
    words = sorted(set(word_of))
    by_word = defaultdict(list)
    for i, w in enumerate(word_of):
        by_word[w].append(i)
    rng = np.random.default_rng(BOOT_SEED)
    boots = []
    for _ in range(N_BOOT):
        pick = rng.choice(len(words), len(words), replace=True)
        boots.append(100 * diff[[i for j in pick for i in by_word[words[j]]]].mean())
    lo, hi = np.percentile(boots, [2.5, 97.5])

    per_seed = {}
    for s in SEEDS:
        a, b = augmented[s]["preds"], july[s]["preds"]
        fixed = sum(1 for k in keys if a[k]["wer_per_sample"] == 0 < b[k]["wer_per_sample"])
        broken = sum(1 for k in keys if b[k]["wer_per_sample"] == 0 < a[k]["wer_per_sample"])
        per_seed[s] = {"fixed": fixed, "broken": broken, "p": mcnemar(fixed, broken)}
    nj, na = ej.sum(0), ea.sum(0)
    changed = [(k, july[SEEDS[0]]["preds"][k]["ref"], int(nj[i]), int(na[i])) for i, k in enumerate(keys) if nj[i] != na[i]]
    return {"july": july, "aug": augmented, "n": len(keys), "n_words": len(words), "per_seed": per_seed,
            "diff": 100 * diff.mean(), "lo": lo, "hi": hi, "changed": changed,
            "agree": {name: (int((n == 3).sum()), int(((n > 0) & (n < 3)).sum()), int((n == 0).sum()))
                      for name, n in (("july", nj), ("aug", na))},
            "versions": {k: version(k) for k in ("numpy", "torch", "transformers", "peft", "audiomentations")}}


def means(f: dict) -> dict:
    m = {}
    for name in ("july", "aug"):
        runs = f[name]
        m[name] = {"dev": statistics.mean(runs[s]["best_dev"] for s in SEEDS),
                   "wer": statistics.mean(runs[s]["wer"] for s in SEEDS),
                   "exact": statistics.mean(runs[s]["exact"] for s in SEEDS),
                   "train": (min(runs[s]["train_min"] for s in SEEDS), max(runs[s]["train_min"] for s in SEEDS))}
    return m


def fig_summary(f: dict) -> Path:
    FDIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), dpi=300)
    panels = [("best_dev", "Development: best WER (%)", 14, 2), ("wer", "Test: WER (%)", 24, 4)]
    for ax, (key, title, top, tick) in zip(axes, panels):
        for s in SEEDS:
            ax.plot([0, 1], [f["july"][s][key], f["aug"][s][key]], color=CONTEXT, linewidth=1.4, marker="o",
                    markersize=4, zorder=2, label="One seed" if s == SEEDS[0] else None)
        ax.plot([0, 1], [statistics.mean(f[n][s][key] for s in SEEDS) for n in ("july", "aug")], color=ORANGE,
                linewidth=2.2, marker="o", markersize=5, zorder=3, label="Mean of the three seeds")
        for x, name, ha, dx in ((0, "july", "right", -0.06), (1, "aug", "left", 0.06)):
            at = defaultdict(list)
            for s in SEEDS:
                at[f[name][s][key]].append(s)
            for y, seeds in at.items():
                ax.text(x + dx, y, ", ".join(seeds), ha=ha, va="center", fontsize=7.5, color=MUTED)
        ax.set_xlim(-0.55, 1.55)
        ax.set_ylim(0, top)
        ax.set_yticks(range(0, top + 1, tick))
        ax.set_xticks([0, 1], ["LoRA (July)", "LoRA +\naugmentation"])
        ax.set_title(title, fontsize=8.5, color=INK, loc="left")
        ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=MUTED, labelsize=8)
    leg = fig.legend(*axes[0].get_legend_handles_labels(), fontsize=8, frameon=False, loc="lower center", ncol=2)
    for text in leg.get_texts():
        text.set_color(INK)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    out = FDIR / "lora_aug_summary.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def seed_rows(f: dict, m: dict, mean_label: str) -> list[list]:
    rows = []
    for s in SEEDS:
        j, a, ps = f["july"][s], f["aug"][s], f["per_seed"][s]
        rows.append([s, num(j["best_dev"]), num(a["best_dev"]), f"{j['wer']}%", f"{a['wer']}%",
                     f"{j['exact']}/{j['n']}", f"{a['exact']}/{a['n']}", ps["fixed"], ps["broken"], f"{ps['p']:.2f}"])
    rows.append([mean_label, num(m["july"]["dev"]), num(m["aug"]["dev"]), f"{m['july']['wer']:.1f}%",
                 f"{m['aug']['wer']:.1f}%", f"{m['july']['exact']:.1f}", f"{m['aug']['exact']:.1f}",
                 sum(f["per_seed"][s]["fixed"] for s in SEEDS), sum(f["per_seed"][s]["broken"] for s in SEEDS), ""])
    return rows


def signed(v: float) -> str:
    return f"{v:+.1f}"


def seeds_en(seeds: list[str]) -> str:
    return f"{'seeds' if len(seeds) > 1 else 'seed'} {' and '.join(seeds)}"


def seeds_ar(seeds: list[str]) -> str:
    return f"{'الـ seeds' if len(seeds) > 1 else 'الـ seed'} {' و'.join(seeds)}"


def build_en(f: dict, fig: Path, out: Path) -> None:
    w = Writer(arabic=False)
    m = means(f)
    n, d, lo, hi = f["n"], f["diff"], f["lo"], f["hi"]
    better = [s for s in SEEDS if f["aug"][s]["exact"] > f["july"][s]["exact"]]
    worse = [s for s in SEEDS if f["aug"][s]["exact"] < f["july"][s]["exact"]]
    dev_better = [s for s in SEEDS if f["aug"][s]["best_dev"] < f["july"][s]["best_dev"]]
    dev_same = [s for s in SEEDS if f["aug"][s]["best_dev"] == f["july"][s]["best_dev"]]
    zero_in = lo <= 0 <= hi
    uses = m["aug"]["dev"] < RULE_MEAN
    w.doc.add_heading("LoRA with data augmentation: the three seeds (P17 to P19)", 0)
    w.p("pdsr project, EXTENSION_PLAN.md Phase 14. This report adds no test-set contact: it reads the saved test "
        "predictions of the three augmented runs (P17 to P19, each scored once) and of the three July LoRA runs of "
        "Chapter 4 (P3 to P5). Every number below is computed from the run directories when the report is built.")

    w.h("1. In one minute")
    w.bullets([
        f"All three augmented LoRA runs are finished (seeds {', '.join(SEEDS)}). On test, augmentation got "
        f"{m['aug']['exact']:.1f} of {n} words exact on average against {m['july']['exact']:.1f} for the July LoRA runs "
        f"(WER {m['aug']['wer']:.1f}% against {m['july']['wer']:.1f}%). {seeds_en(better).capitalize()} improved and "
        f"{seeds_en(worse)} got worse.",
        f"The comparison declared before the runs: exact-word accuracy against LoRA with the same seed, averaged over "
        f"the three seeds, {signed(d)} points, 95% bootstrap interval {signed(lo)} to {signed(hi)}. "
        + ("The interval includes zero, so the test partition does not show that augmentation helps, nor that it "
           "harms." if zero_in else
           f"The interval excludes zero, so on the test partition augmentation {'helps' if d > 0 else 'harms'}."),
        f"Development: mean best WER {num(m['aug']['dev'])} against {num(m['july']['dev'])} (better for "
        f"{seeds_en(dev_better)}, the same for {seeds_en(dev_same)}). By the rule fixed before the runs, "
        f"the sentence model is trained {'with' if uses else 'without'} augmentation; the test results play no part "
        "in that choice.",
        f"Training took {m['aug']['train'][0]:.0f} to {m['aug']['train'][1]:.0f} minutes against "
        f"{m['july']['train'][0]:.0f} to {m['july']['train'][1]:.0f} in July: the augmentation runs on the CPU, and the "
        "laptop was in standby for most of each run (section 6 of each seed's report).",
    ])

    w.h("2. What was compared")
    w.p("The augmented runs use Chapter 4's LoRA configuration (configs/whisper_medium_lora.yaml) with one change, "
        "data.augment, in configs/whisper_medium_lora_aug.yaml. The pipeline (pdsr/data/augment.py, unchanged since "
        "July) alters the training recordings only, never development or test:")
    w.bullets(pipeline())
    w.p(f"The test partition has {n} recordings of {f['n_words']} words. As declared in Phase 14, each recording is "
        "scored, for each configuration, as the fraction of the three seeds that recognise it exactly; the "
        f"difference (augmentation minus July LoRA) is averaged over the {n} recordings, with a 95% percentile "
        f"bootstrap interval from {N_BOOT:,} resamples of the {f['n_words']} words, keeping all test recordings of a "
        f"word together. This is the method of the seed analysis of Chapter 4 (analysis/adaptation/seed_analysis.py, "
        f"L9), with its random seed {BOOT_SEED}. Every recording has one reference word and no output has more errors "
        "than words, so WER is 100 minus exact-word accuracy and the WER difference is the same number with the "
        f"opposite sign: {signed(-d)} points ({signed(-hi)} to {signed(-lo)}).")

    w.h("3. Results")
    w.table(["Seed", "Dev LoRA", "Dev + aug", "Test WER LoRA", "Test WER + aug", "Exact LoRA", "Exact + aug",
             "Fixed", "Broken", "McNemar p"], seed_rows(f, m, "Mean"))
    w.p("Dev: best development WER (80 recordings), which also chose each run's checkpoint. Fixed and broken: test "
        "recordings that only the augmented run, or only the July run, got right (exact McNemar test per seed); in the "
        "last row they are totals over the three seeds.")
    w.figure(fig, "Figure 1. Best development WER and test WER of each seed (grey, labelled with the seed) and their "
                  "mean (orange), for the July LoRA runs and with augmentation. Both axes start at zero.")

    ja, aa = f["agree"]["july"], f["agree"]["aug"]
    gained = [c for c in f["changed"] if c[3] > c[2]]
    lost = [c for c in f["changed"] if c[3] < c[2]]
    w.h("4. Across the seeds")
    w.p(f"The July LoRA runs recognised {ja[0]} test recordings exactly in all three seeds, {ja[1]} in one or two and "
        f"{ja[2]} in none; with augmentation the counts are {aa[0]}, {aa[1]} and {aa[2]}. The table lists the "
        f"{len(f['changed'])} recordings whose number of correct seeds changed: {len(gained)} gained "
        f"{sum(c[3] - c[2] for c in gained)} correct seeds and {len(lost)} lost {sum(c[2] - c[3] for c in lost)}, a net "
        f"{sum(c[3] - c[2] for c in f['changed']):+d} over three seeds, which is the {signed(d)} points above.")
    w.table(["Recording", "Word", "LoRA: seeds exact (of 3)", "LoRA + aug: seeds exact (of 3)"],
            [[k, ref, nj, na] for k, ref, nj, na in f["changed"]])

    w.h("5. What this means")
    w.p(f"On test, augmentation recognised about {abs(d) * n / 100:.1f} more of the {n} words per seed. The interval "
        f"runs from about {abs(lo) * n / 100:.1f} {'fewer' if lo < 0 else 'more'} to {abs(hi) * n / 100:.1f} "
        f"{'more' if hi > 0 else 'fewer'} words, so "
        + ("a gain of this size cannot be told apart from chance with this test partition. " if zero_in else
           "the difference is unlikely to be chance alone. ")
        + f"The augmented runs also vary more between seeds (test WER {min(f['aug'][s]['wer'] for s in SEEDS)}% to "
        f"{max(f['aug'][s]['wer'] for s in SEEDS)}%, against {min(f['july'][s]['wer'] for s in SEEDS)}% to "
        f"{max(f['july'][s]['wer'] for s in SEEDS)}% in July), and a run is not exactly repeatable even with the same "
        "seed (seed 42 report, section 2).")
    w.p(f"Development moved more clearly (mean {num(m['july']['dev'])} to {num(m['aug']['dev'])}), but the "
        "development set chose each checkpoint, so its WER is optimistic for every run; that is why the comparison "
        "for Chapter 4 is on test. In short: with the July pipeline, augmentation did not measurably change test "
        "accuracy; the estimate favours it by about one word in 68, and development favours it more.")

    w.h("6. Decision for the sentence model")
    w.p("The rule, fixed in Phase 14 before the runs: the sentence model uses augmentation if the mean best "
        "development WER of the three augmented runs is lower than that of the three LoRA runs of Chapter 4 "
        f"({', '.join(num(f['july'][s]['best_dev']) for s in SEEDS)}, mean {num(RULE_MEAN)}); otherwise it does not. "
        f"The augmented runs give {', '.join(num(f['aug'][s]['best_dev']) for s in SEEDS)}, mean "
        f"{num(m['aug']['dev'])}, so the sentence model is trained {'with' if uses else 'without'} augmentation. "
        "The test results play no part in this. " + ("For seed 42, the stopped first attempt (best 8.75) would give "
                                                     "the same answer." if "42" in RESTART_NOTE else ""))

    w.h("7. Provenance")
    w.bullets([
        "Runs: runs/whisper_medium_lora_aug_<seed> and runs/whisper_medium_lora_<seed> (metrics.json, "
        "train_summary.json, predictions.jsonl, checkpoints). Per-seed reports: "
        "reports/augmentation/lora_aug_<seed>_report{,_ar}.docx.",
        "No test-set contact: the predictions were saved when P17 to P19 and P3 to P5 were scored. No new row for the "
        "test-set log.",
        "Versions: " + ", ".join(f"{k} {v}" for k, v in f["versions"].items()) + ".",
        "Builder: analysis/adaptation/build_augmentation_summary.py.",
    ])
    w.save(out)


def build_ar(f: dict, fig: Path, out: Path) -> None:
    w = Writer(arabic=True)
    m = means(f)
    n, d, lo, hi = f["n"], f["diff"], f["lo"], f["hi"]
    better = [s for s in SEEDS if f["aug"][s]["exact"] > f["july"][s]["exact"]]
    worse = [s for s in SEEDS if f["aug"][s]["exact"] < f["july"][s]["exact"]]
    dev_better = [s for s in SEEDS if f["aug"][s]["best_dev"] < f["july"][s]["best_dev"]]
    dev_same = [s for s in SEEDS if f["aug"][s]["best_dev"] == f["july"][s]["best_dev"]]
    zero_in = lo <= 0 <= hi
    uses = m["aug"]["dev"] < RULE_MEAN
    head = w.doc.add_heading("LoRA مع تعزيز البيانات (data augmentation): الـ seeds الثلاثة (P17 إلى P19)", 0)
    _rtl(head)
    w.p("مشروع pdsr، المرحلة 14 من EXTENSION_PLAN.md. لا يلمس هذا التقرير مجموعة الاختبار من جديد: يقرأ التنبؤات "
        "المحفوظة لتشغيلات تعزيز البيانات الثلاثة (P17 إلى P19، كل منها قُيِّم مرة واحدة) ولتشغيلات LoRA الثلاثة في "
        "يوليو من الفصل 4 (P3 إلى P5). كل رقم أدناه يُحسب من ملفات التشغيل عند بناء التقرير.")

    w.h("1. الخلاصة")
    w.bullets([
        f"اكتملت تشغيلات LoRA الثلاثة مع تعزيز البيانات (الـ seeds {'، '.join(SEEDS)}). على الاختبار، أصاب تعزيز البيانات "
        f"{m['aug']['exact']:.1f} من {n} كلمة تماماً في المتوسط، مقابل {m['july']['exact']:.1f} لتشغيلات LoRA في يوليو "
        f"(WER {m['aug']['wer']:.1f}% مقابل {m['july']['wer']:.1f}%). تحسّنت النتيجة في {seeds_ar(better)} "
        f"وساءت في {seeds_ar(worse)}.",
        f"المقارنة المعلنة قبل التشغيلات: دقة الكلمة الصحيحة تماماً مقابل LoRA بالـ seed نفسه، متوسطةً على الـ seeds "
        f"الثلاثة، {signed(d)} نقطة، بفترة bootstrap عند 95% من {signed(lo)} إلى {signed(hi)}. "
        + ("الفترة تشمل الصفر، فمجموعة الاختبار لا تُظهر أن تعزيز البيانات ينفع، ولا أنه يضر." if zero_in else
           f"الفترة لا تشمل الصفر، فتعزيز البيانات {'ينفع' if d > 0 else 'يضر'} على مجموعة الاختبار."),
        f"التطوير (dev): متوسط أفضل WER هو {num(m['aug']['dev'])} مقابل {num(m['july']['dev'])} (أفضل في "
        f"{seeds_ar(dev_better)}، ومساوٍ في {seeds_ar(dev_same)}). وبحسب القاعدة المحددة قبل التشغيلات، "
        f"يُدرَّب نموذج الجمل {'مع' if uses else 'دون'} تعزيز البيانات؛ ولا دور لنتائج الاختبار في هذا الاختيار.",
        f"استغرق التدريب من {m['aug']['train'][0]:.0f} إلى {m['aug']['train'][1]:.0f} دقيقة مقابل "
        f"{m['july']['train'][0]:.0f} إلى {m['july']['train'][1]:.0f} في يوليو: تعزيز البيانات يعمل على الـ CPU، وكان "
        "الجهاز في وضع standby معظم وقت كل تشغيل (القسم 6 من تقرير كل seed).",
    ])

    w.h("2. ما الذي قورن")
    w.p("تستخدم تشغيلات تعزيز البيانات إعدادات LoRA في الفصل 4 (configs/whisper_medium_lora.yaml) بتغيير واحد هو "
        "data.augment، في configs/whisper_medium_lora_aug.yaml. الـ pipeline (pdsr/data/augment.py، دون تغيير منذ "
        "يوليو) يعدّل تسجيلات التدريب فقط، ولا يعدّل التطوير أو الاختبار أبداً:")
    w.bullets(pipeline(ar=True))
    w.p(f"في مجموعة الاختبار {n} تسجيلاً لـ {f['n_words']} كلمة. وكما أُعلن في المرحلة 14، يُعطى كل تسجيل، لكل إعداد، "
        "نسبة الـ seeds الثلاثة التي تتعرف عليه تماماً؛ ثم يؤخذ متوسط الفرق (تعزيز البيانات ناقص LoRA في يوليو) على "
        f"التسجيلات الـ {n}، مع فترة percentile bootstrap عند 95% من {N_BOOT:,} إعادة سحب للكلمات الـ {f['n_words']}، "
        "مع إبقاء كل تسجيلات الكلمة الواحدة معاً. هذه طريقة تحليل الـ seeds في الفصل 4 "
        f"(analysis/adaptation/seed_analysis.py، L9)، بالـ random seed نفسه {BOOT_SEED}. لكل تسجيل كلمة مرجعية واحدة، "
        "ولا يزيد عدد الأخطاء في أي ناتج على عدد الكلمات، فـ WER يساوي 100 ناقص دقة الكلمة الصحيحة تماماً، وفرق WER هو "
        f"الرقم نفسه بالإشارة المعاكسة: {signed(-d)} نقطة ({signed(-hi)} إلى {signed(-lo)}).")

    w.h("3. النتائج")
    w.table(["الـ seed", "Dev LoRA", "Dev + aug", "WER اختبار LoRA", "WER اختبار + aug", "صحيح LoRA",
             "صحيح + aug", "صُحِّح", "أُفسد", "McNemar p"], seed_rows(f, m, "المتوسط"))
    w.p("Dev: أفضل WER للتطوير (80 تسجيلاً)، وهو الذي اختار الـ checkpoint في كل تشغيل. صُحِّح وأُفسد: تسجيلات اختبار "
        "أصابها تشغيل تعزيز البيانات وحده، أو تشغيل يوليو وحده (اختبار McNemar exact لكل seed)؛ وهما في الصف الأخير "
        "مجموعان على الـ seeds الثلاثة.")
    w.figure(fig, "الشكل 1. أفضل WER للتطوير وWER الاختبار لكل seed (بالرمادي، مع رقم الـ seed) ومتوسطها (بالبرتقالي)، "
                  "لتشغيلات LoRA في يوليو ومع تعزيز البيانات. المحوران يبدآن من الصفر.")

    ja, aa = f["agree"]["july"], f["agree"]["aug"]
    gained = [c for c in f["changed"] if c[3] > c[2]]
    lost = [c for c in f["changed"] if c[3] < c[2]]
    w.h("4. عبر الـ seeds")
    w.p(f"تعرّفت تشغيلات LoRA في يوليو على {ja[0]} تسجيلاً من الاختبار تماماً في الـ seeds الثلاثة، وعلى {ja[1]} في "
        f"seed واحد أو اثنين، ولم تتعرف على {ja[2]} في أي منها؛ ومع تعزيز البيانات الأعداد {aa[0]} و{aa[1]} و{aa[2]}. "
        f"يعرض الجدول التسجيلات الـ {len(f['changed'])} التي تغيّر عدد الـ seeds الصحيحة فيها: كسب {len(gained)} منها "
        f"{sum(c[3] - c[2] for c in gained)} seeds صحيحة، وخسر {len(lost)} منها {sum(c[2] - c[3] for c in lost)}، أي صافي "
        f"{sum(c[3] - c[2] for c in f['changed']):+d} على ثلاثة seeds، وهو الفرق {signed(d)} نقطة المذكور أعلاه.")
    w.table(["التسجيل", "الكلمة", "LoRA: seeds صحيحة (من 3)", "LoRA + aug: seeds صحيحة (من 3)"],
            [[k, ref, nj, na] for k, ref, nj, na in f["changed"]])

    w.h("5. ماذا يعني هذا")
    w.p(f"على الاختبار، تعرّف تعزيز البيانات على نحو {abs(d) * n / 100:.1f} كلمة إضافية من {n} في كل seed. وتمتد الفترة "
        f"من نحو {abs(lo) * n / 100:.1f} {'كلمة أقل' if lo < 0 else 'كلمة أكثر'} إلى {abs(hi) * n / 100:.1f} "
        f"{'كلمة أكثر' if hi > 0 else 'كلمة أقل'}، "
        + ("فلا يمكن تمييز فرق بهذا الحجم عن الصدفة بمجموعة الاختبار هذه. " if zero_in else
           "فمن غير المرجح أن يكون الفرق صدفة. ")
        + f"وتتفاوت تشغيلات تعزيز البيانات بين الـ seeds أكثر (WER الاختبار من {min(f['aug'][s]['wer'] for s in SEEDS)}% "
        f"إلى {max(f['aug'][s]['wer'] for s in SEEDS)}%، مقابل {min(f['july'][s]['wer'] for s in SEEDS)}% إلى "
        f"{max(f['july'][s]['wer'] for s in SEEDS)}% في يوليو)، ولا يتكرر التشغيل بالضبط حتى بالـ seed نفسه (تقرير الـ "
        "seed 42، القسم 2).")
    w.p(f"تحرّك التطوير بوضوح أكبر (المتوسط من {num(m['july']['dev'])} إلى {num(m['aug']['dev'])})، لكن مجموعة التطوير "
        "هي التي اختارت الـ checkpoint في كل تشغيل، فـ WER التطوير متفائل في كل تشغيل؛ لذلك تكون المقارنة في الفصل 4 على "
        "الاختبار. باختصار: مع الـ pipeline الموجود منذ يوليو، لم يغيّر تعزيز البيانات دقة الاختبار تغييراً يمكن قياسه؛ "
        "التقدير يميل لصالحه بنحو كلمة واحدة من 68، والتطوير يميل لصالحه أكثر.")

    w.h("6. القرار لنموذج الجمل")
    w.p("القاعدة المحددة في المرحلة 14 قبل التشغيلات: يستخدم نموذج الجمل تعزيز البيانات إذا كان متوسط أفضل WER للتطوير "
        "في تشغيلات تعزيز البيانات الثلاثة أقل منه في تشغيلات LoRA الثلاثة في الفصل 4 "
        f"({'، '.join(num(f['july'][s]['best_dev']) for s in SEEDS)}، والمتوسط {num(RULE_MEAN)})؛ وإلا فلا. "
        f"تعطي تشغيلات تعزيز البيانات {'، '.join(num(f['aug'][s]['best_dev']) for s in SEEDS)}، والمتوسط "
        f"{num(m['aug']['dev'])}، فيُدرَّب نموذج الجمل {'مع' if uses else 'دون'} تعزيز البيانات. ولا دور لنتائج الاختبار "
        "في ذلك. " + ("وبالنسبة إلى الـ seed 42، كانت المحاولة الأولى الموقوفة (أفضل قيمة 8.75) ستعطي النتيجة نفسها."
                      if "42" in RESTART_NOTE else ""))

    w.h("7. المصدر")
    w.bullets([
        "التشغيلات: runs/whisper_medium_lora_aug_<seed> وruns/whisper_medium_lora_<seed> (metrics.json "
        "وtrain_summary.json وpredictions.jsonl والـ checkpoints). تقارير كل seed: "
        "reports/augmentation/lora_aug_<seed>_report{,_ar}.docx.",
        "لا تواصل مع مجموعة الاختبار: التنبؤات حُفظت عند تقييم P17 إلى P19 وP3 إلى P5. لا صف جديد في سجل الاختبار.",
        "الإصدارات: " + "، ".join(f"{k} {v}" for k, v in f["versions"].items()) + ".",
        "الـ builder: analysis/adaptation/build_augmentation_summary.py.",
    ])
    w.save(out)


def main() -> None:
    f = facts()
    fig = fig_summary(f)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_en, out_ar = OUT_DIR / "lora_aug_summary_report.docx", OUT_DIR / "lora_aug_summary_report_ar.docx"
    build_en(f, fig, out_en)
    build_ar(f, fig, out_ar)
    print(f"wrote {out_en.name}, {out_ar.name}, {fig.name}")
    print(f"exact-word accuracy, augmentation minus LoRA: {signed(f['diff'])} [{signed(f['lo'])}, {signed(f['hi'])}]")


if __name__ == "__main__":
    main()
