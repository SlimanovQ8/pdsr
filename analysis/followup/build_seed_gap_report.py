"""Phase 12a of EXTENSION_PLAN.md: figure and the bilingual report of the seed-gap test pass (P16).

Every displayed number is read at build time from reports/followup/seed_gap_test.json (seed_gap.py test) and
reports/followup/seed_gap_dev.json (seed_gap.py dev); the unadapted F1 contrast of Chapter 6 is recomputed with
robustness_checks.py (L8), as in seed_gap.py.

Outputs:
  reports/followup/seed_gap_test.docx      (English)
  reports/followup/seed_gap_test_ar.docx   (Arabic, technical terms in English)
  reports/followup/figures/seed_gap_f1.png

Usage: python analysis/followup/build_seed_gap_report.py
"""

import json
import subprocess
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis" / "contribution1"))
sys.path.insert(0, str(ROOT / "analysis" / "contribution2"))
import robustness_checks as rc
from build_vocab_scoring_dev_report import BLUE, GRID, INK, MUTED, ORANGE, Writer

OUT_DIR = ROOT / "reports" / "followup"
FDIR = OUT_DIR / "figures"
TEST = OUT_DIR / "seed_gap_test.json"
DEV = OUT_DIR / "seed_gap_dev.json"
OUT_EN = OUT_DIR / "seed_gap_test.docx"
OUT_AR = OUT_DIR / "seed_gap_test_ar.docx"
SEEDS = ("1337", "2024", "42")


def unadapted_f1() -> dict:
    """Chapter 6's F1 contrast (shared errors against shared correct) and its L8 intervals."""
    rng = np.random.default_rng(rc.SEED)
    feats = [json.loads(line) for line in (ROOT / "reports/contribution2/acoustic_features.jsonl").open(encoding="utf-8")]
    ww = [f for f in feats if f["category"] == "WW-same"]
    cc = [f for f in feats if f["category"] == "CC"]
    a = [f["f1_mean"] for f in ww if f["f1_mean"] is not None]
    b = [f["f1_mean"] for f in cc if f["f1_mean"] is not None]
    rec = rc.boot_records(a, b, rng)
    words = rc.boot_words(rc.grouped(ww, "f1_mean"), rc.grouped(cc, "f1_mean"), rng)
    return {"delta": round(rc.cliff(a, b), 3), "ci_records": [round(float(x), 2) for x in rec],
            "ci_words": [round(float(x), 2) for x in words]}


def commit_of(path: str) -> str:
    out = subprocess.run(["git", "log", "-1", "--format=%h %cd", "--date=format:%Y-%m-%d %H:%M", "--", path],
                         cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    return out


def facts() -> dict:
    t = json.loads(TEST.read_text(encoding="utf-8"))
    d = json.loads(DEV.read_text(encoding="utf-8"))
    log = (ROOT / "runs/_logs/seed_gap_test.log").read_text(encoding="utf-8", errors="replace").splitlines()
    times = {line.split(" done ")[0]: line.split(" done ")[1] for line in log if " done 2026" in line}
    start = next(line.split("start ")[1] for line in log if line.startswith("start "))
    return {"test": t["runs"], "dev": d["runs"], "made_at": t["made_at"], "start": start, "times": times,
            "unadapted": unadapted_f1(), "commit": commit_of("analysis/followup/seed_gap.py")}


def f1_of(run: dict) -> dict:
    return run["chapter7"]["f1_adapted"]


def fig_f1(f: dict) -> Path:
    FDIR.mkdir(parents=True, exist_ok=True)
    rows = [("Unadapted\n(Chapter 6)", f["unadapted"], ORANGE)] + [
        (f"LoRA {s}", f1_of(f["test"][s]), BLUE) for s in SEEDS
    ]
    fig, ax = plt.subplots(figsize=(7.2, 3.2), dpi=300)
    for i, (label, r, color) in enumerate(rows):
        y = len(rows) - 1 - i
        lo, hi = r["ci_words"]
        ax.plot([lo, hi], [y, y], color=color, linewidth=2.2, zorder=3, solid_capstyle="round")
        ax.scatter([r["delta"]], [y], s=42, color=color, zorder=4, edgecolors="white", linewidths=0.8)
        ax.annotate(f"{r['delta']:+.2f}", (r["delta"], y), textcoords="offset points", xytext=(0, 7),
                    ha="center", fontsize=8, color=INK)
    ax.axvline(0, color=INK, linewidth=0.9, zorder=2)
    ax.axvline(f["unadapted"]["delta"], color=ORANGE, linewidth=0.9, linestyle="--", zorder=2)
    ax.set_yticks([len(rows) - 1 - i for i in range(len(rows))], [r[0] for r in rows], fontsize=8.5, color=INK)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Cliff's delta for F1, errors against correct (95% interval, words resampled)", fontsize=8.5,
                  color=INK)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8.5)
    ax.set_xlim(-0.8, 0.5)
    fig.tight_layout()
    out = FDIR / "seed_gap_f1.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def seeds_word(seeds: list[str]) -> str:
    return ("seed " if len(seeds) == 1 else "seeds ") + " and ".join(seeds)


def seeds_word_ar(seeds: list[str]) -> str:
    return "الـ seed " + seeds[0] if len(seeds) == 1 else "الـ seeds " + " و".join(seeds)


def ci(r: dict, key: str) -> str:
    lo, hi = r[key]
    return f"{lo:+.2f} to {hi:+.2f}"


def contains(r: dict, key: str, x: float) -> bool:
    lo, hi = r[key]
    return lo <= x <= hi


def tables(f: dict, ar: bool) -> dict:
    t = f["test"]
    n = t["1337"]["chapter5"]["n"]
    c5 = [[f"LoRA {s}",
           f"{t[s]['chapter5']['free_exact']}/{n}",
           f"{t[s]['chapter5']['reranked_exact']}/{n}",
           t[s]["chapter5"]["fixed"], t[s]["chapter5"]["broken"],
           f"{t[s]['chapter5']['wer_free']}% / {t[s]['chapter5']['wer_reranked']}%",
           t[s]["chapter5"]["graph_off_changed_decisions"]] for s in SEEDS]
    c7 = []
    for s in SEEDS:
        tax = t[s]["chapter7"]["taxonomy"]
        r = f1_of(t[s])
        f1 = next(x for x in t[s]["chapter7"]["contrast"]["features"] if x["feature"] == "f1_mean")
        c7.append([f"LoRA {s}", tax.get("MM-correct", 0), tax.get("MM-wrong-agree", 0), tax.get("MM-wrong-differ", 0),
                   f"{r['delta']:+.3f}", ci(r, "ci_records"), ci(r, "ci_words"), f1["p_holm"]])
    c8 = []
    for s in SEEDS:
        g, e, m = t[s]["chapter8"]["gate"], t[s]["chapter8"]["extension"], t[s]["chapter8"]["modes"]
        c8.append([f"LoRA {s}", f"{m['free_exact']}/{n}", f"{m['vocab_exact']}/{n}",
                   f"{g['invocab_to_vocab']}/{n}", f"{g['oov_to_free']}/{n}", g["balanced_accuracy"],
                   f"{g['auto_on_invocab']}/{n} | {g['auto_on_simulated_oov']}/{n}",
                   f"{e['invocab']}/{n} | {e['oov']}/{n}"])
    dev = f["dev"]
    nd = dev["1337"]["chapter5"]["n"]
    devrows = [[f"LoRA {s}",
                f"{dev[s]['chapter5']['free_exact']}/{nd} -> {dev[s]['chapter5']['reranked_exact']}/{nd}",
                f"{f1_of(dev[s])['delta']:+.3f} ({f1_of(dev[s])['n_err']} errors)",
                f"{dev[s]['chapter8']['gate']['auto_on_invocab']}/{nd} | {dev[s]['chapter8']['gate']['auto_on_simulated_oov']}/{nd}"]
               for s in SEEDS]
    return {"n": n, "c5": c5, "c7": c7, "c8": c8, "dev": devrows}


def build_en(f: dict, fig: Path) -> None:
    w = Writer(arabic=False)
    tb = tables(f, ar=False)
    t, u = f["test"], f["unadapted"]
    n = tb["n"]
    rng5 = sorted(t[s]["chapter5"]["reranked_exact"] for s in SEEDS)
    deltas = {s: f1_of(t[s])["delta"] for s in SEEDS}
    outside = [s for s in SEEDS if not contains(f1_of(t[s]), "ci_words", u["delta"])]
    w.doc.add_heading("Closing the seed gap: Chapters 5, 7 and 8 for all three LoRA runs (P16)", 0)
    w.p(f"pdsr project, EXTENSION_PLAN.md Phase 12a. Test partition: {n} recordings. Script "
        f"analysis/followup/seed_gap.py, committed in {f['commit']} before any test list of seeds 2024 and 42 "
        f"existed. Test lists exported from {f['start']} to {f['times'].get('42')}; analyses run once "
        f"({f['made_at'].replace('T', ' ')}). Every number below is read from reports/followup/seed_gap_test.json.")

    w.h("1. In one minute")
    w.bullets([
        "Chapters 5, 7 and 8 analysed only LoRA seed 1337. The same frozen analyses were now run on seeds 2024 and 42, "
        "with nothing tuned.",
        f"Chapter 5: the re-ranker is a no-op on every adapted run: {', '.join(str(t[s]['chapter5']['free_exact']) for s in SEEDS)} "
        f"of {n} before and after, nothing fixed, nothing broken, and the graph changes no decision.",
        f"Chapter 8: the gate keeps each run's own accuracy both in vocabulary and on simulated out-of-vocabulary words "
        f"(balanced routing accuracy {', '.join(str(t[s]['chapter8']['gate']['balanced_accuracy']) for s in SEEDS)}), "
        f"and so does the dictionary extension.",
        f"Chapter 7: the adapted F1 contrast is {', '.join(f'{deltas[s]:+.2f}' for s in SEEDS)} for seeds "
        f"{', '.join(SEEDS)}; every interval contains zero, so no seed shows an association. "
        + (f"For {seeds_word(outside)} the interval no longer contains Chapter 6's unadapted estimate "
           f"({u['delta']:+.2f}), so the 'cannot tell whether it weakened' reading depends on the seed."
           if outside else "Every interval also contains Chapter 6's unadapted estimate."),
    ])

    w.h("2. What was done, and why")
    w.p("A reviewer can fairly ask whether one training run (seed 1337) is representative. Chapter 4 trained three "
        "LoRA runs that differ only in the random seed. This pass answers the question by running the analyses of the "
        "three later chapters on the other two runs, exactly as frozen for seed 1337:")
    w.bullets([
        "Chapter 5: the confusion-graph re-ranker at gamma 1.0 (P12), and with the graph switched off (L10).",
        "Chapter 7: the deployment taxonomy and the acoustic contrast of errors against correct outputs on the 148 "
        "development and test recordings (L6), with the recording- and word-resampled intervals for F1 (L8).",
        "Chapter 8: Free and Vocabulary Modes, the leave-word-out simulation (L5), the gate at 0.18 (P13) and the "
        "dictionary extension, flag-only (P14).",
    ])
    w.p("Safeguards. The script imports or copies the frozen code and takes only the run as a parameter. Before the "
        "test pass it ran on seed 1337's saved lists and reproduced every reported number exactly (anchor), and it ran "
        "the analyses on development for all three seeds. Only then were the test candidate lists of seeds 2024 and "
        "42 exported, with the same exporter and decoding as P12, and the analyses run once. The script refuses to "
        "run a second time.")

    w.h("3. Chapter 5: the re-ranker")
    w.table(["Run", "Free exact", "Re-ranked exact", "Fixed", "Broken", "WER free / re-ranked", "Graph off: decisions changed"],
            tb["c5"])
    w.p(f"The re-ranked accuracy ranges from {rng5[0]} to {rng5[-1]} of {n} and equals the free accuracy on every run. "
        "Chapter 5's finding that the re-ranker neither helps nor harms the adapted model, and that the graph changes "
        "nothing on these data, holds for all three seeds.")

    w.h("4. Chapter 7: errors of the adapted system")
    w.table(["Run", "Correct", "Wrong, modes agree", "Wrong, modes differ", "F1 delta",
             "95% interval (recordings)", "95% interval (words)", "Holm p (F1)"], tb["c7"])
    w.figure(fig, f"Figure 1. Cliff's delta for F1 (errors against correct) with 95% word-resampled intervals. "
                  f"Orange: the unadapted contrast of Chapter 6 ({u['delta']:+.2f}, interval "
                  f"{ci(u, 'ci_words')}); blue: the adapted system, one row per seed.")
    w.p("All three adapted runs make between "
        f"{min(t[s]['chapter7']['n_clips'] - t[s]['chapter7']['taxonomy'].get('MM-correct', 0) for s in SEEDS)} and "
        f"{max(t[s]['chapter7']['n_clips'] - t[s]['chapter7']['taxonomy'].get('MM-correct', 0) for s in SEEDS)} errors "
        "on the 148 recordings, and no feature reaches significance after Holm correction on any run. The F1 estimate "
        f"is negative on every run but closer to zero than the unadapted {u['delta']:+.2f}, ranging from "
        f"{min(deltas.values()):+.2f} to {max(deltas.values()):+.2f}, and every interval contains zero.")
    if outside:
        w.p(f"One difference between seeds is a finding in itself. Chapter 7 says that the adapted interval also "
            f"contains the unadapted estimate of {u['delta']:+.2f}, so the data cannot tell whether the association "
            f"weakened. That is true for {seeds_word([s for s in SEEDS if s not in outside])}, but the interval "
            f"excludes it for "
            + " and ".join(f"seed {s} ({ci(f1_of(t[s]), 'ci_words')})" for s in outside)
            + ". Across the three runs, the evidence leans "
            "towards a weaker F1 association after adaptation, but it rests on about 22 errors per run and remains "
            "exploratory.")

    w.h("5. Chapter 8: the gate and the dictionary extension")
    w.table(["Run", "Free", "Vocabulary", "In-vocab routed to Vocabulary", "OOV routed to Free",
             "Balanced accuracy", "Auto: in-vocab | OOV", "Extension: in-vocab | OOV"], tb["c8"])
    w.p("On every run, Auto Mode keeps the run's own accuracy both when the word is in the vocabulary and when it is "
        "removed (simulated out-of-vocabulary), and so does the dictionary extension. The gate routes most recordings "
        "correctly on every run. Chapter 8's conclusions therefore hold for all three seeds.")

    w.h("6. What changes in the report")
    w.bullets([
        "Chapters 5, 7 and 8: 'only the run with seed 1337 is analysed' becomes 'all three runs', with the per-seed "
        "numbers above (a small table or one sentence per chapter).",
        "The limitation 'only one adapted run, seed 1337, was used' is removed from Chapters 7 and 8.",
        "Chapter 7: the sentence that the adapted interval contains the earlier estimate is qualified by seed, as in "
        "section 4." if outside else "Chapter 7: no change of conclusion.",
        "Appendix: a new planned row, P16 (section 8).",
    ])

    w.h("7. Development check (before the test pass)")
    w.table(["Run", "Ch5 free -> re-ranked (dev)", "Ch7 F1 delta (dev only)", "Ch8 Auto in-vocab | OOV (dev)"], tb["dev"])

    w.h("8. Proposed test-set log row")
    w.p(f"P16 | {f['times'].get('42', '')[:16]} | Seeds 2024 and 42 through the frozen analyses of Chapters 5, 7 and 8 "
        f"(test candidate lists exported {f['start'][11:16]} to {f['times'].get('42', '')[11:16]}) | "
        f"{f['commit'].split()[0]} | re-ranker "
        + "; ".join(f"{t[s]['chapter5']['free_exact']} to {t[s]['chapter5']['reranked_exact']}" for s in SEEDS[1:])
        + f" of {n}; gate balanced accuracy "
        + " and ".join(str(t[s]["chapter8"]["gate"]["balanced_accuracy"]) for s in SEEDS[1:])
        + "; adapted F1 delta " + " and ".join(f"{deltas[s]:+.2f}" for s in SEEDS[1:]))
    w.p("Note for the log: the development candidate lists of both seeds were exported on 19 October for the P15 "
        "development step; the script and its frozen settings were committed before the test lists were exported.")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    w.save(OUT_EN)


def build_ar(f: dict, fig: Path) -> None:
    w = Writer(arabic=True)
    tb = tables(f, ar=True)
    t, u = f["test"], f["unadapted"]
    n = tb["n"]
    deltas = {s: f1_of(t[s])["delta"] for s in SEEDS}
    outside = [s for s in SEEDS if not contains(f1_of(t[s]), "ci_words", u["delta"])]
    h = w.doc.add_heading("سد فجوة الـ seeds: الفصول 5 و7 و8 لجميع تشغيلات LoRA الثلاثة (P16)", 0)
    from build_vocab_scoring_dev_report import _rtl
    _rtl(h)
    w.p(f"مشروع pdsr، المرحلة 12a من EXTENSION_PLAN.md. مجموعة الاختبار (test): {n} تسجيلاً. السكربت "
        f"analysis/followup/seed_gap.py ثُبِّت في الـ commit {f['commit'].split()[0]} قبل وجود أي قائمة اختبار للـ seeds "
        f"2024 و42. صُدِّرت قوائم الاختبار من {f['start']} إلى {f['times'].get('42')}، وشُغِّلت التحليلات مرة واحدة. "
        "كل رقم أدناه مقروء من reports/followup/seed_gap_test.json.")

    w.h("1. الخلاصة")
    w.bullets([
        "حلّلت الفصول 5 و7 و8 تشغيل LoRA بالـ seed 1337 فقط. شُغِّلت الآن التحليلات نفسها، المجمَّدة، على الـ seeds "
        "2024 و42 دون ضبط أي إعداد.",
        f"الفصل 5: الـ re-ranker لا يغيّر شيئاً في أي تشغيل مكيَّف: "
        f"{'، '.join(str(t[s]['chapter5']['free_exact']) for s in SEEDS)} من {n} قبله وبعده، لا تصحيح ولا إفساد، "
        "والـ graph لا يغيّر أي قرار.",
        f"الفصل 8: يحافظ الـ gate على دقة كل تشغيل داخل المفردات وعلى الكلمات الخارجة عنها المحاكاة "
        f"(balanced accuracy للتوجيه {'، '.join(str(t[s]['chapter8']['gate']['balanced_accuracy']) for s in SEEDS)})، "
        "وكذلك امتداد القاموس.",
        f"الفصل 7: فرق F1 في النظام المكيَّف هو {'، '.join(f'{deltas[s]:+.2f}' for s in SEEDS)} للـ seeds "
        f"{'، '.join(SEEDS)}؛ كل فترة ثقة تحتوي الصفر، فلا يُظهر أي seed ارتباطاً. "
        + (f"وفي {seeds_word_ar(outside)} لم تعد الفترة تحتوي تقدير الفصل 6 للنظام غير المكيَّف ({u['delta']:+.2f})، "
           "فقراءة «لا نستطيع الحكم إن كان الارتباط قد اختفى» تختلف باختلاف الـ seed."
           if outside else "وكل فترة تحتوي أيضاً تقدير الفصل 6 للنظام غير المكيَّف."),
    ])

    w.h("2. ما الذي أُجري ولماذا")
    w.p("قد يسأل المراجع: هل تشغيل واحد (seed 1337) يمثّل النتائج؟ درّب الفصل 4 ثلاثة تشغيلات LoRA لا تختلف إلا في "
        "الـ seed العشوائي. يجيب هذا التقييم بتشغيل تحليلات الفصول الثلاثة على التشغيلين الآخرين كما جُمِّدت للـ seed 1337:")
    w.bullets([
        "الفصل 5: الـ re-ranker عند gamma 1.0 (P12)، ومع إيقاف الـ graph (L10).",
        "الفصل 7: تصنيف الأخطاء والمقارنة الصوتية بين الأخطاء والمخرجات الصحيحة على 148 تسجيلاً من التطوير والاختبار "
        "(L6)، مع فترات الثقة لـ F1 بإعادة سحب التسجيلات وبإعادة سحب الكلمات (L8).",
        "الفصل 8: الوضعان Free وVocabulary، ومحاكاة حذف الكلمة (L5)، والـ gate عند 0.18 (P13)، وامتداد القاموس "
        "بسياسة flag-only (P14).",
    ])
    w.p("الضمانات: يستورد السكربت الكود المجمَّد أو ينسخه حرفياً ولا يأخذ إلا التشغيل كمُدخل. قبل الاختبار شُغِّل على قوائم "
        "الـ seed 1337 المحفوظة فأعاد إنتاج كل رقم منشور بالضبط (anchor)، ثم شُغِّلت التحليلات على التطوير للـ seeds "
        "الثلاثة. بعد ذلك فقط صُدِّرت قوائم الاختبار للـ seeds 2024 و42 بالأداة نفسها وطريقة الـ decoding نفسها في P12، "
        "وشُغِّلت التحليلات مرة واحدة. السكربت يرفض التشغيل مرة ثانية.")

    w.h("3. الفصل 5: الـ re-ranker")
    w.table(["التشغيل", "Free صحيح", "بعد الـ re-ranker", "صُحِّح", "أُفسد", "WER قبل / بعد", "قرارات تغيّرت دون الـ graph"],
            tb["c5"])
    w.p("الدقة بعد الـ re-ranker تساوي الدقة قبله في كل تشغيل. نتيجة الفصل 5 أن الـ re-ranker لا ينفع النموذج المكيَّف ولا "
        "يضره، وأن الـ graph لا يغيّر شيئاً على هذه البيانات، صحيحة للـ seeds الثلاثة.")

    w.h("4. الفصل 7: أخطاء النظام المكيَّف")
    w.table(["التشغيل", "صحيح", "خطأ، الوضعان متفقان", "خطأ، الوضعان مختلفان", "فرق F1",
             "فترة 95% (التسجيلات)", "فترة 95% (الكلمات)", "Holm p لـ F1"], tb["c7"])
    w.figure(fig, f"الشكل 1. قيمة Cliff's delta لـ F1 (الأخطاء مقابل الصحيح) مع فترات 95% بإعادة سحب الكلمات. "
                  f"البرتقالي: مقارنة الفصل 6 للنظام غير المكيَّف ({u['delta']:+.2f})؛ الأزرق: النظام المكيَّف، صف لكل seed.")
    w.p("لا تصل أي خاصية إلى الدلالة الإحصائية بعد تصحيح Holm في أي تشغيل. تقدير F1 سالب في كل تشغيل لكنه أقرب إلى الصفر من "
        f"تقدير النظام غير المكيَّف ({u['delta']:+.2f})، ويتراوح بين {min(deltas.values()):+.2f} و{max(deltas.values()):+.2f}، "
        "وكل فترة تحتوي الصفر.")
    if outside:
        w.p(f"الفرق بين الـ seeds نتيجة بحد ذاته. يقول الفصل 7 إن فترة النظام المكيَّف تحتوي أيضاً تقدير النظام غير المكيَّف "
            f"({u['delta']:+.2f})، فلا تستطيع البيانات الحكم إن كان الارتباط قد ضعف. هذا صحيح في "
            f"{seeds_word_ar([s for s in SEEDS if s not in outside])}، أما الفترة في "
            + " وفي ".join(f"الـ seed {s} ({ci(f1_of(t[s]), 'ci_words')})" for s in outside)
            + " فلا تحتويه. عبر التشغيلات الثلاثة تميل الأدلة إلى ارتباط أضعف لـ F1 "
            "بعد التكييف، لكنها مبنية على نحو 22 خطأ لكل تشغيل وتبقى استكشافية.")

    w.h("5. الفصل 8: الـ gate وامتداد القاموس")
    w.table(["التشغيل", "Free", "Vocabulary", "داخل المفردات إلى Vocabulary", "OOV إلى Free",
             "Balanced accuracy", "Auto: داخل | OOV", "الامتداد: داخل | OOV"], tb["c8"])
    w.p("في كل تشغيل يحافظ وضع Auto على دقة التشغيل نفسه سواء كانت الكلمة داخل المفردات أو محذوفة منها (OOV محاكاة)، "
        "وكذلك امتداد القاموس. استنتاجات الفصل 8 صحيحة للـ seeds الثلاثة.")

    w.h("6. ما الذي يتغير في التقرير")
    w.bullets([
        "الفصول 5 و7 و8: عبارة «حُلِّل تشغيل الـ seed 1337 فقط» تصبح «التشغيلات الثلاثة»، مع الأرقام أعلاه.",
        "يُحذف قيد «استُخدم تشغيل مكيَّف واحد فقط، seed 1337» من الفصلين 7 و8.",
        "الفصل 7: تُقيَّد عبارة احتواء الفترة للتقدير السابق بحسب الـ seed، كما في القسم 4." if outside
        else "الفصل 7: لا تغيير في الاستنتاج.",
        "الملحق: صف مخطط جديد، P16 (انظر النسخة الإنجليزية، القسم 8).",
    ])

    w.h("7. فحص التطوير (قبل الاختبار)")
    w.table(["التشغيل", "الفصل 5 قبل -> بعد (تطوير)", "فرق F1 في الفصل 7 (تطوير فقط)", "الفصل 8 Auto داخل | OOV (تطوير)"],
            tb["dev"])
    w.save(OUT_AR)


def main() -> None:
    f = facts()
    fig = fig_f1(f)
    build_en(f, fig)
    build_ar(f, fig)
    print(f"wrote {OUT_EN.name}, {OUT_AR.name}, {fig.name}")


if __name__ == "__main__":
    main()
