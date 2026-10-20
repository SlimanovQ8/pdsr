"""Full-vocabulary scoring, Phase 4: figure and the bilingual report of the single test pass.

Every displayed number is read at build time from
reports/contribution1/vocab_scoring_test_results.json (vocab_scoring_test.py evaluate)
and, for the comparison with development, vocab_scoring_dev_results.json.

By Sulaiman's decision (20 October 2026) this result is kept out of the project report
(chapters, appendix test-set log, facts files) until he has discussed it with
Dr. Lulwah; these Word reports and IMPROVEMENT_PLAN.md are the only places it is recorded.

Outputs:
  reports/contribution1/vocab_scoring_test.docx      (English)
  reports/contribution1/vocab_scoring_test_ar.docx   (Arabic, technical terms in English)
  reports/contribution1/figures/vocab_scoring_test_accuracy.png

Usage: python build_vocab_scoring_test_report.py
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from build_vocab_scoring_dev_report import (
    AQUA,
    BLUE,
    FDIR,
    INK,
    ORANGE,
    SHORT,
    Writer,
    _rtl,
    _style_axes,
    fmt_ci,
)

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "reports" / "contribution1" / "vocab_scoring_test_results.json"
DEV_RESULTS = ROOT / "reports" / "contribution1" / "vocab_scoring_dev_results.json"
OUT_EN = ROOT / "reports" / "contribution1" / "vocab_scoring_test.docx"
OUT_AR = ROOT / "reports" / "contribution1" / "vocab_scoring_test_ar.docx"
AR_NAMES = {
    "whisper_medium_zeroshot_1337": "Whisper غير المكيَّف",
    "whisper_medium_lora_1337": "LoRA seed 1337",
    "whisper_medium_lora_2024": "LoRA seed 2024",
    "whisper_medium_lora_42": "LoRA seed 42",
}


def by_run(res: dict, run: str) -> dict:
    return next(r for r in res["runs"] if r["run"] == run)


def fig_accuracy(res: dict) -> Path:
    runs = res["runs"]
    n = runs[0]["n"]
    methods = [
        ("beam1", "Beam 1", BLUE),
        ("reranker", "Re-ranker", ORANGE),
        ("scoring", f"Scoring {res['variant']}", AQUA),
    ]
    w = 0.26
    fig, ax = plt.subplots(figsize=(7.2, 3.9), dpi=300)
    for j, (key, label, color) in enumerate(methods):
        xs, vals = [], []
        for i, r in enumerate(runs):
            if key in r["systems"]:
                xs.append(i + (j - 1) * (w + 0.02))
                vals.append(r["systems"][key]["exact"])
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
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    fig.tight_layout()
    out = FDIR / "vocab_scoring_test_accuracy.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def acc(run: dict, key: str) -> str:
    s, n = run["systems"][key], run["n"]
    return f"{s['exact']}/{n} ({100 * s['exact'] / n:.1f}%, WER {s['wer']}%)"


def contact_window(res: dict) -> tuple[str, str]:
    """From the freeze commit (scoring started right after it) to the last scoring end."""
    start = res["config_commit"].split()[1].replace("T", " ")[:16]
    end = sorted(res["scored_at"].values())[-1].replace("T", " ")[:16]
    return start, end


def p15_row(res: dict) -> str:
    """The proposed test-set log row, as text only (not written into the report)."""
    p = by_run(res, res["config"]["systems"]["primary"])
    z = by_run(res, "whisper_medium_zeroshot_1337")
    first, last = contact_window(res)
    seeds = ", ".join(
        f"seed {r['run'].rsplit('_', 1)[1]} {r['systems']['beam1']['exact']} to {r['systems']['scoring']['exact']}"
        for r in res["runs"]
        if r["run"] in ("whisper_medium_lora_2024", "whisper_medium_lora_42")
    )
    return (
        f"P15 | {first} to {last[11:]} | Full-vocabulary scoring ({res['variant']}, frozen) on LoRA seed 1337, "
        f"unadapted Whisper and LoRA seeds 2024 and 42 | {res['config_commit'].split()[0]} | LoRA 1337: "
        f"{p['systems']['beam1']['exact']} to {p['systems']['scoring']['exact']} of {p['n']} "
        f"({fmt_ci(p['vs_beam1'])} pp); unadapted: re-ranker {z['systems']['reranker']['exact']}, scoring "
        f"{z['systems']['scoring']['exact']}; {seeds}"
    )


def build_en(res: dict, dev: dict, fig: Path) -> Writer:
    w = Writer(arabic=False)
    v = res["variant"]
    p = by_run(res, res["config"]["systems"]["primary"])
    n = p["n"]
    first, last = contact_window(res)
    dp = next(r for r in dev["runs"] if r["run"] == p["run"])

    w.doc.add_heading(
        "Full-Vocabulary Scoring: The Single Test Pass (Improvement Plan, Phase 4)", 0
    )
    w.p(
        f"Project pdsr. Test partition: {n} recordings of {p['n_words']} words. The configuration ({v}) was "
        f"frozen and committed in {res['config_commit'].split()[0]} before any test recording was scored, after "
        f"Sulaiman approved it on 20 October 2026. Each system was scored once ({first} to {last}). Every "
        "number below is computed at build time from reports/contribution1/vocab_scoring_test_results.json."
    )
    w.p(
        "Status: this result is not in the project report. By Sulaiman's decision (20 October 2026) it stays "
        "out of the chapters, the appendix test-set log and the facts files until he has discussed it with "
        "Dr. Lulwah. The test contact itself is recorded here and in IMPROVEMENT_PLAN.md, with the proposed "
        "log row in section 8, so that it can be logged as P15 if the result is reported."
    )

    w.h("1. What was frozen")
    w.bullets(
        [
            f"Variant {v}: {res['config']['variant_definition']}.",
            f"Chosen on development: {res['config']['selection_on_development']}.",
            "Same computation as on development: adapter merged, fp16 on the GPU, all 185 words in one batch, "
            "log_softmax in fp32.",
            "Baselines: beam 1 and the re-ranker from the existing test beam lists for LoRA seed 1337 and "
            "unadapted Whisper; the reported Chapter 4 test outputs for LoRA seeds 2024 and 42 (no new beam lists "
            "were generated, to add no test contact).",
            f"Paired differences: word-resampled 95% percentile bootstrap, {res['config']['bootstrap']['resamples']:,} "
            f"resamples, seed {res['config']['bootstrap']['seed']}.",
        ]
    )

    w.h("2. Primary result: LoRA seed 1337")
    vb = p["vs_beam1"]
    w.p(
        f"Beam 1 {acc(p, 'beam1')}; full-vocabulary scoring {acc(p, 'scoring')}. "
        f"Fixed {len(vb['fixed'])}, broken {len(vb['broken'])}. Difference {fmt_ci(vb)} percentage points "
        "(scoring minus beam 1; unit of analysis the recording; interval resamples words)."
    )
    fixed = "; ".join(f'"{f["ref"]}" (beam 1 heard "{f["before"]}")' for f in vb["fixed"]) or "none"
    broken = (
        "; ".join(f'"{f["ref"]}" (scoring picked "{f["after"]}")' for f in vb["broken"]) or "none"
    )
    w.p(f"Fixed: {fixed}. Broken: {broken}.")

    w.h("3. All systems")
    rows = []
    for r in res["runs"]:
        s, b = r["systems"], r["vs_beam1"]
        rr_txt = f"{s['reranker']['exact']}/{n}" if "reranker" in s else "not available"
        vr = fmt_ci(r["vs_reranker"]) if "vs_reranker" in r else "not available"
        rows.append(
            [
                r["name"],
                f"{s['beam1']['exact']}/{n} (WER {s['beam1']['wer']}%)",
                rr_txt,
                f"{s['scoring']['exact']}/{n} (WER {s['scoring']['wer']}%)",
                f"{len(b['fixed'])} / {len(b['broken'])}",
                fmt_ci(b),
                vr,
            ]
        )
    w.table(
        [
            "System",
            "Beam 1",
            "Re-ranker",
            f"Scoring {v}",
            "Fixed / broken vs beam 1",
            "Diff vs beam 1 [95% CI]",
            "Diff vs re-ranker [95% CI]",
        ],
        rows,
    )
    w.figure(fig, f"Figure 1. Exact words out of {n} test recordings, per system and method.")

    w.h("4. Where the right word ranks")
    rows = [
        [r["name"], r["ref_rank"]["top1"], r["ref_rank"]["top3"], r["ref_rank"]["top5"]]
        for r in res["runs"]
    ]
    w.table(["System", "Top 1", "Top 3", "Top 5"], rows)
    if p["errors"]:
        w.p(
            f"LoRA seed 1337, the {len(p['errors'])} errors with scoring (correct word: picked word, rank of the "
            "correct word): "
            + "; ".join(f"{e['ref']}: {e['pred']}, {e['rank_of_ref']}" for e in p["errors"])
            + "."
        )

    w.h("5. Auto mode (Chapter 8) with scoring in place of the re-ranker")
    rows = []
    for r in res["runs"]:
        if "auto" in r:
            a = r["auto"]
            rows.append(
                [
                    r["name"],
                    f"{a['invocab_reranker']}/{n}",
                    f"{a['invocab_scoring']}/{n}",
                    f"{a['lwo_reranker']}/{n}",
                    f"{a['lwo_scoring']}/{n}",
                ]
            )
    w.table(
        [
            "System",
            "In vocabulary: re-ranker",
            f"In vocabulary: scoring {v}",
            "Leave-word-out: re-ranker",
            f"Leave-word-out: scoring {v}",
        ],
        rows,
    )

    w.h("6. Development and test side by side (LoRA seed 1337)")
    rows = [
        [
            "Development",
            f"{dp['systems']['beam1']['exact']}/{dp['n']}",
            f"{dp['systems'][v]['exact']}/{dp['n']}",
            fmt_ci(dp["variants"][v]["vs_beam1"]),
        ],
        [
            "Test",
            f"{p['systems']['beam1']['exact']}/{n}",
            f"{p['systems']['scoring']['exact']}/{n}",
            fmt_ci(vb),
        ],
    ]
    w.table(["Partition", "Beam 1", f"Scoring {v}", "Difference [95% CI]"], rows)

    w.h("7. Interpretation (separate from the results above)")
    seeds = [
        r for r in res["runs"] if r["run"] in ("whisper_medium_lora_2024", "whisper_medium_lora_42")
    ]
    lora = [p, *seeds]
    z = by_run(res, "whisper_medium_zeroshot_1337")
    excl = [r["name"] for r in lora if r["vs_beam1"]["ci95_pp"][0] > 0]
    w.bullets(
        [
            f"On the primary system, scoring fixed {len(vb['fixed'])} of the {n - p['systems']['beam1']['exact']} "
            f"beam-1 errors and broke {len(vb['broken'])}: {fmt_ci(vb)} percentage points. The gain is small and "
            "the interval reaches zero.",
            "Every LoRA seed gained and none lost a correct word: "
            + "; ".join(
                f"{r['name']} {r['systems']['beam1']['exact']} to {r['systems']['scoring']['exact']} "
                f"(fixed {len(r['vs_beam1']['fixed'])}, broken {len(r['vs_beam1']['broken'])})"
                for r in lora
            )
            + ". Intervals that exclude zero: "
            + (", ".join(excl) if excl else "none")
            + ".",
            f"Unadapted Whisper gains most ({z['systems']['beam1']['exact']} to {z['systems']['scoring']['exact']}, "
            f"against {z['systems']['reranker']['exact']} for its re-ranker; {fmt_ci(z['vs_reranker'])} points "
            f"against the re-ranker) and breaks {len(z['vs_beam1']['broken'])}.",
            f"Auto mode does not change ({p['auto']['invocab_reranker']}/{n} with either Vocabulary Mode): the "
            "gain of scoring on its own does not carry over to Auto mode as currently gated.",
            f"Development and test point the same way for LoRA seed 1337 ({fmt_ci(dp['variants'][v]['vs_beam1'])} "
            f"on development, {fmt_ci(vb)} on test). Nothing was changed after the test result was seen.",
        ]
    )

    w.h("8. Status and the proposed log row")
    w.p(
        "Not reported yet (Sulaiman's decision). If the result goes into the report, the appendix test-set log "
        "gets this row (date and time from the scoring timestamps; commit of the frozen configuration):"
    )
    w.p(p15_row(res))
    return w


def build_ar(res: dict, dev: dict, fig: Path) -> Writer:
    w = Writer(arabic=True)
    v = res["variant"]
    p = by_run(res, res["config"]["systems"]["primary"])
    n = p["n"]
    first, last = contact_window(res)
    dp = next(r for r in dev["runs"] if r["run"] == p["run"])

    title = w.doc.add_heading("التقييم الكامل للمفردات: جولة الاختبار الوحيدة (المرحلة 4)", 0)
    _rtl(title)
    w.p(
        f"مشروع pdsr. مجموعة الاختبار (test): {n} تسجيلاً لـ {p['n_words']} كلمة. جُمِّد الإعداد ({v}) وثُبِّت في "
        f"الـ commit {res['config_commit'].split()[0]} قبل تقييم أي تسجيل من الاختبار، بعد موافقة سليمان في 20 "
        f"أكتوبر 2026. قُيِّم كل نظام مرة واحدة ({first} إلى {last}). كل رقم أدناه محسوب عند بناء التقرير من "
        "الملف reports/contribution1/vocab_scoring_test_results.json."
    )
    w.p(
        "الحالة: هذه النتيجة ليست في تقرير المشروع. بقرار من سليمان (20 أكتوبر 2026) تبقى خارج الفصول وسجل "
        "الاختبار في الملحق وملفات الحقائق حتى يناقشها مع د. لولوة. أما ملامسة مجموعة الاختبار نفسها فمسجلة "
        "هنا وفي IMPROVEMENT_PLAN.md، مع الصف المقترح للسجل في القسم 8، لكي تُسجَّل كـ P15 إذا نُشرت النتيجة."
    )

    w.h("1. ما الذي جُمِّد")
    w.bullets(
        [
            f"الصيغة {v}: مجموع log-probabilities لـ tokens الـ label الخاص بالكلمة بعد الـ prompt (tokens الكلمة مع <|endoftext|>).",
            "اختيرت على مجموعة التطوير بالقاعدة المعلنة مسبقاً: V1 صحيح في 72/80 و V2 في 71/80.",
            "الحساب نفسه كما في التطوير: الـ adapter مدموج، و fp16 على الـ GPU، والكلمات الـ 185 في batch واحد، والـ log_softmax بدقة fp32.",
            "خطوط الأساس: الـ beam 1 والـ re-ranker من قوائم الـ beams الموجودة للاختبار لـ LoRA seed 1337 و Whisper غير "
            "المكيَّف؛ ومخرجات الاختبار المنشورة في الفصل الرابع لـ LoRA seeds 2024 و 42 (لم تُولَّد قوائم beams جديدة حتى "
            "لا تزيد ملامسة الاختبار).",
            f"الفروق المزدوجة: bootstrap بنسبة 95% يعيد معاينة الكلمات، {res['config']['bootstrap']['resamples']:,} إعادة "
            f"معاينة، seed {res['config']['bootstrap']['seed']}.",
        ]
    )

    w.h("2. النتيجة الأساسية: LoRA seed 1337")
    vb = p["vs_beam1"]
    w.p(
        f"الـ beam 1: {acc(p, 'beam1')}؛ التقييم الكامل: {acc(p, 'scoring')}. أُصلح {len(vb['fixed'])}، "
        f"وأُفسد {len(vb['broken'])}. الفرق {fmt_ci(vb)} نقطة مئوية (التقييم ناقص الـ beam 1؛ وحدة التحليل التسجيل؛ "
        "الفترة تعيد معاينة الكلمات)."
    )
    fixed = (
        "؛ ".join(f'"{f["ref"]}" (سمع الـ beam 1 "{f["before"]}")' for f in vb["fixed"]) or "لا شيء"
    )
    broken = (
        "؛ ".join(f'"{f["ref"]}" (اختار التقييم "{f["after"]}")' for f in vb["broken"]) or "لا شيء"
    )
    w.p(f"أُصلح: {fixed}. أُفسد: {broken}.")

    w.h("3. كل الأنظمة")
    rows = []
    for r in res["runs"]:
        s, b = r["systems"], r["vs_beam1"]
        rows.append(
            [
                AR_NAMES[r["run"]],
                f"{s['beam1']['exact']}/{n} (WER {s['beam1']['wer']}%)",
                f"{s['reranker']['exact']}/{n}" if "reranker" in s else "غير متاح",
                f"{s['scoring']['exact']}/{n} (WER {s['scoring']['wer']}%)",
                f"{len(b['fixed'])} / {len(b['broken'])}",
                fmt_ci(b),
                fmt_ci(r["vs_reranker"]) if "vs_reranker" in r else "غير متاح",
            ]
        )
    w.table(
        [
            "النظام",
            "Beam 1",
            "Re-ranker",
            f"Scoring {v}",
            "أُصلح / أُفسد مقابل beam 1",
            "الفرق مقابل beam 1 [95% CI]",
            "الفرق مقابل re-ranker [95% CI]",
        ],
        rows,
    )
    w.figure(fig, f"الشكل 1. عدد الكلمات الصحيحة تماماً من {n} تسجيلاً للاختبار، لكل نظام وطريقة.")

    w.h("4. أين تقع الكلمة الصحيحة في الترتيب")
    rows = [
        [AR_NAMES[r["run"]], r["ref_rank"]["top1"], r["ref_rank"]["top3"], r["ref_rank"]["top5"]]
        for r in res["runs"]
    ]
    w.table(["النظام", "الأولى", "ضمن 3", "ضمن 5"], rows)
    if p["errors"]:
        w.p(
            f"LoRA seed 1337، الأخطاء الـ {len(p['errors'])} مع التقييم (الكلمة الصحيحة: الكلمة المختارة، ترتيب الكلمة "
            "الصحيحة): "
            + "؛ ".join(f"{e['ref']}: {e['pred']}، {e['rank_of_ref']}" for e in p["errors"])
            + "."
        )

    w.h("5. Auto mode (الفصل الثامن) مع التقييم بدل الـ re-ranker")
    rows = []
    for r in res["runs"]:
        if "auto" in r:
            a = r["auto"]
            rows.append(
                [
                    AR_NAMES[r["run"]],
                    f"{a['invocab_reranker']}/{n}",
                    f"{a['invocab_scoring']}/{n}",
                    f"{a['lwo_reranker']}/{n}",
                    f"{a['lwo_scoring']}/{n}",
                ]
            )
    w.table(
        [
            "النظام",
            "داخل المفردات: re-ranker",
            f"داخل المفردات: scoring {v}",
            "leave-word-out: re-ranker",
            f"leave-word-out: scoring {v}",
        ],
        rows,
    )

    w.h("6. التطوير والاختبار جنباً إلى جنب (LoRA seed 1337)")
    rows = [
        [
            "التطوير",
            f"{dp['systems']['beam1']['exact']}/{dp['n']}",
            f"{dp['systems'][v]['exact']}/{dp['n']}",
            fmt_ci(dp["variants"][v]["vs_beam1"]),
        ],
        [
            "الاختبار",
            f"{p['systems']['beam1']['exact']}/{n}",
            f"{p['systems']['scoring']['exact']}/{n}",
            fmt_ci(vb),
        ],
    ]
    w.table(["المجموعة", "Beam 1", f"Scoring {v}", "الفرق [95% CI]"], rows)

    w.h("7. التفسير (منفصل عن النتائج أعلاه)")
    seeds = [
        r for r in res["runs"] if r["run"] in ("whisper_medium_lora_2024", "whisper_medium_lora_42")
    ]
    lora = [p, *seeds]
    z = by_run(res, "whisper_medium_zeroshot_1337")
    excl = [AR_NAMES[r["run"]] for r in lora if r["vs_beam1"]["ci95_pp"][0] > 0]
    w.bullets(
        [
            f"على النظام الأساسي أصلح التقييم {len(vb['fixed'])} من أخطاء الـ beam 1 الـ "
            f"{n - p['systems']['beam1']['exact']} وأفسد {len(vb['broken'])}: {fmt_ci(vb)} نقطة مئوية. المكسب صغير "
            "والفترة تصل إلى الصفر.",
            "كل seeds الـ LoRA تحسنت ولم يفقد أي منها كلمة صحيحة: "
            + "؛ ".join(
                f"{AR_NAMES[r['run']]} من {r['systems']['beam1']['exact']} إلى {r['systems']['scoring']['exact']} "
                f"(أُصلح {len(r['vs_beam1']['fixed'])}، أُفسد {len(r['vs_beam1']['broken'])})"
                for r in lora
            )
            + ". الفترات التي لا تشمل الصفر: "
            + ("، ".join(excl) if excl else "لا يوجد")
            + ".",
            f"أكبر مكسب لـ Whisper غير المكيَّف (من {z['systems']['beam1']['exact']} إلى "
            f"{z['systems']['scoring']['exact']}، مقابل {z['systems']['reranker']['exact']} للـ re-ranker الخاص به؛ "
            f"{fmt_ci(z['vs_reranker'])} نقطة مقابل الـ re-ranker) وأفسد {len(z['vs_beam1']['broken'])}.",
            f"لا يتغير Auto mode ({p['auto']['invocab_reranker']}/{n} مع أي من نوعي Vocabulary Mode): مكسب التقييم "
            "وحده لا ينتقل إلى Auto mode بالبوابة الحالية.",
            f"التطوير والاختبار في الاتجاه نفسه لـ LoRA seed 1337 ({fmt_ci(dp['variants'][v]['vs_beam1'])} على "
            f"التطوير، و {fmt_ci(vb)} على الاختبار). لم يتغير شيء بعد رؤية نتيجة الاختبار.",
        ]
    )

    w.h("8. الحالة والصف المقترح للسجل")
    w.p(
        "لم تُنشر بعد (قرار سليمان). إذا دخلت النتيجة التقرير فسيُضاف هذا الصف إلى سجل الاختبار في الملحق (التاريخ "
        "والوقت من أوقات التقييم، والـ commit هو commit الإعداد المجمَّد):"
    )
    w.p(p15_row(res))
    return w


def main() -> None:
    FDIR.mkdir(parents=True, exist_ok=True)
    res = json.loads(RESULTS.read_text(encoding="utf-8"))
    dev = json.loads(DEV_RESULTS.read_text(encoding="utf-8"))
    fig = fig_accuracy(res)
    build_en(res, dev, fig).save(OUT_EN)
    build_ar(res, dev, fig).save(OUT_AR)
    print(f"wrote {OUT_EN}")
    print(f"wrote {OUT_AR}")


if __name__ == "__main__":
    main()
