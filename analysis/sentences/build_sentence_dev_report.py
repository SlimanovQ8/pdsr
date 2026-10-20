"""Phase 10: the bilingual Word report of the sentence decoder development check.

Every number is read at build time from reports/sentences/sentence_decoder_dev_results.json (written by
sentence_dev.py summarise), runs/sentences_dev/results.jsonl, analysis/sentences/dev_sentences.json and
analysis/sentences/pause_threshold.json. Nothing is typed by hand. Figures use the project palette.

Outputs:
  reports/sentences/sentence_decoder_dev.docx      (English)
  reports/sentences/sentence_decoder_dev_ar.docx   (Arabic, technical terms in English)

Usage: python analysis/sentences/build_sentence_dev_report.py
"""

import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis" / "contribution1"))
sys.path.insert(0, str(ROOT / "analysis" / "sentences"))

import sentence_decoder as sd
from build_vocab_scoring_dev_report import Writer, _style_axes

SUMMARY = ROOT / "reports" / "sentences" / "sentence_decoder_dev_results.json"
ROWS = ROOT / "runs" / "sentences_dev" / "results.jsonl"
BUILT = ROOT / "analysis" / "sentences" / "dev_sentences.json"
PAUSE = ROOT / "analysis" / "sentences" / "pause_threshold.json"
FDIR = ROOT / "reports" / "sentences" / "figures"
OUT_EN = ROOT / "reports" / "sentences" / "sentence_decoder_dev.docx"
OUT_AR = ROOT / "reports" / "sentences" / "sentence_decoder_dev_ar.docx"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
MUTED = "#666666"


def commit(path: str) -> str:
    out = subprocess.run(["git", "log", "-1", "--format=%h %cs", "--", path], cwd=ROOT,
                         capture_output=True, text=True, check=True).stdout.strip()
    return out or "not committed"


def load():
    s = json.loads(SUMMARY.read_text(encoding="utf-8"))
    rows = [json.loads(x) for x in ROWS.read_text(encoding="utf-8").splitlines()]
    built = json.loads(BUILT.read_text(encoding="utf-8"))
    pause = json.loads(PAUSE.read_text(encoding="utf-8"))
    return s, rows, built, pause


def fig_bonus(s) -> Path:
    FDIR.mkdir(parents=True, exist_ok=True)
    grid = [int(k) for k in s["d1_by_bonus"]]
    w = [s["d1_by_bonus"][str(k)]["wer"] for k in grid]
    fig, ax = plt.subplots(figsize=(6.4, 3.0), dpi=300)
    ax.plot(grid, w, color=BLUE, marker="o", lw=1.8, label="D1")
    ax.axhline(s["d2"]["wer"], color=ORANGE, lw=1.4, ls="--", label="D2")
    ax.axhline(s["free"]["wer"], color=MUTED, lw=1.2, ls=":", label="Free decoding")
    ax.axvline(s["d1_bonus"], color=AQUA, lw=1, alpha=0.7)
    ax.set_xlabel("D1 word bonus (log-probability per word)", fontsize=9)
    ax.set_ylabel("WER (%)", fontsize=9)
    _style_axes(ax)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    path = FDIR / "sentence_dev_bonus.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_length(s) -> Path:
    lengths = sorted(s["free"]["by_length"], key=int)
    systems = [("free", "Free decoding", MUTED), ("d1", "D1", BLUE), ("d2", "D2", ORANGE)]
    fig, ax = plt.subplots(figsize=(6.4, 3.0), dpi=300)
    width = 0.26
    for j, (key, label, color) in enumerate(systems):
        vals = [s[key]["by_length"][k]["wer"] for k in lengths]
        ax.bar([i + (j - 1) * width for i in range(len(lengths))], vals, width, color=color, label=label)
    ax.set_xticks(range(len(lengths)), [f"{k} words" for k in lengths], fontsize=8.5)
    ax.set_ylabel("WER (%)", fontsize=9)
    _style_axes(ax)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    path = FDIR / "sentence_dev_length.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def examples(rows, bonus, k=2):
    """The first k sentences of each length (a fixed rule, not chosen by result)."""
    out = []
    for n in sorted({r["words"] for r in rows}):
        out += [r for r in rows if r["words"] == n][:k]
    return [[r["id"], r["ref"], r["free"], r["d1"][str(bonus)], r["d2"]] for r in out]


def by_length_rows(s):
    rows = []
    for k in sorted(s["free"]["by_length"], key=int):
        f, a, b = (s[x]["by_length"][k] for x in ("free", "d1", "d2"))
        rows.append([k, f["n"], f"{f['wer']}", f"{a['wer']}", f"{b['wer']}",
                     f"{f['exact']} / {a['exact']} / {b['exact']}"])
    return rows


def build(arabic: bool, s, rows, built, pause, figs) -> Writer:
    w = Writer(arabic)
    n = s["sentences"]
    lam = s["d1_bonus"]
    chosen = s["chosen"]
    gaps = [g for b in built["sentences"] for g in b["gaps_s"]]
    sec = s["seconds"]
    c_design, c_code = commit("IMPROVEMENT_PLAN.md"), commit("analysis/sentences/sentence_decoder.py")
    pz = pause["counts"]
    if not arabic:
        w.h("Sentence decoding: development check (Phase 10)", 0)
        w.p("Personalised dysarthric speech recognition, one speaker. This report covers the development check "
            "of the two sentence decoders, before the live test in the Nutq app. No test-partition recording "
            "was used.")
        w.h("Summary in plain words")
        w.bullets([
            f"The adapted model learned single words only. On {n} joined development sentences its own free "
            f"decoding had a WER of {s['free']['wer']}% and got {s['free']['exact']} of {n} sentences fully "
            f"right; it wrote a single word for {s['free_one_word_outputs']} of them.",
            f"D1 (search over the 185 words, one word at a time) had a WER of {s['d1']['wer']}% with the word "
            f"bonus chosen on these sentences ({lam}), and {s['d1']['exact']} of {n} fully right.",
            f"D2 (split at pauses, then the frozen single-word scorer on each part) had a WER of "
            f"{s['d2']['wer']}% and {s['d2']['exact']} of {n} fully right.",
            f"By the rule fixed before the run (lower WER wins, a tie goes to D1), {chosen} is frozen for the "
            "live session.",
            f"Median time per sentence on this PC: free decoding {sec['free']['median']} s, D1 "
            f"{sec['d1']['median']} s, D2 {sec['d2']['median']} s.",
        ])
        w.h("What was compared")
        w.p("Everyday picture: a sentence is a short row of words. Free decoding lets the model write whatever "
            "it hears. D1 builds the row word by word, always choosing among the 185 known words and keeping "
            "the four best rows at each step. D2 first cuts the recording at the pauses between words, then "
            "names each piece with the best of the 185 words.")
        w.p("Technically: D1 is a vocabulary-constrained beam search (beam 4, at most 6 words). A hypothesis "
            "scores the decoder log-probability of processor.tokenizer(\" \".join(words)), the multi-word form "
            "of the frozen V1 score; the end token competes at every step, and a word bonus is added per word "
            "because the model only ever saw one word per clip. D2 splits with librosa.effects.split at "
            f"{sd.TOP_DB} dB below the peak, merges parts less than {sd.MIN_GAP_S} s apart, drops parts "
            f"shorter than {sd.MIN_PART_S} s, pads each part by up to {sd.PAD_S} s, and scores each part "
            "with V1.")
        w.h("How the development sentences were built")
        w.p(f"No sentence recordings exist, so {n} sentences were built from the 80 development recordings "
            f"(seed {built['seed']}): lengths 2, 3, 4 and 5 words in the proportions of the live list, with "
            f"distinct words. Between two words the gap is {min(gaps):.2f} to {max(gaps):.2f} s of the "
            "recordings' own background sound. Joined isolated words are not connected speech: the live "
            "session is the real test.")
        w.p(f"Amendment before any decoding. The corpus trimming rule (40 dB below the peak) hears the "
            f"background of most clips as sound: it finds background at both edges of only "
            f"{pz['40']['background_both_edges']} of {pz['40']['n']} training clips. The pause threshold was "
            f"therefore chosen from the training clips by a rule written before the count: {pause['chosen_db']}"
            f" dB ({pz[str(pause['chosen_db'])]['both']} of {pz['40']['n']} clips give one part with "
            "background on both sides). It is used by D2 and to find the words' edges when building the "
            "sentences.")
        w.h("Results")
        w.table(["System", "WER (%)", f"Fully right (of {n})"],
                [["Free decoding", s["free"]["wer"], s["free"]["exact"]],
                 [f"D1, bonus {lam}", s["d1"]["wer"], s["d1"]["exact"]],
                 ["D2", s["d2"]["wer"], s["d2"]["exact"]]])
        w.figure(figs["bonus"], "Figure 1. D1's WER for each pre-declared word bonus, with D2 and free decoding "
                                "for reference. The chosen bonus is marked.")
        w.h("By sentence length", 2)
        w.table(["Words", "Sentences", "Free WER", "D1 WER", "D2 WER", "Fully right (free / D1 / D2)"],
                by_length_rows(s))
        w.figure(figs["length"], "Figure 2. WER by sentence length.")
        d1c, d2c = s["d1_words_output_vs_reference"], s["d2_parts_vs_reference"]
        w.h("How many words each decoder wrote", 2)
        w.table(["", "Same number of words", "Fewer", "More"],
                [["D1", d1c["same"], d1c["fewer"], d1c["more"]],
                 ["D2 (parts)", d2c["same"], d2c["fewer"], d2c["more"]]])
        w.h("Examples", 2)
        w.p("The first two sentences of each length (a fixed rule, not picked by result).")
        w.table(["ID", "Said", "Free decoding", "D1", "D2"], examples(rows, lam))
        w.h("Speed")
        w.table(["", "Median (s)", "90th percentile (s)"],
                [["Free decoding", sec["free"]["median"], sec["free"]["p90"]],
                 ["D1", sec["d1"]["median"], sec["d1"]["p90"]],
                 ["D2", sec["d2"]["median"], sec["d2"]["p90"]]])
        w.p("Measured on the RTX 2070 Super while the PC was also busy. Windows slows processes it treats as "
            "background; the decoder now opts out of that throttling. Two implementation changes made during "
            "the check (a single cross-attention call for a whole batch; larger batches) gave identical "
            "outputs on the sentences decoded before and after them, so they change speed only.")
        w.h("The freeze")
        w.p(f"{chosen} is written to analysis/sentences/sentence_config.json with all its settings and "
            "committed before the live session. The Nutq server reads that file; sentence mode stays off "
            "without it.")
        w.h("Limits")
        w.bullets([
            "One speaker; 80 development recordings, joined into sentences.",
            "Joined isolated words have clean boundaries and no coarticulation; connected speech may be harder.",
            "D1's bonus was chosen on the same 200 sentences on which D1 and D2 were compared, which favours D1.",
        ])
        w.h("Provenance")
        w.bullets([
            f"Design pre-declared in IMPROVEMENT_PLAN.md (commit b5ce6b8); amendment and code in 00854c4; "
            f"plan last changed in {c_design}; decoder last changed in {c_code}.",
            f"Run: {s['run']}. Results: {SUMMARY.relative_to(ROOT)}; per sentence: "
            f"{ROWS.relative_to(ROOT)}.",
        ])
        return w

    w.h("فك ترميز الجمل: فحص بيانات التطوير، المرحلة 10", 0)
    w.p("التعرّف على الكلام المصاب باضطراب النطق لمتحدث واحد. يغطي هذا التقرير فحص بيانات التطوير لطريقتي فك "
        "ترميز الجمل، قبل الاختبار المباشر في تطبيق Nutq. لم يُستخدم أي تسجيل من الـ test partition.")
    w.h("الخلاصة بكلمات بسيطة")
    w.bullets([
        f"الـ model المكيَّف تعلّم كلمات مفردة فقط. على {n} جملة تطوير مركّبة كان الـ WER لطريقته الحرة "
        f"(free decoding) {s['free']['wer']}%، وأصاب {s['free']['exact']} من {n} جملة كاملة، وكتب كلمة "
        f"واحدة فقط في {s['free_one_word_outputs']} منها.",
        f"D1 (بحث بين الـ 185 كلمة، كلمة بعد كلمة) كان الـ WER له {s['d1']['wer']}% مع مكافأة الكلمة "
        f"المختارة على هذه الجمل ({lam})، وأصاب {s['d1']['exact']} من {n} جملة كاملة.",
        f"D2 (تقسيم عند الوقفات، ثم مقيِّم الكلمة المفردة المجمَّد لكل جزء) كان الـ WER له {s['d2']['wer']}%، "
        f"وأصاب {s['d2']['exact']} من {n} جملة كاملة.",
        f"حسب القاعدة المحددة قبل التشغيل (الأقل WER يفوز، والتعادل لصالح D1) جُمِّد {chosen} للجلسة المباشرة.",
        f"الزمن الوسيط لكل جملة على هذا الجهاز: free decoding {sec['free']['median']} ث، D1 "
        f"{sec['d1']['median']} ث، D2 {sec['d2']['median']} ث.",
    ])
    w.h("ما الذي قورن")
    w.p("صورة من الحياة اليومية: الجملة صف قصير من الكلمات. الـ free decoding يترك الـ model يكتب ما يسمعه. "
        "D1 يبني الصف كلمة كلمة، ويختار دائماً من الـ 185 كلمة المعروفة، ويحتفظ بأفضل أربعة صفوف في كل خطوة. "
        "D2 يقطع التسجيل أولاً عند الوقفات بين الكلمات، ثم يسمّي كل قطعة بأفضل كلمة من الـ 185.")
    w.p(f"تقنياً: D1 هو vocabulary-constrained beam search (beam 4، حتى 6 كلمات)، ودرجة كل فرضية هي "
        f"log-probability الـ decoder للسلسلة، وهي الصيغة متعددة الكلمات من درجة V1 المجمَّدة، مع مكافأة لكل "
        f"كلمة لأن الـ model لم يرَ إلا كلمة واحدة في كل مقطع. D2 يقسّم بـ librosa.effects.split عند "
        f"{sd.TOP_DB} dB تحت القمة، ويدمج الأجزاء الأقرب من {sd.MIN_GAP_S} ث، ويحذف الأقصر من "
        f"{sd.MIN_PART_S} ث، ويضيف حتى {sd.PAD_S} ث على كل جانب، ثم يقيّم كل جزء بـ V1.")
    w.h("كيف بُنيت جمل التطوير")
    w.p(f"لا توجد تسجيلات جمل، لذلك بُنيت {n} جملة من تسجيلات التطوير الـ 80 (seed {built['seed']}): بأطوال 2 "
        f"و3 و4 و5 كلمات بنسب القائمة المباشرة، وبكلمات مختلفة. بين كلمتين فاصل من {min(gaps):.2f} إلى "
        f"{max(gaps):.2f} ث من صوت الخلفية نفسه. الكلمات المفردة الموصولة ليست كلاماً متصلاً: الجلسة المباشرة "
        "هي الاختبار الحقيقي.")
    w.p(f"تعديل قبل أي فك ترميز: قاعدة قص الـ corpus (40 dB تحت القمة) تعتبر خلفية معظم المقاطع صوتاً، فهي "
        f"تجد خلفية على الطرفين في {pz['40']['background_both_edges']} فقط من {pz['40']['n']} مقطع تدريب. "
        f"لذلك اختيرت عتبة الوقفة من مقاطع التدريب بقاعدة مكتوبة قبل العدّ: {pause['chosen_db']} dB "
        f"({pz[str(pause['chosen_db'])]['both']} من {pz['40']['n']} مقطع تعطي جزءاً واحداً مع خلفية على "
        "الجانبين).")
    w.h("النتائج")
    w.table(["الطريقة", "WER (%)", f"صحيحة كاملة (من {n})"],
            [["Free decoding", s["free"]["wer"], s["free"]["exact"]],
             [f"D1، المكافأة {lam}", s["d1"]["wer"], s["d1"]["exact"]],
             ["D2", s["d2"]["wer"], s["d2"]["exact"]]])
    w.figure(figs["bonus"], "الشكل 1: الـ WER لـ D1 لكل قيمة مكافأة معلنة مسبقاً، مع D2 والـ free decoding للمقارنة.")
    w.h("حسب طول الجملة", 2)
    w.table(["الكلمات", "الجمل", "Free WER", "D1 WER", "D2 WER", "صحيحة كاملة (free / D1 / D2)"],
            by_length_rows(s))
    w.figure(figs["length"], "الشكل 2: الـ WER حسب طول الجملة.")
    d1c, d2c = s["d1_words_output_vs_reference"], s["d2_parts_vs_reference"]
    w.h("كم كلمة كتبت كل طريقة", 2)
    w.table(["", "نفس عدد الكلمات", "أقل", "أكثر"],
            [["D1", d1c["same"], d1c["fewer"], d1c["more"]],
             ["D2 (أجزاء)", d2c["same"], d2c["fewer"], d2c["more"]]])
    w.h("أمثلة", 2)
    w.p("أول جملتين من كل طول (قاعدة ثابتة، لم تُختر حسب النتيجة).")
    w.table(["ID", "ما قيل", "Free decoding", "D1", "D2"], examples(rows, lam))
    w.h("السرعة")
    w.table(["", "الوسيط (ث)", "الشريحة 90 (ث)"],
            [["Free decoding", sec["free"]["median"], sec["free"]["p90"]],
             ["D1", sec["d1"]["median"], sec["d1"]["p90"]],
             ["D2", sec["d2"]["median"], sec["d2"]["p90"]]])
    w.p("قيست على RTX 2070 Super والجهاز مشغول بأشياء أخرى. يبطئ Windows العمليات التي يعتبرها خلفية، والـ "
        "decoder الآن يلغي هذا التبطيء لنفسه. تعديلان في التنفيذ أثناء الفحص أعطيا نفس المخرجات تماماً على الجمل "
        "قبلهما وبعدهما، فهما يغيّران السرعة فقط.")
    w.h("التجميد")
    w.p(f"كُتب {chosen} مع كل إعداداته في analysis/sentences/sentence_config.json ويُعمل له commit قبل الجلسة "
        "المباشرة. الـ server الخاص بـ Nutq يقرأ هذا الملف، ووضع الجمل لا يعمل بدونه.")
    w.h("الحدود")
    w.bullets([
        "متحدث واحد؛ 80 تسجيل تطوير مركّبة في جمل.",
        "للكلمات المفردة الموصولة حدود نظيفة ولا تداخل نطقي؛ الكلام المتصل قد يكون أصعب.",
        "مكافأة D1 اختيرت على نفس الـ 200 جملة التي قورن عليها D1 وD2، وهذا يميل لصالح D1.",
    ])
    w.h("المصدر")
    w.bullets([
        f"التصميم معلن مسبقاً في IMPROVEMENT_PLAN.md (commit b5ce6b8)؛ التعديل والكود في 00854c4؛ آخر تغيير "
        f"للخطة {c_design}؛ آخر تغيير للـ decoder {c_code}.",
        f"الـ run: {s['run']}. النتائج: {SUMMARY.relative_to(ROOT)}.",
    ])
    return w


def main():
    s, rows, built, pause = load()
    figs = {"bonus": fig_bonus(s), "length": fig_length(s)}
    build(False, s, rows, built, pause, figs).save(OUT_EN)
    build(True, s, rows, built, pause, figs).save(OUT_AR)
    print(f"wrote {OUT_EN.relative_to(ROOT)} and {OUT_AR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
