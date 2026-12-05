"""Phase 16b, Contribution 2 on sentences: the bilingual Word report (analysis/sentences/C2_SENTENCES_PLAN.md).

Every number is read at build time from reports/sentences/c2_sentences_results.json (written by c2_sentences.py).
Nothing is measured here.

Outputs: reports/sentences/c2_sentences.docx (English) and c2_sentences_ar.docx (Arabic, technical terms in English).

Usage: .venv/Scripts/python.exe analysis/sentences/build_c2_sentences_report.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis" / "contribution1"))

from build_vocab_scoring_dev_report import Writer, _rtl

REPORTS = ROOT / "reports" / "sentences"
RESULTS = REPORTS / "c2_sentences_results.json"
CONFIG = ROOT / "analysis" / "sentences" / "c2_sentences_config.json"


def pv(p: float) -> str:
    if p == 0:
        return "< 0.00001"
    return f"{p:.2g}" if p < 0.001 else f"{p:.3f}"


def sha(s: str) -> str:
    return s[:7]


def build(res: dict, cfg: dict, out: Path, ar: bool) -> None:
    w = Writer(arabic=ar)

    def t(en: str, arabic: str) -> str:
        return arabic if ar else en

    def rng(v: list[float], d: int = 1) -> str:
        return f"{v[0]:.{d}f} {t('to', 'إلى')} {v[1]:.{d}f}"

    v, q1, q2, q3, q4 = res["validation"], res["q1"], res["q2"], res["q3"], res["q4"]
    sens = q1["sensitivity_aligned_alone"]
    lower = q1["median_d_hz"] < 0
    sig = q1["wilcoxon_p"] < 0.05
    ok = v["adequate"]
    diag = json.loads((REPORTS / "c2_sentences_diagnosis.json").read_text(encoding="utf-8"))
    flag = "" if ok else t(" (unreliable)", " (غير موثوقة)")

    head = w.doc.add_heading(t("Contribution 2 on sentences: does F1 change when words are said together?",
                               "المساهمة 2 على الجمل: هل يتغيّر F1 عندما تُنطق الكلمات معًا؟"), 0)
    if ar:
        _rtl(head)
    w.p(t(f"pdsr project, EXTENSION_PLAN.md Phase 16b, part 2. The analysis plan and every setting were committed before "
          f"anything was measured ({res['plan_commit']}: analysis/sentences/C2_SENTENCES_PLAN.md and "
          "c2_sentences_config.json). Only training and development recordings were used: no test recording, test output "
          "or test feature was read, so this is not a contact with the test set.",
          f"مشروع pdsr، المرحلة 16b من EXTENSION_PLAN.md، الجزء الثاني. حُفظت خطة التحليل وكل الإعدادات في commit قبل قياس "
          f"أي شيء ({res['plan_commit']}: الملفان analysis/sentences/C2_SENTENCES_PLAN.md وc2_sentences_config.json). "
          "واستُخدمت تسجيلات التدريب والتطوير فقط: لم يُقرأ أي تسجيل اختبار أو ناتج اختبار أو خاصية اختبار، فهذا التحليل "
          "ليس اتصالًا بمجموعة الاختبار."))

    # 1. summary
    w.h(t("1. In one minute", "1. الخلاصة"))
    if not ok:
        w.p(t("By the rule fixed before anything was measured, the aligner did not pass its check, so every F1 and "
              "duration result inside sentences below is listed only for completeness, marked unreliable, and not "
              "interpreted. Contribution 2 on sentences therefore stays open.",
              "بحسب القاعدة المحددة قبل أي قياس، لم تنجح أداة المحاذاة في فحصها، فكل نتائج F1 والمدة داخل الجمل أدناه "
              "مدرجة للاكتمال فقط، وموسومة بأنها غير موثوقة، ولا تُفسَّر. ولذلك تبقى المساهمة 2 على الجمل مفتوحة."))
    direction = t("lower" if lower else "higher", "أقل" if lower else "أعلى")
    w.bullets([
        t(f"Aligner check: on the 200 joined sequences, {100 * v['share_iou_at_least_0.5']:.1f}% of words were placed with "
          f"at least half overlap with their true position, and F1 inside the placed and the true intervals agreed with a "
          f"Spearman correlation of {v['v2_spearman']:.2f}. By the rule fixed in advance the alignment is "
          + ("adequate." if v["adequate"] else "NOT adequate, so the F1 results below are unreliable."),
          f"فحص المحاذاة: على التسلسلات المدمجة الـ 200، وُضعت {100 * v['share_iou_at_least_0.5']:.1f}% من الكلمات بتداخل "
          f"لا يقل عن النصف مع موضعها الحقيقي، واتفق F1 داخل المقطع الموضوع والمقطع الحقيقي بارتباط Spearman قدره "
          f"{v['v2_spearman']:.2f}. وبحسب القاعدة المحددة مسبقًا فإن المحاذاة "
          + ("كافية." if v["adequate"] else "غير كافية، فنتائج F1 أدناه غير موثوقة.")),
        t(f"Primary result (Q1){flag}: over {q1['words']} words, F1 inside sentences was {direction} than alone by a median of "
          f"{abs(q1['median_d_hz']):.1f} Hz (95% interval {rng(q1['median_ci95_words'])} Hz); "
          f"{q1['words_lower_in_sentences']} of {q1['words']} words were lower; Wilcoxon p = {pv(q1['wilcoxon_p'])}"
          + (", so " if ok else "; ") + (("F1 differs inside sentences." if sig else "the difference was not shown.") if ok
             else "not read, because the aligner failed its check."),
          f"النتيجة الأساسية (Q1){flag}: على {q1['words']} كلمة، كان F1 داخل الجمل {direction} منه منفردة بوسيط "
          f"{abs(q1['median_d_hz']):.1f} Hz (فترة 95% من {rng(q1['median_ci95_words'])} Hz)؛ و"
          f"{q1['words_lower_in_sentences']} من {q1['words']} كلمة كانت أقل؛ وp لاختبار Wilcoxon = {pv(q1['wilcoxon_p'])}، "
          + (("فـ F1 يختلف داخل الجمل." if sig else "فلم يثبت الفرق.") if ok
             else "ولا تُقرأ النتيجة لأن المحاذاة لم تنجح في فحصها.")),
        t(f"Q2{flag}: the change in F1 and the change in how often a word is misheard had a Spearman correlation of "
          f"{q2['spearman']:.2f} (95% interval {rng(q2['ci95_words'], 2)}).",
          f"Q2{flag}: بلغ ارتباط Spearman بين تغيّر F1 وتغيّر عدد مرات سوء سماع الكلمة {q2['spearman']:.2f} "
          f"(فترة 95% من {rng(q2['ci95_words'], 2)})."),
        t(f"Q3{flag}, the Chapter 6 contrast inside sentences: Cliff's delta {q3['A']['cliff_delta']:.2f} for same-wrong against "
          f"both-correct ({q3['A']['n_a']} and {q3['A']['n_b']} occurrences, interval "
          f"{rng(q3['A']['delta_ci95_words'], 2)}), and {q3['B']['cliff_delta']:.2f} for all both-wrong against "
          f"both-correct (interval {rng(q3['B']['delta_ci95_words'], 2)}).",
          f"Q3{flag}، مقارنة الفصل السادس داخل الجمل: Cliff's delta = {q3['A']['cliff_delta']:.2f} للخطأ المشترك نفسه مقابل "
          f"الصواب المشترك ({q3['A']['n_a']} و{q3['A']['n_b']} ظهورًا، الفترة {rng(q3['A']['delta_ci95_words'], 2)})، "
          f"و{q3['B']['cliff_delta']:.2f} لكل الأخطاء المشتركة مقابل الصواب المشترك (الفترة "
          f"{rng(q3['B']['delta_ci95_words'], 2)})."),
        t(f"Q4{flag}: words were {100 * (1 - q4['median_ratio']):.0f}% shorter inside sentences (median ratio "
          f"{q4['median_ratio']:.2f}); the F1 change and the shortening had a Spearman correlation of "
          f"{q4['spearman_d_log_ratio']:.2f} (interval {rng(q4['ci95_words'], 2)}).",
          f"Q4{flag}: كانت الكلمات أقصر داخل الجمل بنسبة {100 * (1 - q4['median_ratio']):.0f}% (وسيط النسبة "
          f"{q4['median_ratio']:.2f})؛ وبلغ ارتباط Spearman بين تغيّر F1 والقِصَر {q4['spearman_d_log_ratio']:.2f} "
          f"(الفترة {rng(q4['ci95_words'], 2)})."),
    ])

    # 2. aligner
    w.h(t("2. Finding the words inside each sentence", "2. تحديد مواضع الكلمات داخل كل جملة"))
    w.p(t("Forced alignment: the unadapted wav2vec2-large is given the known sentence text and places each word in time "
          "(20 ms frames). It was tested on the 200 joined development sequences, where each word's true position is "
          "known; their audio was rebuilt from the word recordings and matched the saved files sample for sample.",
          "المحاذاة القسرية: يُعطى wav2vec2-large غير المكيّف نص الجملة المعروف فيضع كل كلمة في موضعها الزمني (إطارات 20 "
          "ms). واختُبرت على تسلسلات التطوير المدمجة الـ 200 التي يُعرف فيها الموضع الحقيقي لكل كلمة؛ وأُعيد بناء صوتها من "
          "تسجيلات الكلمات فطابق الملفات المحفوظة عينةً بعينة."))
    w.table([t("Check", "الفحص"), t("Result", "النتيجة"), t("Rule", "القاعدة")], [
        [t("Words with overlap (IoU) of at least 0.5", "كلمات بتداخل (IoU) لا يقل عن 0.5"),
         f"{100 * v['share_iou_at_least_0.5']:.1f}%", t("at least 80%", "80% على الأقل")],
        [t("Median IoU", "وسيط IoU"), f"{v['median_iou']:.2f}", "-"],
        [t("Median start and end errors", "وسيط خطأ البداية والنهاية"),
         f"{v['median_start_error_ms']:.0f} ms, {v['median_end_error_ms']:.0f} ms", "-"],
        [t("F1 in placed against true interval (Spearman)", "F1 في المقطع الموضوع مقابل الحقيقي (Spearman)"),
         f"{v['v2_spearman']:.2f}", t("at least 0.8", "0.8 على الأقل")],
        [t("Median F1 difference", "وسيط فرق F1"), f"{v['v2_median_abs_diff_hz']:.1f} Hz", "-"],
        [t("Adequate", "كافية"), t("yes" if v["adequate"] else "no", "نعم" if v["adequate"] else "لا"), ""],
    ])
    bp = diag["by_position"]
    w.p(t(f"Why it failed (described after the run, changing nothing): the placed interval is mostly inside the word "
          f"({100 * diag['median_share_of_aligned_inside_true']:.0f}% of it, median) but covers only "
          f"{100 * diag['median_share_of_true_covered']:.0f}% of the word, starting about "
          f"{1000 * diag['median_signed_start_error_s']:.0f} ms late; {100 * diag['share_with_no_overlap']:.1f}% of words "
          f"were placed with no overlap at all; and the last word of a sequence was placed worst "
          f"({100 * bp['last']['share_iou_at_least_0.5']:.0f}% with IoU of at least 0.5, against "
          f"{100 * bp['first']['share_iou_at_least_0.5']:.0f}% for the first). This aligner marks each letter at a short "
          "peak, so its word spans come out narrow.",
          f"سبب الإخفاق (وُصف بعد التشغيل دون تغيير شيء): يقع المقطع الموضوع في معظمه داخل الكلمة "
          f"({100 * diag['median_share_of_aligned_inside_true']:.0f}% منه، بالوسيط) لكنه لا يغطي إلا "
          f"{100 * diag['median_share_of_true_covered']:.0f}% من الكلمة، ويبدأ متأخرًا بنحو "
          f"{1000 * diag['median_signed_start_error_s']:.0f} ms؛ ووُضعت {100 * diag['share_with_no_overlap']:.1f}% من "
          f"الكلمات دون أي تداخل؛ وكانت الكلمة الأخيرة في التسلسل الأسوأ موضعًا "
          f"({100 * bp['last']['share_iou_at_least_0.5']:.0f}% بتداخل IoU لا يقل عن 0.5، مقابل "
          f"{100 * bp['first']['share_iou_at_least_0.5']:.0f}% للأولى). فهذه الأداة تعلّم كل حرف عند قمة قصيرة، فتخرج "
          "مقاطع الكلمات ضيقة."))
    pl, rp = res["plausibility"], res["ch6_reproduction"]
    w.p(t(f"The joined sequences have pauses between words, so this check is easier than connected speech. On the real "
          f"sentences the median placed word lasted {pl['median_duration_s']:.2f} s, against {pl['alone_median_aligned_duration_s']:.2f} s "
          f"for the same words alone, and {pl['missing_f1']} of {pl['occurrences']} occurrences had no F1 value. F1 alone, "
          f"recomputed with the Chapter 6 settings, matched the saved Chapter 6 values for all {rp['compared']} recordings "
          f"(largest difference {rp['max_abs_diff_hz']} Hz).",
          f"في التسلسلات المدمجة فواصل بين الكلمات، فهذا الفحص أسهل من الكلام المتصل. وعلى الجمل الحقيقية بلغ وسيط مدة "
          f"الكلمة الموضوعة {pl['median_duration_s']:.2f} ثانية، مقابل {pl['alone_median_aligned_duration_s']:.2f} ثانية "
          f"للكلمات نفسها منفردة، ولم يكن لـ {pl['missing_f1']} من {pl['occurrences']} ظهورًا قيمة F1. وطابق F1 للكلمات "
          f"المنفردة، بعد إعادة حسابه بإعدادات الفصل السادس، القيم المحفوظة في الفصل السادس لكل التسجيلات الـ {rp['compared']} "
          f"(أكبر فرق {rp['max_abs_diff_hz']} Hz)."))

    # 3. Q1
    w.h(t("3. Q1: F1 alone and inside sentences", "3. Q1: F1 منفردة وداخل الجمل") + flag)
    w.table([t("F1 alone measured", "طريقة قياس F1 منفردة"), t("Words", "الكلمات"), t("Median alone", "الوسيط منفردة"),
             t("Median in sentences", "الوسيط في الجمل"), t("Median change (95% interval)", "وسيط التغيّر (فترة 95%)"),
             t("Lower in sentences", "أقل في الجمل"), "Wilcoxon p"],
            [[t(label_en, label_ar), b["words"], f"{b['median_f1_alone_hz']:.0f} Hz", f"{b['median_f1_sentences_hz']:.0f} Hz",
              f"{b['median_d_hz']:+.1f} Hz ({rng(b['median_ci95_words'])})", b["words_lower_in_sentences"],
              pv(b["wilcoxon_p"])]
             for b, label_en, label_ar in ((q1, "whole recording (Chapter 6)", "التسجيل كاملًا (الفصل السادس)"),
                                           (sens, "placed interval", "المقطع الموضوع"))])
    w.p(t("The change is F1 in sentences minus F1 alone, one value per word (the mean of its occurrences or recordings).",
          "التغيّر هو F1 في الجمل ناقص F1 منفردة، بقيمة واحدة لكل كلمة (متوسط ظهوراتها أو تسجيلاتها)."))

    # 4. Q2 and Q4
    w.h(t("4. Q2 and Q4: misrecognition and duration", "4. Q2 وQ4: سوء التعرّف والمدة") + flag)
    w.table([t("Question", "السؤال"), t("Words", "الكلمات"), "Spearman", t("95% interval", "فترة 95%"), "p"],
            [[t("Q2: F1 change against change in error rate", "Q2: تغيّر F1 مقابل تغيّر معدل الخطأ"), q2["words"],
              f"{q2['spearman']:.2f}", rng(q2["ci95_words"], 2), pv(q2["p"])],
             [t("Q4: F1 change against shortening (log ratio)", "Q4: تغيّر F1 مقابل القِصَر (log النسبة)"), q4["words"],
              f"{q4['spearman_d_log_ratio']:.2f}", rng(q4["ci95_words"], 2), pv(q4["p"])]])
    w.p(t(f"The error rate is averaged over the two unadapted recognisers, from the Contribution 1 analysis; its median "
          f"change was {100 * q2['median_error_change']:+.1f} points. Median word duration: {q4['median_duration_alone_s']:.2f} s "
          f"alone and {q4['median_duration_sentences_s']:.2f} s in sentences (ratio {q4['median_ratio']:.2f}, interval "
          f"{rng(q4['median_ratio_ci95_words'], 2)}).",
          f"معدل الخطأ هو متوسط الـ recognisers غير المكيّفين، من تحليل المساهمة 1؛ وكان وسيط تغيّره "
          f"{100 * q2['median_error_change']:+.1f} نقطة. وسيط مدة الكلمة: {q4['median_duration_alone_s']:.2f} ثانية منفردة "
          f"و{q4['median_duration_sentences_s']:.2f} ثانية في الجمل (النسبة {q4['median_ratio']:.2f}، الفترة "
          f"{rng(q4['median_ratio_ci95_words'], 2)})."))

    # 5. Q3
    w.h(t("5. Q3: the Chapter 6 contrast inside sentences", "5. Q3: مقارنة الفصل السادس داخل الجمل") + flag)
    g = q3["groups"]
    w.p(t(f"Groups of word occurrences by the two recognisers' outputs: both correct {g.get('CC', 0)}, same wrong output "
          f"{g.get('WW-same', 0)}, different wrong outputs {g.get('WW-diff', 0)}, only Whisper correct "
          f"{g.get('RW-whisper', 0)}, only wav2vec2 correct {g.get('RW-wav2vec2', 0)}.",
          f"مجموعات ظهورات الكلمات بحسب ناتجي الـ recognisers: كلاهما صحيح {g.get('CC', 0)}، والناتج الخاطئ نفسه "
          f"{g.get('WW-same', 0)}، ونواتج خاطئة مختلفة {g.get('WW-diff', 0)}، وWhisper وحده صحيح {g.get('RW-whisper', 0)}، "
          f"وwav2vec2 وحده صحيح {g.get('RW-wav2vec2', 0)}."))
    rows = []
    for key, en, arl in (("A", "same wrong against both correct", "الخطأ نفسه مقابل الصواب المشترك"),
                         ("B", "all both wrong against both correct", "كل الأخطاء المشتركة مقابل الصواب المشترك")):
        c, r = q3[key], q3[key + "_residual"]
        rows.append([t(en, arl), f"{c['n_a']} / {c['n_b']}", f"{c['median_a']:.0f} / {c['median_b']:.0f} Hz",
                     f"{c['cliff_delta']:.2f} ({rng(c['delta_ci95_words'], 2)})", pv(c["mann_whitney_p"]),
                     f"{r['cliff_delta']:.2f} (p {pv(r['mann_whitney_p'])})"])
    w.table([t("Contrast", "المقارنة"), t("Occurrences", "الظهورات"), t("Median F1", "وسيط F1"),
             t("Cliff's delta (95% interval)", "Cliff's delta (فترة 95%)"), "Mann-Whitney p",
             t("After the vowel check", "بعد فحص الحروف المتحركة")], rows)
    ex = q3["expected_f1_difference_A"]
    w.p(t(f"Chapter 6 found delta = -0.40 between the same two groups of single-word recordings. The vowel check removes "
          f"the F1 expected from each word's vowels; the expected F1 itself differed between the groups of contrast A by "
          f"delta {ex['cliff_delta']:.2f}.",
          f"وجد الفصل السادس delta = -0.40 بين المجموعتين نفسيهما من تسجيلات الكلمات المفردة. ويزيل فحص الحروف المتحركة "
          f"قيمة F1 المتوقعة من حروف كل كلمة؛ واختلفت القيمة المتوقعة نفسها بين مجموعتي المقارنة A بقيمة delta "
          f"{ex['cliff_delta']:.2f}."))

    # 6. limits
    w.h(t("6. How to read this", "6. كيف تُقرأ هذه النتائج"))
    w.bullets([
        t("Exploratory, planned after the sentence test and Contribution 1 results were known; Q1 is the only primary "
          "test, and the others are reported without correction.",
          "تحليل استكشافي خُطط له بعد معرفة نتائج اختبار الجمل والمساهمة 1؛ وQ1 هو الاختبار الأساسي الوحيد، والباقي "
          "يُعرض دون تصحيح."),
        t("The aligner is an unadapted recogniser on dysarthric speech; boundaries are approximate, and the check on joined "
          "sequences is easier than connected speech.",
          "أداة المحاذاة recogniser غير مكيّف على كلام مصاب بعسر النطق؛ فالحدود تقريبية، والفحص على التسلسلات المدمجة أسهل "
          "من الكلام المتصل."),
        t("Neighbouring sounds blend at word edges in connected speech, so part of a word's interval may carry its "
          "neighbour.",
          "تمتزج الأصوات المتجاورة عند حدود الكلمات في الكلام المتصل، فقد يحمل جزء من مقطع الكلمة صوت جارتها."),
        t("Formant values are automatic estimates, not checked by hand; a whole-word mean F1 is not a clinical measure.",
          "قيم الـ formants تقديرات آلية لم تُراجع يدويًا؛ ومتوسط F1 للكلمة كاملة ليس مقياسًا سريريًا."),
        t("One speaker and 60 fixed texts; the results describe these recordings as prepared for the corpus, not live "
          "speech.",
          "متحدث واحد و60 نصًا ثابتًا؛ وتصف النتائج هذه التسجيلات كما أُعدّت للمدوّنة، لا الكلام المباشر."),
    ])
    w.h(t("7. Files", "7. الملفات"))
    w.bullets([
        f"analysis/sentences/C2_SENTENCES_PLAN.md, c2_sentences_config.json (commit {res['plan_commit']}, config sha256 "
        f"{res['config_sha256'][:12]})",
        f"analysis/sentences/c2_sentences.py (run on the working copy of {sha(res['script_git_sha'])}, the script not yet "
        f"committed; device {res['device']}); reports/sentences/c2_sentences_results.json, c2_sentences_occurrences.jsonl, "
        "c2_sentences_alignment.jsonl",
        "analysis/sentences/c2_sentences_diagnosis.py (added after the run, listed in the plan's deviation log); "
        "reports/sentences/c2_sentences_diagnosis.json",
    ])
    w.save(out)


def main() -> None:
    res = json.loads(RESULTS.read_text(encoding="utf-8"))
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    for ar, name in ((False, "c2_sentences.docx"), (True, "c2_sentences_ar.docx")):
        build(res, cfg, REPORTS / name, ar)
        print("wrote", name)


if __name__ == "__main__":
    main()
