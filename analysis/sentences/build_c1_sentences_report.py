"""Phase 16b, Contribution 1 on sentences: the bilingual Word report (analysis/sentences/C1_SENTENCES_PLAN.md).

Every number is read at build time from reports/sentences/c1_sentences_results.json (written by c1_sentences.py) and
the step 2 run records. Nothing is decoded here. Offensive outputs are masked; the raw files stay as they are.

Outputs: reports/sentences/c1_sentences.docx (English) and c1_sentences_ar.docx (Arabic, technical terms in English).

Usage: .venv/Scripts/python.exe analysis/sentences/build_c1_sentences_report.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for sub in ("analysis/contribution1", "analysis/oov"):
    sys.path.insert(0, str(ROOT / sub))

from build_reports import OFFENSIVE
from build_vocab_scoring_dev_report import Writer, _rtl


def mask(text: str) -> str:
    """Presentation-layer masking, also inside joined tokens (a merge can glue an offensive word to another)."""
    words = []
    for w in text.split():
        for bad in OFFENSIVE:
            i = w.find(bad)
            if i >= 0 and len(bad) > 2:
                w = w[: i + 1] + "*" + w[i + 2:]
        words.append(w)
    return " ".join(words)

REPORTS = ROOT / "reports" / "sentences"
RESULTS = REPORTS / "c1_sentences_results.json"
CONFIG = ROOT / "analysis" / "sentences" / "c1_sentences_config.json"
NAMES = {"whisper": "Whisper-medium", "wav2vec2": "wav2vec2-large"}
RUNS = {"whisper_medium_lora_sentences_random_1337": "1337", "whisper_medium_lora_sentences_random_2024": "2024",
        "whisper_medium_lora_sentences_random_42": "42"}


def pct(v: float, d: int = 1) -> str:
    return f"{100 * v:.{d}f}%"


def pv(p: float) -> str:
    """p values: 0.0001 is the smallest possible with 10,000 shuffles."""
    return "0.0001" if p <= 0.0001 else f"{p:.3f}"


def sha(s: str) -> str:
    return s[:7] + (" (dirty)" if s.endswith("-dirty") else "")


def yesno(v: bool, ar: bool) -> str:
    return ("نعم" if v else "لا") if ar else ("yes" if v else "no")


def build(res: dict, cfg: dict, out: Path, ar: bool) -> None:
    w = Writer(arabic=ar)

    def t(en: str, arabic: str) -> str:
        return arabic if ar else en

    def ci(v: list[float], d: int = 1) -> str:
        return f"{100 * v[0]:.{d}f} {t('to', 'إلى')} {100 * v[1]:.{d}f}"

    q1, q2, q3, q4 = res["q1"], res["q2"], res["q3"], res["q4"]
    pooled = q1["pooled"]
    perm = pooled["permutation"]
    above = perm["p_one_sided"] < 0.05
    sw = res["software_check"]
    n_rec = cfg["data"]["recordings"]["total"]
    n_words = cfg["data"]["reference_words"]["total"]

    head = w.doc.add_heading(t("Contribution 1 on sentences: do the word confusions carry over?",
                               "المساهمة 1 على الجمل: هل تتكرر أخطاء الخلط بين الكلمات؟"), 0)
    if ar:
        _rtl(head)
    w.p(t(f"pdsr project, EXTENSION_PLAN.md Phase 16b, part 1. The analysis plan and every setting were committed before "
          f"anything was decoded ({res['plan_commit']}: analysis/sentences/C1_SENTENCES_PLAN.md and "
          f"c1_sentences_config.json). The two unadapted recognisers of Chapter 5 decoded the {n_rec} training and "
          f"development sentence recordings ({n_words} words). The test partition was not decoded and no test output was "
          "read, so this is not a contact with the test set.",
          f"مشروع pdsr، المرحلة 16b من EXTENSION_PLAN.md، الجزء الأول. حُفظت خطة التحليل وكل الإعدادات في commit قبل فك "
          f"ترميز أي شيء ({res['plan_commit']}: الملفان analysis/sentences/C1_SENTENCES_PLAN.md و"
          f"c1_sentences_config.json). وفكّ الـ recognisers غير المكيّفين من الفصل الخامس ترميز تسجيلات الجمل الـ {n_rec} "
          f"في مجموعتي التدريب والتطوير ({n_words} كلمة). ولم يُفكّ ترميز مجموعة الاختبار ولم يُقرأ أي ناتج اختبار، فهذا "
          "التحليل ليس اتصالًا بمجموعة الاختبار."))

    # 1. summary
    w.h(t("1. In one minute", "1. الخلاصة"))
    reading = t(
        f"This is above the chance level of {pct(perm['chance_mean'])} (one-sided p = {pv(perm['p_one_sided'])}), so the "
        "speaker's single-word confusions recur inside sentences more often than chance, as an association."
        if above else
        f"This is not above the chance level of {pct(perm['chance_mean'])} (one-sided p = {pv(perm['p_one_sided'])}), so "
        "the overlap was not shown to be more than chance.",
        f"وهذه النسبة أعلى من مستوى الصدفة البالغ {pct(perm['chance_mean'])} (p أحادية الطرف = {pv(perm['p_one_sided'])})، أي "
        "أن أخطاء الخلط في الكلمات المفردة تتكرر داخل الجمل أكثر مما تتوقعه الصدفة، بوصفه ارتباطًا."
        if above else
        f"وهذه النسبة ليست أعلى من مستوى الصدفة البالغ {pct(perm['chance_mean'])} (p أحادية الطرف = "
        f"{pv(perm['p_one_sided'])})، فلم يثبت أن التداخل أكبر من الصدفة.")
    w.bullets([
        t(f"Primary result (Q1): {pooled['matching']} of {pooled['projectable']} in-sentence substitutions "
          f"({pct(pooled['share'])}, 95% interval {ci(pooled['ci95_texts'])}) match an edge of the single-word confusion "
          "graph. " + reading,
          f"النتيجة الأساسية (Q1): {pooled['matching']} من {pooled['projectable']} استبدالًا داخل الجمل "
          f"({pct(pooled['share'])}، فترة 95% من {ci(pooled['ci95_texts'])}) تطابق edge في الـ confusion graph للكلمات "
          "المفردة. " + reading),
        t(f"Exact recurrence (Q1b): {pooled['q1b_exact_recurrence']['count']} of {pooled['q1b_exact_recurrence']['of']} "
          "in-sentence substitutions are the very same mistake (same word, same output) that the same recogniser made on "
          "a single word.",
          f"التكرار الحرفي (Q1b): {pooled['q1b_exact_recurrence']['count']} من {pooled['q1b_exact_recurrence']['of']} "
          "استبدالًا داخل الجمل هي الخطأ نفسه تمامًا (الكلمة نفسها والناتج نفسه) الذي ارتكبه الـ recogniser نفسه على "
          "كلمة مفردة."),
        t("Mistakes only sentences can have (Q2): " + "; ".join(
            f"{NAMES[m]} {q2[m]['merges']} merges, {q2[m]['splits']} splits and {q2[m]['boundary_shifts']} boundary "
            f"shifts (chance level {q2[m]['boundary_permutation']['chance_mean']:.1f})" for m in NAMES) + ".",
          "أخطاء لا تقع إلا في الجمل (Q2): " + "؛ ".join(
            f"{NAMES[m]}: {q2[m]['merges']} دمج، و{q2[m]['splits']} انقسام، و{q2[m]['boundary_shifts']} انتقال عند حدود "
            f"الكلمات (مستوى الصدفة {q2[m]['boundary_permutation']['chance_mean']:.1f})" for m in NAMES) + "."),
        t("Words alone against inside sentences (Q3): " + "; ".join(
            f"{NAMES[m]} {pct(q3[m]['alone']['accuracy'])} alone and {pct(q3[m]['in_sentences']['accuracy'])} in "
            f"sentences (difference {ci(q3[m]['difference_ci95_words'])} points)" for m in NAMES) + ".",
          "الكلمات منفردة مقابل داخل الجمل (Q3): " + "؛ ".join(
            f"{NAMES[m]}: {pct(q3[m]['alone']['accuracy'])} منفردة و{pct(q3[m]['in_sentences']['accuracy'])} داخل "
            f"الجمل (الفرق من {ci(q3[m]['difference_ci95_words'])} نقطة)" for m in NAMES) + "."),
        t(f"The sentence model's own development mistakes (Q4) are too few for statistics: D1 made "
          f"{', '.join(str(q4[r]['d1']['word_errors']) for r in RUNS)} word errors on the three seeds; they are listed in "
          "Section 6.",
          f"أخطاء نموذج الجمل نفسه على مجموعة التطوير (Q4) أقل من أن تُحلّل إحصائيًا: ارتكب D1 "
          f"{'، '.join(str(q4[r]['d1']['word_errors']) for r in RUNS)} خطأ كلمة على الـ seeds الثلاثة؛ وهي مدرجة في "
          "القسم 6."),
    ])

    # 2. what was run
    w.h(t("2. What was run", "2. ما الذي شُغّل"))
    dec = res["decoding"]
    w.p(t(f"Software check first: the 80 development words were decoded again with today's software. Whisper gave "
          f"{sw['whisper']['raw_identical']} of {sw['whisper']['n']} outputs identical to the saved ones of July and "
          f"wav2vec2 {sw['wav2vec2']['raw_identical']} of {sw['wav2vec2']['n']}, so the sentence outputs come from the "
          "same recognisers, at the same settings, as the outputs that built the graph.",
          f"أولًا فحص البرمجيات: أُعيد فك ترميز كلمات التطوير الثمانين بالبرمجيات الحالية. فأعطى Whisper "
          f"{sw['whisper']['raw_identical']} من {sw['whisper']['n']} ناتجًا مطابقًا للنواتج المحفوظة من يوليو، وأعطى "
          f"wav2vec2 ‏{sw['wav2vec2']['raw_identical']} من {sw['wav2vec2']['n']}، فنواتج الجمل صادرة عن الـ recognisers "
          "أنفسهم وبالإعدادات نفسها التي بُني منها الـ graph."))
    w.table([t("Recogniser", "الـ recogniser"), t("Split", "المجموعة"), t("Recordings", "التسجيلات"),
             t("WER (pdsr eval)", "WER (pdsr eval)"), "RTF"],
            [[NAMES[m], s, dec[m][s]["n_samples"], f"{dec[m][s]['wer']}%", dec[m][s]["rtf"]]
             for m in NAMES for s in ("train", "dev")])
    dc = res["digit_tokens_changed"]
    w.p(t("The WER of pdsr eval uses its own normaliser. The analysis uses the Chapter 5 normaliser after turning digits "
          "that stand for vocabulary numbers into words; tokens changed: " + ", ".join(
              f"{NAMES[m]} {dc[m]['sentences']} in sentences and {dc[m]['words_alone']} in single words" for m in NAMES)
          + ".",
          "يستخدم WER في pdsr eval الـ normaliser الخاص به. أما التحليل فيستخدم normaliser الفصل الخامس بعد تحويل الأرقام "
          "التي تمثل أعدادًا من المفردات إلى كلمات؛ الرموز التي تغيّرت: " + "، ".join(
              f"{NAMES[m]}: {dc[m]['sentences']} في الجمل و{dc[m]['words_alone']} في الكلمات المفردة" for m in NAMES)
          + "."))

    # 3. Q1
    w.h(t("3. Q1: do the single-word confusions come back?", "3. Q1: هل تعود أخطاء الخلط في الكلمات المفردة؟"))
    w.p(t("A substitution matches the graph when one of the three nearest vocabulary words to what was heard (within "
          "distance 0.65, not the true word) is an edge of the true word, the same rule that built the edges. The chance "
          "level shuffles the true words among the substitutions of each recogniser 10,000 times.",
          "يطابق الاستبدال الـ graph إذا كانت إحدى أقرب ثلاث كلمات من المفردات إلى ما سُمع (ضمن مسافة 0.65، وليست الكلمة "
          "الصحيحة) edge للكلمة الصحيحة، وهي القاعدة نفسها التي بُنيت بها الـ edges. ويُحسب مستوى الصدفة بخلط الكلمات "
          "الصحيحة بين استبدالات كل recogniser عشرة آلاف مرة."))
    rows = []
    for key, label in (("pooled", t("Both", "الاثنان")), ("whisper", NAMES["whisper"]), ("wav2vec2", NAMES["wav2vec2"])):
        b = q1[key]
        rows.append([label, b["substitutions"], b["projectable"], b["matching"], pct(b["share"]), ci(b["ci95_texts"]),
                     pct(b["permutation"]["chance_mean"]), pv(b["permutation"]["p_one_sided"])])
    w.table([t("Recogniser", "الـ recogniser"), t("Substitutions", "الاستبدالات"), t("Projectable", "قابلة للإسقاط"),
             t("Match", "تطابق"), t("Share", "النسبة"), t("95% interval", "فترة 95%"), t("Chance", "الصدفة"),
             t("p (one-sided)", "p أحادية الطرف")], rows)
    sp = pooled["same_pronunciation"]
    w.p(t(f"Same pronunciation, different spelling: {sp['count']} substitutions (for example "
          f"{', '.join(f'{a} as {b}' for (a, b), _ in sp['examples'][:4])}); without them the share is "
          f"{pct(sp['share_without'])}. Exact recurrence (Q1b): {pooled['q1b_exact_recurrence']['count']} of "
          f"{pooled['q1b_exact_recurrence']['of']} ({pct(pooled['q1b_exact_recurrence']['share'])}).",
          f"نطق واحد وكتابة مختلفة: {sp['count']} استبدالًا (مثل "
          f"{'، '.join(f'{a} كُتبت {b}' for (a, b), _ in sp['examples'][:4])})؛ ومن دونها تصبح النسبة "
          f"{pct(sp['share_without'])}. التكرار الحرفي (Q1b): {pooled['q1b_exact_recurrence']['count']} من "
          f"{pooled['q1b_exact_recurrence']['of']} ({pct(pooled['q1b_exact_recurrence']['share'])})."))
    w.table([t("Said", "المنطوق"), t("Heard as", "سُمع"), "Whisper", "wav2vec2", t("Nearest vocabulary words", "أقرب كلمات"),
             t("In the graph", "في الـ graph")],
            [[x["true"], mask(x["token"]), x["whisper"], x["wav2vec2"], ", ".join(x["targets"]) or "-",
              yesno(x["matches_graph"], ar)] for x in q1["most_frequent"]])

    # 4. Q2
    w.h(t("4. Q2: mistakes that only sentences have", "4. Q2: أخطاء لا تقع إلا في الجمل"))
    w.p(t("A merge is two said words heard as one token that sounds like both together; a split is one word heard as two "
          "tokens that together sound like it; a boundary shift is a substitution that sounds closer to the word once a "
          "sound of its neighbour is added. They are found by rules on text, without listening.",
          "الدمج كلمتان منطوقتان سُمعتا رمزًا واحدًا يشبه نطقهما معًا؛ والانقسام كلمة سُمعت رمزين يشبهان نطقها معًا؛ "
          "والانتقال عند الحدود استبدال يقترب من الكلمة إذا أُضيف إليها صوت من الكلمة المجاورة. وتُحدد بقواعد على النص "
          "دون استماع."))
    w.table([t("Recogniser", "الـ recogniser"), "WER", t("Correct", "صحيحة"), t("Substituted", "مستبدلة"),
             t("Deleted", "محذوفة"), t("Merges", "دمج"), t("Splits", "انقسام"), t("Inserted", "مُضافة"),
             t("Boundary shifts (chance, p)", "انتقال عند الحدود (الصدفة، p)"), t("Sentences fully right", "جمل صحيحة")],
            [[NAMES[m], f"{q2[m]['wer']:.1f}%", q2[m]["correct"], q2[m]["substituted"], q2[m]["deleted"], q2[m]["merges"],
              q2[m]["splits"], q2[m]["inserted"],
              f"{q2[m]['boundary_shifts']} ({q2[m]['boundary_permutation']['chance_mean']:.1f}, "
              f"{pv(q2[m]['boundary_permutation']['p_one_sided'])})",
              f"{q2[m]['sentences_fully_right']} / {q2[m]['sentences']}"] for m in NAMES])
    lw = q2["whisper"]["outputs_3x_longer"]
    w.p(t(f"Whisper wrote {lw['recordings']} outputs at least three times longer than their sentence, often the same "
          f"short sound repeated; they hold {lw['insertions']} of its {q2['whisper']['inserted']} inserted words, which is "
          "why its WER is above 100%.",
          f"كتب Whisper ‏{lw['recordings']} نواتج طولها ثلاثة أضعاف جملتها على الأقل، وكثيرًا ما تكون صوتًا قصيرًا مكررًا؛ "
          f"وفيها {lw['insertions']} من كلماته المُضافة البالغة {q2['whisper']['inserted']}، ولهذا يتجاوز WER لديه 100%."))
    ex_rows = []
    labels = {"merges": t("merge", "دمج"), "splits": t("split", "انقسام"), "boundary_shifts": t("boundary shift", "انتقال"),
              "substitutions": t("substitution", "استبدال")}
    for m in NAMES:
        for kind, label in labels.items():
            for (said, heard), n in q2[m]["examples"][kind][:3]:
                ex_rows.append([NAMES[m], label, said, mask(heard), n])
    w.table([t("Recogniser", "الـ recogniser"), t("Type", "النوع"), t("Said", "المنطوق"), t("Heard as", "سُمع"),
             t("Times", "المرات")], ex_rows)

    # 5. Q3
    w.h(t("5. Q3: words alone against inside sentences", "5. Q3: الكلمات منفردة مقابل داخل الجمل"))
    w.p(t(f"The {q3['words']} vocabulary words that the sentences use, on their training and development recordings. "
          "Intervals resample words with all their recordings, 10,000 times.",
          f"كلمات المفردات الـ {q3['words']} التي تستخدمها الجمل، على تسجيلاتها في التدريب والتطوير. وتُعيد الفترات "
          "معاينة الكلمات مع كل تسجيلاتها عشرة آلاف مرة."))
    w.table([t("Recogniser", "الـ recogniser"), t("Right alone", "صحيحة منفردة"), t("Right in sentences", "صحيحة في الجمل"),
             t("Difference (95% interval)", "الفرق (فترة 95%)"), t("Words always wrong alone", "كلمات خاطئة دائمًا منفردة"),
             t("Spearman (95% interval)", "Spearman (فترة 95%)")],
            [[NAMES[m], f"{q3[m]['alone']['correct']} / {q3[m]['alone']['n']} ({pct(q3[m]['alone']['accuracy'])})",
              f"{q3[m]['in_sentences']['correct']} / {q3[m]['in_sentences']['n']} "
              f"({pct(q3[m]['in_sentences']['accuracy'])})",
              f"{100 * q3[m]['difference']:+.1f} ({ci(q3[m]['difference_ci95_words'])})",
              f"{q3[m]['words_error_rate_1_alone']} / {q3['words']}",
              f"{q3[m]['spearman']:.2f} ({q3[m]['spearman_ci95_words'][0]:.2f} {t('to', 'إلى')} "
              f"{q3[m]['spearman_ci95_words'][1]:.2f})"]
             for m in NAMES])

    # 6. Q4
    w.h(t("6. Q4: the sentence model's own development mistakes", "6. Q4: أخطاء نموذج الجمل نفسه على مجموعة التطوير"))
    w.p(t("The three runs of the chosen data on the 28 real development sentences, D1 at each run's bonus (0) and free "
          "decoding. Description only: too few mistakes for statistics, and development chose the checkpoints.",
          "التشغيلات الثلاثة للبيانات المختارة على جمل التطوير الحقيقية الـ 28، مع D1 بقيمة bonus الخاصة بكل تشغيل (0) ومع "
          "free decoding. للوصف فقط: الأخطاء أقل من أن تُحلّل إحصائيًا، ومجموعة التطوير هي التي اختارت الـ checkpoints."))
    w.table([t("Seed", "الـ seed"), t("D1 word errors", "أخطاء D1"), t("D1 substitutions in the graph", "استبدالات D1 في الـ graph"),
             t("Free word errors", "أخطاء free"), t("Free substitutions in the graph", "استبدالات free في الـ graph")],
            [[RUNS[r], q4[r]["d1"]["word_errors"],
              f"{q4[r]['d1']['substitutions_matching_graph']} / {q4[r]['d1']['substitutions']}",
              q4[r]["free"]["word_errors"],
              f"{q4[r]['free']['substitutions_matching_graph']} / {q4[r]['free']['substitutions']}"] for r in RUNS])
    w.table([t("Seed", "الـ seed"), t("Recording", "التسجيل"), t("D1 output", "ناتج D1"), t("Type", "النوع"),
             t("Said", "المنطوق"), t("Heard as", "سُمع"), t("In the graph", "في الـ graph")],
            [[RUNS[r], e["audio"], mask(e["hyp"]), e["type"], e.get("true", "-"), mask(e.get("token", "-")),
              yesno(e["matches_graph"], ar) if "matches_graph" in e else "-"]
             for r in RUNS for e in q4[r]["d1"]["errors"]])

    # 7. limits and provenance
    w.h(t("7. How to read this", "7. كيف تُقرأ هذه النتائج"))
    w.bullets([
        t("Exploratory, planned after the sentence test results were known; it uses no test data, tunes nothing and "
          "changes no earlier result.",
          "تحليل استكشافي خُطط له بعد معرفة نتائج اختبار الجمل؛ لا يستخدم بيانات اختبار ولا يضبط شيئًا ولا يغيّر أي نتيجة سابقة."),
        t("One speaker, and 60 fixed texts recorded up to four times, so the same mistake can repeat across recordings of "
          "one text; the bootstrap over texts allows for this only approximately.",
          "متحدث واحد، و60 نصًا ثابتًا سُجّل كل منها حتى أربع مرات، فقد يتكرر الخطأ نفسه في تسجيلات النص الواحد؛ والـ "
          "bootstrap على النصوص يراعي ذلك تقريبيًا فقط."),
        t("The unadapted recognisers are not the system used in the application; this asks whether the speaker's "
          "single-word confusion pattern also describes mistakes inside sentences, not how the adapted model fails.",
          "الـ recognisers غير المكيّفين ليسوا النظام المستخدم في التطبيق؛ فالسؤال هنا هل يصف نمط الخلط في الكلمات المفردة "
          "أخطاء الجمل أيضًا، لا كيف يخطئ النموذج المكيّف."),
        t("The word alignment is the standard one behind WER: it pairs words by position, not by sound, so when a "
          "recogniser writes a different phrase, some substitutions pair words that were not confused. This pulls the "
          "share towards chance, and the chance level is computed on the same pairs.",
          "محاذاة الكلمات هي المحاذاة المعتادة في WER: تقرن الكلمات بحسب موضعها لا بحسب صوتها، فإذا كتب الـ recogniser "
          "عبارة مختلفة اقترنت بعض الاستبدالات بكلمات لم يُخلط بينها. وهذا يقرّب النسبة من مستوى الصدفة، ومستوى الصدفة "
          "محسوب على الأزواج نفسها."),
        t("Whisper's language model can turn a misheard word into a fluent phrase, so its mistakes mix sound and language.",
          "قد يحوّل نموذج اللغة في Whisper كلمة أُسيء سماعها إلى عبارة سلسة، فأخطاؤه تخلط بين الصوت واللغة."),
        t("Merges, splits and boundary shifts are found by rules on text, without listening, so the counts are approximate.",
          "يُحدَّد الدمج والانقسام والانتقال عند الحدود بقواعد على النص دون استماع، فالأعداد تقريبية."),
        t("The results describe these recordings as prepared for the corpus, not live speech.",
          "تصف النتائج هذه التسجيلات كما أُعدّت للمدوّنة، لا الكلام المباشر."),
    ])
    w.h(t("8. Files", "8. الملفات"))
    w.bullets([
        f"analysis/sentences/C1_SENTENCES_PLAN.md, c1_sentences_config.json (commit {res['plan_commit']}, config sha256 "
        f"{res['config_sha256'][:12]})",
        "analysis/sentences/run_c1_sentences_decode.sh; runs/zeroshot_recheck/, runs/whisper_medium_zeroshot_sentences_1337/, "
        "runs/wav2vec2_large_zeroshot_sentences_1337/ (decoded at " + ", ".join(
            f"{NAMES[m]} {sha(res['decoding'][m]['git_sha'])}" for m in NAMES) + ")",
        f"analysis/sentences/c1_sentences.py (run on the working copy of {res['script_git_sha'][:7]}, the script not yet "
        "committed); reports/sentences/"
        "c1_sentences_results.json and c1_sentences_alignments.jsonl",
    ])
    w.save(out)


def main() -> None:
    res = json.loads(RESULTS.read_text(encoding="utf-8"))
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    for ar, name in ((False, "c1_sentences.docx"), (True, "c1_sentences_ar.docx")):
        build(res, cfg, REPORTS / name, ar)
        print("wrote", name)


if __name__ == "__main__":
    main()
