"""Phase 16 of EXTENSION_PLAN.md: the bilingual report of the single sentence test pass (test-set log P20 to P23).

Every number is read at build time from reports/sentences/sentence_test_results.json and the saved outputs of the
test pass (runs/sentences_test/<run>/test_sentences.jsonl, runs/<run>/predictions_test_words.jsonl). Nothing is
decoded here.

Outputs: reports/sentences/sentence_test_report.docx (English) and sentence_test_report_ar.docx (Arabic, technical terms
in English).

Usage: .venv/Scripts/python.exe analysis/sentences/build_sentence_test_report.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for sub in ("analysis/contribution1", "analysis/oov", "analysis/sentences"):
    sys.path.insert(0, str(ROOT / sub))
sys.path.insert(0, str(ROOT))

from build_reports import mask
from build_vocab_scoring_dev_report import Writer, _rtl

from pdsr.metrics.wer_cer import normalize_text
from pdsr.utils.io import read_jsonl

REPORTS = ROOT / "reports" / "sentences"
RESULTS = REPORTS / "sentence_test_results.json"
CONFIG = ROOT / "analysis" / "sentences" / "sentence_test_config.json"
TRAIN = ROOT / "data" / "processed_sentence_model" / "train" / "manifest.jsonl"
LABEL = {"d1": "D1", "free": "Free", "d2": "D2", "phrase": "Closed-phrase"}
SHORT = {"whisper_medium_lora_sentences_1337": ("plain", "1337"),
         "whisper_medium_lora_sentences_random_1337": ("random", "1337"),
         "whisper_medium_lora_sentences_random_2024": ("random", "2024"),
         "whisper_medium_lora_sentences_random_42": ("random", "42")}


def num(v: float) -> str:
    s = f"{v:.2f}".rstrip("0")
    return s + "0" if s.endswith(".") else s


def build(res: dict, cfg: dict, out: Path, ar: bool) -> None:
    w = Writer(arabic=ar)

    def t(en: str, arabic: str) -> str:
        return arabic if ar else en

    runs = res["runs"]
    names = list(runs)
    trained = {normalize_text(r["text"]) for r in read_jsonl(TRAIN)}
    rows = {r: read_jsonl(ROOT / "runs" / "sentences_test" / r / "test_sentences.jsonl") for r in names}
    first = rows[names[0]]
    n_sent = len(first)
    n_seen = sum(normalize_text(r["ref"]) in trained for r in first)
    unseen = sorted({r["ref"] for r in first if normalize_text(r["ref"]) not in trained})
    mean = res["random_mean"]
    log = cfg["test_set_log"]

    head = w.doc.add_heading(t("The sentence test: one pass on the test partition",
                               "اختبار الجمل: تمريرة واحدة على مجموعة الاختبار"), 0)
    if ar:
        _rtl(head)
    starts = [runs[r]["meta"]["started"] for r in names]
    ends = [runs[r]["meta"]["finished"] for r in names]
    w.p(t(f"pdsr project, EXTENSION_PLAN.md Phase 16. Test-set log {log[names[0]]} to {log[names[-1]]}. The settings were "
          f"frozen in analysis/sentences/sentence_test_config.json and committed before any test recording was decoded "
          f"(commits 8a7c7d5 and 6379f33). The pass ran from {min(starts)} to {max(ends)}. Each run was scored on the test "
          "partition once.",
          f"مشروع pdsr، المرحلة 16 من EXTENSION_PLAN.md. سجل مجموعة الاختبار من {log[names[0]]} إلى {log[names[-1]]}. ثُبّتت "
          "الإعدادات في analysis/sentences/sentence_test_config.json وحُفظت في commit قبل فك ترميز أي تسجيل اختبار "
          f"(الـ commits ‏8a7c7d5 و6379f33). جرت التمريرة من {min(starts)} إلى {max(ends)}. وقُيّم كل تشغيل على مجموعة "
          "الاختبار مرة واحدة."))

    w.h(t("1. In one minute", "1. الخلاصة"))
    w.bullets([
        t(f"The chosen setup (random-order examples, three seeds), with D1 on the {n_sent} test sentences: mean WER "
          f"{num(mean['d1']['wer'])}%, mean {num(mean['d1']['fully_right'])} of {n_sent} sentences fully right.",
          f"الإعداد المختار (أمثلة الترتيب العشوائي، ثلاثة seeds)، مع D1 على جمل الاختبار الـ {n_sent}: متوسط WER "
          f"{num(mean['d1']['wer'])}%، ومتوسط {num(mean['d1']['fully_right'])} من {n_sent} جملة صحيحة بالكامل."),
        t(f"Closed-phrase scoring, which can only answer with one of the 60 phrases: mean {num(mean['phrase']['fully_right'])} "
          f"of {n_sent} fully right.",
          f"closed-phrase scoring، الذي لا يجيب إلا بإحدى العبارات الستين: متوسط {num(mean['phrase']['fully_right'])} من "
          f"{n_sent} صحيحة بالكامل."),
        t(f"The 68 test words with free decoding: mean WER {num(mean['words_wer'])}% over the three seeds; each run is "
          "compared below with the augmented word run of the same seed.",
          f"كلمات الاختبار الـ 68 مع free decoding: متوسط WER {num(mean['words_wer'])}% على الـ seeds الثلاثة؛ ويُقارن كل "
          "تشغيل أدناه بتشغيل الكلمات مع augmentation بالـ seed نفسه."),
        t(f"{n_seen} of the {n_sent} test sentence recordings have the same text in training, in other recordings (option A). "
          "So the test measures fixed phrases said on another day, not new sentences or random sequences said live.",
          f"{n_seen} من تسجيلات جمل الاختبار الـ {n_sent} نصّها موجود في التدريب في تسجيلات أخرى (الخيار A). فالاختبار يقيس "
          "عبارات ثابتة تُنطق في يوم آخر، لا جملًا جديدة ولا تسلسلات عشوائية تُنطق مباشرة."),
    ])

    w.h(t("2. What was run", "2. ما الذي شُغّل"))
    w.p(t("On the test sentences, the audio was prepared as the app's server prepares it (peak normalised to -1 dBFS), as in "
          "the real sentence check of development. D1 was the primary decoder, with each run's own word bonus from its "
          "development sequences; free decoding and D2 came from the same pass as secondary results. Closed-phrase scoring "
          "scored all 60 phrases with variant V1, chosen on development (28 of 28 against 27 of 28 for V2). The 68 test "
          "words were scored with pdsr eval, free decoding.",
          "على جمل الاختبار، أُعدّ الصوت كما يعدّه خادم التطبيق (ضبط الذروة على ‎-1 dBFS)، كما في فحص الجمل الحقيقية على "
          "development. وكان D1 هو الـ decoder الأساسي، بقيمة bonus الخاصة بكل تشغيل من تسلسلات development الخاصة به؛ "
          "وجاء free decoding وD2 من التمريرة نفسها نتائجَ ثانوية. وقيّم closed-phrase scoring العبارات الستين كلها بالـ "
          "variant ‏V1، الذي اختير على development (28 من 28 مقابل 27 من 28 لـ V2). وقُيّمت كلمات الاختبار الـ 68 بالأمر "
          "pdsr eval مع free decoding."))
    if unseen:
        w.p(t(f"Test texts with no training recording: {', '.join(unseen)}.",
              f"نصوص اختبار ليس لها تسجيل تدريب: {', '.join(unseen)}."))

    w.h(t("3. The test sentences", "3. جمل الاختبار"))
    header = [t("Run", "التشغيل"), t("Method", "الطريقة"), "WER", t("95% interval", "فترة 95%"),
              t("Word errors", "أخطاء الكلمات"), t("Fully right", "صحيحة بالكامل")]
    table = []
    for r in names:
        data, seed = SHORT[r]
        for m in ("d1", "phrase", "free", "d2"):
            s = runs[r]["sentences"][m]
            table.append([f"{log[r]} {data} {seed}", LABEL[m], f"{num(s['wer'])}%", f"{num(s['ci95'][0])} to {num(s['ci95'][1])}",
                          f"{s['word_errors']} / {s['words']}", f"{s['fully_right']} / {s['n']}"])
    w.table(header, table)
    w.p(t("D1 is the pre-declared primary result. Free decoding and D2 are secondary. Closed-phrase scoring answers a "
          "different question: which of the 60 phrases was said.",
          "D1 هو النتيجة الأساسية المعلنة مسبقًا. وfree decoding وD2 ثانويان. أما closed-phrase scoring فيجيب عن سؤال مختلف: "
          "أي العبارات الستين قيلت."))
    lengths = sorted(runs[names[0]]["sentences"]["d1"]["by_length"], key=int)
    w.table([t("Run", "التشغيل")] + [t(f"{n} words: D1 WER, fully right", f"{n} كلمات: WER لـ D1، صحيحة بالكامل")
                                     for n in lengths],
            [[f"{SHORT[r][0]} {SHORT[r][1]}"] + [
                f"{num(runs[r]['sentences']['d1']['by_length'][n]['wer'])}%, "
                f"{runs[r]['sentences']['d1']['by_length'][n]['fully_right']} / {runs[r]['sentences']['d1']['by_length'][n]['n']}"
                for n in lengths] for r in names])
    w.table([t("Method", "الطريقة"), t("Mean WER, three random seeds", "متوسط WER، ثلاثة seeds لـ random"),
             t(f"Mean fully right of {n_sent}", f"متوسط الصحيحة بالكامل من {n_sent}")],
            [[LABEL[m], f"{num(mean[m]['wer'])}%", num(mean[m]["fully_right"])] for m in ("d1", "phrase", "free", "d2")])
    wrong = []
    for r in names:
        for x in rows[r]:
            if normalize_text(x["d1"]) != normalize_text(x["ref"]):
                wrong.append([f"{SHORT[r][0]} {SHORT[r][1]}", x["audio"], x["ref"], mask(x["d1"]), mask(x["phrase"])])
    w.p(t("Every test sentence D1 got wrong, with the closed-phrase answer for the same recording:",
          "كل جملة اختبار أخطأ فيها D1، مع إجابة closed-phrase scoring للتسجيل نفسه:"))
    w.table([t("Run", "التشغيل"), t("Recording", "التسجيل"), t("Said", "المنطوق"), "D1", t("Closed-phrase", "Closed-phrase")],
            wrong or [["", "", t("none", "لا شيء"), "", ""]])

    w.h(t("4. The 68 test words", "4. كلمات الاختبار الـ 68"))
    w.table([t("Run", "التشغيل"), t("WER, this run", "WER، هذا التشغيل"), t("Right", "صحيحة"),
             t("Word run, same seed", "تشغيل الكلمات، نفس الـ seed"), t("Fixed", "صُحّحت"), t("Broken", "خَربت"),
             t("Exact McNemar p", "قيمة p لـ McNemar")],
            [[f"{SHORT[r][0]} {SHORT[r][1]}", f"{num(runs[r]['words']['wer'])}%", f"{runs[r]['words']['exact']} / 68",
              f"{num(runs[r]['words']['baseline_wer'])}%, {runs[r]['words']['baseline_exact']} / 68",
              runs[r]["words"]["fixed"], runs[r]["words"]["broken"], runs[r]["words"]["mcnemar_p"]] for r in names])
    w.p(t("Fixed: words this run got right and the word run of the same seed got wrong; broken: the reverse. The word runs "
          "are the augmented LoRA runs (test-set log P17 to P19), the same recipe without sentences.",
          "صُحّحت: كلمات أصاب فيها هذا التشغيل وأخطأ فيها تشغيل الكلمات بالـ seed نفسه؛ وخَربت: العكس. وتشغيلات الكلمات هي "
          "تشغيلات LoRA مع augmentation (سجل الاختبار من P17 إلى P19)، أي الوصفة نفسها بدون جمل."))

    w.h(t("5. Plain against random on the test, seed 1337", "5. plain مقابل random على الاختبار، الـ seed 1337"))
    a, b = runs[names[0]], runs[names[1]]
    w.table([t("Measure", "المقياس"), "plain 1337", "random 1337"],
            [[t("D1, word errors", "D1، أخطاء الكلمات"), f"{a['sentences']['d1']['word_errors']} / {a['sentences']['d1']['words']}",
              f"{b['sentences']['d1']['word_errors']} / {b['sentences']['d1']['words']}"],
             [t("D1, fully right", "D1، صحيحة بالكامل"), f"{a['sentences']['d1']['fully_right']} / {n_sent}",
              f"{b['sentences']['d1']['fully_right']} / {n_sent}"],
             [t("Closed-phrase, fully right", "Closed-phrase، صحيحة بالكامل"), f"{a['sentences']['phrase']['fully_right']} / {n_sent}",
              f"{b['sentences']['phrase']['fully_right']} / {n_sent}"],
             [t("68 words, right", "الـ 68 كلمة، صحيحة"), f"{a['words']['exact']} / 68", f"{b['words']['exact']} / 68"]])
    w.p(t("The choice between the two data sets was fixed on development before this pass; these numbers do not reopen it. "
          "The test sentences repeat trained phrases, so they cannot show whether the random-order examples help with "
          "word orders the model has no reason to expect.",
          "ثُبّت الاختيار بين مجموعتي البيانات على development قبل هذه التمريرة؛ ولا تعيد هذه الأرقام فتحه. وجمل الاختبار تكرر "
          "عبارات متدرَّبًا عليها، فلا يمكنها أن تُظهر إن كانت أمثلة الترتيب العشوائي تساعد في ترتيب كلمات لا سبب لأن يتوقعه "
          "النموذج."))

    w.h(t("6. Limits", "6. الحدود"))
    w.bullets([
        t(f"{n_sent} test sentence recordings are few; the intervals above show how wide the uncertainty is.",
          f"تسجيلات جمل الاختبار الـ {n_sent} قليلة؛ وتُظهر الفترات أعلاه مدى اتساع عدم اليقين."),
        t("Test phrases were practised in training as other recordings of the same text; this is the design of option A.",
          "العبارات المختبرة تدرب عليها النموذج بتسجيلات أخرى للنص نفسه؛ وهذا تصميم الخيار A."),
        t("There is no measured number for random sequences said live; the joined development sequences are not one.",
          "لا يوجد رقم مقيس لتسلسلات عشوائية تُنطق مباشرة؛ والتسلسلات المدمجة على development ليست كذلك."),
        t("All results are for this one speaker and this recording setup.",
          "كل النتائج لهذا المتحدث وحده ولإعداد التسجيل هذا."),
    ])

    w.h(t("7. Provenance", "7. المصدر"))
    w.bullets([
        t("Settings: analysis/sentences/sentence_test_config.json; code: analysis/sentences/sentence_test.py (commits 8a7c7d5 "
          "and 6379f33); results: reports/sentences/sentence_test_results.json; outputs: runs/sentences_test/<run>/ and "
          "runs/<run>/predictions_test_words.jsonl.",
          "الإعدادات: analysis/sentences/sentence_test_config.json؛ الكود: analysis/sentences/sentence_test.py (الـ commits "
          "‏8a7c7d5 و6379f33)؛ النتائج: reports/sentences/sentence_test_results.json؛ المخرجات: runs/sentences_test/<run>/ "
          "وruns/<run>/predictions_test_words.jsonl."),
        t("The first start of the pass stopped with a KeyError before the model loaded or any test recording was opened; it "
          "was no test contact (plan decision log, 8 November).",
          "توقف أول تشغيل للتمريرة بخطأ KeyError قبل تحميل النموذج أو فتح أي تسجيل اختبار؛ فلم يكن تماسًا مع الاختبار (سجل "
          "القرارات في الخطة، 8 نوفمبر)."),
        t("The first attempt of P22 (random 2024) was cut off when the PC had to be shut down, after about 8 of its 20 test "
          "sentences had been decoded. Its outputs are written only at the end of the sentence loop, so nothing from it was "
          "saved or seen. It was run again from the beginning with the same frozen settings; its log is kept in "
          "runs/_interrupted.",
          "انقطعت المحاولة الأولى لـ P22 ‏(random 2024) عندما اضطُر إلى إطفاء الجهاز، بعد فك ترميز نحو 8 من جمل الاختبار الـ 20. "
          "ولا تُكتب مخرجاتها إلا في نهاية حلقة الجمل، فلم يُحفظ منها شيء ولم يُطّلع على شيء. ثم أُعيدت من البداية بالإعدادات "
          "المثبتة نفسها؛ وسجلها محفوظ في runs/_interrupted."),
        t("Builder: analysis/sentences/build_sentence_test_report.py.", "سكربت البناء: analysis/sentences/build_sentence_test_report.py."),
    ])
    w.save(out)


def main() -> None:
    res = json.loads(RESULTS.read_text(encoding="utf-8"))
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    build(res, cfg, REPORTS / "sentence_test_report.docx", ar=False)
    build(res, cfg, REPORTS / "sentence_test_report_ar.docx", ar=True)
    print("wrote sentence_test_report.docx and sentence_test_report_ar.docx")


if __name__ == "__main__":
    main()
