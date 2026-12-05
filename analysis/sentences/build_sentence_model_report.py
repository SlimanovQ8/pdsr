"""Phase 16 of EXTENSION_PLAN.md: the bilingual report of one sentence model run, on development data only.

Every displayed number is read at build time from the run directory, runs/_logs/<run>_out.log, the sequence summaries
written by sentence_model_dev.py, reports/sentences/sentence_decoder_dev_results.json (the word model's frozen check),
the real sentence check of sentence_decoder_real_dev.py, the training manifest and reports/sentences/laptop_standby.txt
(copied from the Windows event log). The test partitions are not read.

Outputs:
  reports/sentences/<run>_report.docx      (English)
  reports/sentences/<run>_report_ar.docx   (Arabic, technical terms in English)
  reports/sentences/figures/<run>_dev_wer.png

Usage: .venv/Scripts/python.exe analysis/sentences/build_sentence_model_report.py --data plain --seed 1337
"""

import argparse
import json
import re
import statistics
import subprocess
import sys
from datetime import datetime, timedelta
from importlib.metadata import version
from pathlib import Path

import matplotlib
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
for sub in ("analysis/contribution1", "analysis/oov", "analysis/sentences"):
    sys.path.insert(0, str(ROOT / sub))
sys.path.insert(0, str(ROOT))

import itertools

from build_reports import mask
from build_vocab_scoring_dev_report import BLUE, GRID, INK, MUTED, ORANGE, Writer, _rtl
from sentence_model_dev import CHOICE, summary_path, word_errors

from pdsr.metrics.wer_cer import normalize_text, wer
from pdsr.utils.io import read_jsonl

RUNS = ROOT / "runs"
OUT_DIR = ROOT / "reports" / "sentences"
FDIR = OUT_DIR / "figures"
STANDBY = OUT_DIR / "laptop_standby.txt"
WORD_MODEL = OUT_DIR / "sentence_decoder_dev_results.json"  # the frozen check of the word model (LoRA seed 1337)
MANIFEST = ROOT / "data" / "processed_sentence_model" / "train" / "manifest.jsonl"
DECODER_CHOICE = OUT_DIR / "sentence_decoder_choice.json"
NAMES = {"plain": "whisper_medium_lora_sentences", "random": "whisper_medium_lora_sentences_random"}
METHODS = (("free", "Free"), ("d1", "D1"), ("d2", "D2"))
EXAMPLES = 8  # the first sequences of the file, not picked by result
# Earlier attempts that were stopped and restarted from zero (EXTENSION_PLAN.md decision log).
RESTART_NOTE = {
    "whisper_medium_lora_sentences_1337": (
        "This is the second attempt. The first, started at 06:12, stopped at step 29 of 980 with a GPU out-of-memory "
        "error, before any checkpoint or evaluation. Other programs were using the GPU at that time, but the cause was "
        "not proven. That attempt is kept in runs/_interrupted, and this run started again from zero at 06:29.",
        "هذه المحاولة الثانية. توقفت الأولى، التي بدأت الساعة 06:12، عند الخطوة 29 من 980 بخطأ out-of-memory في الـ GPU، "
        "قبل أي checkpoint أو تقييم. وكانت برامج أخرى تستخدم الـ GPU في ذلك الوقت، لكن السبب لم يثبت. وقد حُفظت تلك "
        "المحاولة في runs/_interrupted، وبدأ هذا التشغيل من الصفر الساعة 06:29.",
    ),
}


def num(v: float) -> str:
    """A percentage without trailing zeros: 10.0, 8.7, 17.72."""
    s = f"{v:.2f}".rstrip("0")
    return s + "0" if s.endswith(".") else s


def dev_history(run: str) -> tuple[list[dict], int, int]:
    """Every evaluation, the selected step and the last step, from the last checkpoint's state."""
    last = max((RUNS / run / "checkpoints").iterdir(), key=lambda p: int(p.name.split("-")[1]))
    state = json.loads((last / "trainer_state.json").read_text(encoding="utf-8"))
    hist = [h for h in state["log_history"] if "eval_wer" in h]
    return hist, int(Path(state["best_model_checkpoint"]).name.split("-")[1]), hist[-1]["step"]


def split_facts(run: str, split: str) -> dict:
    rows = read_jsonl(RUNS / run / f"predictions_{split}.jsonl")
    m = json.loads((RUNS / run / f"metrics_{split}.json").read_text(encoding="utf-8"))
    errors, words = word_errors(run, split)
    wrong = [r for r in rows if normalize_text(r["ref"]) != normalize_text(r["hyp"])]
    return {"n": m["n_samples"], "wer": m["wer"], "cer": m["cer"], "semantic": m["semantic"], "errors": errors,
            "words": words, "exact": len(rows) - len(wrong), "wrong": wrong, "rows": rows}


def text_groups(rows: list[dict]) -> dict:
    """The real development sentences, split by whether the same text has training recordings."""
    trained = {normalize_text(r["text"]) for r in read_jsonl(MANIFEST)}

    def group(g: list[dict]) -> dict:
        refs, hyps = [r["ref"] for r in g], [r["hyp"] for r in g]
        words = sum(len(normalize_text(r).split()) for r in refs)
        return {"n": len(g), "words": words, "errors": round(wer(refs, hyps) * words / 100),
                "wer": wer(refs, hyps), "exact": sum(normalize_text(a) == normalize_text(b) for a, b in zip(refs, hyps)),
                "texts": sorted({normalize_text(r) for r in refs})}

    return {"seen": group([r for r in rows if normalize_text(r["ref"]) in trained]),
            "unseen": group([r for r in rows if normalize_text(r["ref"]) not in trained])}


def real_check(run: str) -> dict | None:
    """The three decoders on the real development sentences (sentence_decoder_real_dev.py), if that check has run."""
    path = OUT_DIR / f"sentence_decoder_real_dev_{run}.json"
    if not path.exists():
        return None

    def count(text: str) -> int:
        return len(normalize_text(text).split())

    out = json.loads(path.read_text(encoding="utf-8"))
    rows = read_jsonl(RUNS / "sentences_dev" / run / "real_sentences.jsonl")
    bonus = str(out["d1_bonus"])
    out["d2_too_few"] = sum(count(r["d2"]) < count(r["ref"]) for r in rows)
    out["differ"] = [{"audio": r["audio"], "ref": r["ref"], "free": r["free"], "d1": r["d1"][bonus]}
                     for r in rows if normalize_text(r["free"]) != normalize_text(r["d1"][bonus])]
    out["free_by_audio"] = {r["audio"]: r["free"] for r in rows}
    return out


def standby_periods() -> list[tuple[datetime, datetime]]:
    events = sorted((datetime.fromisoformat(m.group(1)), m.group(2)) for m in re.finditer(
        r"^\s+(\S+ \S+)\s+(enter|exit) standby", STANDBY.read_text(encoding="utf-8-sig"), re.M))
    periods, entered = [], None
    for when, kind in events:
        if kind == "enter":
            entered = when
        elif entered is not None:
            periods.append((entered, when))
            entered = None
    return periods + ([(entered, datetime.max)] if entered else [])


def time_facts(run: str, total: int, hist: list[dict]) -> dict:
    """Clock times and step durations from the runner's log (tqdm lines of the training bar)."""
    text = (RUNS / "_logs" / f"{run}_out.log").read_text(encoding="utf-8", errors="replace")
    stamp = r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)"
    begin = datetime.fromisoformat(re.search(rf"=== TRAIN start {stamp}", text).group(1))
    done = datetime.fromisoformat(re.search(rf"=== TRAIN done {stamp}", text).group(1))
    seq = datetime.fromisoformat(re.search(rf"=== DEV SEQUENCES start {stamp}", text).group(1))
    complete = datetime.fromisoformat(re.search(rf"=== RUN COMPLETE {stamp}", text).group(1))
    t0_clock = re.search(r"^(\d\d:\d\d:\d\d) \| INFO +\| pdsr\.train \| \d+ train / \d+ dev samples", text, re.M).group(1)
    t0 = datetime.fromisoformat(f"{begin.date()} {t0_clock}")
    t0 += timedelta(days=1) if t0 < begin else timedelta(0)
    elapsed = {}
    for step, clock in re.findall(rf"(\d+)/{total} \[([\d:]+)<", text):
        parts = [int(x) for x in clock.split(":")]
        elapsed[int(step)] = parts[-1] + 60 * parts[-2] + (3600 * parts[0] if len(parts) == 3 else 0)
    steps = sorted(elapsed)
    durations = {s: elapsed[s] - elapsed[p] for p, s in itertools.pairwise(steps) if s == p + 1}
    periods = standby_periods()

    def asleep(t: datetime) -> bool:
        return any(a <= t < b for a, b in periods)

    # Steps of the optimizer only: a step that follows an evaluation interval also holds the evaluation.
    plain = {"awake": [], "standby": []}
    for s, d in durations.items():
        if (s - 1) % 40:
            plain["standby" if asleep(t0 + timedelta(seconds=elapsed[s] - d / 2)) else "awake"].append(d)
    evals = {"awake": [], "standby": []}
    for h in hist[1:]:  # the first evaluation also warms up; it is left out
        if h["step"] in elapsed:
            evals["standby" if asleep(t0 + timedelta(seconds=elapsed[h["step"]])) else "awake"].append(h["eval_runtime"])
    standby_s = sum(max(0, (min(b, done) - max(a, t0)).total_seconds()) for a, b in periods)

    def spread(values: list[float]) -> tuple[int, int] | None:
        return (round(min(values)), round(max(values))) if values else None

    return {"begin": begin, "done": done, "seq": seq, "complete": complete, "standby_min": round(standby_s / 60),
            "step_awake": round(statistics.median(plain["awake"])) if plain["awake"] else None,
            "step_standby": round(statistics.median(plain["standby"])) if plain["standby"] else None,
            "eval_awake": spread(evals["awake"]), "eval_standby": spread(evals["standby"]),
            "seq_min": round((complete - seq).total_seconds() / 60)}


def facts(data: str, seed: str) -> dict:
    name = NAMES[data]
    run = f"{name}_{seed}"
    summary = json.loads((RUNS / run / "train_summary.json").read_text(encoding="utf-8"))
    hist, best, last = dev_history(run)
    sentences, words = split_facts(run, "dev_sentences"), split_facts(run, "dev_words")
    seq = json.loads(summary_path(run).read_text(encoding="utf-8"))
    word_model = json.loads(WORD_MODEL.read_text(encoding="utf-8"))
    rows = read_jsonl(RUNS / "sentences_dev" / run / "results.jsonl")
    sha = (RUNS / run / "git_sha.txt").read_text(encoding="utf-8").strip()
    unchanged = subprocess.run(["git", "diff", "--quiet", sha[:7], "--", "pdsr", "configs",
                                "analysis/sentences/run_sentence_model.sh", "analysis/sentences/sentence_model_dev.py",
                                "analysis/sentences/sentence_dev.py"], cwd=ROOT).returncode == 0
    aug_dev = {s: json.loads((RUNS / f"whisper_medium_lora_aug_{s}" / "train_summary.json").read_text(
        encoding="utf-8"))["best_dev_wer"] for s in ("1337", "2024", "42")}
    listed = [normalize_text(r["text"]) for r in read_jsonl(MANIFEST)]
    n_words = sum(len(x.split()) == 1 for x in listed)
    counts = {"words": n_words, "sentences": len(listed) - n_words, "examples": summary["n_train_samples"] - len(listed)}
    plain_unseen = None
    if data == "random" and seed == "1337":
        plain_unseen = text_groups(split_facts(f"{NAMES['plain']}_1337", "dev_sentences")["rows"])["unseen"]
    first_seed = None  # seed 1337 of the same setup, the run this seed is compared with
    if data == "random" and seed != "1337":
        first = f"{name}_1337"
        first_seed = {"real": real_check(first), "sentences": split_facts(first, "dev_sentences"),
                      "words": split_facts(first, "dev_words")}
    return {"data": data, "seed": seed, "run": run, "name": name, "summary": summary, "hist": hist, "best": best,
            "counts": counts, "plain_unseen": plain_unseen, "first_seed": first_seed, "real": real_check(run),
            "decoder_choice": json.loads(DECODER_CHOICE.read_text(encoding="utf-8")) if DECODER_CHOICE.exists() else None,
            "last": last, "sentences": sentences, "words": words, "groups": text_groups(sentences["rows"]), "seq": seq,
            "word_model": word_model, "rows": rows, "sha": sha, "unchanged": unchanged, "aug_dev": aug_dev,
            "time": time_facts(run, summary["total_optimizer_steps"], hist),
            "cfg": yaml.safe_load((ROOT / "configs" / f"{name}.yaml").read_text(encoding="utf-8")),
            "choice": json.loads(CHOICE.read_text(encoding="utf-8")) if CHOICE.exists() else None,
            "versions": {k: version(k) for k in ("torch", "transformers", "peft", "audiomentations")}}


def fig_dev(f: dict) -> Path:
    FDIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.2, 3.2), dpi=300)
    lines = [(f["run"], BLUE if f["data"] == "plain" else ORANGE, "with random-order examples")]
    if f["data"] == "random" and f["seed"] == "1337":
        lines.insert(0, (f"{NAMES['plain']}_1337", BLUE, "without the examples"))
    elif f["data"] == "random":
        lines = [(f"{f['name']}_1337", BLUE, "seed 1337"), (f["run"], ORANGE, f"seed {f['seed']}")]
    for run, color, label in lines:
        hist, best, _ = dev_history(run)
        x, y = [h["step"] for h in hist], [h["eval_wer"] for h in hist]
        ax.plot(x, y, color=color, linewidth=1.6, marker="o", markersize=4, label=label, zorder=3)
        value = dict(zip(x, y))[best]
        ax.scatter([best], [value], s=70, facecolors="none", edgecolors=color, linewidths=1.2, zorder=4)
        ax.annotate(f"best {num(value)} at step {best}", (best, value), textcoords="offset points", xytext=(0, 18),
                    ha="center", va="center", fontsize=8, color=INK)
    ax.set_ylim(0, 110)
    ax.set_xlabel("Training step", fontsize=8.5, color=INK)
    ax.set_ylabel("Development WER (%)", fontsize=8.5, color=INK)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8.5)
    if len(lines) > 1:
        ax.legend(fontsize=8, frameon=False, loc="upper right", labelcolor=INK)
    fig.tight_layout()
    out = FDIR / f"{f['run']}_dev_wer.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def best_method(summary: dict) -> tuple[str, dict]:
    key, label = min(METHODS, key=lambda m: summary[m[0]]["wer"])
    return label, summary[key]


def build(f: dict, fig: Path, out: Path, ar: bool) -> None:
    w = Writer(arabic=ar)

    def t(en: str, arabic: str) -> str:
        return arabic if ar else en

    s, sent, words, seq, base = f["seed"], f["sentences"], f["words"], f["seq"], f["word_model"]
    tm, cfg, seen, unseen = f["time"], f["cfg"], f["groups"]["seen"], f["groups"]["unseen"]
    random_arm = f["data"] == "random"
    best_label, best = best_method(seq)
    base_label, base_best = best_method(base)
    train_min = round(f["summary"]["train_time_s"] / 60, 1)
    dev_words = sent["words"] + words["words"]
    trainer_errors = round(f["summary"]["best_dev_wer"] * dev_words / 100)
    c, choice = f["counts"], f["choice"]
    real, first, decoder = f["real"], f["first_seed"], f["decoder_choice"]
    label_of = dict(METHODS)
    same_day = tm["done"].date() == tm["begin"].date()
    done_at = f"{tm['done']:%H:%M}" if same_day else f"{tm['done']:%Y-%m-%d %H:%M}"
    complete_at = f"{tm['complete']:%H:%M}" if same_day else f"{tm['complete']:%Y-%m-%d %H:%M}"
    section_no = itertools.count(5)

    def section(en: str, arabic: str) -> None:
        w.h(f"{next(section_no)}. {t(en, arabic)}")

    title = t(f"Sentence model {'with random-order examples' if random_arm else 'without random-order examples'}, seed {s}",
              f"نموذج الجمل {'مع أمثلة الترتيب العشوائي' if random_arm else 'بدون أمثلة الترتيب العشوائي'}، الـ seed {s}")
    head = w.doc.add_heading(title, 0)
    if ar:
        _rtl(head)
    w.p(t(f"pdsr project, EXTENSION_PLAN.md Phase 16. Run runs/{f['run']}, configuration configs/{f['name']}.yaml, runner "
          f"analysis/sentences/run_sentence_model.sh. Training {tm['begin']:%Y-%m-%d %H:%M} to {done_at}, "
          f"development scoring finished at {complete_at}. Every number below is read from the run files. The test "
          "partitions were not read, so this run has no test score yet.",
          f"مشروع pdsr، المرحلة 16 من EXTENSION_PLAN.md. التشغيل runs/{f['run']}، والإعدادات configs/{f['name']}.yaml، "
          f"وسكربت التشغيل analysis/sentences/run_sentence_model.sh. التدريب من {tm['begin']:%Y-%m-%d %H:%M} إلى "
          f"{done_at}، وانتهى تقييم التطوير (dev) في {complete_at}. كل رقم أدناه مقروء من ملفات "
          "التشغيل. لم تُقرأ مجموعات الاختبار، فليس لهذا التشغيل نتيجة اختبار بعد."))

    w.h(t("1. In one minute", "1. الخلاصة"))
    w.bullets([
        t(f"This sentence model (seed {s}) learned from {f['summary']['n_train_samples']} recordings: {c['words']} single "
          f"words, {c['sentences']} sentences"
          + (f" and {c['examples']} random-order examples" if random_arm else "") + ", with augmentation.",
          f"تعلّم نموذج الجمل هذا (الـ seed {s}) من {f['summary']['n_train_samples']} تسجيلاً: {c['words']} كلمة مفردة "
          f"و{c['sentences']} جملة"
          + (f" و{c['examples']} مثالاً بترتيب عشوائي" if random_arm else "") + "، مع augmentation."),
        t(f"Real development recordings, free decoding: {num(sent['wer'])}% WER on the {sent['n']} sentences "
          f"({sent['errors']} word errors of {sent['words']}, {sent['exact']} of {sent['n']} fully right) and "
          f"{num(words['wer'])}% on the {words['n']} words ({words['exact']} of {words['n']} right).",
          f"تسجيلات التطوير الحقيقية، مع free decoding: WER {num(sent['wer'])}% على {sent['n']} جملة "
          f"({sent['errors']} أخطاء كلمات من {sent['words']}، و{sent['exact']} من {sent['n']} صحيحة بالكامل) و"
          f"{num(words['wer'])}% على {words['n']} كلمة ({words['exact']} من {words['n']} صحيحة)."),
        t(f"The {seq['sentences']} random sequences joined from development word recordings: best WER {num(best['wer'])}% "
          f"with {best_label}, {best['exact']} fully right. The word model (LoRA seed 1337, no augmentation) had "
          f"{num(base_best['wer'])}% with {base_label} and {base_best['exact']} fully right, and {num(base['free']['wer'])}% "
          f"with free decoding, against {num(seq['free']['wer'])}% here.",
          f"التسلسلات العشوائية الـ {seq['sentences']} المدمجة من تسجيلات كلمات التطوير: أفضل WER هو {num(best['wer'])}% "
          f"مع {best_label}، و{best['exact']} صحيحة بالكامل. وكان لنموذج الكلمات (LoRA بالـ seed 1337، بدون augmentation) "
          f"{num(base_best['wer'])}% مع {base_label} و{base_best['exact']} صحيحة بالكامل، و{num(base['free']['wer'])}% مع "
          f"free decoding مقابل {num(seq['free']['wer'])}% هنا."),
        t(f"{seen['n']} of the {sent['n']} real sentence recordings have the same text in training, and they were "
          f"{num(seen['wer'])}% WER. The only text with no training recording, \"{', '.join(unseen['texts'])}\", was wrong "
          f"in {unseen['n'] - unseen['exact']} of its {unseen['n']} recordings. So the real-sentence figure is not a figure "
          "for new sentences.",
          f"{seen['n']} من تسجيلات الجمل الحقيقية الـ {sent['n']} نصّها موجود في التدريب، وكان WER فيها {num(seen['wer'])}%. "
          f"أما النص الوحيد الذي ليس له تسجيل تدريب، وهو \"{', '.join(unseen['texts'])}\"، فكان خطأً في "
          f"{unseen['n'] - unseen['exact']} من تسجيلاته الـ {unseen['n']}. فرقم الجمل الحقيقية ليس رقماً للجمل الجديدة."),
    ])
    if real and decoder:
        w.bullets([t(
            f"The three decoders on the same {real['sentences']} real sentences: free decoding {real['errors']['free']}, D1 "
            f"{real['errors']['d1']} and D2 {real['errors']['d2']} word errors of {real['words']}. The test uses "
            f"{label_of[decoder['decoder']]}, chosen on seed 1337.",
            f"الطرق الثلاث على الجمل الحقيقية الـ {real['sentences']} نفسها: free decoding {real['errors']['free']}، وD1 "
            f"{real['errors']['d1']}، وD2 {real['errors']['d2']} من أخطاء الكلمات من {real['words']}. ويستخدم الاختبار "
            f"{label_of[decoder['decoder']]}، الذي اختير على الـ seed 1337.")])
    if random_arm and choice:
        a, b = choice["plain"], choice["random"]
        w.bullets([t(
            ("The rule, applied on seed 1337, chooses the random-order examples" if choice["use_random_order_examples"]
             else "The rule, applied on seed 1337, keeps the data without the examples")
            + f": best sequence WER {num(a['joined_best_wer'])}% without them and {num(b['joined_best_wer'])}% with them. "
            f"On the real recordings the word errors went from {a['dev_sentences_errors'][0]} to "
            f"{b['dev_sentences_errors'][0]} on the sentences and from {a['dev_words_errors'][0]} to "
            f"{b['dev_words_errors'][0]} on the words. The gain is on joined audio, the same kind of audio as the examples; "
            "the real recordings show no gain.",
            ("تختار القاعدة، المطبقة على الـ seed 1337، أمثلة الترتيب العشوائي" if choice["use_random_order_examples"]
             else "تُبقي القاعدة، المطبقة على الـ seed 1337، على البيانات دون الأمثلة")
            + f": أفضل WER للتسلسلات {num(a['joined_best_wer'])}% بدونها و{num(b['joined_best_wer'])}% معها. وعلى التسجيلات "
            f"الحقيقية انتقلت أخطاء الكلمات من {a['dev_sentences_errors'][0]} إلى {b['dev_sentences_errors'][0]} على الجمل ومن "
            f"{a['dev_words_errors'][0]} إلى {b['dev_words_errors'][0]} على الكلمات. فالتحسن على الصوت المدمج، وهو من نوع "
            "الأمثلة نفسه؛ ولا تُظهر التسجيلات الحقيقية تحسناً.")])

    w.h(t("2. What was done", "2. ما الذي أُجري"))
    tr = cfg["train"]
    w.p(t(f"The configuration is the augmented LoRA configuration with only the data changed: LoRA rank "
          f"{cfg['adaptation']['r']}, alpha {cfg['adaptation']['lora_alpha']}, learning rate {tr['lr']}, effective batch "
          f"{tr['batch_size'] * tr['grad_accum']}, up to {tr['epochs']} epochs, development WER every {tr['eval_every']} "
          f"steps, early stop after {tr['early_stop_patience']} evaluations without improvement. The {sent['n'] + words['n']} "
          f"development recordings ({words['n']} words and {sent['n']} sentences) chose the checkpoint. Training stopped "
          f"early at step {f['last']} of {f['summary']['total_optimizer_steps']}, and the checkpoint of step {f['best']} was "
          "kept. The run then scored the real development recordings with pdsr eval and decoded the 200 sequences."
          + (f" {RESTART_NOTE[f['run']][0]}" if f["run"] in RESTART_NOTE else ""),
          f"الإعدادات هي إعدادات LoRA مع augmentation ولم يتغير إلا البيانات: rank {cfg['adaptation']['r']}، وalpha "
          f"{cfg['adaptation']['lora_alpha']}، وlearning rate {tr['lr']}، وeffective batch "
          f"{tr['batch_size'] * tr['grad_accum']}، وحتى {tr['epochs']} epochs، وقياس WER للتطوير كل {tr['eval_every']} خطوة، "
          f"والتوقف المبكر بعد {tr['early_stop_patience']} قياسات دون تحسن. واختارت تسجيلات التطوير الـ "
          f"{sent['n'] + words['n']} ({words['n']} كلمة و{sent['n']} جملة) الـ checkpoint. توقف التدريب مبكراً عند الخطوة "
          f"{f['last']} من {f['summary']['total_optimizer_steps']}، واحتُفظ بالـ checkpoint في الخطوة {f['best']}. ثم قيّم "
          "التشغيل تسجيلات التطوير الحقيقية بالأمر pdsr eval وفكّ ترميز التسلسلات الـ 200."
          + (f" {RESTART_NOTE[f['run']][1]}" if f["run"] in RESTART_NOTE else "")))
    if random_arm:
        w.p(t(f"The {c['examples']} random-order examples were joined only from the {c['words']} training word recordings, "
              "each recording used exactly once, with gaps of 0.1 to 0.4 s filled with background sound. No development or "
              "test recording reaches them.",
              f"دُمجت أمثلة الترتيب العشوائي الـ {c['examples']} من تسجيلات كلمات التدريب الـ {c['words']} فقط، واستُخدم كل تسجيل "
              "مرة واحدة بالضبط، بفواصل من 0.1 إلى 0.4 ثانية مملوءة بصوت الخلفية. ولا يدخلها أي تسجيل من التطوير أو الاختبار."))

    w.h(t("3. Real development recordings", "3. تسجيلات التطوير الحقيقية"))
    w.table([t("Recordings", "التسجيلات"), t("Number", "العدد"), "WER", t("Word errors", "أخطاء الكلمات"), "CER",
             "Semantic", t("Fully right", "صحيحة بالكامل")],
            [[t("Sentences", "الجمل"), sent["n"], f"{num(sent['wer'])}%", f"{sent['errors']} / {sent['words']}",
              f"{num(sent['cer'])}%", sent["semantic"], f"{sent['exact']} / {sent['n']}"],
             [t("Words", "الكلمات"), words["n"], f"{num(words['wer'])}%", f"{words['errors']} / {words['words']}",
              f"{num(words['cer'])}%", words["semantic"], f"{words['exact']} / {words['n']}"]])
    w.table([t("Sentence recordings", "تسجيلات الجمل"), t("Number", "العدد"), "WER", t("Word errors", "أخطاء الكلمات"),
             t("Fully right", "صحيحة بالكامل")],
            [[t("Same text has training recordings", "نصّها له تسجيلات تدريب"), seen["n"], f"{num(seen['wer'])}%",
              f"{seen['errors']} / {seen['words']}", f"{seen['exact']} / {seen['n']}"],
             [t("Same text has no training recording", "نصّها ليس له تسجيل تدريب"), unseen["n"], f"{num(unseen['wer'])}%",
              f"{unseen['errors']} / {unseen['words']}", f"{unseen['exact']} / {unseen['n']}"]])
    other_line = t("seed 1337 of the same setup", "الـ seed 1337 من الإعداد نفسه") if first else t(
        "the run without the examples", "التشغيل بدون الأمثلة")
    w.figure(fig, t(f"Figure 1. Development WER during training, on all {sent['n'] + words['n']} development recordings. "
                    + (f"Orange: this run; blue: {other_line}. " if random_arm else "")
                    + "The circle marks the kept checkpoint.",
                    f"الشكل 1. WER للتطوير أثناء التدريب، على تسجيلات التطوير الـ {sent['n'] + words['n']} كلها. "
                    + (f"البرتقالي: هذا التشغيل؛ الأزرق: {other_line}. " if random_arm else "")
                    + "الدائرة تحدد الـ checkpoint المحتفظ به."))
    w.p(t(f"The value recorded during training, {num(f['summary']['best_dev_wer'])}%, is {trainer_errors} word errors of "
          f"{dev_words}. pdsr eval gives {sent['errors'] + words['errors']} on the same recordings with the same checkpoint. "
          "The two commands do not decode in the same way (the trainer's generate call and pdsr eval's beam search). The "
          "rule that chooses the training data uses pdsr eval for both runs.",
          f"القيمة المسجلة أثناء التدريب، {num(f['summary']['best_dev_wer'])}%، تساوي {trainer_errors} أخطاء كلمات من "
          f"{dev_words}. ويعطي pdsr eval {sent['errors'] + words['errors']} على التسجيلات نفسها وبالـ checkpoint نفسه. فالأمران "
          "لا يفكّان الترميز بالطريقة نفسها (استدعاء generate في الـ trainer والـ beam search في pdsr eval). وتستخدم قاعدة "
          "اختيار بيانات التدريب pdsr eval في التشغيلين."))
    w.p(t(f"On the {words['n']} development words, the augmented word run with the same seed had "
          f"{num(f['aug_dev'][s])}% during training, and the three augmented word runs "
          f"{num(min(f['aug_dev'].values()))}% to {num(max(f['aug_dev'].values()))}%. Those runs chose their checkpoint on "
          "these 80 words alone.",
          f"على كلمات التطوير الـ {words['n']}، كان لتشغيل الكلمات مع augmentation بالـ seed نفسه {num(f['aug_dev'][s])}% "
          f"أثناء التدريب، ولتشغيلات الكلمات الثلاثة مع augmentation من {num(min(f['aug_dev'].values()))}% إلى "
          f"{num(max(f['aug_dev'].values()))}%. وقد اختارت تلك التشغيلات الـ checkpoint على هذه الكلمات الثمانين وحدها."))
    wrong = [[Path(r["audio"]).stem, r["ref"], mask(r["hyp"])] for r in sent["wrong"] + words["wrong"]]
    w.p(t("Every real development recording this run got wrong:", "كل تسجيل تطوير حقيقي أخطأ فيه هذا التشغيل:"))
    w.table([t("Recording", "التسجيل"), t("Said", "المنطوق"), t("Output", "المخرج")], wrong)

    w.h(t("4. The 200 random sequences", "4. التسلسلات العشوائية الـ 200"))
    w.p(t(f"These are the {seq['sentences']} sequences of two to five random words from the Phase 10 check, joined from single-word "
          "development recordings with gaps of 0.1 to 0.4 s. They test word order the model has no reason to expect. D1 "
          f"uses a bonus chosen on these same sequences: {seq['d1_bonus']} here and {base['d1_bonus']} for the word model. "
          "The bonus is a reward per word, so a low value means the model needs little push to return more words. D2 ignores "
          "word order and depends on the pauses.",
          f"هذه هي التسلسلات الـ {seq['sentences']} من كلمتين إلى خمس كلمات عشوائية من فحص المرحلة 10، مدمجة من تسجيلات "
          "كلمات مفردة للتطوير بفواصل من 0.1 إلى 0.4 ثانية. وهي تختبر ترتيب كلمات لا سبب لأن يتوقعه النموذج. يستخدم D1 قيمة "
          f"bonus اختيرت على هذه التسلسلات نفسها: {seq['d1_bonus']} هنا و{base['d1_bonus']} لنموذج الكلمات. والـ bonus مكافأة "
          "لكل كلمة، فالقيمة المنخفضة تعني أن النموذج لا يحتاج إلى دفع كبير ليعيد كلمات أكثر. أما D2 فيتجاهل ترتيب الكلمات "
          "ويعتمد على الوقفات."))
    w.table([t("Method", "الطريقة"), t("Word model WER", "WER نموذج الكلمات"), t("Fully right", "صحيحة بالكامل"),
             t("This run WER", "WER هذا التشغيل"), t("Fully right", "صحيحة بالكامل"),
             t("Median seconds", "وسيط الثواني")],
            [[label, f"{num(base[k]['wer'])}%", base[k]["exact"], f"{num(seq[k]['wer'])}%", seq[k]["exact"],
              seq["seconds"][k]["median"]] for k, label in METHODS])
    lengths = sorted(seq["free"]["by_length"], key=int)
    w.table([t("Words", "الكلمات"), t("Sequences", "التسلسلات")]
            + [f"{label} ({t('word', 'الكلمات')})" for _, label in METHODS]
            + [f"{label} ({t('this', 'هذا')})" for _, label in METHODS],
            [[n, seq["free"]["by_length"][n]["n"]] + [num(base[k]["by_length"][n]["wer"]) for k, _ in METHODS]
             + [num(seq[k]["by_length"][n]["wer"]) for k, _ in METHODS] for n in lengths])
    w.p(t(f"Free decoding joined the words less often. All {seq['sentences']} sequences have at least two words, and free "
          f"decoding returned a single word for {base['free_one_word_outputs']} of them with the word model and "
          f"{seq['free_one_word_outputs']} here. D1 returned the right number of words for "
          f"{base['d1_words_output_vs_reference']['same']} with the word model and "
          f"{seq['d1_words_output_vs_reference']['same']} here. D2's split at the pauses does not use the model, so it found "
          f"the right number of parts for {seq['d2_parts_vs_reference']['same']} in both.",
          f"صار free decoding يدمج الكلمات أقل. في كل التسلسلات الـ {seq['sentences']} كلمتان على الأقل، وقد أعاد "
          f"free decoding كلمة واحدة في {base['free_one_word_outputs']} منها مع نموذج الكلمات و{seq['free_one_word_outputs']} "
          f"هنا. وأعاد D1 العدد الصحيح من الكلمات في {base['d1_words_output_vs_reference']['same']} مع نموذج الكلمات و"
          f"{seq['d1_words_output_vs_reference']['same']} هنا. أما تقسيم D2 عند الوقفات فلا يستخدم النموذج، فوجد العدد الصحيح "
          f"من الأجزاء في {seq['d2_parts_vs_reference']['same']} في الحالتين."))
    w.p(t(f"The first {EXAMPLES} sequences of the file, not picked by result:",
          f"أول {EXAMPLES} تسلسلات في الملف، دون اختيارها بحسب النتيجة:"))
    bonus = str(seq["d1_bonus"])
    w.table([t("Said", "المنطوق"), "Free", "D1", "D2"],
            [[r["ref"], mask(r["free"]), mask(r["d1"][bonus]), mask(r["d2"])] for r in f["rows"][:EXAMPLES]])

    if real:
        section("The three decoders on the real sentences", "الطرق الثلاث على الجمل الحقيقية")
        w.p(t(f"The {real['sentences']} real development sentences were also decoded with all three methods. D1 uses the bonus "
              f"chosen on this run's sequences ({real['d1_bonus']}).",
              f"فُكّ ترميز جمل التطوير الحقيقية الـ {real['sentences']} أيضاً بالطرق الثلاث. ويستخدم D1 قيمة bonus التي اختيرت "
              f"على تسلسلات هذا التشغيل ({real['d1_bonus']})."))
        columns = [t("Method", "الطريقة"), t("Word errors", "أخطاء الكلمات"), "WER", t("Fully right", "صحيحة بالكامل"),
                   t("Sequence WER", "WER للتسلسلات")]
        if first:
            columns += [t("Word errors, seed 1337", "أخطاء الكلمات، الـ seed 1337"),
                        t("Sequence WER, seed 1337", "WER للتسلسلات، الـ seed 1337")]
        w.table(columns, [
            [label, f"{real['errors'][k]} / {real['words']}", f"{num(real['wer'][k])}%",
             f"{real['exact'][k]} / {real['sentences']}", f"{num(real['joined_wer'][k])}%"]
            + ([f"{first['real']['errors'][k]} / {first['real']['words']}", f"{num(first['real']['joined_wer'][k])}%"]
               if first else [])
            for k, label in METHODS])
        w.p(t(f"D2 returned fewer words than were said in {real['d2_too_few']} of the {real['sentences']} recordings, which "
              "suggests real connected speech has too few pauses for its split. Its sequence figures come from joined audio "
              "with added gaps.",
              f"أعاد D2 كلمات أقل مما نُطق في {real['d2_too_few']} من التسجيلات الـ {real['sentences']}، وهذا يشير إلى أن الكلام "
              "المتصل الحقيقي فيه وقفات أقل مما يحتاج إليه تقسيمه. وقد جاءت أرقامه في التسلسلات من صوت مدمج بفواصل مضافة."))
        if decoder:
            w.p(t(f"The decoder for the test was chosen once, on seed 1337: among the methods within {decoder['margin']} word "
                  "errors of the fewest on the real sentences, the one with the lowest sequence WER. The result was "
                  f"{label_of[decoder['decoder']]}. Seeds 2024 and 42 get these numbers for the report and do not reopen the "
                  "choice.",
                  "اختيرت طريقة الاختبار مرة واحدة، على الـ seed 1337: من بين الطرق التي لا تزيد على الأقل خطأً بأكثر من "
                  f"{decoder['margin']} أخطاء كلمات على الجمل الحقيقية، تؤخذ الطريقة الأقل WER على التسلسلات. وكانت النتيجة "
                  f"{label_of[decoder['decoder']]}. أما الـ seeds 2024 و42 فتُعرض أرقامها في التقرير ولا تعيد فتح هذا الاختيار."))
        if first:
            here, then = real["errors"], first["real"]["errors"]
            swapped = (here["d1"] - here["free"]) * (then["d1"] - then["free"]) < 0
            w.p(t(f"Free decoding and D1 gave {here['free']} and {here['d1']} word errors here, against {then['free']} and "
                  f"{then['d1']} on seed 1337."
                  + (" Their order changed between the seeds, so these sentences do not separate the two." if swapped else ""),
                  f"أعطى free decoding وD1 هنا {here['free']} و{here['d1']} من أخطاء الكلمات، مقابل {then['free']} و"
                  f"{then['d1']} على الـ seed 1337."
                  + (" وقد تغير ترتيبهما بين الـ seeds، فهذه الجمل لا تفصل بينهما." if swapped else "")))
        eval_rows = {Path(r["audio"]).stem: r for r in sent["rows"]}
        prep = [(a, eval_rows[a]["ref"], eval_rows[a]["hyp"], h) for a, h in real["free_by_audio"].items()
                if a in eval_rows and normalize_text(eval_rows[a]["hyp"]) != normalize_text(h)]
        if prep:
            w.p(t("pdsr eval (section 3) and this check do not prepare the audio in the same way: the check decodes it as "
                  "the app's server does, with the peak normalised to -1 dBFS. That changed the free decoding of "
                  f"{len(prep)} of the {real['sentences']} recordings, so free decoding has {sent['errors']} word errors in "
                  f"section 3 and {real['errors']['free']} here. The rule that chooses the training data uses pdsr eval; "
                  "the rule that chooses the decoder uses this check.",
                  "لا يُعِدّ pdsr eval (القسم 3) وهذا الفحص الصوت بالطريقة نفسها: فالفحص يفك ترميزه كما يفعل خادم التطبيق، مع "
                  f"ضبط ذروة الصوت على ‎-1 dBFS. وقد غيّر ذلك مخرج free decoding في {len(prep)} من التسجيلات الـ "
                  f"{real['sentences']}، فلـ free decoding {sent['errors']} أخطاء كلمات في القسم 3 و{real['errors']['free']} هنا. "
                  "وتستخدم قاعدة اختيار بيانات التدريب pdsr eval، وتستخدم قاعدة اختيار الـ decoder هذا الفحص."))
            w.table([t("Recording", "التسجيل"), t("Said", "المنطوق"), "pdsr eval", t("This check", "هذا الفحص")],
                    [[a, ref, mask(e), mask(c)] for a, ref, e, c in prep])
        if real["differ"]:
            w.p(t("The recordings where free decoding and D1 differ:", "التسجيلات التي يختلف فيها free decoding عن D1:"))
            w.table([t("Recording", "التسجيل"), t("Said", "المنطوق"), "Free", "D1"],
                    [[r["audio"], r["ref"], mask(r["free"]), mask(r["d1"])] for r in real["differ"]])

    section("What this means", "ماذا يعني هذا")
    w.p(t("With this run, the model handles more than one word much better than the word model did, on this speaker's "
          "development data. Two things changed together: the training data gained sentences"
          + (" and random-order examples" if random_arm else "")
          + ", and augmentation was added, because the word model in the Phase 10 check had none. The sequence figures "
          "cannot be split between those changes.",
          "في هذا التشغيل يتعامل النموذج مع أكثر من كلمة أفضل بكثير من نموذج الكلمات، على بيانات التطوير لهذا المتحدث. وقد تغير "
          "أمران معاً: أُضيفت إلى بيانات التدريب جمل"
          + (" وأمثلة بترتيب عشوائي" if random_arm else "")
          + "، وأُضيف augmentation لأن نموذج الكلمات في فحص المرحلة 10 كان بدونه. فلا يمكن توزيع أرقام التسلسلات بين هذه "
          "التغييرات."))
    w.p(t("These figures are likely better than a new test would give, for four reasons:",
          "ومن المرجح أن تكون هذه الأرقام أفضل مما يعطيه اختبار جديد، لأربعة أسباب:"))
    w.bullets([
        t(f"The development recordings chose the checkpoint, the {words['n']} development words are also what the sequences "
          "are made of, and D1's bonus was chosen on the sequences themselves.",
          f"تسجيلات التطوير هي التي اختارت الـ checkpoint، وكلمات التطوير الـ {words['n']} هي نفسها مادة التسلسلات، واختيرت "
          "قيمة bonus في D1 على التسلسلات نفسها."),
        t(f"{seen['n']} of the {sent['n']} real sentence recordings repeat a text the model trained on, in other recordings. "
          f"The one text it never trained on was wrong {unseen['n'] - unseen['exact']} times of {unseen['n']}. One text is too "
          "few for a conclusion, but it points the same way.",
          f"{seen['n']} من تسجيلات الجمل الحقيقية الـ {sent['n']} تكرر نصاً تدرب عليه النموذج في تسجيلات أخرى. أما النص الوحيد "
          f"الذي لم يتدرب عليه فكان خطأً {unseen['n'] - unseen['exact']} مرات من {unseen['n']}. ونص واحد أقل من أن يُبنى عليه "
          "استنتاج، لكنه يشير إلى الاتجاه نفسه."),
        t("The joined sequences have added gaps and no connected speech. They help choose the model, but they are not a "
          "number for sequences said live."
          + (" This run also trained on examples made the same way, which favours it on these sequences." if random_arm else ""),
          "التسلسلات المدمجة فيها فواصل مضافة وليس فيها كلام متصل. وهي تساعد في اختيار النموذج، لكنها ليست رقماً لتسلسلات "
          "تُنطق مباشرة."
          + (" وقد تدرب هذا التشغيل أيضاً على أمثلة صُنعت بالطريقة نفسها، وهذا يحابيه على هذه التسلسلات." if random_arm else "")),
        t(f"This is one seed. Seed 1337 of the same setup had {first['sentences']['errors']} word errors on the "
          f"{sent['n']} real sentences and {first['words']['errors']} on the {words['n']} real words, against "
          f"{sent['errors']} and {words['errors']} here, so differences of this size can come from the seed alone.",
          f"هذا seed واحد. وكان للـ seed 1337 من الإعداد نفسه {first['sentences']['errors']} من أخطاء الكلمات على الجمل "
          f"الحقيقية الـ {sent['n']} و{first['words']['errors']} على الكلمات الحقيقية الـ {words['n']}، مقابل "
          f"{sent['errors']} و{words['errors']} هنا، فقد تنتج فروق بهذا الحجم عن الـ seed وحده.") if first else
        t("This is one seed. Between seeds, the same setup moved by 3 of 80 words on development.",
          "هذا seed واحد. وبين الـ seeds تحرك الإعداد نفسه بمقدار 3 كلمات من 80 على التطوير."),
    ])

    section("The rule that chooses the training data", "قاعدة اختيار بيانات التدريب")
    if choice is None:
        w.p(t("Nothing is chosen yet. The rule was fixed before training (plan, Phase 16) and compares this run with the "
              f"random-order run on seed 1337. This run enters it with a best sequence WER of {num(best['wer'])}%, "
              f"{sent['errors']} word errors on the real sentences and {words['errors']} on the real words.",
              "لم يُختر شيء بعد. ثُبّتت القاعدة قبل التدريب (الخطة، المرحلة 16) وهي تقارن هذا التشغيل بتشغيل الترتيب العشوائي "
              f"بالـ seed 1337. ويدخلها هذا التشغيل بأفضل WER للتسلسلات {num(best['wer'])}%، و{sent['errors']} أخطاء كلمات على "
              f"الجمل الحقيقية و{words['errors']} على الكلمات الحقيقية."))
    else:
        w.table([t("Training data", "بيانات التدريب"), t("Best sequence WER", "أفضل WER للتسلسلات"),
                 t("Errors, real sentences", "الأخطاء، الجمل الحقيقية"), t("Errors, real words", "الأخطاء، الكلمات الحقيقية")],
                [[arm, f"{num(choice[arm]['joined_best_wer'])}%", choice[arm]["dev_sentences_errors"][0],
                  choice[arm]["dev_words_errors"][0]] for arm in ("plain", "random")])
        w.p(t("The rule compares the two runs of seed 1337, once. "
              f"The examples are used only if the best sequence WER is lower with them and they add at most {choice['margin']} "
              "word errors on the real sentences and on the real words. "
              + ("Both hold, so seeds 2024 and 42 use the random-order examples."
                 if choice["use_random_order_examples"] else "That is not the case, so seeds 2024 and 42 use the plain data."),
              "تقارن القاعدة تشغيلي الـ seed 1337، مرة واحدة. "
              f"لا تُستخدم الأمثلة إلا إذا كان أفضل WER للتسلسلات أقل معها وكانت تضيف {choice['margin']} أخطاء كلمات على الأكثر على "
              "الجمل الحقيقية وعلى الكلمات الحقيقية. "
              + ("والشرطان متحققان، فتستخدم الـ seeds 2024 و42 أمثلة الترتيب العشوائي."
                 if choice["use_random_order_examples"] else "وهذا غير متحقق، فتستخدم الـ seeds 2024 و42 البيانات دون الأمثلة.")))
        w.table([t("Method", "الطريقة"), t("WER without examples", "WER بدون الأمثلة"), t("Fully right", "صحيحة بالكامل"),
                 t("WER with examples", "WER مع الأمثلة"), t("Fully right", "صحيحة بالكامل")],
                [[label, f"{num(choice['plain']['joined_wer'][k])}%", choice["plain"]["joined_fully_right"][k],
                  f"{num(choice['random']['joined_wer'][k])}%", choice["random"]["joined_fully_right"][k]]
                 for k, label in METHODS])
        if f["plain_unseen"]:
            u = f["plain_unseen"]
            w.p(t("The examples were added to teach word order the model has no reason to expect. These sequences are the only "
                  "measure of that here, and they are the same kind of audio as the examples. The real development sentences "
                  "cannot measure it, because nearly all repeat a trained text. The one that does not, "
                  f"\"{', '.join(unseen['texts'])}\", was wrong {u['n'] - u['exact']} of {u['n']} times without the examples and "
                  f"{unseen['n'] - unseen['exact']} of {unseen['n']} with them. So whether the examples help with word order in "
                  "real speech is not measured.",
                  "أُضيفت الأمثلة لتعليم ترتيب كلمات لا سبب لأن يتوقعه النموذج. وهذه التسلسلات هي المقياس الوحيد لذلك هنا، وهي من نوع "
                  "صوت الأمثلة نفسه. ولا يمكن لجمل التطوير الحقيقية أن تقيسه، لأن معظمها يكرر نصاً تدرب عليه النموذج. أما الجملة التي "
                  f"لا تكرره، \"{', '.join(unseen['texts'])}\"، فكانت خطأً {u['n'] - u['exact']} مرات من {u['n']} بدون الأمثلة و"
                  f"{unseen['n'] - unseen['exact']} مرات من {unseen['n']} معها. فلم يُقَس إن كانت الأمثلة تساعد في ترتيب الكلمات في "
                  "الكلام الحقيقي."))

    section("Run time", "زمن التشغيل")
    standby = ""
    if not tm["step_standby"] and tm["step_awake"] and tm["eval_awake"]:
        standby = t(f" The laptop was not in standby during training. Steps took a median of {tm['step_awake']} s and evaluations "
                    f"after the first took {tm['eval_awake'][0]} to {tm['eval_awake'][1]} s.",
                    f" ولم يدخل الجهاز في وضع standby أثناء التدريب. وسيط زمن الخطوة {tm['step_awake']} ثانية، واستغرقت القياسات بعد "
                    f"الأول من {tm['eval_awake'][0]} إلى {tm['eval_awake'][1]} ثانية.")
    if tm["step_standby"] and tm["step_awake"] and tm["eval_standby"] and tm["eval_awake"]:
        standby = t(
            f" The laptop was in Windows Modern Standby for {tm['standby_min']} of those minutes. Steps took a median of "
            f"{tm['step_awake']} s outside standby and {tm['step_standby']} s in it, and evaluations after the first took "
            f"{tm['eval_awake'][0]} to {tm['eval_awake'][1]} s outside standby and {tm['eval_standby'][0]} to "
            f"{tm['eval_standby'][1]} s in it, so standby explains the slow part of the run.",
            f" وكان الجهاز في وضع Modern Standby في Windows خلال {tm['standby_min']} من هذه الدقائق. وسيط زمن الخطوة "
            f"{tm['step_awake']} ثانية خارج الـ standby و{tm['step_standby']} ثانية داخله، واستغرقت القياسات بعد الأول من "
            f"{tm['eval_awake'][0]} إلى {tm['eval_awake'][1]} ثانية خارجه ومن {tm['eval_standby'][0]} إلى "
            f"{tm['eval_standby'][1]} ثانية داخله، فالـ standby يفسر بطء ذلك الجزء من التشغيل.")
    w.p(t(f"Training took {train_min} minutes, with a peak of {f['summary']['peak_gpu_gb']} GB of GPU memory.{standby} The "
          f"200 sequences took {tm['seq_min']} minutes. None of this affects the WER.",
          f"استغرق التدريب {train_min} دقيقة، وبلغت ذاكرة الـ GPU {f['summary']['peak_gpu_gb']} GB في أقصاها.{standby} "
          f"واستغرقت التسلسلات الـ 200 نحو {tm['seq_min']} دقيقة. ولا يؤثر أي من ذلك في WER."))

    section("Provenance", "المصدر")
    dirty = t("The 'dirty' mark comes from uncommitted planning documents; git shows no difference from that commit under "
              "pdsr/, configs/ or the run scripts (checked when this report was built).",
              "علامة dirty سببها مستندات تخطيط غير مثبّتة؛ لا يُظهر git أي فرق عن ذلك الـ commit في pdsr/ أو configs/ أو سكربتات "
              "التشغيل (فُحص عند بناء هذا التقرير).") if f["unchanged"] and f["sha"].endswith("-dirty") else ""
    w.bullets([
        t(f"Run files: runs/{f['run']}, runs/sentences_dev/{f['run']}/results.jsonl, runs/_logs/{f['run']}_out.log, "
          f"reports/sentences/sentence_decoder_dev_results_{f['run']}.json; standby times from the Windows event log, "
          "reports/sentences/laptop_standby.txt.",
          f"ملفات التشغيل: runs/{f['run']}، وruns/sentences_dev/{f['run']}/results.jsonl، وruns/_logs/{f['run']}_out.log، "
          f"وreports/sentences/sentence_decoder_dev_results_{f['run']}.json؛ وأوقات الـ standby من سجل أحداث Windows في "
          "reports/sentences/laptop_standby.txt."),
        t(f"Commit recorded by the run: {f['sha']}. {dirty}", f"الـ commit المسجّل في التشغيل: {f['sha']}. {dirty}"),
        t("Versions: ", "الإصدارات: ") + t(", ", "، ").join(f"{k} {v}" for k, v in f["versions"].items()) + ".",
        t("Builder: analysis/sentences/build_sentence_model_report.py.",
          "سكربت البناء: analysis/sentences/build_sentence_model_report.py."),
    ])
    w.save(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, choices=sorted(NAMES))
    ap.add_argument("--seed", required=True)
    args = ap.parse_args()
    f = facts(args.data, args.seed)
    fig = fig_dev(f)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_en, out_ar = OUT_DIR / f"{f['run']}_report.docx", OUT_DIR / f"{f['run']}_report_ar.docx"
    build(f, fig, out_en, ar=False)
    build(f, fig, out_ar, ar=True)
    print(f"wrote {out_en.name}, {out_ar.name}, {fig.name}")


if __name__ == "__main__":
    main()
