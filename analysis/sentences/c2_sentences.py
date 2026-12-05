"""Phase 16b, Contribution 2 on sentences (analysis/sentences/C2_SENTENCES_PLAN.md).

Implements the plan committed in d0b4aee and reads every setting from c2_sentences_config.json. It places each word
in time with forced alignment (the unadapted wav2vec2), tests the aligner on the 200 joined development sequences,
measures F1 and duration of each word inside the 220 training and development sentence recordings and in the 560
word recordings alone, and runs Q1 to Q4. It reads no test recording, test output or test feature.

Every bootstrap draws from its own fresh numpy.random.default_rng(1337).

Outputs: reports/sentences/c2_sentences_results.json, c2_sentences_occurrences.jsonl, c2_sentences_alignment.jsonl.

Usage: .venv/Scripts/python.exe analysis/sentences/c2_sentences.py
"""

from __future__ import annotations

import hashlib
import io
import json
import random
import subprocess
import sys
import time
import warnings
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path

import numpy as np
import parselmouth
import soundfile as sf
import torch
import torchaudio
from scipy.stats import ConstantInputWarning, mannwhitneyu, spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parents[2]
for sub in ("analysis/contribution1", "analysis/contribution2", "analysis/sentences"):
    sys.path.insert(0, str(ROOT / sub))
sys.path.insert(0, str(ROOT))

import phoneme_distance as pd
import sentence_dev as sdev
from robustness_checks import F1_REF, cliff

from pdsr.models.registry import resolve
from pdsr.models.wav2vec2_finetune import load_wav2vec2

warnings.filterwarnings("ignore", category=ConstantInputWarning)

CONFIG_PATH = ROOT / "analysis" / "sentences" / "c2_sentences_config.json"
CFG = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
OUT = ROOT / "reports" / "sentences"
RESULTS = OUT / "c2_sentences_results.json"
OCCURRENCES = OUT / "c2_sentences_occurrences.jsonl"
ALIGNMENT = OUT / "c2_sentences_alignment.jsonl"
PLAN_COMMIT = "d0b4aee"
SR = 16_000
FRAME_S = CFG["alignment"]["frame_s"]
N_RES = CFG["stats"]["resamples"]
SEED = 1337
SPLITS = ("train", "dev")
MODELS = ("whisper", "wav2vec2")


# --- inputs -------------------------------------------------------------------------------------------------------------

def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_inputs() -> None:
    for item in CFG["inputs_frozen"].values():
        got = sha256(ROOT / item["path"])
        if got != item["sha256"]:
            raise SystemExit(f"{item['path']} is not the frozen file (sha256 {got})")
    if version("torchaudio").split("+")[0] != "2.6.0":
        raise SystemExit(f"torchaudio {version('torchaudio')} is installed; the plan fixes 2.6.0")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def manifest(corpus: str, split: str) -> list[dict]:
    rows = read_jsonl(ROOT / corpus / split / "manifest.jsonl")
    for r in rows:
        r["path"] = ROOT / corpus / split / r["audio_path"]
        r["split"] = split
    return rows


# --- forced alignment ---------------------------------------------------------------------------------------------------

class Aligner:
    def __init__(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, self.processor = load_wav2vec2(resolve("wav2vec2-large"))
        self.model = self.model.to(self.device).eval()
        self.tok = self.processor.tokenizer

    def emissions(self, y: np.ndarray) -> torch.Tensor:
        x = self.processor([y], sampling_rate=SR, return_tensors="pt", padding=True).input_values.to(self.device)
        with torch.no_grad():
            logits = self.model(x).logits
        return torch.log_softmax(logits.float(), dim=-1)[0].cpu()

    def align(self, y: np.ndarray, words: list[str]) -> list[tuple[float, float]]:
        """(start, end) in seconds for each word, by CTC forced alignment of the reference text."""
        target = "|".join(w.upper() for w in words)
        ids = [self.tok.convert_tokens_to_ids(c) for c in target]
        assert all(i not in (None, self.tok.unk_token_id) for i in ids), target
        lp = self.emissions(y)
        ali, scores = torchaudio.functional.forced_align(
            lp.unsqueeze(0), torch.tensor([ids], dtype=torch.int32), blank=0)
        spans = torchaudio.functional.merge_tokens(ali[0], scores[0].exp())
        assert len(spans) == len(ids), (target, len(spans), len(ids))
        out, k = [], 0
        for w in words:
            first, last = spans[k], spans[k + len(w) - 1]
            out.append((round(first.start * FRAME_S, 3), round(last.end * FRAME_S, 3)))
            k += len(w) + 1  # skip the '|' after the word
        return out


# --- Praat -------------------------------------------------------------------------------------------------------------

def voiced_f1(path_or_sound) -> tuple[np.ndarray, np.ndarray]:
    """Times of voiced frames and F1 at each (NaN where Praat gives none): the Chapter 6 settings."""
    snd = path_or_sound if isinstance(path_or_sound, parselmouth.Sound) else parselmouth.Sound(str(path_or_sound))
    pitch = snd.to_pitch(time_step=0.01, pitch_floor=60.0, pitch_ceiling=400.0)
    mask = pitch.selected_array["frequency"] > 0
    if not mask.any():
        return np.array([]), np.array([])
    formants = snd.to_formant_burg(time_step=0.01, maximum_formant=5000.0)
    times = pitch.xs()[mask]
    return times, np.array([formants.get_value_at_time(1, t) for t in times])


def mean_f1(times: np.ndarray, f1: np.ndarray, start: float | None = None, end: float | None = None):
    """Mean F1 over voiced frames (inside [start, end) if given), skipping frames without F1; (value, frames)."""
    keep = ~np.isnan(f1) if len(f1) else np.array([], bool)
    if start is not None:
        keep &= (times >= start) & (times < end)
    n = int(keep.sum())
    return (round(float(f1[keep].mean()), 1) if n else None), n


# --- joined sequences: true intervals --------------------------------------------------------------------------------

def joined_with_truth() -> list[dict]:
    """Rebuild the 200 joined sequences as sentence_dev.build does, with each word's true (active) interval."""
    dev = ROOT / "data" / "processed" / "dev"
    rows = read_jsonl(dev / "manifest.jsonl")
    recs: dict[str, list[str]] = {}
    for r in rows:
        recs.setdefault(r["text"], []).append(r["audio_path"])
    words = sorted(recs)
    rng = random.Random(sdev.SEED)
    clips = {r["audio_path"]: sf.read(dev / r["audio_path"], dtype="float32")[0] for r in rows}
    built = json.loads((ROOT / CFG["inputs_frozen"]["dev_sentences"]["path"]).read_text(encoding="utf-8"))["sentences"]
    out = []
    for i, k in enumerate(sdev.LENGTHS, start=1):
        chosen = rng.sample(words, k)
        paths = [rng.choice(recs[w]) for w in chosen]
        gaps = [rng.uniform(*sdev.GAP_S) for _ in range(k - 1)]
        cl = [clips[p] for p in paths]
        bounds = [sdev.activity(c) for c in cl]
        left = [bounds[0][0]] + [0] * (k - 1)
        right = [0] * (k - 1) + [len(cl[-1]) - bounds[-1][1]]
        for j, g in enumerate(gaps):  # the same arithmetic as sentence_dev.join
            want = round(g * SR)
            trail = len(cl[j]) - bounds[j][1]
            lead = bounds[j + 1][0]
            right[j] = min(trail, want // 2)
            left[j + 1] = min(lead, want - right[j])
            right[j] = min(trail, want - left[j + 1])
        parts, truth, offset = [], [], 0
        for j, (c, (a, b)) in enumerate(zip(cl, bounds, strict=True)):
            part = c[a - left[j]: b + right[j]]
            truth.append((round((offset + left[j]) / SR, 4), round((offset + left[j] + b - a) / SR, 4)))
            parts.append(part)
            offset += len(part)
        y = np.concatenate(parts)
        y_ref, _ = sdev.join(cl, gaps)
        assert np.array_equal(y, y_ref)
        sid = f"D{i:03d}"
        meta = built[i - 1]
        assert meta["id"] == sid and meta["text"] == " ".join(chosen) and meta["recordings"] == paths
        buf = io.BytesIO()
        sf.write(buf, y, SR, subtype="PCM_16", format="WAV")
        buf.seek(0)
        rebuilt = sf.read(buf, dtype="int16")[0]
        saved = sf.read(sdev.AUDIO / f"{sid}.wav", dtype="int16")[0]
        if not np.array_equal(rebuilt, saved):
            raise SystemExit(f"{sid}: rebuilt audio differs from the saved file")
        out.append({"id": sid, "words": chosen, "truth": truth, "path": sdev.AUDIO / f"{sid}.wav"})
    return out


# --- recognition groups (Q3) -------------------------------------------------------------------------------------------

def position_outputs(r: dict) -> list[tuple[str, str]]:
    words = r["text"].split()
    out: list = [None] * len(words)
    for i, s in enumerate(r["status"]):
        if s == "C":
            out[i] = ("C", words[i])
    for s in r["substitutions"]:
        out[s["ref_idx"]] = ("W", s["token"])
    for d in r["deletions"]:
        out[d["ref_idx"]] = ("W", "")
    for m in r["merges"]:
        for i in m["ref_idx"]:
            out[i] = ("W", m["token"])
    for s in r["splits"]:
        for i in s["ref_idx"]:
            out[i] = ("W", " ".join(s["tokens"]))
    assert all(o is not None for o in out)
    return out


def groups() -> dict[tuple[str, int], str]:
    rows = read_jsonl(ROOT / CFG["inputs_frozen"]["c1_alignments"]["path"])
    by = {(r["model"], r["audio"]): r for r in rows}
    out = {}
    for (m, audio), r in by.items():
        if m != "whisper":
            continue
        ow, ov = position_outputs(r), position_outputs(by[("wav2vec2", audio)])
        for i, (x, y) in enumerate(zip(ow, ov, strict=True)):
            if x[0] == "C" and y[0] == "C":
                g = "CC"
            elif x[0] == "C":
                g = "RW-whisper"
            elif y[0] == "C":
                g = "RW-wav2vec2"
            elif x[1] == y[1]:
                g = "WW-same"
            else:
                g = "WW-diff"
            out[(audio, i)] = g
    expected = {k: v for k, v in CFG["stats"]["Q3"]["counts_known_before_measuring"].items() if "_" not in k}
    assert dict(Counter(out.values())) == expected, Counter(out.values())
    return out


# --- statistics helpers ------------------------------------------------------------------------------------------------

def boot_stat(values: np.ndarray, fn) -> list[float]:
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(values), size=(N_RES, len(values)))
    vals = np.array([fn(values[i]) for i in idx], float)
    vals = vals[~np.isnan(vals)]
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


def boot_spearman(x: np.ndarray, y: np.ndarray) -> tuple[list[float], int]:
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(x), size=(N_RES, len(x)))
    vals = np.array([spearmanr(x[i], y[i]).statistic for i in idx], float)
    nan = int(np.isnan(vals).sum())
    vals = vals[~np.isnan(vals)]
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)], nan


def boot_words_delta(ga: dict, gb: dict) -> list[float]:
    """Chapter 6's word bootstrap: resample words within each group, keeping all their values."""
    rng = np.random.default_rng(SEED)
    ka, kb = list(ga), list(gb)
    d = []
    for _ in range(N_RES):
        a = np.concatenate([ga[k] for k in rng.choice(ka, len(ka))])
        b = np.concatenate([gb[k] for k in rng.choice(kb, len(kb))])
        d.append(cliff(a, b))
    return [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)]


def contrast(occ: list[dict], key: str, group_a: set[str], label: str) -> dict:
    a = [o for o in occ if o["group"] in group_a and o[key] is not None]
    b = [o for o in occ if o["group"] == "CC" and o[key] is not None]
    ga, gb = defaultdict(list), defaultdict(list)
    for o in a:
        ga[o["word"]].append(o[key])
    for o in b:
        gb[o["word"]].append(o[key])
    va, vb = np.array([o[key] for o in a]), np.array([o[key] for o in b])
    res = {"label": label, "n_a": len(va), "n_b": len(vb), "words_a": len(ga), "words_b": len(gb),
           "median_a": round(float(np.median(va)), 1), "median_b": round(float(np.median(vb)), 1),
           "cliff_delta": round(cliff(va, vb), 4),
           "mann_whitney_p": round(float(mannwhitneyu(va, vb, alternative="two-sided").pvalue), 5)}
    if key == "f1":
        res["delta_ci95_words"] = boot_words_delta({k: np.array(v) for k, v in ga.items()},
                                                   {k: np.array(v) for k, v in gb.items()})
    return res


def expected_f1(word: str) -> float | None:
    vowels = [F1_REF[p] for p in pd.word_phonemes(word) if p in F1_REF]
    return float(np.mean(vowels)) if vowels else None


# --- main ----------------------------------------------------------------------------------------------------------------

def main() -> None:
    t0 = time.time()
    check_inputs()
    aligner = Aligner()
    res: dict = {"plan": "analysis/sentences/C2_SENTENCES_PLAN.md", "plan_commit": PLAN_COMMIT,
                 "config_sha256": sha256(CONFIG_PATH), "device": aligner.device,
                 "script_git_sha": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                                  text=True).stdout.strip()}

    # validation on the joined sequences
    vrows = []
    for seq in joined_with_truth():
        y, _ = sf.read(seq["path"], dtype="float32")
        aligned = aligner.align(y, seq["words"])
        times, f1 = voiced_f1(seq["path"])
        for w, (ts, te), (as_, ae) in zip(seq["words"], seq["truth"], aligned, strict=True):
            inter = max(0.0, min(te, ae) - max(ts, as_))
            union = max(te, ae) - min(ts, as_)
            f_true, _ = mean_f1(times, f1, ts, te)
            f_al, _ = mean_f1(times, f1, as_, ae)
            vrows.append({"id": seq["id"], "word": w, "true": [ts, te], "aligned": [as_, ae],
                          "iou": round(inter / union, 4) if union > 0 else 0.0,
                          "start_error_ms": round(1000 * abs(as_ - ts), 1), "end_error_ms": round(1000 * abs(ae - te), 1),
                          "f1_true": f_true, "f1_aligned": f_al})
    with ALIGNMENT.open("w", encoding="utf-8") as f:
        for r in vrows:
            f.write(json.dumps(r) + "\n")
    iou = np.array([r["iou"] for r in vrows])
    both = [r for r in vrows if r["f1_true"] is not None and r["f1_aligned"] is not None]
    v2_rho = float(spearmanr([r["f1_true"] for r in both], [r["f1_aligned"] for r in both]).statistic)
    share_ok = float((iou >= 0.5).mean())
    res["validation"] = {
        "words": len(vrows), "median_iou": round(float(np.median(iou)), 3), "share_iou_at_least_0.5": round(share_ok, 4),
        "median_start_error_ms": float(np.median([r["start_error_ms"] for r in vrows])),
        "median_end_error_ms": float(np.median([r["end_error_ms"] for r in vrows])),
        "v2_words_with_both": len(both), "v2_spearman": round(v2_rho, 4),
        "v2_median_abs_diff_hz": round(float(np.median([abs(r["f1_true"] - r["f1_aligned"]) for r in both])), 1),
        "adequate": bool(share_ok >= 0.8 and v2_rho >= 0.8),
    }

    # words alone: Chapter 6 measure, aligned measure and aligned duration
    sent_rows = [r for s in SPLITS for r in manifest("data/processed_sentences", s)]
    sent_words = sorted({w for r in sent_rows for w in r["text"].split()})
    alone_rows = [r for s in SPLITS for r in manifest("data/processed", s) if r["text"] in sent_words]
    assert len(alone_rows) == CFG["data"]["words_alone"]["recordings"]
    ch6 = {}
    for line in (ROOT / CFG["inputs_frozen"]["ch6_features"]["path"]).read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["split"] in SPLITS:
            ch6[(r["split"], r["file"])] = r["f1_mean"]
    alone = []
    for r in alone_rows:
        y, _ = sf.read(r["path"], dtype="float32")
        times, f1 = voiced_f1(r["path"])
        whole, _ = mean_f1(times, f1)
        (as_, ae), = aligner.align(y, [r["text"]])
        al, _ = mean_f1(times, f1, as_, ae)
        alone.append({"split": r["split"], "file": Path(r["audio_path"]).name, "word": r["text"], "f1": whole,
                      "f1_aligned": al, "duration": round(ae - as_, 3)})
    diffs = [abs(a["f1"] - ch6[(a["split"], a["file"])]) for a in alone
             if a["f1"] is not None and ch6.get((a["split"], a["file"])) is not None]
    mismatched_missing = sum((a["f1"] is None) != (ch6[(a["split"], a["file"])] is None) for a in alone)
    res["ch6_reproduction"] = {"compared": len(diffs), "max_abs_diff_hz": round(max(diffs), 3),
                               "missing_mismatch": mismatched_missing}

    # words inside sentences
    grp = groups()
    occ = []
    for r in sent_rows:
        y, _ = sf.read(r["path"], dtype="float32")
        words = r["text"].split()
        aligned = aligner.align(y, words)
        times, f1 = voiced_f1(r["path"])
        stem = Path(r["audio_path"]).stem
        for i, (w, (as_, ae)) in enumerate(zip(words, aligned, strict=True)):
            v, n = mean_f1(times, f1, as_, ae)
            occ.append({"recording": stem, "split": r["split"], "word": w, "position": i, "start": as_, "end": ae,
                        "duration": round(ae - as_, 3), "f1": v, "f1_frames": n, "group": grp[(stem, i)]})
    assert len(occ) == CFG["data"]["sentences"]["word_occurrences"]
    with OCCURRENCES.open("w", encoding="utf-8") as f:
        for o in occ:
            f.write(json.dumps(o) + "\n")
    res["plausibility"] = {"occurrences": len(occ), "missing_f1": sum(o["f1"] is None for o in occ),
                           "median_duration_s": float(np.median([o["duration"] for o in occ])),
                           "alone_missing_f1": sum(a["f1"] is None for a in alone),
                           "alone_median_aligned_duration_s": float(np.median([a["duration"] for a in alone]))}

    # per-word values
    def per_word(rows: list[dict], key: str) -> dict[str, float]:
        g = defaultdict(list)
        for x in rows:
            if x[key] is not None:
                g[x["word"]].append(x[key])
        return {w: float(np.mean(v)) for w, v in g.items()}

    f1_sent, f1_alone, f1_alone_al = per_word(occ, "f1"), per_word(alone, "f1"), per_word(alone, "f1_aligned")
    dur_sent, dur_alone = per_word(occ, "duration"), per_word(alone, "duration")

    def q1_block(ref: dict[str, float]) -> tuple[dict, list[str], np.ndarray]:
        ws = [w for w in sent_words if w in f1_sent and w in ref]
        d = np.array([f1_sent[w] - ref[w] for w in ws])
        test = wilcoxon(d, zero_method="wilcox", alternative="two-sided")
        return ({"words": len(ws), "median_d_hz": round(float(np.median(d)), 1),
                 "median_ci95_words": [round(v, 1) for v in boot_stat(d, np.median)],
                 "mean_d_hz": round(float(d.mean()), 1), "words_lower_in_sentences": int((d < 0).sum()),
                 "wilcoxon_statistic": float(test.statistic), "wilcoxon_p": float(f"{test.pvalue:.3g}"),
                 "median_f1_alone_hz": round(float(np.median([ref[w] for w in ws])), 1),
                 "median_f1_sentences_hz": round(float(np.median([f1_sent[w] for w in ws])), 1)}, ws, d)

    q1, ws, d = q1_block(f1_alone)
    q1["sensitivity_aligned_alone"] = q1_block(f1_alone_al)[0]
    q1["per_word"] = {w: [round(f1_alone[w], 1), round(f1_sent[w], 1)] for w in ws}
    res["q1"] = q1

    # Q2
    c1 = json.loads((ROOT / CFG["inputs_frozen"]["c1_results"]["path"]).read_text(encoding="utf-8"))["q3"]
    e = []
    for w in ws:
        err_alone = np.mean([1 - c1[m]["per_word"][w][0] / c1[m]["per_word"][w][1] for m in MODELS])
        err_sent = np.mean([1 - c1[m]["per_word"][w][2] / c1[m]["per_word"][w][3] for m in MODELS])
        e.append(err_sent - err_alone)
    e = np.array(e)
    rho = spearmanr(d, e)
    ci, nan = boot_spearman(d, e)
    res["q2"] = {"words": len(ws), "spearman": round(float(rho.statistic), 4), "p": float(f"{rho.pvalue:.3g}"),
                 "ci95_words": ci, "undefined_resamples": nan,
                 "median_error_change": round(float(np.median(e)), 4)}

    # Q3
    exp = {w: expected_f1(w) for w in sent_words}
    fit = [o for o in occ if o["f1"] is not None and exp[o["word"]] is not None]
    slope, intercept = np.polyfit([exp[o["word"]] for o in fit], [o["f1"] for o in fit], 1)
    for o in occ:
        o["f1_residual"] = (round(o["f1"] - (slope * exp[o["word"]] + intercept), 1)
                            if o["f1"] is not None and exp[o["word"]] is not None else None)
    res["q3"] = {
        "groups": dict(Counter(o["group"] for o in occ)),
        "A": contrast(occ, "f1", {"WW-same"}, "WW-same against CC"),
        "B": contrast(occ, "f1", {"WW-same", "WW-diff"}, "both wrong against CC"),
        "vowel_fit": {"slope": round(float(slope), 4), "intercept": round(float(intercept), 1), "occurrences": len(fit)},
        "A_residual": contrast(occ, "f1_residual", {"WW-same"}, "WW-same against CC, vowel residual"),
        "B_residual": contrast(occ, "f1_residual", {"WW-same", "WW-diff"}, "both wrong against CC, vowel residual"),
        "expected_f1_difference_A": contrast([dict(o, exp=exp[o["word"]]) for o in occ], "exp", {"WW-same"},
                                             "expected F1, WW-same against CC"),
    }

    # Q4
    wd = [w for w in ws if w in dur_sent and w in dur_alone]
    ratio = np.array([dur_sent[w] / dur_alone[w] for w in wd])
    dd = np.array([f1_sent[w] - f1_alone[w] for w in wd])
    rho4 = spearmanr(dd, np.log(ratio))
    ci4, nan4 = boot_spearman(dd, np.log(ratio))
    res["q4"] = {"words": len(wd), "median_ratio": round(float(np.median(ratio)), 4),
                 "median_ratio_ci95_words": boot_stat(ratio, np.median),
                 "median_duration_alone_s": round(float(np.median([dur_alone[w] for w in wd])), 3),
                 "median_duration_sentences_s": round(float(np.median([dur_sent[w] for w in wd])), 3),
                 "spearman_d_log_ratio": round(float(rho4.statistic), 4), "p": float(f"{rho4.pvalue:.3g}"),
                 "ci95_words": ci4, "undefined_resamples": nan4}

    res["seconds"] = round(time.time() - t0, 1)
    RESULTS.write_text(json.dumps(res, indent=1), encoding="utf-8")
    v = res["validation"]
    print("validation", {k: v[k] for k in ("median_iou", "share_iou_at_least_0.5", "median_start_error_ms",
                                           "median_end_error_ms", "v2_spearman", "v2_median_abs_diff_hz", "adequate")})
    print("ch6 reproduction", res["ch6_reproduction"], "plausibility", res["plausibility"])
    print("Q1", {k: q1[k] for k in ("words", "median_d_hz", "median_ci95_words", "mean_d_hz",
                                    "words_lower_in_sentences", "wilcoxon_p")})
    print("Q1 sensitivity", {k: q1["sensitivity_aligned_alone"][k] for k in ("median_d_hz", "median_ci95_words",
                                                                            "wilcoxon_p")})
    print("Q2", res["q2"])
    print("Q3 A", res["q3"]["A"])
    print("Q3 B", res["q3"]["B"])
    print("Q3 residual", res["q3"]["A_residual"]["cliff_delta"], res["q3"]["B_residual"]["cliff_delta"])
    print("Q4", res["q4"])
    print(f"wrote {RESULTS.name} in {res['seconds']} s")


if __name__ == "__main__":
    main()
