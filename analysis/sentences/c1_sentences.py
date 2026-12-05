"""Phase 16b, Contribution 1 on sentences, step 3 (analysis/sentences/C1_SENTENCES_PLAN.md).

Implements the plan committed in 40c8503 and reads every setting from c1_sentences_config.json. It reads the step 2
zero-shot outputs on the training and development sentence recordings, the saved zero-shot outputs on the training and
development word recordings, the frozen confusion graph and its error pairs, and the sentence model's saved outputs on
the 28 real development sentences. It decodes nothing and reads no test recording and no test output.

Every bootstrap and permutation draws from its own fresh numpy.random.default_rng(1337).

Outputs: reports/sentences/c1_sentences_results.json and reports/sentences/c1_sentences_alignments.jsonl.

Usage: .venv/Scripts/python.exe analysis/sentences/c1_sentences.py
"""

from __future__ import annotations

import hashlib
import json
import string
import subprocess
import sys
import time
import warnings
from collections import Counter
from functools import cache
from importlib.metadata import version
from pathlib import Path

import jiwer
import numpy as np
from scipy.stats import ConstantInputWarning, spearmanr

warnings.filterwarnings("ignore", category=ConstantInputWarning)  # resamples with one error rate give nan, counted

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis" / "contribution1"))
import phoneme_distance as pd
import reranker as rr

CONFIG_PATH = ROOT / "analysis" / "sentences" / "c1_sentences_config.json"
CFG = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
OUT = ROOT / "reports" / "sentences"
RESULTS = OUT / "c1_sentences_results.json"
ALIGNMENTS = OUT / "c1_sentences_alignments.jsonl"
PLAN_COMMIT = "40c8503"

MODELS = {"whisper": "whisper_medium_zeroshot", "wav2vec2": "wav2vec2_large_zeroshot"}
SPLITS = CFG["data"]["splits_decoded"]
N_RES = 10_000
SEED = 1337
MAXD = CFG["projection"]["max_distance"]
K = CFG["projection"]["neighbours"]
DIGITS = CFG["text"]["digit_tokens"]["map"]
MIN_PROJECTABLE = 30
VOCAB = sorted(pd.VOCAB)
VOCAB_PH = {w: tuple(pd.word_phonemes(w)) for w in VOCAB}
SENTENCE_RUNS = [Path(p).parent.name for p in CFG["inputs_frozen"]["sentence_model_dev"]]


# --- text and phonemes ---------------------------------------------------------------------------------------------

def prepare(text: str) -> tuple[str, int]:
    """Hyphens to spaces, vocabulary digit tokens to words, then the Chapter 5 normaliser. Returns (text, changed)."""
    tokens, changed = [], 0
    for tok in text.replace("-", " ").split():
        core = tok.strip(string.punctuation).lower()
        if core in DIGITS:
            tokens.append(DIGITS[core])
            changed += 1
        else:
            tokens.append(tok)
    return rr.norm(" ".join(tokens)), changed


@cache
def tok_ph(token: str) -> tuple[str, ...]:
    return tuple(rr.text_phonemes(token))


@cache
def dist(a: tuple[str, ...], b: tuple[str, ...]) -> float:
    return pd.phoneme_distance(list(a), list(b))


@cache
def targets(token: str) -> tuple[str, ...]:
    """The token's K nearest vocabulary words (stable sort, so ties stay alphabetical), kept if within MAXD."""
    ph = tok_ph(token)
    ranked = sorted(((dist(ph, VOCAB_PH[v]), v) for v in VOCAB), key=lambda t: t[0])[:K]
    return tuple(v for d, v in ranked if d <= MAXD)


def matches(true: str, tg: tuple[str, ...], edges: dict[str, set]) -> bool:
    return any(t != true and t in edges.get(true, ()) for t in tg)


# --- alignment and error types ---------------------------------------------------------------------------------------

def classify(ref: list[str], hyp: list[str]) -> dict:
    """Align with jiwer and sort every reference and hypothesis word into one type, as the plan defines them."""
    n = len(ref)
    status = ["D"] * n
    sub: dict[int, int] = {}
    inserted: set[int] = set()
    if hyp:
        out = jiwer.process_words(" ".join(ref), " ".join(hyp))
        for c in out.alignments[0]:
            span = range(c.ref_end_idx - c.ref_start_idx)
            if c.type == "equal":
                for k in span:
                    status[c.ref_start_idx + k] = "C"
            elif c.type == "substitute":
                for k in span:
                    status[c.ref_start_idx + k] = "S"
                    sub[c.ref_start_idx + k] = c.hyp_start_idx + k
            elif c.type == "insert":
                inserted.update(range(c.hyp_start_idx, c.hyp_end_idx))
    used_del: set[int] = set()
    used_ins: set[int] = set()
    merges, splits, plain = [], [], []
    for i in sorted(sub):
        k = sub[i]
        h = hyp[k]
        hp = tok_ph(h)
        ri = VOCAB_PH[ref[i]]
        d_true = dist(hp, ri)
        found = False
        for j in (i - 1, i + 1):
            if 0 <= j < n and status[j] == "D" and j not in used_del:
                a, b = sorted((i, j))
                dj = dist(hp, VOCAB_PH[ref[a]] + VOCAB_PH[ref[b]])
                if dj <= MAXD and dj < d_true and dj < dist(hp, VOCAB_PH[ref[j]]):
                    merges.append({"ref_idx": [a, b], "ref": [ref[a], ref[b]], "token": h, "dist": round(dj, 3)})
                    used_del.add(j)
                    found = True
                    break
        if not found:
            for g in (k - 1, k + 1):
                if g in inserted and g not in used_ins:
                    a, b = sorted((k, g))
                    dj = dist(tok_ph(hyp[a]) + tok_ph(hyp[b]), ri)
                    if dj <= MAXD and dj < d_true and dj < dist(tok_ph(hyp[g]), ri):
                        splits.append({"ref_idx": [i], "ref": ref[i], "tokens": [hyp[a], hyp[b]], "dist": round(dj, 3)})
                        used_ins.add(g)
                        found = True
                        break
        if found:
            continue
        left = VOCAB_PH[ref[i - 1]][-1] if i > 0 else None
        right = VOCAB_PH[ref[i + 1]][0] if i < n - 1 else None
        d_left = dist(hp, (left, *ri)) if left else float("inf")
        d_right = dist(hp, (*ri, right)) if right else float("inf")
        best = min(d_left, d_right)
        plain.append({
            "ref_idx": i, "true": ref[i], "token": h, "d_true": round(d_true, 3), "targets": list(targets(h)),
            "left": left, "right": right, "boundary_shift": bool(best < d_true and best <= MAXD),
            "prev": ref[i - 1] if i > 0 else None, "next": ref[i + 1] if i < n - 1 else None,
        })
    deletions = [{"ref_idx": j, "ref": ref[j]} for j in range(n) if status[j] == "D" and j not in used_del]
    insertions = [{"hyp_idx": g, "token": hyp[g]} for g in sorted(inserted) if g not in used_ins]
    return {"status": status, "correct": status.count("C"), "merges": merges, "splits": splits,
            "substitutions": plain, "deletions": deletions, "insertions": insertions}


# --- statistics helpers -----------------------------------------------------------------------------------------------

def share_ci(num: np.ndarray, den: np.ndarray) -> list[float]:
    """95% percentile bootstrap of sum(num) / sum(den) over the units of num and den (fresh rng(1337))."""
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(num), size=(N_RES, len(num)))
    with np.errstate(invalid="ignore", divide="ignore"):
        vals = num[idx].sum(axis=1) / den[idx].sum(axis=1)
    vals = vals[~np.isnan(vals)]
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


def permutation_q1(groups: list[list[dict]], edges: dict[str, set]) -> dict:
    """Shuffle true words within each recogniser's substitutions, targets kept; share among projectable ones."""
    rng = np.random.default_rng(SEED)
    mats = []
    for subs in groups:
        words = sorted({s["true"] for s in subs})
        col = {w: c for c, w in enumerate(words)}
        m = np.array([[matches(w, tuple(s["targets"]), edges) for w in words] for s in subs], dtype=bool)
        true_idx = np.array([col[s["true"]] for s in subs])
        mats.append((m, true_idx))
    proj = sum(sum(1 for s in subs if s["targets"]) for subs in groups)
    observed = sum(int(m[np.arange(len(t)), t].sum()) for m, t in mats) / proj
    perm = np.empty(N_RES)
    for r in range(N_RES):
        hits = 0
        for m, t in mats:
            hits += int(m[np.arange(len(t)), t[rng.permutation(len(t))]].sum())
        perm[r] = hits / proj
    return {"observed": round(observed, 4), "chance_mean": round(float(perm.mean()), 4),
            "chance_95th": round(float(np.percentile(perm, 95)), 4),
            "p_one_sided": round(float((1 + (perm >= observed - 1e-12).sum()) / (N_RES + 1)), 5)}


def permutation_boundary(subs: list[dict]) -> dict:
    """Shuffle the (previous, next) phoneme contexts among the plain substitutions; count boundary shifts."""
    rng = np.random.default_rng(SEED)
    lefts = sorted({s["left"] for s in subs if s["left"]})
    rights = sorted({s["right"] for s in subs if s["right"]})
    li = {p: c for c, p in enumerate(lefts)}
    ri_ = {p: c for c, p in enumerate(rights)}
    n = len(subs)
    dl = np.full((n, len(lefts) + 1), np.inf)
    dr = np.full((n, len(rights) + 1), np.inf)
    d0 = np.array([dist(tok_ph(s["token"]), VOCAB_PH[s["true"]]) for s in subs])
    for a, s in enumerate(subs):
        hp, ph = tok_ph(s["token"]), VOCAB_PH[s["true"]]
        for p, c in li.items():
            dl[a, c] = dist(hp, (p, *ph))
        for p, c in ri_.items():
            dr[a, c] = dist(hp, (*ph, p))
    lid = np.array([li[s["left"]] if s["left"] else len(lefts) for s in subs])
    rid = np.array([ri_[s["right"]] if s["right"] else len(rights) for s in subs])
    ar = np.arange(n)

    def count(order: np.ndarray) -> int:
        best = np.minimum(dl[ar, lid[order]], dr[ar, rid[order]])
        return int(((best < d0) & (best <= MAXD)).sum())

    observed = count(ar)
    assert observed == sum(s["boundary_shift"] for s in subs)
    perm = np.array([count(rng.permutation(n)) for _ in range(N_RES)])
    return {"observed": observed, "chance_mean": round(float(perm.mean()), 2),
            "p_one_sided": round(float((1 + (perm >= observed).sum()) / (N_RES + 1)), 5)}


def top(counter: Counter, n: int) -> list:
    return [[list(k) if isinstance(k, tuple) else k, v] for k, v in counter.most_common(n)]


# --- inputs ------------------------------------------------------------------------------------------------------------

def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_inputs() -> None:
    for key in ("confusion_graph", "confusion_pairs", "vocab_phonemes"):
        item = CFG["inputs_frozen"][key]
        got = sha256(ROOT / item["path"])
        if got != item["sha256"]:
            raise SystemExit(f"{item['path']} is not the frozen file (sha256 {got})")
    if version("jiwer") != "4.0.0":
        raise SystemExit(f"jiwer {version('jiwer')} is installed; the plan fixes jiwer 4.0.0")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sentence_outputs(model: str) -> list[dict]:
    rows = []
    run = ROOT / "runs" / f"{MODELS[model]}_sentences_1337"
    for split in SPLITS:
        for r in read_jsonl(run / f"predictions_{split}.jsonl"):
            audio = Path(r["audio"])
            if audio.parent.parent.name != split or audio.parent.parent.parent.name != "processed_sentences":
                raise SystemExit(f"unexpected audio path {audio}")
            rows.append({"split": split, "audio": audio.stem, "text": r["ref"], "hyp_raw": r["hyp"]})
    expected = CFG["data"]["recordings"]["total"]
    if len(rows) != expected:
        raise SystemExit(f"{model}: {len(rows)} sentence outputs, expected {expected}")
    return rows


def software_check() -> dict:
    out = {}
    for model, name in MODELS.items():
        old = {Path(r["audio"]).name: r["hyp"] for r in read_jsonl(ROOT / "runs" / f"{name}_1337" / "predictions_dev.jsonl")}
        new = {Path(r["audio"]).name: r["hyp"]
               for r in read_jsonl(ROOT / "runs" / "zeroshot_recheck" / f"{name}_1337" / "predictions_dev.jsonl")}
        assert set(old) == set(new), model
        diff = [{"audio": a, "saved": old[a], "today": new[a]} for a in sorted(old) if prepare(old[a])[0] != prepare(new[a])[0]]
        out[model] = {"n": len(old), "raw_identical": sum(old[a] == new[a] for a in old),
                      "different_after_preparation": len(diff), "differences": diff}
    return out


def decoding_meta() -> dict:
    out = {}
    for model, name in MODELS.items():
        run = ROOT / "runs" / f"{name}_sentences_1337"
        out[model] = {"git_sha": (run / "git_sha.txt").read_text(encoding="utf-8").strip()}
        for split in SPLITS:
            m = json.loads((run / f"metrics_{split}.json").read_text(encoding="utf-8"))
            out[model][split] = {k: m[k] for k in ("n_samples", "wer", "cer", "rtf")}
    return out


# --- the analysis --------------------------------------------------------------------------------------------------------

def main() -> None:
    t0 = time.time()
    check_inputs()
    graph = json.loads((ROOT / CFG["inputs_frozen"]["confusion_graph"]["path"]).read_text(encoding="utf-8"))
    edges = {w: set(v) for w, v in graph.items()}
    pairs = {(p["model"], p["true"], p["hyp"]) for p in read_jsonl(ROOT / CFG["inputs_frozen"]["confusion_pairs"]["path"])}

    results: dict = {
        "plan": "analysis/sentences/C1_SENTENCES_PLAN.md", "plan_commit": PLAN_COMMIT,
        "config_sha256": sha256(CONFIG_PATH),
        "script_git_sha": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                         text=True).stdout.strip(),
        "software_check": software_check(), "decoding": decoding_meta(),
    }

    # alignment of every sentence output
    aligned: dict[str, list[dict]] = {}
    digit_changes: dict[str, dict] = {}
    with ALIGNMENTS.open("w", encoding="utf-8") as f:
        for model in MODELS:
            rows = sentence_outputs(model)
            changed = 0
            for r in rows:
                hyp, ch = prepare(r["hyp_raw"])
                changed += ch
                c = classify(r["text"].split(), hyp.split())
                r.update({"model": model, "hyp": hyp, "digit_changes": ch, **c})
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            aligned[model] = rows
            digit_changes[model] = {"sentences": changed}

    # Q1
    subs = {m: [dict(s, model=m, text=r["text"]) for r in aligned[m] for s in r["substitutions"]] for m in MODELS}
    texts = sorted({r["text"] for m in MODELS for r in aligned[m]})
    tid = {t: c for c, t in enumerate(texts)}

    def q1_block(groups: list[list[dict]]) -> dict:
        allsubs = [s for g in groups for s in g]
        proj = [s for s in allsubs if s["targets"]]
        hit = [s for s in proj if matches(s["true"], tuple(s["targets"]), edges)]
        num, den = np.zeros(len(texts)), np.zeros(len(texts))
        for s in proj:
            den[tid[s["text"]]] += 1
            num[tid[s["text"]]] += matches(s["true"], tuple(s["targets"]), edges)
        block = {"substitutions": len(allsubs), "projectable": len(proj), "matching": len(hit),
                 "true_words_without_graph_row": sum(1 for s in allsubs if s["true"] not in edges)}
        if len(proj) < MIN_PROJECTABLE:
            block["note"] = f"fewer than {MIN_PROJECTABLE} projectable substitutions: counts only, no test"
            return block
        block["share"] = round(len(hit) / len(proj), 4)
        block["ci95_texts"] = share_ci(num, den)
        block["permutation"] = permutation_q1(groups, edges)
        same = [s for s in allsubs if s["d_true"] == 0]
        proj_ns = [s for s in proj if s["d_true"] != 0]
        block["same_pronunciation"] = {
            "count": len(same), "examples": top(Counter((s["true"], s["token"]) for s in same), 10),
            "share_without": round(sum(matches(s["true"], tuple(s["targets"]), edges) for s in proj_ns) / len(proj_ns), 4)
            if proj_ns else None}
        rec = [s for s in allsubs if (s["model"], s["true"], s["token"]) in pairs]
        block["q1b_exact_recurrence"] = {"count": len(rec), "of": len(allsubs),
                                         "share": round(len(rec) / len(allsubs), 4) if allsubs else None,
                                         "examples": top(Counter((s["true"], s["token"]) for s in rec), 10)}
        return block

    q1 = {"pooled": q1_block([subs[m] for m in MODELS])}
    for m in MODELS:
        q1[m] = q1_block([subs[m]])
    common = Counter((s["true"], s["token"]) for m in MODELS for s in subs[m])
    per_model = {m: Counter((s["true"], s["token"]) for s in subs[m]) for m in MODELS}
    q1["most_frequent"] = [{
        "true": t, "token": h, "count": n, **{m: per_model[m][(t, h)] for m in MODELS},
        "targets": list(targets(h)), "matches_graph": matches(t, targets(h), edges),
        "graph_edges_of_true": len(edges.get(t, ())),
    } for (t, h), n in common.most_common(15)]
    results["q1"] = q1

    # Q2
    q2 = {}
    for m in MODELS:
        rows = aligned[m]
        n_words = sum(len(r["status"]) for r in rows)
        c = {
            "reference_words": n_words,
            "correct": sum(r["correct"] for r in rows),
            "substituted": sum(len(r["substitutions"]) for r in rows),
            "deleted": sum(len(r["deletions"]) for r in rows),
            "merges": sum(len(r["merges"]) for r in rows),
            "splits": sum(len(r["splits"]) for r in rows),
            "inserted": sum(len(r["insertions"]) for r in rows),
            "boundary_shifts": sum(s["boundary_shift"] for s in subs[m]),
        }
        c["words_in_merges"] = 2 * c["merges"]
        assert c["correct"] + c["substituted"] + c["deleted"] + 2 * c["merges"] + c["splits"] == n_words
        errors = c["substituted"] + c["deleted"] + c["inserted"] + 2 * c["merges"] + 2 * c["splits"]
        c["wer"] = round(100 * errors / n_words, 2)
        c["sentences_fully_right"] = sum(r["hyp"] == r["text"] for r in rows)
        c["sentences"] = len(rows)
        long_rows = [r for r in rows if len(r["hyp"].split()) >= 3 * len(r["status"])]
        c["outputs_3x_longer"] = {"recordings": len(long_rows),  # descriptive, added after the plan (deviation log)
                                  "insertions": sum(len(r["insertions"]) for r in long_rows)}
        c["boundary_permutation"] = permutation_boundary(subs[m]) if subs[m] else None
        c["examples"] = {
            "merges": top(Counter((" ".join(x["ref"]), x["token"]) for r in rows for x in r["merges"]), 5),
            "splits": top(Counter((x["ref"], " ".join(x["tokens"])) for r in rows for x in r["splits"]), 5),
            "boundary_shifts": top(Counter((f"{s['prev'] or ''} [{s['true']}] {s['next'] or ''}".strip(), s["token"])
                                           for s in subs[m] if s["boundary_shift"]), 5),
            "substitutions": top(Counter((s["true"], s["token"]) for s in subs[m]), 5),
            "deletions": top(Counter(x["ref"] for r in rows for x in r["deletions"]), 5),
            "insertions": top(Counter(x["token"] for r in rows for x in r["insertions"]), 5),
        }
        q2[m] = c
    results["q2"] = q2

    # Q3
    sent_words = sorted({w for r in aligned["whisper"] for w in r["text"].split()})
    q3 = {"words": len(sent_words)}
    for m, name in MODELS.items():
        alone_c, alone_n = Counter(), Counter()
        changed = 0
        for split in SPLITS:
            for r in read_jsonl(ROOT / "runs" / f"{name}_1337" / f"predictions_{split}.jsonl"):
                if r["ref"] not in sent_words:
                    continue
                hyp, ch = prepare(r["hyp"])
                changed += ch
                alone_n[r["ref"]] += 1
                alone_c[r["ref"]] += hyp == r["ref"]
        digit_changes[m]["words_alone"] = changed
        sent_c, sent_n = Counter(), Counter()
        for r in aligned[m]:
            for w, st in zip(r["text"].split(), r["status"]):
                sent_n[w] += 1
                sent_c[w] += st == "C"
        ca = np.array([alone_c[w] for w in sent_words], float)
        na = np.array([alone_n[w] for w in sent_words], float)
        cs = np.array([sent_c[w] for w in sent_words], float)
        ns = np.array([sent_n[w] for w in sent_words], float)
        assert (na > 0).all() and (ns > 0).all()
        rng = np.random.default_rng(SEED)
        idx = rng.integers(0, len(sent_words), size=(N_RES, len(sent_words)))
        diff = cs[idx].sum(1) / ns[idx].sum(1) - ca[idx].sum(1) / na[idx].sum(1)
        ea, es = 1 - ca / na, 1 - cs / ns
        rho = spearmanr(ea, es).statistic
        rhos = np.array([spearmanr(ea[i], es[i]).statistic for i in idx])
        nan = int(np.isnan(rhos).sum())
        rhos = rhos[~np.isnan(rhos)]
        q3[m] = {
            "alone": {"correct": int(ca.sum()), "n": int(na.sum()), "accuracy": round(float(ca.sum() / na.sum()), 4)},
            "in_sentences": {"correct": int(cs.sum()), "n": int(ns.sum()), "accuracy": round(float(cs.sum() / ns.sum()), 4)},
            "difference": round(float(cs.sum() / ns.sum() - ca.sum() / na.sum()), 4),
            "difference_ci95_words": [round(float(np.percentile(diff, 2.5)), 4), round(float(np.percentile(diff, 97.5)), 4)],
            "words_error_rate_1_alone": int((ea == 1).sum()),
            "spearman": round(float(rho), 4),
            "spearman_ci95_words": [round(float(np.percentile(rhos, 2.5)), 4), round(float(np.percentile(rhos, 97.5)), 4)],
            "spearman_resamples_undefined": nan,
            "per_word": {w: [int(alone_c[w]), int(alone_n[w]), int(sent_c[w]), int(sent_n[w])] for w in sent_words},
        }
    results["q3"] = q3
    results["digit_tokens_changed"] = digit_changes

    # Q4
    q4 = {}
    for run in SENTENCE_RUNS:
        bonus = json.loads((OUT / f"sentence_decoder_dev_results_{run}.json").read_text(encoding="utf-8"))["d1_bonus"]
        rows = read_jsonl(ROOT / "runs" / "sentences_dev" / run / "real_sentences.jsonl")
        q4[run] = {"d1_bonus": bonus, "sentences": len(rows)}
        for dec in ("d1", "free"):
            errs, n_err = [], 0
            for r in rows:
                raw = r["d1"][str(bonus)] if dec == "d1" else r["free"]
                hyp, _ = prepare(raw)
                c = classify(r["ref"].split(), hyp.split())
                for s in c["substitutions"]:
                    errs.append({"audio": r["audio"], "ref": r["ref"], "hyp": hyp, "type": "substitution",
                                 "true": s["true"], "token": s["token"], "targets": s["targets"],
                                 "matches_graph": matches(s["true"], tuple(s["targets"]), edges),
                                 "boundary_shift": s["boundary_shift"]})
                for x in c["merges"]:
                    errs.append({"audio": r["audio"], "ref": r["ref"], "hyp": hyp, "type": "merge",
                                 "true": " ".join(x["ref"]), "token": x["token"]})
                for x in c["splits"]:
                    errs.append({"audio": r["audio"], "ref": r["ref"], "hyp": hyp, "type": "split",
                                 "true": x["ref"], "token": " ".join(x["tokens"])})
                for x in c["deletions"]:
                    errs.append({"audio": r["audio"], "ref": r["ref"], "hyp": hyp, "type": "deletion", "true": x["ref"]})
                for x in c["insertions"]:
                    errs.append({"audio": r["audio"], "ref": r["ref"], "hyp": hyp, "type": "insertion", "token": x["token"]})
                n_err += (len(c["substitutions"]) + len(c["deletions"]) + len(c["insertions"])
                          + 2 * len(c["merges"]) + 2 * len(c["splits"]))
            q4[run][dec] = {"word_errors": n_err, "errors": errs,
                            "substitutions_matching_graph": sum(1 for e in errs if e.get("matches_graph")),
                            "substitutions": sum(1 for e in errs if e["type"] == "substitution")}
    results["q4"] = q4
    results["seconds"] = round(time.time() - t0, 1)
    RESULTS.write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    p = q1["pooled"]
    print(f"Q1 pooled: {p.get('matching')}/{p.get('projectable')} = {p.get('share')} CI {p.get('ci95_texts')} "
          f"chance {p.get('permutation', {}).get('chance_mean')} p {p.get('permutation', {}).get('p_one_sided')}")
    for m in MODELS:
        print(m, {k: q2[m][k] for k in ("wer", "correct", "substituted", "deleted", "merges", "splits", "inserted",
                                        "boundary_shifts")}, q2[m]["boundary_permutation"])
        print("   Q3", {k: q3[m][k] for k in ("alone", "in_sentences", "difference", "difference_ci95_words",
                                             "spearman", "spearman_ci95_words")})
    print("Q4", {r: (q4[r]["d1"]["word_errors"], q4[r]["free"]["word_errors"]) for r in q4})
    print(f"wrote {RESULTS.name} and {ALIGNMENTS.name} in {results['seconds']} s")


if __name__ == "__main__":
    main()
