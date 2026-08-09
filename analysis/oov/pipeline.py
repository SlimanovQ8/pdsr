"""OOV extension: the composed Free branch and Auto Mode.

Free branch = Path 1 validator + Path 2 extended projection, in two
pre-registered composition policies (plan section 2, decision 8):

  project-all : every clip routed to the Free branch goes through the
                extended projection (the literal Path 2 description).
  flag-only   : the raw best beam is kept when the validator passes it;
                only flagged (non-word) outputs are projected.

Auto Mode reuses the frozen Stage 3 gate (threshold 0.18, not re-tuned):
signal >= threshold routes to Vocabulary Mode, else to this Free branch.

Flag-not-drop: the validator flag always travels with the output; under the
default fallback policy a flagged non-word is replaced by its best real-word
neighbour, which the extended projection provides for free (plan decision 9).
"""

import sys
from pathlib import Path

ROOT = Path(r"c:\Users\sms_7\Desktop\pdsr")
sys.path.insert(0, str(ROOT / "analysis" / "contribution1"))
sys.path.insert(0, str(ROOT / "analysis" / "followup"))
sys.path.insert(0, str(Path(__file__).parent))

import stage3_gate as sg
import two_mode as tm
import validator as vd
from open_vocab import OpenVocab

POLICIES = ("project-all", "flag-only")


def extended_free(
    beams: list[dict],
    ov: OpenVocab,
    policy: str = "project-all",
    exclude: str | None = None,
) -> dict:
    """The new Free branch: validator + extended projection."""
    if policy not in POLICIES:
        raise ValueError(f"unknown policy {policy!r}")
    raw = tm.free_mode(beams)
    check = vd.validate(raw, ov.lex)
    flagged = not check["valid"]
    if policy == "flag-only" and not flagged:
        return {"word": raw, "raw": raw, "flagged": False, "projected": False}
    out = ov.project(beams, exclude=exclude)
    word = out["word"] if out["word"] is not None else raw
    return {
        "word": word,
        "raw": raw,
        "flagged": flagged,
        "projected": True,
        "invalid_tokens": check["invalid_tokens"],
    }


def auto_extended(
    beams: list[dict],
    ov: OpenVocab,
    policy: str = "project-all",
    exclude: str | None = None,
) -> dict:
    """Auto Mode with the extended Free branch.

    `exclude` simulates leave-word-out OOV: the word is removed from the
    gate's vocabulary and the re-ranker's vocabulary (and from every graph
    privilege inside the projection), but stays in the CMUdict lexicon.
    """
    signal = tm.best_vocab_similarity(beams, exclude=exclude)
    if signal >= sg.PREREGISTERED_THRESHOLD:
        if exclude is None:
            picked = tm.vocab_mode(beams)["word"]
        else:
            picked = tm.rerank_excluding(beams, exclude=exclude)["word"]
        return {"word": picked, "branch": "vocab", "signal": round(signal, 3)}
    out = extended_free(beams, ov, policy=policy, exclude=exclude)
    out["branch"] = "free"
    out["signal"] = round(signal, 3)
    return out
