"""Same-output check of the server's sentence mode, on development data only.

Sends the 28 real development sentences through a running server (POST /sentence and
POST /phrase) and compares the answers with the saved development results of the configured
sentence run: D1 from the real sentence check (runs/sentences_dev/<run>/real_sentences.jsonl,
at the run's own bonus) and V1 closed-phrase scoring (reports/sentences/closed_phrase_dev.json).
Also records the time per take. Writes reports/sentences/app_sentence_check.json. Test
recordings are never sent.

Usage: start the server, then
  .venv\\Scripts\\python.exe nutq_server\\check_dev_sentences.py [--base http://127.0.0.1:8765]
"""

import argparse
import json
import statistics
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pdsr.metrics.wer_cer import normalize_text
from pdsr.utils.io import read_jsonl

DEV = ROOT / "data" / "processed_sentence_model" / "dev_sentences"
DEV_AUDIO = (ROOT / "data" / "processed_sentences" / "dev").resolve()
REPORTS = ROOT / "reports" / "sentences"
CONFIG = ROOT / "analysis" / "sentences" / "app_sentence_config.json"
PHRASE_RUN = "whisper_medium_lora_sentences_random_1337"  # the run of closed_phrase_dev.json


def post(base: str, path: str, wav: bytes) -> dict:
    req = urllib.request.Request(
        f"{base}{path}", data=wav, method="POST", headers={"Content-Type": "audio/wav"}
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.load(resp)


def same(a: str | None, b: str | None) -> bool:
    return normalize_text(a or "") == normalize_text(b or "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8765")
    args = ap.parse_args()
    with urllib.request.urlopen(f"{args.base}/health", timeout=10) as resp:
        health = json.load(resp)
    run = health["sentence_run"]
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    bonus = str(cfg["d1_bonus"]) if run == cfg["run"] else None
    saved_path = ROOT / "runs" / "sentences_dev" / run / "real_sentences.jsonl"
    saved = {r["audio"]: r for r in read_jsonl(saved_path)}
    phrase_rows = json.loads((REPORTS / "closed_phrase_dev.json").read_text(encoding="utf-8"))
    phrases_dev = {r["audio"]: r["V1"] for r in phrase_rows["rows"]} if run == PHRASE_RUN else {}
    rows = []
    for m in read_jsonl(DEV / "manifest.jsonl"):
        path = (DEV / m["audio_path"]).resolve()
        if not path.is_relative_to(DEV_AUDIO):
            raise SystemExit(f"refusing a recording outside the development partition: {path}")
        wav = path.read_bytes()
        s = post(args.base, "/sentence", wav)
        p = post(args.base, "/phrase", wav)
        stem = path.stem
        rows.append(
            {
                "audio": stem,
                "ref": m["text"],
                "d1": s["text"],
                "d1_saved": saved[stem]["d1"][bonus] if bonus else None,
                "phrase": p["text"],
                "alternatives": p["alternatives"],
                "phrase_saved": phrases_dev.get(stem),
                "ms_sentence": s["ms"],
                "ms_phrase": p["ms"],
            }
        )
        print(
            f"{len(rows):2d} {m['text']!r}: D1 {s['text']!r} ({s['ms']} ms), "
            f"phrase {p['text']!r} ({p['ms']} ms)",
            flush=True,
        )

    def timing(key: str) -> dict:
        return {"median": statistics.median(r[key] for r in rows), "max": max(r[key] for r in rows)}

    out = {
        "run": run,
        "design": health["sentences"],
        "n": len(rows),
        "d1_same_as_saved": sum(same(r["d1"], r["d1_saved"]) for r in rows) if bonus else None,
        "d1_fully_right": sum(same(r["d1"], r["ref"]) for r in rows),
        "phrase_same_as_saved": (
            sum(same(r["phrase"], r["phrase_saved"]) for r in rows) if phrases_dev else None
        ),
        "phrase_fully_right": sum(same(r["phrase"], r["ref"]) for r in rows),
        "ms_sentence": timing("ms_sentence"),
        "ms_phrase": timing("ms_phrase"),
        "rows": rows,
    }
    (REPORTS / "app_sentence_check.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
