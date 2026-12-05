"""Nutq recognition server: the phone app sends one recorded word, this returns
the closest of the 185 vocabulary words.

Runs the thesis pipeline on this PC, unchanged:

  1. pdsr.data.prepare.process_audio - 16 kHz mono and the training silence trim
  2. whisper-medium + the LoRA seed 1337 adapter, merged, fp16, beam width 5
     (as analysis/contribution1/export_beams.py, but one search: see N_BEAMS)
  3. the Contribution 1 re-ranker at the pre-registered gamma = 1.0, which
     always lands on one of the 185 words

One step is added for live audio: the take is peak-normalised to -1 dBFS,
because phone takes arrive at whatever level the mic gave while the training
clips peak near 0 dBFS (median -0.1). Audio is never kept: the upload goes to a
temporary file that is deleted straight after decoding.

Sentence mode (the Sentences screen) runs a second model, the sentence model of
EXTENSION_PLAN.md Phase 16, set in analysis/sentences/app_sentence_config.json: D1 for any
sentence of the 185 words, and closed-phrase scoring over the 60 recorded phrases for the
phrase mode. The word screen keeps the word model above.

Usage, from the repo root:
  .venv\\Scripts\\python.exe nutq_server\\server.py [--run whisper_medium_lora_1337]
      [--sentence-run <run>] [--port 8765]

Endpoints:
  GET  /health      {"ok": true, "run": ..., "device": ..., "vocab": 185,
                     "sentences": "D1" | "D2" | null, "sentence_run": ..., "phrases": 60}
  POST /transcribe  body = WAV bytes ->
                    {"kind": "strong" | "unsure" | "didntCatch", "word": ...,
                     "alternatives": [...], "heard": ..., "logprob": ..., "ms": ...}
  POST /sentence    body = WAV bytes, optional headers X-Nutq-Session and X-Nutq-Item (an ID of
                    analysis/sentences/live_sentences.json) and X-Nutq-Retake: 1 ->
                    {"kind": "sentence" | "didntCatch", "design", "text", "words", "free",
                     "outputs": {"D1", "D2"}, "reference", "ms", ...}
                    With a session header, each take adds one text line (no audio) to
                    runs/live_sentences/<session>.jsonl.
  POST /phrase      body = WAV bytes ->
                    {"kind": "phrase" | "didntCatch", "text", "alternatives": [3 phrases],
                     "ms", ...}
"""

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import re
import socket
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis" / "contribution1"))
sys.path.insert(0, str(ROOT / "analysis" / "sentences"))

import reranker as rr

from pdsr.utils.logging import get_logger

logger = get_logger("nutq_server")

DEFAULT_RUN = "whisper_medium_lora_1337"  # best adapted run: WER 19.1% on test
GAMMA = 1.0  # pre-registered re-ranker graph weight (test log P12)
# Beam width as in export_beams.py. That script also asked for 5 returned
# sequences, but Whisper's generate() answers num_return_sequences by running
# the same search 5 times: every exported dev list holds 5 identical copies.
# One search gives the same text on all 80 dev clips (scores within 0.005,
# fp16 batch rounding) and the same re-ranker pick, in about a third the time.
N_BEAMS = 5
# First-beam length-normalised log-probability at or above which a result is
# shown as a strong match. Tuned on DEV ONLY (beams_dev.jsonl, LoRA 1337):
# 70 of 80 clips pass and 65 of those are right; of the 10 sent to "unsure",
# 6 are right, so the confirmation step lands where errors concentrate.
STRONG_LOGPROB = -0.1
# A take whose loudest 30 ms frame is below this is treated as silence. The
# quietest training or dev clip peaks at -20.2 dBFS on the same measure.
SILENCE_DBFS = -45.0
TARGET_PEAK = 10 ** (-1 / 20)  # -1 dBFS
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # ~5 min of 16 kHz mono WAV
SR = 16_000
# Sentence mode: the sentence model and its decoder (EXTENSION_PLAN.md Phase 16; the Phase 10
# record stays in sentence_config.json), the 60 phrases of the phrase mode, the fixed live list
# and the text-only live log.
SENTENCE_CONFIG = ROOT / "analysis" / "sentences" / "app_sentence_config.json"
PHRASES = ROOT / "analysis" / "sentences" / "recording_sentences.json"
N_PHRASE_ALTERNATIVES = 3
SENTENCE_REPORTS = ROOT / "reports" / "sentences"
LIVE_SENTENCES = ROOT / "analysis" / "sentences" / "live_sentences.json"
LIVE_LOG_DIR = ROOT / "runs" / "live_sentences"
SESSION_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")  # becomes a file name


def load_sentence_config(path: Path = SENTENCE_CONFIG) -> tuple[dict | None, str | None]:
    """(frozen sentence decoder settings, sha1 of the file), or (None, None) before the freeze."""
    if not path.exists():
        return None, None
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha1(raw).hexdigest()


def load_phrases(path: Path = PHRASES) -> list[str]:
    """The 60 recorded phrases, in list order (the order breaks a tie)."""
    return [s["text"] for s in json.loads(path.read_text(encoding="utf-8"))["sentences"]]


def rank_phrases(
    scores, phrases: list[str], k: int = N_PHRASE_ALTERNATIVES
) -> tuple[str, list[str]]:
    """The best phrase and the next k, highest score first; ties keep list order."""
    order = sorted(range(len(phrases)), key=lambda i: -float(scores[i]))
    return phrases[order[0]], [phrases[i] for i in order[1 : k + 1]]


def d1_bonus_for(run: str) -> float:
    """A sentence run's own D1 bonus, chosen on its 200 development sequences."""
    path = SENTENCE_REPORTS / f"sentence_decoder_dev_results_{run}.json"
    if not path.exists():
        raise SystemExit(f"{path} not found: {run} has no development sequences, so no D1 bonus")
    return float(json.loads(path.read_text(encoding="utf-8"))["d1_bonus"])


def live_items(path: Path = LIVE_SENTENCES) -> dict[str, str]:
    """Sentence and practice IDs of the fixed live list, to their reference text."""
    d = json.loads(path.read_text(encoding="utf-8"))
    return {r["id"]: r["text"] for r in d["sentences"] + d["practice"]}


def append_live_log(log_dir: Path, session: str, record: dict) -> Path:
    """One JSON line per take; text only, never audio."""
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / f"{session}.jsonl"
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    return path


def loudest_frame_dbfs(samples: np.ndarray, frame: int = 480) -> float:
    """RMS level of the loudest 30 ms frame, in dBFS (-inf-safe)."""
    if samples.size == 0:
        return -120.0
    n = max(1, len(samples) // frame)
    padded = np.zeros(n * frame, dtype=np.float32)
    padded[: min(len(samples), n * frame)] = samples[: n * frame]
    rms = np.sqrt((padded.reshape(n, frame) ** 2).mean(axis=1))
    return float(20 * np.log10(rms.max() + 1e-9))


def peak_normalise(samples: np.ndarray) -> np.ndarray:
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    if peak <= 0:
        return samples
    return (samples * (TARGET_PEAK / peak)).astype(np.float32)


def rank_vocab(beams: list[dict], gamma: float = GAMMA) -> list[tuple[str, float]]:
    """Every vocabulary word with its re-ranker score, best first.

    Same score as reranker.rerank (which returns only the winner); ties keep
    vocabulary order, so the first entry always equals rerank()'s pick.
    """
    hyps = [rr.norm(b["text"]) for b in beams]
    raw = [b["score"] for b in beams]
    mx = max(raw)
    exp = [math.exp(s - mx) for s in raw]
    probs = [e / sum(exp) for e in exp]
    scored = []
    for v in rr.VOCAB:
        s = 0.0
        for h, p in zip(hyps, probs, strict=True):
            if h:
                s += p * rr._sim(h, v) * (1.0 + gamma * rr._graph_boost(v, h))
        scored.append((v, s))
    return sorted(scored, key=lambda t: -t[1])


def decide(beams: list[dict]) -> dict:
    """Map Whisper's beams to the app's three outcomes."""
    heard = rr.norm(beams[0]["text"]) if beams else ""
    logprob = beams[0]["score"] if beams else None
    base = {"heard": heard, "logprob": logprob}
    # Nothing near any of the 185 words (the re-ranker's own 0.65 phoneme
    # distance cutoff): better to offer the word board than a wild guess.
    if not any(rr._nearest_vocab(rr.norm(b["text"])) for b in beams if rr.norm(b["text"])):
        return {**base, "kind": "didntCatch", "word": None, "alternatives": []}
    ranked = rank_vocab(beams)
    word = ranked[0][0]
    if heard == word and logprob >= STRONG_LOGPROB:
        return {**base, "kind": "strong", "word": word, "alternatives": []}
    return {
        **base,
        "kind": "unsure",
        "word": word,
        "alternatives": [w for w, _ in ranked[1:4]],
    }


class Recogniser:
    """The merged Whisper model plus the per-request pipeline."""

    def __init__(self, run_name: str, sentence_run: str | None = None):
        import torch
        import transformers

        transformers.logging.set_verbosity_error()  # keep the console to one line per word

        self.run = run_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._torch = torch
        self._lock = threading.Lock()  # one GPU, one decode at a time
        self.model, self.processor = self._load(run_name)
        self.sentence_config, self.sentence_config_sha1 = load_sentence_config()
        self.sentence_run = None
        self.phrases: list[str] = []
        if self.sentence_config:
            self.sentence_run = sentence_run or self.sentence_config["run"]
            # A run's own development bonus: the frozen one for the configured run.
            self.d1_bonus = (
                float(self.sentence_config["d1_bonus"])
                if self.sentence_run == self.sentence_config["run"]
                else d1_bonus_for(self.sentence_run)
            )
            if self.sentence_run == run_name:
                self.sentence_model, self.sentence_processor = self.model, self.processor
            else:
                self.sentence_model, self.sentence_processor = self._load(self.sentence_run)
            self.phrases = load_phrases()
        # Untimed warm-up through the whole path: librosa compiles its trim
        # code on first use (~8 s), which would otherwise land on the first word.
        self.transcribe_wav(_tone_wav())
        if self.sentence_config:
            self.sentence_wav(_tone_wav())
            self.phrase_wav(_tone_wav())

    def _load(self, run_name: str):
        """One run's merged Whisper model (fp16 on the GPU) and its processor."""
        from pdsr.evaluate import _load_model_for_eval, _load_run_config
        from pdsr.utils.seeding import set_all_seeds

        run_dir = ROOT / "runs" / run_name
        if not run_dir.exists():
            raise SystemExit(f"{run_dir} not found")
        cfg, _ = _load_run_config(run_dir)
        set_all_seeds(cfg.seed)
        model, processor, family = _load_model_for_eval(cfg, run_dir)
        if family != "whisper":
            raise SystemExit(f"{run_name} is not a Whisper run")
        model = model.to(self.device).eval()
        if self.device == "cuda":
            model = model.half()  # as export_beams.py, so scores match the dev calibration
        return model, processor

    @property
    def sentence_design(self) -> str | None:
        return self.sentence_config["design"] if self.sentence_config else None

    def beams(self, waveform: np.ndarray, model=None, processor=None) -> list[dict]:
        model = model or self.model
        processor = processor or self.processor
        inputs = processor.feature_extractor(
            [waveform], sampling_rate=SR, return_tensors="pt"
        ).input_features.to(device=self.device, dtype=model.dtype)
        with self._lock, self._torch.no_grad():
            out = model.generate(
                inputs,
                num_beams=N_BEAMS,
                do_sample=False,
                max_new_tokens=64,
                output_scores=True,
                return_dict_in_generate=True,
            )
        texts = processor.batch_decode(out.sequences, skip_special_tokens=True)
        scores = out.sequences_scores.tolist()
        return [
            {"text": t.strip(), "score": round(s, 4)} for t, s in zip(texts, scores, strict=True)
        ]

    @staticmethod
    def _prepare(wav: bytes) -> tuple[np.ndarray, float]:
        """The corpus preparation of an upload, and its loudest-frame level."""
        from pdsr.data.prepare import process_audio

        fd, tmp = tempfile.mkstemp(suffix=".wav")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(wav)
            samples = process_audio(Path(tmp)).samples
        finally:
            os.unlink(tmp)
        return samples, loudest_frame_dbfs(samples)

    def sentence_answer(self, wav: bytes):
        """The frozen design's sentence for one take, and a function that completes the log record.

        The phone gets the answer as soon as the frozen design has decoded the take; free
        decoding and the other design (logged on every take, IMPROVEMENT_PLAN.md Phase 10) run
        after the reply. Returns (answer, rest); ``rest()`` returns the free text, both designs'
        outputs and timings.
        """
        import reranker as vocab
        import sentence_decoder as sd

        cfg = self.sentence_config
        if not cfg:
            raise RuntimeError("sentence mode is not frozen yet")
        samples, level = self._prepare(wav)
        design = cfg["design"]
        answer = {"level_dbfs": round(level, 1), "design": design}
        if level < SILENCE_DBFS:
            answer.update(kind="didntCatch", text="", words=[])
            return answer, lambda: {"free": "", "outputs": {}, "ms_parts": {}}
        y = peak_normalise(samples)
        words = list(vocab.VOCAB)

        model, processor = self.sentence_model, self.sentence_processor

        def run(which):
            t = time.perf_counter()
            with self._lock:
                if which == "D1":
                    feats = sd.features(processor, y)
                    out, _ = sd.d1_decode(model, processor, feats, words, bonus=self.d1_bonus)
                else:
                    out = sd.d2_decode(model, processor, y, words)
            return " ".join(out), round((time.perf_counter() - t) * 1000)

        text, ms_design = run(design)
        answer.update(kind="sentence", text=text, words=text.split())

        def rest():
            other = "D2" if design == "D1" else "D1"
            t = time.perf_counter()
            free = self.beams(y, model, processor)[0]["text"]
            ms_free = round((time.perf_counter() - t) * 1000)
            other_text, ms_other = run(other)
            return {
                "free": free,
                "outputs": {design: text, other: other_text},
                "ms_parts": {design: ms_design, other: ms_other, "free": ms_free},
            }

        return answer, rest

    def phrase_wav(self, wav: bytes) -> dict:
        """Phrase mode: the closest of the 60 phrases by closed-phrase scoring, and 3 more."""
        import sentence_decoder as sd
        import vocab_scoring as vs

        if not self.sentence_config:
            raise RuntimeError("sentence mode is not set up")
        samples, level = self._prepare(wav)
        answer = {"level_dbfs": round(level, 1)}
        if level < SILENCE_DBFS:
            return {**answer, "kind": "didntCatch", "text": "", "alternatives": []}
        y = peak_normalise(samples)
        with self._lock:
            feats = sd.features(self.sentence_processor, y)
            sums, _ = vs.score_vocab(
                self.sentence_model, self.sentence_processor, feats, self.phrases
            )
        best, alternatives = rank_phrases(sums, self.phrases)
        return {**answer, "kind": "phrase", "text": best, "alternatives": alternatives}

    def sentence_wav(self, wav: bytes) -> dict:
        """Answer and log record together (used for the warm-up and by scripts)."""
        answer, rest = self.sentence_answer(wav)
        return {**answer, **rest()}

    def transcribe_wav(self, wav: bytes) -> dict:
        samples, level = self._prepare(wav)
        if level < SILENCE_DBFS:
            return {
                "kind": "didntCatch",
                "word": None,
                "alternatives": [],
                "heard": "",
                "logprob": None,
                "level_dbfs": round(level, 1),
            }
        result = decide(self.beams(peak_normalise(samples)))
        return {**result, "level_dbfs": round(level, 1)}


def _tone_wav(seconds: float = 1.0) -> bytes:
    """A 220 Hz tone at -20 dBFS as WAV bytes (loud enough to pass the gate)."""
    import io

    import soundfile as sf

    t = np.arange(int(SR * seconds)) / SR
    buf = io.BytesIO()
    sf.write(buf, (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), SR, format="WAV")
    return buf.getvalue()


def make_handler(engine, log_dir: Path = LIVE_LOG_DIR):
    """Request handler bound to [engine] (anything with run, device, sentence_design,
    transcribe_wav(bytes) -> dict and sentence_wav(bytes) -> dict, so tests can pass a fake)."""
    items = live_items()

    class Handler(BaseHTTPRequestHandler):
        def _json(self, status: int, payload: dict) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self._json(
                    200,
                    {
                        "ok": True,
                        "run": engine.run,
                        "device": engine.device,
                        "vocab": len(rr.VOCAB),
                        "sentences": engine.sentence_design,
                        "sentence_run": getattr(engine, "sentence_run", None),
                        "phrases": len(getattr(engine, "phrases", [])),
                    },
                )
            else:
                self._json(404, {"error": "not found"})

        def _read_wav(self) -> bytes | None:
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0 or length > MAX_UPLOAD_BYTES:
                self._json(400, {"error": "send one WAV file as the request body"})
                return None
            return self.rfile.read(length)

        def do_POST(self):
            if self.path == "/sentence":
                self._sentence()
                return
            if self.path == "/phrase":
                self._phrase()
                return
            if self.path != "/transcribe":
                self._json(404, {"error": "not found"})
                return
            wav = self._read_wav()
            if wav is None:
                return
            start = time.perf_counter()
            try:
                result = engine.transcribe_wav(wav)
            except Exception as e:  # bad upload or decode failure: tell the phone
                logger.exception("transcribe failed")
                self._json(500, {"error": f"{type(e).__name__}: {e}"})
                return
            result["ms"] = round((time.perf_counter() - start) * 1000)
            logger.info(
                "heard %r (logprob %s) -> %s %r %s in %d ms",
                result.get("heard"),
                result.get("logprob"),
                result["kind"],
                result.get("word"),
                result.get("alternatives") or "",
                result["ms"],
            )
            self._json(200, result)

        def _phrase(self):
            if not engine.sentence_design:
                self._json(503, {"error": "sentence mode is not set up"})
                return
            wav = self._read_wav()
            if wav is None:
                return
            start = time.perf_counter()
            try:
                result = engine.phrase_wav(wav)
            except Exception as e:
                logger.exception("phrase failed")
                self._json(500, {"error": f"{type(e).__name__}: {e}"})
                return
            result["ms"] = round((time.perf_counter() - start) * 1000)
            logger.info(
                "phrase -> %s %r %s in %d ms",
                result["kind"],
                result.get("text"),
                result.get("alternatives") or "",
                result["ms"],
            )
            self._json(200, result)

        def _sentence(self):
            if not engine.sentence_design:
                self._json(503, {"error": "sentence mode is not frozen yet"})
                return
            session = self.headers.get("X-Nutq-Session")
            item = self.headers.get("X-Nutq-Item")
            if session is not None and not SESSION_ID.match(session):
                self._json(400, {"error": "bad session name"})
                return
            if item is not None and item not in items:
                self._json(400, {"error": f"unknown sentence ID {item!r}"})
                return
            wav = self._read_wav()
            if wav is None:
                return
            start = time.perf_counter()
            try:
                answer, rest = engine.sentence_answer(wav)
            except Exception as e:
                logger.exception("sentence failed")
                self._json(500, {"error": f"{type(e).__name__}: {e}"})
                return
            answer["ms"] = round((time.perf_counter() - start) * 1000)
            answer["reference"] = items.get(item) if item else None
            self._json(200, answer)  # the phone shows this now; the rest is for the log
            record = dict(answer)
            # Free decoding and the other design are only for a logged test session; in plain
            # sentence mode they would only keep the GPU busy before the next sentence.
            if session:
                try:
                    record.update(rest())
                except Exception:
                    logger.exception("free decoding or the other design failed after the reply")
                    record.update(free=None, outputs=None, ms_parts=None, error="after reply")
                append_live_log(
                    log_dir,
                    session,
                    {
                        "time": dt.datetime.now().isoformat(timespec="seconds"),
                        "session": session,
                        "item": item,
                        "mode": "practice" if item and item.startswith("P") else "test",
                        "reference": answer["reference"],
                        "retake": self.headers.get("X-Nutq-Retake") == "1",
                        "run": engine.run,
                        "config_sha1": getattr(engine, "sentence_config_sha1", None),
                        **{
                            k: record.get(k)
                            for k in (
                                "kind",
                                "design",
                                "text",
                                "free",
                                "outputs",
                                "level_dbfs",
                                "ms",
                                "ms_parts",
                            )
                        },
                    },
                )
            logger.info(
                "sentence %s: %r -> %r (free %r) answered in %d ms",
                item,
                answer["reference"],
                answer.get("text"),
                record.get("free"),
                answer["ms"],
            )

        def log_message(self, format, *args):  # one line per word is logged above
            pass

    return Handler


def lan_addresses() -> tuple[str | None, list[str]]:
    """(the address the PC uses for its default route, every other IPv4 one).

    Virtual adapters (VirtualBox, WSL, VPNs) add addresses the phone cannot
    reach, so the default-route one is the one to type into the app.
    """
    primary = None
    try:
        # UDP connect sends nothing; it only picks the outgoing interface.
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            primary = s.getsockname()[0]
    except OSError:
        pass
    others = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            others.add(info[4][0])
    except OSError:
        pass
    others.discard(primary)
    return primary, sorted(a for a in others if not a.startswith("127."))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", default=DEFAULT_RUN, help="run directory name under runs/")
    parser.add_argument(
        "--sentence-run",
        default=None,
        help="sentence model run under runs/ (default: the one in app_sentence_config.json)",
    )
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    import sentence_decoder

    # Windows throttles background processes; a throttled CPU thread slows every GPU step.
    logger.info("power throttling off: %s", sentence_decoder.prefer_speed())
    logger.info("loading %s ...", args.run)
    engine = Recogniser(args.run, sentence_run=args.sentence_run)
    server = ThreadingHTTPServer(("0.0.0.0", args.port), make_handler(engine))
    logger.info("ready on %s (%s)", args.run, engine.device)
    if engine.sentence_run:
        logger.info(
            "sentences: %s on %s (bonus %s); phrases: %d",
            engine.sentence_design,
            engine.sentence_run,
            engine.d1_bonus,
            len(engine.phrases),
        )
    primary, others = lan_addresses()
    if primary:
        logger.info("in the app: Settings > Recognition > %s:%d", primary, args.port)
    if others:
        logger.info(
            "if the phone cannot connect, try: %s",
            ", ".join(f"{ip}:{args.port}" for ip in others),
        )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
