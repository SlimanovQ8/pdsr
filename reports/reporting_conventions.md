# Reporting Conventions (standing rules for all phases and reports)

These rules apply to every deliverable in this project from 2026-07-25 onward.

1. **No em dashes and no en dashes.** Use hyphens, colons, commas, or restructure
   the sentence. This applies to docx reports, figures (titles, captions, labels),
   markdown files, code comments, and chat summaries.
2. **Every contribution phase produces TWO reports: English and Arabic.** The
   Arabic report keeps technical terms in English (WER, phoneme, beam search, ...)
   and uses RTL paragraph direction. Both reports carry the same content.
3. **Every phase produces figures** where the data allows it: validated palette
   (categorical blue #2a78d6 / orange #eb6834; single-hue sequential ramp for
   magnitude), 300 dpi PNG saved under the phase's figures/ folder, embedded into
   both reports with captions, and visually inspected before delivery.
4. **Offensive ASR outputs are masked** in all presentation documents (d*ck, g*y,
   ...). Raw JSONL artifacts are never modified: presentation is masked, the
   scientific record is intact, and reports state this.
5. **Every displayed number is computed from artifacts** (metrics.json,
   predictions.jsonl, taxonomy files) at build time, never hand-typed.
6. **Experiment run reports**: every completed training run gets a full docx
   report in reports/ (results vs baselines and sibling seeds, dev trajectory,
   worst predictions, provenance).
7. **Leakage discipline**: tunable decisions are fixed on dev and recorded in the
   relevant plan file before any frozen-test contact; the test split is measured
   once per final system.
