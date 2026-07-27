# -*- coding: utf-8 -*-
"""Embed the four confusion-graph figures into a visual docx report."""

from pathlib import Path

from docx import Document
from docx.shared import Inches, Pt

ROOT = Path(r"c:\Users\sms_7\Desktop\pdsr")
FDIR = ROOT / "reports" / "contribution1" / "figures"
OUT = ROOT / "reports" / "contribution1" / "confusion_graph_visual_report.docx"

doc = Document()
doc.styles["Normal"].font.name = "Calibri"
doc.styles["Normal"].font.size = Pt(10.5)

doc.add_heading("The Speaker Confusion Graph — Visual Report", level=0)
doc.add_paragraph(
    "PDSR project, Contribution 1 (Phase A+B). The figures below visualize the "
    "speaker-specific phonetic confusion graph built from 1,190 misrecognitions across "
    "1,344 train+dev predictions by two zero-shot ASR systems (Whisper-medium, "
    "wav2vec2-large-960h). The frozen test set contributed nothing to these figures. "
    "Sources: reports/contribution1/confusion_pairs.jsonl and confusion_graph.json; "
    "figures regenerable via the analysis scripts."
)

sections = [
    (
        "Figure 1 — The confusion network (30 strongest edges)",
        "fig1_confusion_network.png",
        "Each arrow points from the word Sulaiman said to what the ASR heard, grouped into "
        "connected clusters. Blue edges are confirmed independently by BOTH models — the "
        "strongest evidence that the confusion belongs to the speech, not to either model. "
        "Reading examples: the with/watch/what/wait cluster shows final-consonant "
        "information being lost; high→how/who and hard→hot/side show vowel-height and "
        "coda changes; no↔low↔now↔new form a chain of nasal/vowel neighbors. This figure "
        "IS the 'speaker profile' — a clinician can read articulation patterns straight "
        "off it.",
    ),
    (
        "Figure 2 — Confusion heatmap (12 most-confused words)",
        "fig2_confusion_heatmap.png",
        "Rows are the words most often misheard; columns are what they turn into; darker "
        "cells = stronger confusion. The near-block-diagonal structure shows each word has "
        "a small, stable set of confusion targets rather than random scatter — precisely "
        "the property a re-ranker can exploit: if the ASR proposes 'wait', the graph says "
        "the speaker likely said 'with' or 'watch'.",
    ),
    (
        "Figure 3 — Errors are phonetically systematic",
        "fig3_distance_distribution.png",
        "For every error, the phoneme-level distance between what was heard and the truth. "
        "Both models' distributions mass well below 1.0 (random-word distance), with 40 % "
        "of errors at distance ≤ 0.5. Two architecturally unrelated systems produce nearly "
        "identical distance profiles (medians 0.57 / 0.56) — converging evidence that the "
        "errors encode the speaker's acoustics.",
    ),
    (
        "Figure 4 — Degradation is broad, not confined to one sound class",
        "fig4_articulatory_classes.png",
        "Zero-shot errors per vocabulary word, grouped by the articulatory class of the "
        "word's first sound. Rates are remarkably uniform (6.0–7.2 errors/word) — the "
        "speaker's intelligibility challenge for ASR is distributed across manners of "
        "articulation rather than concentrated in, say, fricatives alone. This motivates "
        "Contribution 2's finer-grained acoustic analysis (formants, duration, energy) "
        "over coarse class labels.",
    ),
]

for title, fname, caption in sections:
    doc.add_heading(title, level=1)
    doc.add_picture(str(FDIR / fname), width=Inches(6.4))
    para = doc.add_paragraph(caption)
    para.runs[0].font.size = Pt(9.5)

doc.add_heading("Files", level=1)
doc.add_paragraph(
    "PNG figures (300 dpi, thesis-ready): reports/contribution1/figures/. Raw data: "
    "confusion_pairs.jsonl (1,190 pairs with phoneme distances), confusion_graph.json "
    "(2,156 weighted edges over 183 words). Plan and status: reports/contribution1_plan.md."
)

doc.save(OUT)
print(f"saved {OUT} ({OUT.stat().st_size // 1024} KB)")
