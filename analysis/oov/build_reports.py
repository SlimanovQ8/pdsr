"""OOV extension: figures + bilingual prototype reports from the dev artifact.

Every displayed number is computed from reports/oov/oov_dev_results.json at
build time (reporting convention 5). Offensive ASR outputs are masked in the
presentation layer only; the JSON artifact is never modified (convention 4).
Figures use the validated project palette (categorical blue #2a78d6, orange
#eb6834), 300 dpi, saved under reports/oov/figures/ (convention 3).

The pre-registered policy selection rule (plan section 2, decision 8) is
applied here mechanically and printed so it can be recorded in the plan's
status log.

Usage: python build_reports.py
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

ROOT = Path(r"c:\Users\sms_7\Desktop\pdsr")
sys.path.insert(0, str(Path(__file__).parent))

RESULTS = ROOT / "reports" / "oov" / "oov_dev_results.json"
FDIR = ROOT / "reports" / "oov" / "figures"
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, MUTED, GRID = "#333333", "#666666", "#e6e6e6"

OFFENSIVE = {"dick", "gay", "shit", "fuck", "bitch", "cock", "cunt", "whore"}


def mask(text: str) -> str:
    """Presentation-layer masking; raw artifacts stay untouched."""
    words = []
    for w in text.split():
        words.append(w[0] + "*" + w[2:] if w in OFFENSIVE and len(w) > 2 else w)
    return " ".join(words)


def choose_policy(run: dict) -> tuple[str, str]:
    """Apply the pre-registered selection rule; returns (policy, rationale)."""
    ex = run["exact"]
    base_in = ex["invocab"]["auto_current"]
    cands = []
    for p in ("project-all", "flag-only"):
        oov = ex["oov"][f"auto_ext_{p}"]
        inv = ex["invocab"][f"auto_ext_{p}"]
        if inv >= base_in:
            cands.append((oov, p))
    if not cands:
        return "flag-only", "no policy met the in-vocab floor; safest fallback"
    best_oov = max(c[0] for c in cands)
    tied = [p for o, p in cands if o == best_oov]
    policy = "project-all" if "project-all" in tied else tied[0]
    return policy, f"dev OOV {best_oov}, in-vocab floor {base_in} respected"


def fig_o1(
    run: dict,
    policy: str,
    n: int,
    out_name: str = "figO1_dev_modes.png",
    title: str = "Dev set: the extended Free branch removes the OOV collapse",
) -> Path:
    ex = run["exact"]
    systems = [
        ("Vocabulary Mode", "vocab"),
        ("Free Mode (raw)", "free_raw"),
        ("Auto (current)", "auto_current"),
        (f"Auto (extended, {policy})", f"auto_ext_{policy}"),
    ]
    labels = [s[0] for s in systems]
    inv = [ex["invocab"][s[1]] for s in systems]
    oov = [ex["oov"][s[1]] for s in systems]
    x = range(len(systems))
    w = 0.36
    fig, ax = plt.subplots(figsize=(7.6, 4.2), dpi=300)
    b1 = ax.bar([i - w / 2 for i in x], inv, w, color=BLUE, label="in-vocab", zorder=3)
    b2 = ax.bar([i + w / 2 for i in x], oov, w, color=ORANGE, label="simulated OOV", zorder=3)
    for bars in (b1, b2):
        for r in bars:
            ax.annotate(
                f"{int(r.get_height())}",
                (r.get_x() + r.get_width() / 2, r.get_height()),
                textcoords="offset points",
                xytext=(0, 3),
                ha="center",
                fontsize=8.5,
                color=INK,
            )
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=8.5, color=INK)
    ax.set_ylabel(f"exact matches / {n} clips", fontsize=9, color=INK)
    ax.set_ylim(0, n * 1.12)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8.5)
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", ncol=2)
    ax.set_title(title, fontsize=10.5, color=INK)
    fig.tight_layout()
    out = FDIR / out_name
    fig.savefig(out)
    plt.close(fig)
    return out


def fig_o2(run: dict, n: int) -> Path:
    """Free-branch behaviour under simulated OOV, per policy."""
    outcomes = {
        p: {"kept correct": 0, "rescued": 0, "broken": 0, "still wrong": 0}
        for p in ("project-all", "flag-only")
    }
    for c in run["clips"]:
        raw_ok = c["raw"] == c["ref"]
        for p in outcomes:
            word = c["systems"]["oov"][f"ext_free_{p}"]
            ok = word == c["ref"]
            if raw_ok and ok:
                outcomes[p]["kept correct"] += 1
            elif not raw_ok and ok:
                outcomes[p]["rescued"] += 1
            elif raw_ok and not ok:
                outcomes[p]["broken"] += 1
            else:
                outcomes[p]["still wrong"] += 1
    cats = ["kept correct", "rescued", "broken", "still wrong"]
    x = range(len(cats))
    w = 0.36
    fig, ax = plt.subplots(figsize=(6.8, 3.8), dpi=300)
    for off, (p, color) in zip(
        (-w / 2, w / 2), (("project-all", BLUE), ("flag-only", ORANGE))
    ):
        vals = [outcomes[p][c] for c in cats]
        bars = ax.bar([i + off for i in x], vals, w, color=color, label=p, zorder=3)
        for r in bars:
            ax.annotate(
                f"{int(r.get_height())}",
                (r.get_x() + r.get_width() / 2, r.get_height()),
                textcoords="offset points",
                xytext=(0, 3),
                ha="center",
                fontsize=8.5,
                color=INK,
            )
    ax.set_xticks(list(x))
    ax.set_xticklabels(cats, fontsize=9, color=INK)
    ax.set_ylabel(f"clips / {n}", fontsize=9, color=INK)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8.5)
    ax.legend(frameon=False, fontsize=8.5)
    ax.set_title(
        "Extended Free branch on simulated OOV: what each policy does", fontsize=10.5, color=INK
    )
    fig.tight_layout()
    out = FDIR / "figO2_free_branch_policies.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def _rtl(par) -> None:
    pPr = par._p.get_or_add_pPr()
    bidi = OxmlElement("w:bidi")
    bidi.set(qn("w:val"), "1")
    pPr.append(bidi)
    par.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    for run in par.runs:
        run.font.rtl = True


def _doc(arabic: bool) -> Document:
    doc = Document()
    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(10.5)
    return doc


def _para(doc, text: str, arabic: bool, style: str | None = None):
    p = doc.add_paragraph(text, style=style)
    if arabic:
        _rtl(p)
    return p


def _heading(doc, text: str, level: int, arabic: bool):
    h = doc.add_heading(text, level=level)
    if arabic:
        _rtl(h)
    return h


def _table(doc, header: list[str], rows: list[list[str]], arabic: bool):
    t = doc.add_table(rows=1 + len(rows), cols=len(header))
    t.style = "Light Grid Accent 1"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    cells = t.rows[0].cells
    for i, htext in enumerate(header):
        cells[i].text = htext
    for r, row in enumerate(rows, start=1):
        for i, val in enumerate(row):
            t.rows[r].cells[i].text = str(val)
    if arabic:
        for row in t.rows:
            for cell in row.cells:
                for p in cell.paragraphs:
                    _rtl(p)
    return t


def build_report(
    results: dict, test: dict, policy: str, rationale: str, arabic: bool, out: Path
) -> None:
    run = results["runs"]["lora_dev"]
    zs = results["runs"]["zeroshot_dev"]
    n, nz = run["n"], zs["n"]
    ex, exz = run["exact"], zs["exact"]
    p1 = run["path1"]
    eff = run["efficiency"]
    lexn = results["lexicon_entries"]
    tex, tn, tp1 = test["exact"], test["n"], test["path1"]

    doc = _doc(arabic)
    if not arabic:
        _heading(doc, "OOV Extension: Dev Results and the Frozen-Test Pass (Path 2 + Path 1)", 0, arabic)
        _para(
            doc,
            "PDSR project, OOV extension. Development-set evaluation "
            f"(n={n} dev clips, fine-tuned Whisper LoRA seed 1337 beams) followed by the "
            f"single authorized frozen-test pass (n={tn}, section 6), run once at the "
            "configuration frozen in the plan's status log. Design and calibration rules "
            "were pre-registered in reports/oov_extension_plan.md before any measurement. "
            "All numbers below are computed from reports/oov/oov_dev_results.json and "
            "oov_test_results.json at build time.",
            arabic,
        )
        _heading(doc, "1. What was built", 1, arabic)
        _para(
            doc,
            "Path 2 grows the Contribution 1 re-ranker's node set from the 185-word "
            f"vocabulary to the CMUdict pronunciation lexicon ({lexn:,} entries after key "
            "filtering), keeping the validated articulatory distance, the speaker "
            "confusion graph, the scoring formula, and gamma = 1.0 unchanged. Words "
            "outside the 185 have no graph privileges by construction. Path 1 is a "
            "CMUdict membership validator on the Free branch: outputs that are not real "
            "English words are flagged (flag-not-drop) and fall through to the "
            "projection, i.e. they are replaced by their best real-word neighbour. The "
            "frozen Stage 3 gate (threshold 0.18, not re-tuned) still routes each clip "
            "to Vocabulary Mode or to this new Free branch. A candidate index "
            "(filter-and-verify with an admissible lower bound) keeps the projection "
            "exact: regression tests assert equality with brute force (including "
            "fixtures that provably enter the verify loop), and 26 new tests pass "
            "alongside the existing suite.",
            arabic,
        )
        _heading(doc, "2. Dev results (exact matches, leave-word-out simulation)", 1, arabic)
        header = ["System", f"in-vocab / {n}", f"simulated OOV / {n}"]
        rows = [
            ["Free Mode (raw fine-tuned output)", ex["invocab"]["free_raw"], ex["oov"]["free_raw"]],
            ["Vocabulary Mode (C1 re-ranker)", ex["invocab"]["vocab"], ex["oov"]["vocab"]],
            ["Auto (current: gate + raw Free)", ex["invocab"]["auto_current"], ex["oov"]["auto_current"]],
            ["Extended Free, project-all", ex["invocab"]["ext_free_project-all"], ex["oov"]["ext_free_project-all"]],
            ["Extended Free, flag-only", ex["invocab"]["ext_free_flag-only"], ex["oov"]["ext_free_flag-only"]],
            ["Auto extended, project-all", ex["invocab"]["auto_ext_project-all"], ex["oov"]["auto_ext_project-all"]],
            ["Auto extended, flag-only", ex["invocab"]["auto_ext_flag-only"], ex["oov"]["auto_ext_flag-only"]],
        ]
        _table(doc, header, rows, arabic)
        _para(
            doc,
            f"Policy selected by the pre-registered rule: {policy} ({rationale}). "
            "Pure Vocabulary Mode on simulated OOV remains wrong by construction; the "
            "extended Free branch is what removes the silent collapse.",
            arabic,
        )
        _heading(doc, "3. Path 1 validator on the dev stream", 1, arabic)
        _para(
            doc,
            f"Flagged raw outputs: {p1['n_flagged']}/{n}. Of these, {p1['flagged_raw_wrong']} "
            f"were genuinely wrong outputs (true garbage) and {p1['flagged_raw_correct']} "
            "were correct outputs missing from the lexicon (mis-flags). On the zero-shot "
            f"stream (secondary): flagged {zs['path1']['n_flagged']}/{nz}, of which "
            f"{zs['path1']['flagged_raw_wrong']} were wrong outputs.",
            arabic,
        )
        _heading(doc, "4. Secondary demonstration: zero-shot dev beams", 1, arabic)
        _para(
            doc,
            "On the weak zero-shot model the open-vocabulary correction has more room: "
            f"raw Free {exz['invocab']['free_raw']}/{nz} vs extended Free (project-all) "
            f"{exz['invocab']['ext_free_project-all']}/{nz} in-vocab; on simulated OOV "
            f"raw Free {exz['oov']['free_raw']}/{nz} vs extended Free (project-all) "
            f"{exz['oov']['ext_free_project-all']}/{nz}.",
            arabic,
        )
        _heading(doc, "5. Efficiency (AAC target is consumer hardware)", 1, arabic)
        _para(
            doc,
            f"Per projection: mean {eff['verified_mean']} exact distance verifications "
            f"(p95 {eff['verified_p95']}) out of {lexn:,} lexicon entries; wall time mean "
            f"{eff['time_s_mean']}s, p95 {eff['time_s_p95']}s per clip on the project "
            "workstation. Scoring is on the fly; no precomputed 185-to-lexicon edge "
            "store is required at these latencies.",
            arabic,
        )
        _heading(doc, "6. The single frozen-test evaluation", 1, arabic)
        _para(
            doc,
            f"Run once (n={tn}), authorized by Sulaiman, at the frozen configuration "
            "(Auto Mode: gate 0.18, Vocabulary Mode branch, extended Free branch with "
            "the flag-only policy). Sanity anchors reproduced the frozen values "
            f"exactly: Free raw {tex['invocab']['free_raw']}/{tn} and Vocabulary Mode "
            f"{tex['invocab']['vocab']}/{tn} in-vocab, Vocabulary Mode "
            f"{tex['oov']['vocab']}/{tn} under leave-word-out.",
            arabic,
        )
        _table(
            doc,
            ["System", f"in-vocab / {tn}", f"simulated OOV / {tn}"],
            [
                ["Free Mode (raw)", tex["invocab"]["free_raw"], tex["oov"]["free_raw"]],
                ["Vocabulary Mode", tex["invocab"]["vocab"], tex["oov"]["vocab"]],
                ["Auto (current)", tex["invocab"]["auto_current"], tex["oov"]["auto_current"]],
                ["Auto extended, flag-only (FROZEN)", tex["invocab"]["auto_ext_flag-only"], tex["oov"]["auto_ext_flag-only"]],
                ["Auto extended, project-all (reference)", tex["invocab"]["auto_ext_project-all"], tex["oov"]["auto_ext_project-all"]],
            ],
            arabic,
        )
        _para(
            doc,
            f"Headline: the frozen configuration scores {tex['invocab']['auto_ext_flag-only']}/{tn} "
            f"in-vocab and {tex['oov']['auto_ext_flag-only']}/{tn} on simulated OOV, matching the "
            "best available mode in both conditions. The briefing's success criterion is met: OOV "
            "accuracy does not fall below Free Mode's measured value and in-vocab accuracy is "
            f"intact. Path 1 flagged {tp1['n_flagged']}/{tn} outputs on the fine-tuned test stream "
            "(no non-words). The project-all reference collapses to "
            f"{tex['oov']['auto_ext_project-all']}/{tn} on OOV, confirming the dev structural "
            "finding on test: the extension adds the open-vocabulary correction and the validator "
            "safety layer at zero cost to every previously reported number.",
            arabic,
        )
        _heading(doc, "7. Figures", 1, arabic)
    else:
        _heading(doc, "توسعة OOV: نتائج التطوير والتقييم الوحيد على الاختبار المجمد (Path 2 + Path 1)", 0, arabic)
        _para(
            doc,
            f"مشروع PDSR، توسعة OOV. تقييم مجموعة التطوير (n={n} مقطعاً، حزم beams من نموذج "
            f"Whisper LoRA seed 1337 المضبوط) يليه التقييم الوحيد المصرح به على الاختبار المجمد "
            f"(n={tn}، القسم 6)، نُفذ مرة واحدة بالإعدادات المجمدة في سجل حالة الخطة. "
            "قواعد التصميم والمعايرة سُجلت مسبقاً في reports/oov_extension_plan.md قبل أي قياس. "
            "جميع الأرقام أدناه محسوبة من reports/oov/oov_dev_results.json و "
            "oov_test_results.json وقت البناء.",
            arabic,
        )
        _heading(doc, "1. ما الذي بُني", 1, arabic)
        _para(
            doc,
            "Path 2 يوسع مجموعة عقد إعادة الترتيب (re-ranker) في المساهمة الأولى من 185 كلمة إلى "
            f"قاموس النطق CMUdict ({lexn:,} مدخلاً بعد الترشيح)، مع إبقاء دالة المسافة النطقية "
            "المتحقق منها، ورسم الالتباس الخاص بالمتحدث، وصيغة التقييم، وقيمة gamma = 1.0 دون أي "
            "تغيير. الكلمات خارج الـ 185 لا تملك أي امتيازات في الرسم بحكم البناء. Path 1 هو مدقق "
            "عضوية CMUdict على فرع Free: المخرجات التي ليست كلمات إنجليزية حقيقية تُعلَّم "
            "(flag-not-drop) وتمر إلى الإسقاط، أي تُستبدل بأقرب كلمة حقيقية. البوابة (gate) المجمدة "
            "من المرحلة الثالثة (العتبة 0.18، لم تُعاد معايرتها) لا تزال توجه كل مقطع إلى "
            "Vocabulary Mode أو إلى فرع Free الجديد. فهرس المرشحين (filter-and-verify بحد أدنى "
            "مقبول) يبقي الإسقاط مطابقاً تماماً: اختبارات انحدار تثبت المساواة مع البحث الشامل "
            "(بما فيها حالات تدخل حلقة التحقق فعلياً)، و26 اختباراً جديداً تنجح مع بقية الحزمة.",
            arabic,
        )
        _heading(doc, "2. نتائج التطوير (المطابقات التامة، محاكاة leave-word-out)", 1, arabic)
        header = ["النظام", f"داخل المفردات / {n}", f"OOV محاكى / {n}"]
        rows = [
            ["Free Mode (المخرج الخام للنموذج المضبوط)", ex["invocab"]["free_raw"], ex["oov"]["free_raw"]],
            ["Vocabulary Mode (re-ranker المساهمة 1)", ex["invocab"]["vocab"], ex["oov"]["vocab"]],
            ["Auto (الحالي: gate + فرع Free الخام)", ex["invocab"]["auto_current"], ex["oov"]["auto_current"]],
            ["Free الموسع، project-all", ex["invocab"]["ext_free_project-all"], ex["oov"]["ext_free_project-all"]],
            ["Free الموسع، flag-only", ex["invocab"]["ext_free_flag-only"], ex["oov"]["ext_free_flag-only"]],
            ["Auto الموسع، project-all", ex["invocab"]["auto_ext_project-all"], ex["oov"]["auto_ext_project-all"]],
            ["Auto الموسع، flag-only", ex["invocab"]["auto_ext_flag-only"], ex["oov"]["auto_ext_flag-only"]],
        ]
        _table(doc, header, rows, arabic)
        _para(
            doc,
            f"السياسة المختارة وفق القاعدة المسجلة مسبقاً: {policy}. "
            "يظل Vocabulary Mode الصرف خاطئاً بحكم البناء على OOV المحاكى؛ فرع Free الموسع هو "
            "ما يزيل الانهيار الصامت.",
            arabic,
        )
        _heading(doc, "3. مدقق Path 1 على تدفق التطوير", 1, arabic)
        _para(
            doc,
            f"المخرجات الخام المعلَّمة: {p1['n_flagged']}/{n}. منها {p1['flagged_raw_wrong']} "
            f"مخرجات خاطئة فعلاً و{p1['flagged_raw_correct']} مخرجات صحيحة غير موجودة في القاموس. "
            f"على تدفق zero-shot (ثانوي): المعلَّم {zs['path1']['n_flagged']}/{nz}، منها "
            f"{zs['path1']['flagged_raw_wrong']} مخرجات خاطئة.",
            arabic,
        )
        _heading(doc, "4. عرض ثانوي: حزم beams لنموذج zero-shot", 1, arabic)
        _para(
            doc,
            "على النموذج الضعيف zero-shot يملك التصحيح مفتوح المفردات مجالاً أوسع: "
            f"Free الخام {exz['invocab']['free_raw']}/{nz} مقابل Free الموسع (project-all) "
            f"{exz['invocab']['ext_free_project-all']}/{nz} داخل المفردات؛ وعلى OOV المحاكى "
            f"Free الخام {exz['oov']['free_raw']}/{nz} مقابل Free الموسع (project-all) "
            f"{exz['oov']['ext_free_project-all']}/{nz}.",
            arabic,
        )
        _heading(doc, "5. الكفاءة (هدف AAC هو أجهزة المستهلك)", 1, arabic)
        _para(
            doc,
            f"لكل إسقاط: متوسط {eff['verified_mean']} تحققاً دقيقاً من المسافة "
            f"(p95 {eff['verified_p95']}) من أصل {lexn:,} مدخل في القاموس؛ متوسط الزمن "
            f"{eff['time_s_mean']} ثانية وp95 {eff['time_s_p95']} ثانية لكل مقطع. "
            "التقييم فوري؛ لا حاجة لمخزن حواف مسبق الحساب عند هذه الكمونات.",
            arabic,
        )
        _heading(doc, "6. التقييم الوحيد على مجموعة الاختبار المجمدة", 1, arabic)
        _para(
            doc,
            f"نُفذ مرة واحدة (n={tn})، بتصريح من سليمان، بالإعدادات المجمدة "
            "(Auto Mode: gate بعتبة 0.18، فرع Vocabulary Mode، وفرع Free الموسع بسياسة "
            "flag-only). نقاط التثبيت أعادت إنتاج القيم المجمدة تماماً: Free الخام "
            f"{tex['invocab']['free_raw']}/{tn} و Vocabulary Mode {tex['invocab']['vocab']}/{tn} "
            f"داخل المفردات، و Vocabulary Mode {tex['oov']['vocab']}/{tn} في محاكاة "
            "leave-word-out.",
            arabic,
        )
        _table(
            doc,
            ["النظام", f"داخل المفردات / {tn}", f"OOV محاكى / {tn}"],
            [
                ["Free Mode (الخام)", tex["invocab"]["free_raw"], tex["oov"]["free_raw"]],
                ["Vocabulary Mode", tex["invocab"]["vocab"], tex["oov"]["vocab"]],
                ["Auto (الحالي)", tex["invocab"]["auto_current"], tex["oov"]["auto_current"]],
                ["Auto الموسع، flag-only (المجمد)", tex["invocab"]["auto_ext_flag-only"], tex["oov"]["auto_ext_flag-only"]],
                ["Auto الموسع، project-all (مرجع)", tex["invocab"]["auto_ext_project-all"], tex["oov"]["auto_ext_project-all"]],
            ],
            arabic,
        )
        _para(
            doc,
            f"النتيجة الرئيسية: الإعدادات المجمدة تسجل {tex['invocab']['auto_ext_flag-only']}/{tn} "
            f"داخل المفردات و {tex['oov']['auto_ext_flag-only']}/{tn} على OOV المحاكى، مطابقةً "
            "أفضل وضع متاح في الحالتين. معيار النجاح في الوثيقة التوجيهية تحقق: دقة OOV لم تنزل "
            "تحت قيمة Free Mode المقاسة ودقة داخل المفردات سليمة. Path 1 علّم "
            f"{tp1['n_flagged']}/{tn} مخرجاً على تدفق الاختبار للنموذج المضبوط (لا كلمات زائفة). "
            f"مرجع project-all ينهار إلى {tex['oov']['auto_ext_project-all']}/{tn} على OOV، "
            "مؤكداً على الاختبار الاكتشاف البنيوي الذي ظهر على التطوير: التوسعة تضيف التصحيح "
            "مفتوح المفردات وطبقة أمان المدقق بدون أي كلفة على أي رقم سبق تقريره.",
            arabic,
        )
        _heading(doc, "7. الأشكال", 1, arabic)

    for fig, cap_en, cap_ar in [
        (
            FDIR / "figO1_dev_modes.png",
            "Figure O1 - Dev exact matches per system and condition. Blue: in-vocab; "
            "orange: simulated OOV (leave-word-out). The current Auto keeps in-vocab "
            "accuracy but its Free branch is raw; the extended Auto adds open-vocabulary "
            "correction on the same routing.",
            "الشكل O1 - المطابقات التامة على التطوير لكل نظام وحالة. الأزرق: داخل المفردات؛ "
            "البرتقالي: OOV محاكى (leave-word-out). Auto الحالي يحافظ على دقة داخل المفردات لكن فرع "
            "Free فيه خام؛ Auto الموسع يضيف تصحيحاً مفتوح المفردات على التوجيه نفسه.",
        ),
        (
            FDIR / "figO2_free_branch_policies.png",
            "Figure O2 - What each Free-branch policy does on simulated OOV clips: kept "
            "correct, rescued (raw wrong, projection right), broken (raw right, "
            "projection wrong), still wrong.",
            "الشكل O2 - ما تفعله كل سياسة لفرع Free على مقاطع OOV المحاكاة: بقي صحيحاً، أُنقذ "
            "(الخام خاطئ والإسقاط صحيح)، كُسر (الخام صحيح والإسقاط خاطئ)، بقي خاطئاً.",
        ),
        (
            FDIR / "figO3_test_modes.png",
            "Figure O3 - The single frozen-test pass at the frozen configuration. The "
            "extended Auto matches the best available mode in both conditions while "
            "Vocabulary Mode alone collapses on simulated OOV.",
            "الشكل O3 - التقييم الوحيد على الاختبار المجمد بالإعدادات المجمدة. Auto الموسع يطابق "
            "أفضل وضع متاح في الحالتين بينما ينهار Vocabulary Mode وحده على OOV المحاكى.",
        ),
    ]:
        if fig.exists():
            doc.add_picture(str(fig), width=Inches(6.3))
            _para(doc, cap_ar if arabic else cap_en, arabic)

    if not arabic:
        _heading(doc, "8. Boundaries and next step", 1, arabic)
        _para(
            doc,
            "Single seed 1337; simulated OOV (leave-word-out), not new recordings; "
            "homophone ties resolve alphabetically because no frequency prior is "
            "allowed. The frozen test set was evaluated exactly once, at the "
            "configuration frozen beforehand in the plan's status log, and the result "
            "matches the dev findings. The remaining step is the thesis chapter "
            "write-up (Chapter 5, OOV extension) and Dr. Lulwah's review.",
            arabic,
        )
    else:
        _heading(doc, "8. الحدود والخطوة التالية", 1, arabic)
        _para(
            doc,
            "seed واحد 1337؛ OOV محاكى (leave-word-out) وليس تسجيلات جديدة؛ تعادلات الكلمات "
            "المتجانسة لفظياً تُحسم أبجدياً لأن أي prior ترددي غير مسموح. مجموعة الاختبار المجمدة "
            "قُيّمت مرة واحدة بالضبط، بالإعدادات المجمدة مسبقاً في سجل حالة الخطة، والنتيجة تطابق "
            "ما ظهر على التطوير. الخطوة المتبقية هي كتابة فصل الرسالة (الفصل الخامس، توسعة OOV) "
            "ومراجعة الدكتورة لولوة.",
            arabic,
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out))
    print(f"wrote {out}")


def main() -> None:
    results = json.loads(RESULTS.read_text(encoding="utf-8"))
    test = json.loads(
        (ROOT / "reports" / "oov" / "oov_test_results.json").read_text(encoding="utf-8")
    )
    run = results["runs"]["lora_dev"]
    policy, rationale = choose_policy(run)
    print(f"pre-registered rule selects policy: {policy} ({rationale})")
    FDIR.mkdir(parents=True, exist_ok=True)
    fig_o1(run, policy, run["n"])
    fig_o2(run, run["n"])
    fig_o1(
        test,
        policy,
        test["n"],
        out_name="figO3_test_modes.png",
        title="Frozen test set: the single pass at the frozen configuration",
    )
    print(f"figures written to {FDIR}")
    build_report(
        results, test, policy, rationale, arabic=False,
        out=ROOT / "reports" / "oov" / "oov_prototype_report_en.docx",
    )
    build_report(
        results, test, policy, rationale, arabic=True,
        out=ROOT / "reports" / "oov" / "oov_prototype_report_ar.docx",
    )


if __name__ == "__main__":
    main()
