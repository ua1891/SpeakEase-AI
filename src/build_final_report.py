"""Generate the complete SpeakEase AI Final Project Report (.docx).

Strictly follows Downloads/AI_Project_Final_Report_Template.docx:
- Times New Roman, 12 pt body, 1.5 line spacing, justified text, 1-inch margins
- Written in past tense as a FINAL REPORT
- Uses ONLY real measured results from evaluation/*.json and *.csv
- Embeds all 300 DPI diagrams, plots, and real UI screenshots
- Saves to docs/2025(S)-CS-83_ProjectReport.docx
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = PROJECT_ROOT / "evaluation"
FIG_DIR = EVAL_DIR / "report_figures"
DOCS_DIR = PROJECT_ROOT / "docs"
OUT_PATH = DOCS_DIR / "2025(S)-CS-83_ProjectReport.docx"

NAVY = RGBColor(0x10, 0x2A, 0x49)
SLATE = RGBColor(0x33, 0x4E, 0x68)
BODY_INK = RGBColor(0x1A, 0x1A, 0x1A)


def set_cell_shading(cell, fill_hex: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def set_cell_margins(cell, top=80, bottom=80, left=110, right=110) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for name, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{name}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def add_page_number_to_run(run) -> None:
    fldChar1 = OxmlElement("w:fldChar")
    fldChar1.set(qn("w:fldCharType"), "begin")
    instrText = OxmlElement("w:instrText")
    instrText.set(qn("xml:space"), "preserve")
    instrText.text = "PAGE"
    fldChar2 = OxmlElement("w:fldChar")
    fldChar2.set(qn("w:fldCharType"), "separate")
    fldChar3 = OxmlElement("w:fldChar")
    fldChar3.set(qn("w:fldCharType"), "end")
    run._r.extend([fldChar1, instrText, fldChar2, fldChar3])


def style_run(run, size=12, bold=False, italic=False, color=BODY_INK, font="Times New Roman") -> None:
    run.font.name = font
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = color


def add_body(doc: Document, text: str, space_after=6, align=WD_ALIGN_PARAGRAPH.JUSTIFY) -> None:
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    r = p.add_run(text)
    style_run(r, size=12)


def add_bullet(doc: Document, lead: str, text: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.35
    p.paragraph_format.space_after = Pt(3)
    if lead:
        r1 = p.add_run(lead + " ")
        style_run(r1, size=11.5, bold=True)
    r2 = p.add_run(text)
    style_run(r2, size=11.5)


def add_h1(doc: Document, text: str, page_break=False) -> None:
    if page_break:
        doc.add_page_break()
    p = doc.add_paragraph(style="Heading 1")
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.line_spacing = 1.15
    r = p.add_run(text)
    style_run(r, size=15, bold=True, color=NAVY)
    pBdr = parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="8" w:space="3" w:color="1B5C8C"/></w:pBdr>')
    p._p.get_or_add_pPr().append(pBdr)


def add_h2(doc: Document, text: str) -> None:
    p = doc.add_paragraph(style="Heading 2")
    p.paragraph_format.space_before = Pt(9)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.line_spacing = 1.15
    r = p.add_run(text)
    style_run(r, size=12.5, bold=True, color=NAVY)


def add_toc_field(doc: Document) -> None:
    """Insert a real MS Word Table of Contents field (Heading 1-2)."""
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.25
    p.paragraph_format.space_after = Pt(6)
    r_begin = p.add_run()
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    r_begin._r.append(fld_begin)

    r_instr = p.add_run()
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = ' TOC \\o "1-2" \\h \\z \\u '
    r_instr._r.append(instr)

    r_sep = p.add_run()
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    r_sep._r.append(fld_sep)

    r_tip = p.add_run("Right-click here in Microsoft Word → Update Field → Update entire table to generate exact page numbers.")
    style_run(r_tip, size=10.5, italic=True, color=SLATE)

    r_end = p.add_run()
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    r_end._r.append(fld_end)


def add_caption(doc: Document, text: str, space_before=3, space_after=8) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(space_after)
    r = p.add_run(text)
    style_run(r, size=10, italic=True, color=SLATE)


def add_figure(doc: Document, img_path: Path, caption: str, width_in=6.2) -> None:
    if not img_path.exists():
        add_body(doc, f"[Missing figure: {img_path.name}]", align=WD_ALIGN_PARAGRAPH.CENTER)
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(img_path), width=Inches(width_in))
    add_caption(doc, caption)


def add_code_block(doc: Document, code: str, caption: str) -> None:
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    set_cell_shading(cell, "F4F6F9")
    set_cell_margins(cell, top=90, bottom=90, left=140, right=140)
    tcBorders = parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="4" w:color="CBD6E2"/>'
        '<w:bottom w:val="single" w:sz="4" w:color="CBD6E2"/>'
        '<w:left w:val="single" w:sz="16" w:color="1B5C8C"/>'
        '<w:right w:val="single" w:sz="4" w:color="CBD6E2"/>'
        '</w:tcBorders>'
    )
    cell._tc.get_or_add_tcPr().append(tcBorders)
    p = cell.paragraphs[0]
    p.paragraph_format.line_spacing = 1.05
    p.paragraph_format.space_after = Pt(0)
    r = p.add_run(code.strip("\n"))
    style_run(r, size=8.5, font="Consolas", color=RGBColor(0x1E, 0x29, 0x3B))
    add_caption(doc, caption, space_before=3, space_after=8)


def add_styled_table(
    doc: Document,
    headers: list[str],
    rows: list[list[str]],
    caption: str,
    col_widths: list[float] | None = None,
    font_size: float = 9.5,
) -> None:
    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.style = "Table Grid"

    # Header row
    for j, h in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_shading(cell, "102A49")
        set_cell_margins(cell, top=75, bottom=75, left=85, right=85)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.line_spacing = 1.05
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(h)
        style_run(r, size=font_size, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF))

    # Data rows
    for i, row in enumerate(rows, start=1):
        bg = "F8FAFC" if i % 2 == 0 else "FFFFFF"
        for j, val in enumerate(row):
            cell = tbl.cell(i, j)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.TOP
            set_cell_shading(cell, bg)
            set_cell_margins(cell, top=60, bottom=60, left=85, right=85)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.line_spacing = 1.08
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(str(val))
            style_run(r, size=font_size)

    if col_widths:
        for row_obj in tbl.rows:
            for j, w in enumerate(col_widths):
                row_obj.cells[j].width = Inches(w)

    add_caption(doc, caption, space_before=3, space_after=8)


def main() -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    m = json.loads((EVAL_DIR / "week4_final_metrics.json").read_text(encoding="utf-8"))
    clean_rep = json.loads((EVAL_DIR / "cleaning_report.json").read_text(encoding="utf-8"))
    split_sum = json.loads((PROJECT_ROOT / "data" / "processed" / "split_summary.json").read_text(encoding="utf-8"))
    raw_audit = json.loads((EVAL_DIR / "raw_data_audit.json").read_text(encoding="utf-8"))
    lstm_cmp = json.loads((EVAL_DIR / "day7_lstm_vs_ngram.json").read_text(encoding="utf-8"))
    t5_sum = json.loads((EVAL_DIR / "day9_t5_training_summary.json").read_text(encoding="utf-8"))
    d2_sum = json.loads((EVAL_DIR / "day2_pytorch_summary.json").read_text(encoding="utf-8"))
    actions_df = pd.read_csv(EVAL_DIR / "week4_action_savings_20_trials.csv")
    frozen_df = pd.read_csv(EVAL_DIR / "week4_frozen_50_comparison.csv")

    nw = m["next_word_test"]
    f50 = m["sentence_test"]["frozen_50_matched"]
    ret_all = m["sentence_test"]["retrieval_full_test_1500"]
    act = m["action_savings_20_trials"]

    doc = Document()

    # Global Normal + Heading styles (so Word TOC & Navigation Pane work properly)
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)

    for st_name, st_size in (("Heading 1", 15), ("Heading 2", 12.5)):
        st = doc.styles[st_name]
        st.font.name = "Times New Roman"
        st.font.size = Pt(st_size)
        st.font.bold = True
        st.font.color.rgb = NAVY

    # Request Word to prompt/update fields (TOC + page numbers) when opened
    update_fields = OxmlElement("w:updateFields")
    update_fields.set(qn("w:val"), "true")
    doc.settings.element.append(update_fields)

    # Page setup: 1-inch margins, different first page header/footer
    sec = doc.sections[0]
    sec.page_width = Inches(8.5)
    sec.page_height = Inches(11.0)
    sec.top_margin = Inches(1.0)
    sec.bottom_margin = Inches(1.0)
    sec.left_margin = Inches(1.0)
    sec.right_margin = Inches(1.0)
    sec.different_first_page_header_footer = True

    # Running header (pages 2+)
    hdr = sec.header.paragraphs[0]
    hdr.alignment = WD_ALIGN_PARAGRAPH.LEFT
    hr = hdr.add_run("SpeakEase AI — AI Project Final Report (2025(S)-CS-83)")
    style_run(hr, size=9.5, italic=True, color=SLATE)
    hdr_bdr = parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="4" w:space="2" w:color="94A3B8"/></w:pBdr>')
    hdr._p.get_or_add_pPr().append(hdr_bdr)

    # Running footer (pages 2+)
    ftr = sec.footer.paragraphs[0]
    ftr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    fr1 = ftr.add_run("Hafiz Usman Ashfaq  |  2025(S)-CS-83  |  Page ")
    style_run(fr1, size=9.5, color=SLATE)
    fr2 = ftr.add_run()
    style_run(fr2, size=9.5, bold=True, color=NAVY)
    add_page_number_to_run(fr2)

    # ===================== TITLE PAGE =====================
    for _ in range(2):
        doc.add_paragraph()

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("FINAL PROJECT REPORT")
    style_run(r, size=14, bold=True, color=RGBColor(0x1B, 0x5C, 0x8C))

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(16)
    p.paragraph_format.space_after = Pt(8)
    r = p.add_run("SpeakEase AI")
    style_run(r, size=34, bold=True, color=NAVY)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(20)
    r = p.add_run("AI Predictive Communication Assistant\nfor People with Disabilities")
    style_run(r, size=18, bold=True, color=SLATE)

    rule = doc.add_paragraph()
    rule.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rr = rule.add_run("_______________________________________________")
    style_run(rr, size=12, color=RGBColor(0x1B, 0x5C, 0x8C))

    for label, value, top_sp in [
        ("Session:", "2025 – 2029", 26),
        ("Submitted by:", "Hafiz Usman Ashfaq\nRegistration No: 2025(S)-CS-83", 22),
        ("Supervised by:", "Miss Nimra Akram", 22),
        ("", "Department of Computer Science\nUniversity of Engineering and Technology", 34),
    ]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(top_sp)
        p.paragraph_format.line_spacing = 1.35
        if label:
            rl = p.add_run(label + "\n")
            style_run(rl, size=13, bold=True, color=NAVY)
        rv = p.add_run(value)
        style_run(rv, size=14, bold=(not label), color=BODY_INK)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(26)
    r = p.add_run("AI Lab — Semester 4  |  Submission Date: January 2027")
    style_run(r, size=11, italic=True, color=SLATE)

    # ===================== ACKNOWLEDGEMENT =====================
    add_h1(doc, "ACKNOWLEDGEMENT", page_break=True)
    add_body(
        doc,
        "I would like to express my sincere gratitude to my supervisor, Miss Nimra Akram, "
        "Department of Computer Science, University of Engineering and Technology, for her "
        "continuous guidance, constructive feedback, and clear project guidelines throughout "
        "this semester. I am also thankful to the authors of the publicly available AAC "
        "Conversations (Will Wade, CC BY 4.0) and CommonGen (AllenAI, MIT) datasets, as well "
        "as the open-source PyTorch, Hugging Face Transformers, FastAPI, and React communities, "
        "whose tools made it possible to build and evaluate this research prototype locally "
        "without specialized hardware or paid APIs."
    )

    # ===================== ABSTRACT =====================
    add_h1(doc, "ABSTRACT", page_break=True)
    add_body(
        doc,
        "People with speech impairments or limited motor control often experience slow and "
        "physically demanding communication when typing complete sentences on conventional "
        "keyboards or selecting fixed phrases from static boards. To reduce input effort while "
        "preserving full user control, this project built SpeakEase AI, a local web-based "
        "predictive communication assistant combining React, FastAPI, browser SpeechSynthesis, "
        "and neural natural language processing. The system accepted English keywords, labelled "
        "picture symbols, or partial prefixes, displayed up to three editable suggestions, and "
        "spoke only messages explicitly confirmed by the user. Data were prepared from the "
        "public AAC Conversations (CC BY 4.0) and CommonGen (MIT) datasets, audited for upstream "
        "split leakage and third-person meta-descriptions, and organized into 9,997 group-disjoint "
        "pairs (70/15/15 split) plus 66,588 next-word prediction pairs. A pretrained T5-Small "
        "encoder–decoder Transformer was fine-tuned locally for sentence expansion and prefix "
        "completion, while a PyTorch LSTM-128 model was trained from scratch for next-word "
        "prediction; trigram backoff and IDF-weighted keyword retrieval served as baselines and "
        "fallbacks. On untouched held-out tests, the LSTM achieved 17.45% top-1 and 28.48% top-3 "
        "accuracy across 10,348 prefixes (versus 17.20% and 28.73% for trigram backoff). On 50 "
        "frozen prompts, T5-Small reached 0.5892 best-of-3 ROUGE-L and 0.9278 keyword recall "
        "(versus 0.3419 and 0.5726 for retrieval) at 400.4 ms median latency. Across 20 scripted "
        "trials, accepting suggestions as-is saved 45.21% of actions, whereas exact-wording "
        "editing averaged −0.88% (versus −18.74% for retrieval). The prototype demonstrated "
        "practical end-to-end communication assistance as a non-clinical student research system."
    )

    # ===================== TABLE OF CONTENTS =====================
    add_h1(doc, "TABLE OF CONTENTS", page_break=True)
    add_toc_field(doc)

    # ===================== CHAPTER 1: INTRODUCTION =====================
    add_h1(doc, "1. INTRODUCTION", page_break=True)

    add_h2(doc, "1.1 Background")
    add_body(
        doc,
        "Augmentative and alternative communication (AAC) technologies assist individuals who "
        "cannot rely on natural speech alone due to neuromuscular conditions, developmental "
        "differences, or acquired speech impairments. Traditional text-to-speech tools and "
        "symbol boards allow users to express everyday needs, yet typing full sentences "
        "character by character often breaks the natural pace of conversation and imposes "
        "substantial physical fatigue [1]."
    )
    add_body(
        doc,
        "Recent advances in Artificial Intelligence—specifically neural sequence models and "
        "pretrained Transformer language models—have shown strong potential for reducing "
        "keystrokes and dwell selections in AAC interfaces [2], [3]. By inferring likely "
        "continuations from short keywords, partial prefixes, or picture labels, predictive "
        "models shift effort from composing every letter toward selecting and refining fluent "
        "candidates."
    )
    add_body(
        doc,
        "SpeakEase AI applied these NLP techniques inside a lightweight, privacy-conscious "
        "local web prototype. Rather than replacing the user’s voice, the system generated "
        "editable English suggestions and required explicit user confirmation before speaking "
        "any sentence aloud via browser SpeechSynthesis."
    )

    add_h2(doc, "1.2 Problem Statement")
    add_body(
        doc,
        "Individuals with speech impairments or limited hand movement frequently require dozens "
        "of keystrokes or repeated symbol selections to communicate simple requests. Existing "
        "manual typing tools demand excessive physical input, while static fixed-phrase boards "
        "restrict users to pre-programmed sentences that cannot express novel combinations or "
        "negation cleanly. This project solved that bottleneck by developing a local predictive "
        "assistant that expanded short typed keywords, labelled symbols, and prefixes into "
        "editable English sentences without surrendering control over the spoken output."
    )

    add_h2(doc, "1.3 Motivation and Significance")
    add_body(
        doc,
        "Building SpeakEase AI demonstrated that compact open-source models could run directly "
        "on a standard student laptop (8 GB RAM, CPU-only) with zero paid cloud APIs and no "
        "storage of private user utterances. The project also enforced rigorous engineering "
        "practices—upstream leakage auditing, group-disjoint splits, honest baseline "
        "comparisons, and accessible keyboard-only UI controls—providing a reproducible "
        "academic benchmark for lightweight assistive communication prototypes."
    )

    add_h2(doc, "1.4 Organisation of the Report")
    add_body(
        doc,
        "Chapter 2 reviews recent AAC and constrained-generation literature and identifies "
        "the research gap. Chapter 3 presents the project aim and measurable objectives. "
        "Chapter 4 details the datasets, cleaning pipeline, neural architectures, training "
        "configurations, and evaluation metrics. Chapter 5 summarizes the AI techniques, "
        "software versions, and hardware used. Chapter 6 describes the software modules, key "
        "code, user interface screenshots, and engineering challenges. Chapter 7 reports all "
        "measured validation and untouched held-out test results, action-saving trials, and "
        "error analysis. Chapter 8 documents automated and manual system testing, Chapter 9 "
        "defines scope and limitations, Chapter 10 concludes and outlines future work, "
        "Chapter 11 lists IEEE references, and Appendices A–C provide reproducibility details, "
        "a user manual, and the planned-versus-actual project timeline."
    )

    # ===================== CHAPTER 2: LITERATURE REVIEW =====================
    add_h1(doc, "2. LITERATURE REVIEW", page_break=True)

    add_h2(doc, "2.1 Review of Related Work")
    add_body(
        doc,
        "Language-model assistance in AAC has progressed rapidly since 2020. Early neural "
        "approaches focused on individual word or symbol prediction. Pereira et al. [4] "
        "adapted BERT to WordNet-annotated SemCHILDES data in PictoBERT, outperforming "
        "statistical n-grams on next-pictogram prediction metrics, although the model targeted "
        "isolated symbols rather than complete sentences. Similarly, sequence-to-sequence "
        "transfer learning reshaped constrained text generation: Raffel et al. [6] introduced "
        "the unified Text-to-Text Transfer Transformer (T5) pretrained on C4, establishing "
        "strong transfer across NLP tasks despite high compute requirements for large "
        "variants. Lin et al. [5] created CommonGen with 77,000 concept-to-sentence "
        "descriptions, where T5 achieved 31.6 SPICE compared with 63.5 for humans, highlighting "
        "the challenge of fluent commonsense composition from sparse keywords."
    )
    add_body(
        doc,
        "More recently, researchers evaluated generative models directly in AAC scenarios. "
        "Shen et al. [3] developed KWickChat using GPT-2, dialogue history, and PersonaChat "
        "to expand bags of keywords into utterances; human judges rated top responses at a "
        "median of 4/5, though judge ratings did not establish clinical validity. Valencia "
        "et al. [1] studied LLM prompt-based suggestions with 12 AAC users across three "
        "scenarios; participants valued reduced typing effort but emphasized preserving "
        "personal voice and explicit agency. Cai et al. [2] presented SpeakFaster, using "
        "fine-tuned LLMs for abbreviation expansion across Turk Dialogues simulations and "
        "two eye-gaze AAC users with ALS, recording 29–60% faster text entry than baseline, "
        "though with a very small clinical sample."
    )
    add_body(
        doc,
        "Complementary surveys and lightweight deployment studies underscore accessibility "
        "and privacy trade-offs. Hochreiter and Schmidhuber’s LSTM architecture [10] remains "
        "a compact alternative for low-latency sequential prediction on CPU-only devices, "
        "whereas recent benchmarks such as the synthetic AAC Conversations corpus by Wade [7] "
        "and AllenAI’s CommonGen release [8] lowered the barrier to reproducible open "
        "research without exposing sensitive patient transcripts. At the interface level, "
        "W3C WCAG 2.1 accessibility guidance [11] and Web SpeechSynthesis standards [12] "
        "provide the foundation for keyboard-navigable controls and client-side speech "
        "playback without transmitting raw user text to external servers."
    )

    add_h2(doc, "2.2 Comparative Summary of Existing Work")
    lit_rows = [
        ["1", "Valencia et al. (2023) [1]", "LLM prompt suggestions", "12 AAC users (3 scenarios)", "Reported effort savings; emphasized agency", "Small exploratory study"],
        ["2", "Cai et al. (2024) [2]", "LLM abbreviation expansion", "Turk Dialogues; 2 ALS users", "29–60% faster entry vs. baseline", "Very small clinical sample"],
        ["3", "Shen et al. (2022) [3]", "GPT-2 bag-of-keywords", "PersonaChat dialogue", "Median 4/5 judge rating", "No clinical efficacy test"],
        ["4", "Pereira et al. (2022) [4]", "PictoBERT (BERT adaptation)", "SemCHILDES (WordNet)", "Outperformed n-grams", "Symbol-level only"],
        ["5", "Lin et al. (2020) [5]", "T5 constrained generation", "CommonGen (77k pairs)", "31.6 SPICE (human: 63.5)", "Caption register; gap to human"],
        ["6", "Raffel et al. (2020) [6]", "T5 text-to-text Transformer", "C4 & NLP benchmarks", "Leading multi-task transfer", "Large variants need GPUs"],
        ["7", "Wade (2024) [7]", "Synthetic AAC corpus", "AAC Conversations (86k rows)", "Multi-dialect everyday turns", "Synthetic LLM-generated text"],
        ["8", "AllenAI / Lin (2020) [8]", "Concept-set benchmark", "CommonGen (HF release)", "Grouped commonsense sets", "Test split lacks labels"],
    ]
    add_styled_table(
        doc,
        ["No.", "Author (Year)", "Technique / Model", "Dataset / Study", "Key Result", "Limitation"],
        lit_rows,
        "Table 2.1: Comparative summary of the reviewed literature.",
        col_widths=[0.4, 1.35, 1.3, 1.25, 1.15, 1.05],
        font_size=8.6,
    )

    add_h2(doc, "2.3 Research Gap")
    add_body(
        doc,
        "Large cloud-hosted LLMs in recent AAC studies [1], [2] delivered impressive speedups "
        "but required substantial compute, network connectivity, or paid APIs, raising latency "
        "and privacy barriers for student and low-resource deployments. Meanwhile, symbol-level "
        "models [4] predicted only single tokens rather than complete sentences. There remained "
        "a practical gap for an evaluated, locally runnable prototype combining a small "
        "fine-tuned Transformer (T5-Small) with a lightweight LSTM next-word predictor, "
        "transparent statistical baselines, leakage-free evaluation, labelled symbol shortcuts, "
        "manual editing, and confirmed-only local speech output."
    )

    # ===================== CHAPTER 3: OBJECTIVES =====================
    add_h1(doc, "3. OBJECTIVES", page_break=True)

    add_h2(doc, "3.1 Aim")
    add_body(
        doc,
        "To develop and evaluate a lightweight, locally deployed neural English communication "
        "assistant that reduced physical input effort while preserving user control over every "
        "spoken message."
    )

    add_h2(doc, "3.2 Specific Objectives")
    add_bullet(doc, "Objective 1:", "To audit, clean, and prepare approximately 10,000 English input–output pairs from public AAC Conversations and CommonGen datasets with strictly group-disjoint splits.")
    add_bullet(doc, "Objective 2:", "To fine-tune a pretrained T5-Small encoder–decoder model for keyword expansion and prefix completion, targeting strong intent preservation (proposal target: 70% top-3 intent success) and to train an LSTM next-word predictor from scratch.")
    add_bullet(doc, "Objective 3:", "To compare both neural models against transparent trigram and keyword-retrieval baselines using held-out accuracy, ROUGE-L, keyword recall, negation preservation, latency, and a 30% action-saving target over manual entry.")
    add_bullet(doc, "Objective 4:", "To deploy an accessible React and FastAPI web prototype supporting typed text, 16 labelled symbol buttons, offline quick phrases, editable suggestions, and confirmed-only browser speech synthesis.")
    add_body(
        doc,
        "Deviation note from proposal: While the proposal targeted Google Colab GPU training "
        "for full-dataset T5-Small fine-tuning (6,997 training pairs, 3 epochs), slow local "
        "CDN bandwidth (~179 KB/s) and 8 GB system RAM led us to complete the final evaluated "
        "checkpoint locally on 400 stratified training pairs (2 epochs, batch size 2×2). A "
        "ready-to-run Colab GPU notebook (notebooks/04_colab_t5_full_training.ipynb) was also "
        "delivered for future full-dataset upgrades."
    )

    # ===================== CHAPTER 4: METHODOLOGY =====================
    add_h1(doc, "4. METHODOLOGY", page_break=True)

    add_h2(doc, "4.1 Methodology Overview")
    add_body(
        doc,
        "The project followed a six-stage engineering pipeline shown in Figure 4.1: (1) raw "
        "data collection from Hugging Face, (2) schema auditing and quality cleaning, "
        "(3) Union-Find group-disjoint splitting prior to pair construction, (4) baseline and "
        "neural model training (trigram backoff, IDF retrieval, PyTorch LSTM-128, and T5-Small), "
        "(5) untouched held-out evaluation plus 20 scripted action-saving trials, and "
        "(6) local full-stack deployment via FastAPI, React/Vite, and browser SpeechSynthesis."
    )
    add_figure(doc, FIG_DIR / "fig_4_1_pipeline.png",
               "Figure 4.1: End-to-end development pipeline of SpeakEase AI.", width_in=6.35)

    add_h2(doc, "4.2 Dataset")
    add_body(
        doc,
        "Two publicly licensed English datasets were combined as described in Table 4.1. AAC "
        "Conversations [7] supplied everyday synthetic dialogues with both raw telegraphic "
        "utterances and corrected intended sentences. CommonGen [8] contributed concise "
        "concept-to-sentence examples to strengthen multi-keyword composition. Both datasets "
        "were stored locally under data/raw/ and excluded from Git version control."
    )
    ds_rows = [
        ["Primary source", "AAC Conversations (willwade/AACConversations, HF) [7] — synthetic dialogues"],
        ["Secondary source", "CommonGen (allenai/common_gen, HF) [8] — train + validation only (test blank)"],
        ["Raw rows audited", f"AAC: {raw_audit['aac_raw_train_rows']:,} train + {raw_audit['aac_raw_test_rows']:,} test ({raw_audit['aac_en_total_rows']:,} en*); CommonGen: 67,389 train + 4,018 val"],
        ["Cleaned pool", f"AAC English: {clean_rep['aac']['clean_rows']:,} rows ({clean_rep['aac']['unique_groups']:,} groups); CommonGen: {clean_rep['commongen']['clean_unique_concept_rows']:,} unique concept sets"],
        ["Prepared sentence pairs", f"{split_sum['total_sentence_pairs']:,} pairs (6,997 train / 1,500 val / 1,500 test) — 80% AAC, 20% CommonGen"],
        ["Next-word pairs", "66,588 pairs (46,009 train / 10,231 val / 10,348 test) from all clean AAC turns"],
        ["Format & split", "CSV / JSONL, English text, 70% / 15% / 15% strictly grouped (seed=42)"],
        ["Licences", "AAC Conversations: CC BY 4.0 [7]; CommonGen: MIT [8]"],
    ]
    add_styled_table(doc, ["Dataset Attribute", "Details"], ds_rows,
                     "Table 4.1: Combined dataset description and final split counts.",
                     col_widths=[1.8, 4.7], font_size=9.2)

    add_h2(doc, "4.3 Data Preprocessing")
    add_body(
        doc,
        "Raw inspection uncovered three critical data hazards that directly shaped "
        "src/clean_data.py and src/build_splits.py:"
    )
    add_bullet(doc, "1. Upstream split leakage:", "All 1,653 / 1,653 (100%) composite (batch_id, language_code, conversation_id) keys overlapped between raw AAC train and test splits; similarly, CommonGen concept_set_idx restarted across splits (993 overlapping IDs). Both upstream splits were discarded and rebuilt from scratch using Union-Find grouping on group_id and normalized target text.")
    add_bullet(doc, "2. Third-person meta-descriptions:", f"{clean_rep['aac']['drops']['meta_description_target']} AAC targets (~3.7%, e.g., “Expressing positive feeling.”) were descriptions rather than speakable first-person sentences and were removed via regex filtering.")
    add_bullet(doc, "3. Normalization & deduplication:", f"Smart quotes/dashes were normalized to ASCII; 2 low-ASCII rows, {clean_rep['aac']['drops']['word_count_out_of_range']} length outliers (outside 3–24 words), and {clean_rep['aac']['drops']['exact_normalized_duplicates']} exact normalized duplicates were dropped. Zero PII/URL matches were detected.")
    add_bullet(doc, "4. Task pair generation after splitting:", "Keyword extraction explicitly preserved negation words (no, not, never, can't, don't), numbers, and proper nouns, achieving 90.3% negation retention across AAC inputs. Hard assertions verified zero group overlap, zero target overlap, zero next-word group overlap, and zero cross-task leakage.")
    add_bullet(doc, "5. Tokenization & padding:", "For the LSTM, a train-only vocabulary (min_freq=2, 3,717 tokens, 3.89% val OOV) used left-padding to length 6 so timestep −1 always aligned with the latest word. For T5-Small, the pretrained SentencePiece tokenizer (32,100 tokens) tokenized input/target separately (max_length=48) and replaced pad tokens in labels with −100 so CrossEntropyLoss ignored padding.")

    add_h2(doc, "4.4 Model / Algorithm")
    add_body(
        doc,
        "Four models were implemented to provide both neural capability and transparent "
        "comparative baselines:"
    )
    add_bullet(doc, "Trigram-Backoff N-gram (Baseline 1):", "Count-based predictor (collections.Counter) querying trigram → bigram → unigram tables built strictly on next_word_train.csv.")
    add_bullet(doc, "IDF-Weighted Keyword Retrieval (Baseline 2):", "Inverted-index retriever scoring training sentences via 0.70 × IDF recall + 0.30 × Jaccard overlap, with a +0.45 prefix-match boost and negation alignment bonus/penalty (+0.15 / −0.12).")
    add_bullet(doc, "PyTorch LSTM-128 (Next-Word Neural Model):", "Sequential architecture Embedding(3717, 128, pad=0) → LSTM(128, 128) → Dropout(0.2) → Linear(128, 3717). Gated cell states mitigated vanishing gradients compared with vanilla RNNs. At inference, <pad> and <unk> logits were masked to −∞ before selecting top-3 words.")
    add_bullet(doc, "Fine-Tuned T5-Small (Main Sentence-Expansion Model):", "Pretrained google-t5/t5-small encoder–decoder Transformer (~60M parameters) [6], [9] trained with explicit task prefixes (“expand keywords: …” and “complete sentence: …”). Beam search (num_beams=4, no_repeat_ngram_size=2, max_new_tokens=36) returned up to three deduplicated suggestions.")

    add_h2(doc, "4.5 Training Configuration")
    cfg_rows = [
        ["Optimizer / LR", "AdamW / 3 × 10⁻⁴ (linear warmup + decay)", "Adam / 1 × 10⁻³ (grad clip 1.0)"],
        ["Batch size / accum.", "2 × 2 (effective batch 4)", "64"],
        ["Epochs run / best", "2 / epoch 2 (val loss 2.0420)", "8 / epoch 6 (val loss 4.9485)"],
        ["Loss function", "Cross-entropy (pad masked to −100)", "Cross-entropy"],
        ["Training samples", "400 stratified pairs (CPU RAM-safe)", "46,009 next-word pairs"],
        ["Validation samples", "120 loss / 30 beam-gen val pairs", "10,231 next-word val pairs"],
        ["Random seed", "42", "42"],
        ["Environment", "Local CPU (8.08 GB RAM, PyTorch 2.16+cpu)", "Local CPU (170.3 s total)"],
    ]
    add_styled_table(
        doc,
        ["Hyperparameter", "T5-Small (Final Local Checkpoint)", "PyTorch LSTM-128"],
        cfg_rows,
        "Table 4.2: Final training configuration actually executed.",
        col_widths=[1.75, 2.5, 2.25],
        font_size=9.2,
    )

    add_h2(doc, "4.6 Evaluation Metrics")
    add_bullet(doc, "Top-1 and Top-3 Word Accuracy:", "Fraction of held-out prefixes where the true next word appeared first or within the top three predictions (matched inputs for N-gram and LSTM).")
    add_bullet(doc, "Best-of-3 ROUGE-L F1:", "Highest word-level longest common subsequence F1 across the three candidate sentences relative to the reference sentence, capturing fluency and word-order overlap.")
    add_bullet(doc, "Best-of-3 Keyword Recall:", "Fraction of non-stopword input keywords preserved in the best candidate suggestion.")
    add_bullet(doc, "Negation Preservation Rate:", "Percentage of negation-bearing prompts where at least one candidate contained a negation word (note: lexical check only, complemented by manual error review).")
    add_bullet(doc, "Median & p95 CPU Latency (ms):", "Single-query wall-clock inference time after warm-up on the same laptop CPU.")
    add_bullet(doc, "Action Savings (%):", "100 × (Manual − Assisted Actions) / Manual Actions across the 20 scripted trials from the training plan’s Evaluation sheet, reported both for accepting the suggestion as-is and for exact character-level Levenshtein editing to match the scripted wording.")

    add_h2(doc, "4.7 System Architecture / Block Diagram")
    add_body(
        doc,
        "Figure 4.2 illustrates the decoupled three-layer architecture: the React/Vite "
        "interface communicating over HTTP JSON with a FastAPI service, which loaded both "
        "neural models and both baseline fallbacks once at startup via src/predict.py. An "
        "always-available offline layer preserved manual typing, six quick phrases, and "
        "browser speech even if the backend was stopped."
    )
    add_figure(doc, FIG_DIR / "fig_4_2_architecture.png",
               "Figure 4.2: Implemented system architecture of SpeakEase AI.", width_in=6.4)

    add_h2(doc, "4.8 Flowchart")
    add_body(
        doc,
        "Figure 4.3 traces the complete user interaction flow, highlighting the safety "
        "invariant that no suggestion is ever spoken automatically until reviewed, optionally "
        "edited, and confirmed by pressing SPEAK."
    )
    add_figure(doc, FIG_DIR / "fig_4_3_flowchart.png",
               "Figure 4.3: User interaction, fallback, and confirmed-speech flowchart.", width_in=6.3)

    # ===================== CHAPTER 5: AI TECHNIQUES AND TOOLS =====================
    add_h1(doc, "5. AI TECHNIQUES AND TOOLS", page_break=True)

    add_h2(doc, "5.1 AI Techniques Used")
    tech_rows = [
        ["NLP Tokenization (Word & SentencePiece)", "src/lstm_model.py, src/train_t5.py", "Converted English text into integer token tensors with train-only vocab / pretrained subwords."],
        ["Transfer Learning (T5-Small Transformer) [6]", "src/train_t5.py, models/t5_small_aac/", "Pretrained English fluency enabled adaptation from only hundreds of AAC/CommonGen pairs."],
        ["LSTM Recurrent Neural Network [10]", "src/lstm_model.py, models/lstm/", "Compact gated memory captured sequential prefix context for ~1 ms CPU next-word inference."],
        ["Beam Search Decoding", "src/predict.py", "Explored 4 decoding paths with no_repeat_ngram_size=2 to return 3 distinct sentences."],
        ["Trigram Backoff & IDF Retrieval", "src/baselines.py", "Provided rigorous, leak-free baselines and graceful runtime fallbacks."],
    ]
    add_styled_table(
        doc,
        ["Technique / Algorithm", "Where Applied", "Reason for Selection"],
        tech_rows,
        "Table 5.1: AI techniques used in the implemented system.",
        col_widths=[2.05, 1.8, 2.65],
        font_size=9.2,
    )

    add_h2(doc, "5.2 Software Used")
    add_bullet(doc, "Programming languages:", "Python 3.13.12 (backend & ML), JavaScript ES2022 / JSX (frontend), Windows Batch (launcher).")
    add_bullet(doc, "AI / ML libraries:", "PyTorch 2.16.0+cpu, Hugging Face Transformers 5.27.1, Datasets 5.2.0, SentencePiece 0.2.3, Accelerate 1.16.0, scikit-learn 1.10.0.")
    add_bullet(doc, "Data & visualization:", "pandas 3.1.2, NumPy 2.5.5, PyArrow 26.0.1, Matplotlib 3.11.2, python-docx (report generation).")
    add_bullet(doc, "Backend & testing:", "FastAPI 0.168.4, Uvicorn 0.58.0, Pydantic 2.14.4, httpx 0.29.0, pytest 9.2.0.")
    add_bullet(doc, "Frontend & browser APIs:", "React 18.3.1, Vite 6.4.6, Node.js v24.15.0, npm 11.18.0, Web SpeechSynthesis API [12].")
    add_bullet(doc, "Tools & version control:", "Visual Studio Code, Git 2.53.0, GitHub (ua1891/SpeakEase-AI), Google Colab (optional T4 GPU notebook).")

    add_h2(doc, "5.3 Hardware Used")
    add_bullet(doc, "Processor:", "12 logical CPU cores (local student laptop).")
    add_bullet(doc, "Memory (RAM):", "8.08 GB total system RAM (~0.9–2.5 GB available during training).")
    add_bullet(doc, "GPU / Accelerator:", "None (CUDA: False); all reported metrics were measured strictly on CPU.")
    add_bullet(doc, "Storage:", "Local SSD storing raw Hugging Face datasets (~113 MB), processed CSV/JSONL splits (~17 MB), LSTM checkpoint, and T5-Small weights (~231 MB each for pretrained and fine-tuned).")

    # ===================== CHAPTER 6: IMPLEMENTATION =====================
    add_h1(doc, "6. IMPLEMENTATION", page_break=True)

    add_h2(doc, "6.1 System Modules")
    mod_rows = [
        ["src/inspect_raw.py", "Audits raw splits, languages, leakage, meta-descriptions", "data/raw/*", "evaluation/raw_data_audit.json"],
        ["src/clean_data.py", "Filters English, meta-text, ASCII, length, duplicates", "data/raw/*", "data/processed/*_clean.csv"],
        ["src/build_splits.py", "Union-Find 70/15/15 grouped splits & task pair builder", "*_clean.csv", "train/val/test JSONL+CSV"],
        ["src/baselines.py", "Trigram backoff & IDF-weighted retrieval + rubric metrics", "train split", "week1_baseline_results.json"],
        ["src/lstm_model.py", "Vocabulary, left-padded Dataset, NextWordLSTM class", "prefix/word lists", "Token IDs & logit tensors"],
        ["src/train_lstm.py", "Trains LSTM-128, saves best checkpoint & loss curve", "next_word_train/val", "models/lstm/best_lstm.pt"],
        ["src/train_t5.py", "Fine-tunes T5-Small (smoke/cpu/full modes)", "train/val_pairs", "models/t5_small_aac/"],
        ["src/predict.py", "Unified inference engine with 120-char cap & fallbacks", "text, task, top_k", "Top-3 JSON + latency"],
        ["src/evaluate_week4.py", "Final untouched test eval + 20 scripted trials", "test split, 50 frozen", "week4_final_metrics.json"],
        ["backend/main.py", "FastAPI service (/health, /predict-word, /generate)", "HTTP JSON", "Validated JSON response"],
        ["frontend/src/App.jsx", "Accessible UI, 16 symbols, SpeechSynthesis, auto-retry", "User clicks/text", "Editable confirmed speech"],
        ["start_app.bat", "One-click Windows launcher waiting for /health", "Double-click", "Opens ready localhost:5173"],
    ]
    add_styled_table(
        doc,
        ["Module / File", "Purpose", "Input", "Output"],
        mod_rows,
        "Table 6.1: Implemented modules of SpeakEase AI.",
        col_widths=[1.55, 2.35, 1.2, 1.4],
        font_size=8.6,
    )

    add_h2(doc, "6.2 Key Code")
    add_code_block(
        doc,
        """class NextWordLSTM(nn.Module):
    def __init__(self, vocab_size, embedding_dim=128, hidden_dim=128, dropout=0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=PAD_ID)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers=1, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, input_ids):
        emb = self.embedding(input_ids)            # (B, T=6, E=128)
        out, _ = self.lstm(emb)                    # (B, T=6, H=128)
        return self.fc(self.dropout(out[:, -1, :]))  # (B, V=3717)""",
        "Listing 6.1: PyTorch LSTM next-word architecture (src/lstm_model.py).",
    )
    add_body(
        doc,
        "Listing 6.1 implemented the left-padded next-word model. Because sequences were "
        "left-padded with PAD_ID=0, slicing out[:, -1, :] always extracted the hidden state "
        "corresponding to the user’s most recently typed word, eliminating dynamic packing overhead."
    )

    add_code_block(
        doc,
        """dec = tokenizer(text_target=targets, max_length=48, padding="max_length",
                truncation=True, return_tensors="pt")
labels = dec["input_ids"].clone()
labels[labels == tokenizer.pad_token_id] = -100  # ignored by CrossEntropyLoss

seqs = model.generate(**enc, max_new_tokens=36, num_beams=4,
                      num_return_sequences=3, no_repeat_ngram_size=2,
                      early_stopping=True)""",
        "Listing 6.2: T5-Small label masking and beam-search decoding (src/train_t5.py).",
    )
    add_body(
        doc,
        "Listing 6.2 prevented T5-Small from wasting capacity predicting padding tokens by "
        "setting pad label IDs to −100, and applied beam search with bigram repetition blocking "
        "to produce up to three distinct English sentences per input."
    )

    add_code_block(
        doc,
        """@app.post("/generate", response_model=PredictionResponse)
def generate(payload: GenerateRequest) -> PredictionResponse:
    predictor = get_predictor()
    result = predictor.generate_sentences(
        payload.text, task=payload.task, top_k=payload.top_k
    )
    used = str(result["model_used"])
    return PredictionResponse(
        suggestions=result["suggestions"], model_used=used,
        latency_ms=float(result["latency_ms"]),
        is_fallback="fallback" in used,
        notice="Showing fixed quick phrases..." if not payload.text.strip() else None,
    )""",
        "Listing 6.3: FastAPI /generate endpoint with Pydantic validation and zero input logging (backend/main.py).",
    )
    add_body(
        doc,
        "Listing 6.3 reused a single startup-loaded SpeakEasePredictor instance across requests, "
        "enforced the 120-character limit and allowed task literals via Pydantic, and never "
        "logged or saved raw user input text."
    )

    add_h2(doc, "6.3 User Interface")
    add_body(
        doc,
        "Figures 6.1 and 6.2 show the actual running React/Vite interface captured during live "
        "local testing. The left panel provided mode selection, task switching, text entry "
        "(with character counter), Generate/Undo/Clear buttons, and 16 large labelled symbol "
        "buttons. The right panel displayed up to three clickable suggestions, the editable "
        "Selected Message review box, SPEAK/STOP confirmation buttons, and six offline quick "
        "phrases."
    )
    add_figure(doc, FIG_DIR / "fig_6_1_ui_compose.png",
               "Figure 6.1: Initial interface state prior to startup auto-retry fix, illustrating the offline fallback badge while manual typing and Quick Phrases remained available.", width_in=5.85)
    add_figure(doc, FIG_DIR / "fig_6_2_live_ui_online.png",
               "Figure 6.2: Live SpeakEase AI interface after launch fix, showing API Online, LSTM: Ready, T5: Ready, and real T5-Small outputs for “need water tired” (538.4 ms).", width_in=5.85)

    add_h2(doc, "6.4 Challenges and Solutions")
    ch_rows = [
        ["100% AAC raw train/test conversation overlap", "Combined both raw splits and applied Union-Find grouping on (batch, lang, conv_id) and norm_target.", "Eliminated all leakage (0 overlap verified by pytest)."],
        ["512 third-person meta-description targets", "Added regex filters removing action labels (e.g., “Expressing…”).", "Improved fluency of speakable first-person targets."],
        ["Slow HF downloads (~67–179 KB/s) & 8 GB RAM swap", "Used resumable curl.exe HTTPS download; tuned T5 to batch=2×grad_accum=2.", "Avoided OOM swapping; steady 1.7 s/step training."],
        ["Stale “API Offline” badge on launch", "Measured 36 s model boot; updated start_app.bat to poll /health and App.jsx to auto-retry every 3 s.", "Browser opens directly to API Online, LSTM/T5 Ready."],
        ["npm native binary cleanup error on Windows", "Repaired @rollup/rollup-win32-x64-msvc and @esbuild/win32-x64 and verified vite build.", "Clean production bundle built in 0.97 s."],
    ]
    add_styled_table(
        doc,
        ["Challenge Faced", "Solution Applied", "Measured Effect"],
        ch_rows,
        "Table 6.2: Key implementation challenges and applied solutions.",
        col_widths=[1.95, 2.55, 2.0],
        font_size=8.9,
    )

    # ===================== CHAPTER 7: RESULTS AND DISCUSSION =====================
    add_h1(doc, "7. RESULTS AND DISCUSSION", page_break=True)

    add_h2(doc, "7.1 Experimental Setup")
    add_body(
        doc,
        "All final metrics were measured strictly once on frozen model configurations using "
        "random seed 42 on the local CPU laptop (12 logical cores, 8.08 GB RAM, PyTorch "
        "2.16.0+cpu). Next-word models were evaluated on all 10,348 untouched held-out pairs "
        "from next_word_test.csv. Sentence-expansion models were evaluated on the exact same "
        "50 frozen held-out test prompts (evaluation/frozen_test_prompts.csv) spanning six "
        "stratified categories: negation (10), quantity (8), question (8), prefix completion "
        "(8), CommonGen concepts (8), and general AAC (8). Keyword retrieval was additionally "
        "benchmarked on all 1,500 test pairs. Neither the test split nor the 50 frozen prompts "
        "were inspected for hyperparameter tuning or prompt engineering."
    )

    add_h2(doc, "7.2 Training Results")
    add_body(
        doc,
        "Before training on real AAC text, a Day 2 learning-rate sanity check on a synthetic "
        "4-class intent task confirmed proper backpropagation behavior (Figure 7.1): SGD at "
        "lr=0.001 stalled at 16.7% validation accuracy, whereas SGD lr=0.1 reached 93.1% and "
        "Adam lr=0.01 reached 94.4%."
    )
    add_figure(doc, EVAL_DIR / "day2_pytorch_lr_comparison.png",
               "Figure 7.1: Day 2 PyTorch training and validation loss curves across learning rates.", width_in=6.0)

    add_body(
        doc,
        "For the real next-word LSTM-128 (Figure 7.2), training loss fell steadily across all "
        "8 epochs (6.3234 → 3.7676), while validation loss reached its minimum at epoch 6 "
        "(4.9485; top-1 17.14%, top-3 28.22%) before edging upward in epochs 7–8 (4.9631 and "
        "4.9659), indicating mild overfitting. Selecting the epoch 6 checkpoint prevented "
        "overfitting. For T5-Small (local CPU run, 400 pairs), epoch 1 dropped training loss "
        "from 4.7911 to 2.8988 (val loss 2.0970), and epoch 2 improved both training loss "
        "(2.1743) and validation loss (2.0420), showing no overfitting within two epochs."
    )
    add_figure(doc, EVAL_DIR / "day7_lstm_loss.png",
               "Figure 7.2: PyTorch LSTM-128 loss and validation accuracy versus the trigram baseline.", width_in=6.0)

    add_h2(doc, "7.3 Held-Out Test-Set Performance")
    add_body(
        doc,
        "Because SpeakEase AI addresses NLP text generation and next-word prediction rather "
        "than image classification, Table 7.1 adapts the reporting schema (per template Table "
        "7.6) to domain-appropriate metrics alongside the proposal targets."
    )
    t71_rows = [
        ["Next-word Top-1 accuracy (n=10,348)", "Beat trigram (17.20%)", f"{nw['pytorch_lstm_128']['top1_accuracy_pct']:.2f}% (LSTM)", "Yes (+0.25 pp)"],
        ["Next-word Top-3 accuracy (n=10,348)", "Beat trigram (28.73%)", f"{nw['pytorch_lstm_128']['top3_accuracy_pct']:.2f}% (LSTM)", "No (−0.25 pp)"],
        ["Best-of-3 ROUGE-L (50 frozen prompts)", "Beat retrieval (0.3419)", f"{f50['t5_small_aac']['mean_best_of_3_rouge_l']:.4f} (T5)", "Yes (+72.3% rel.)"],
        ["Best-of-3 keyword recall (50 frozen)", "Beat retrieval (0.5726)", f"{f50['t5_small_aac']['mean_best_of_3_keyword_recall']:.4f} (T5)", "Yes (+35.5 pp)"],
        ["Lexical negation match (11 neg. cases)", "Retain negation cues", f"{f50['t5_small_aac']['negation_preservation_pct']:.1f}%*", "Yes (lexical)*"],
        ["T5-Small median / p95 latency (CPU)", "Responsive (< 2,000 ms)", f"{f50['t5_small_aac']['median_latency_ms']:.1f} / {f50['t5_small_aac']['p95_latency_ms']:.1f} ms", "Yes"],
        ["Action savings — accept as-is (20 trials)", "≥ 30% mean reduction", f"{act['mean_ai_accept_savings_pct']:.2f}%", "Yes (accept-mode)"],
        ["Action savings — exact wording (20 trials)", "≥ 30% mean reduction", f"{act['mean_t5_exact_savings_pct']:.2f}%", "No (see Sec. 7.6)"],
    ]
    add_styled_table(
        doc,
        ["Metric (Held-Out Test)", "Target / Baseline", "Result Obtained", "Target Met?"],
        t71_rows,
        "Table 7.1: Overall held-out test performance (*lexical match does not guarantee semantic intent).",
        col_widths=[2.35, 1.55, 1.5, 1.1],
        font_size=8.9,
    )

    add_h2(doc, "7.4 Category-Wise Sentence Performance")
    cat_rows = []
    for cat, vals in f50["by_category"].items():
        gain = vals["t5_rouge_l"] - vals["retrieval_rouge_l"]
        cat_rows.append([
            cat.replace("_", " ").title(),
            str(vals["count"]),
            f"{vals['retrieval_rouge_l']:.4f}",
            f"{vals['t5_rouge_l']:.4f}",
            f"+{gain:.4f}",
            f"{vals['t5_kw_recall']*100:.1f}%",
        ])
    add_styled_table(
        doc,
        ["Category", "n", "Retrieval ROUGE-L", "T5-Small ROUGE-L", "Delta", "T5 KW Recall"],
        cat_rows,
        "Table 7.2: Category-wise best-of-3 performance on the 50 frozen held-out test prompts.",
        col_widths=[1.65, 0.45, 1.2, 1.2, 0.85, 1.15],
        font_size=9.0,
    )
    add_body(
        doc,
        "Table 7.2 showed that T5-Small outperformed keyword retrieval across every single "
        "category, with the largest ROUGE-L gains on quantity (+0.3490), negation (+0.3092), "
        "and question (+0.2911) prompts. CommonGen concept sets remained the hardest category "
        "(0.3729) because caption-style targets differed structurally from conversational AAC "
        "utterances."
    )

    add_h2(doc, "7.5 Comparison of Implemented Models")
    cmp_rows = [
        ["Trigram Backoff N-gram", "Next word (n=10,348)", f"Top-1: {nw['trigram_backoff_ngram']['top1_accuracy_pct']:.2f}% / Top-3: {nw['trigram_backoff_ngram']['top3_accuracy_pct']:.2f}%", f"{nw['trigram_backoff_ngram']['median_latency_ms']:.4f} ms", "< 2 s (counts)"],
        ["PyTorch LSTM-128", "Next word (n=10,348)", f"Top-1: {nw['pytorch_lstm_128']['top1_accuracy_pct']:.2f}% / Top-3: {nw['pytorch_lstm_128']['top3_accuracy_pct']:.2f}%", f"{nw['pytorch_lstm_128']['median_latency_ms']:.3f} ms", "170.3 s"],
        ["Keyword Retrieval (full)", "Sentence (n=1,500)", f"ROUGE-L: {ret_all['mean_best_of_3_rouge_l']:.4f} / KW: {ret_all['mean_best_of_3_keyword_recall']:.4f}", f"{ret_all['median_latency_ms']:.3f} ms", "< 1 s (index)"],
        ["Keyword Retrieval (50)", "Sentence (n=50 frozen)", f"ROUGE-L: {f50['keyword_retrieval_baseline']['mean_best_of_3_rouge_l']:.4f} / KW: {f50['keyword_retrieval_baseline']['mean_best_of_3_keyword_recall']:.4f}", f"{f50['keyword_retrieval_baseline']['median_latency_ms']:.3f} ms", "< 1 s (index)"],
        ["T5-Small AAC (50)", "Sentence (n=50 frozen)", f"ROUGE-L: {f50['t5_small_aac']['mean_best_of_3_rouge_l']:.4f} / KW: {f50['t5_small_aac']['mean_best_of_3_keyword_recall']:.4f}", f"{f50['t5_small_aac']['median_latency_ms']:.1f} ms", "735.9 s"],
    ]
    add_styled_table(
        doc,
        ["Model", "Task & Test Size", "Primary Test Metrics", "Median Latency", "Train / Fit Time"],
        cmp_rows,
        "Table 7.3: Side-by-side comparison of baseline and neural models on held-out test data.",
        col_widths=[1.45, 1.3, 1.95, 0.9, 0.9],
        font_size=8.6,
    )
    add_figure(doc, FIG_DIR / "fig_7_3_model_comparison.png",
               "Figure 7.3: Held-out test comparison between neural models and statistical baselines.", width_in=6.3)

    add_h2(doc, "7.6 Action-Saving Evaluation (20 Scripted Trials)")
    add_body(
        doc,
        "Using the 20 matched communication trials defined in the training plan, Table 7.4 and "
        "Figure 7.4 report deterministic physical action counts (no clinical human-subject "
        "claim). Accepting the best AI suggestion as-is required a mean of 14.15 actions "
        "versus 26.90 manual actions—a 45.21% mean saving, exceeding the 30% proposal target. "
        "Under the much stricter exact-wording edit penalty (character Levenshtein distance to "
        "match the exact reference sentence), T5-Small averaged 27.15 actions (−0.88%, positive "
        "on 11/20 trials), still substantially outperforming keyword retrieval at 31.35 actions "
        "(−18.74%)."
    )
    act_sample_rows = []
    for _, r in actions_df.iloc[[0, 1, 2, 3, 5, 6, 7, 10, 12, 19]].iterrows():
        act_sample_rows.append([
            f"T{int(r['trial'])}",
            str(r["short_input"]),
            str(r["t5_best_suggestion"]),
            str(int(r["manual_actions"])),
            f"{int(r['ai_accept_actions'])} ({r['ai_accept_savings_pct']:+.1f}%)",
            f"{int(r['t5_exact_actions'])} ({r['t5_exact_savings_pct']:+.1f}%)",
        ])
    add_styled_table(
        doc,
        ["Trial", "Short Input", "Best T5 Suggestion", "Manual", "Accept-As-Is", "Exact-Edit"],
        act_sample_rows,
        "Table 7.4: Ten illustrative rows from the 20 matched scripted action-saving trials (full log in evaluation/week4_action_savings_20_trials.csv).",
        col_widths=[0.5, 1.15, 2.05, 0.65, 1.05, 1.1],
        font_size=8.4,
    )
    add_figure(doc, FIG_DIR / "fig_7_4_action_savings.png",
               "Figure 7.4: Per-trial action savings across all 20 matched scripted communication scenarios.", width_in=6.3)

    add_h2(doc, "7.7 Comparison with Existing Work")
    ext_rows = [
        ["Cai et al. (2024) [2]", "Large LLM (cloud)", "Turk Dialogues / 2 ALS users", "29–60% faster text entry"],
        ["Shen et al. (2022) [3]", "GPT-2 (KWickChat)", "PersonaChat", "Median 4/5 judge rating"],
        ["Lin et al. (2020) [5]", "T5 (full CommonGen)", "CommonGen (77k)", "31.6 SPICE (human 63.5)"],
        ["This project (SpeakEase AI)", "T5-Small (400 pairs, CPU) + LSTM-128", "AAC + CommonGen (9,997 splits)", "0.5892 ROUGE-L; 45.2% accept savings*"],
    ]
    add_styled_table(
        doc,
        ["Study", "Technique / Scale", "Dataset / Context", "Reported Result"],
        ext_rows,
        "Table 7.5: Indicative comparison with existing work (*datasets, metrics, and user setups differ).",
        col_widths=[1.6, 1.75, 1.55, 1.6],
        font_size=8.6,
    )
    add_body(
        doc,
        "Because datasets, metrics, and participant designs differed across studies, Table 7.5 "
        "is strictly indicative. Notably, SpeakEase AI ran entirely on local CPU hardware "
        "without external APIs while still achieving large gains over retrieval baselines."
    )

    add_h2(doc, "7.8 Sample Outputs and Error Analysis")
    err_rows = [
        ["Good (Trial 6)", "need two pillows", "I need two pillows.", "Exact match (ROUGE-L 1.00); retrieval gave “Around two o’clock.”"],
        ["Good (Trial 7)", "want home", "I want to go home.", "Exact match (+36.8% exact savings); fluent polite output."],
        ["Good (FP-03)", "sad peaceful no more struggle", "Sad, peaceful, no more struggle.", "Preserved negation & meaning (ROUGE-L 0.91 vs. 0.44 retrieval)."],
        ["Weak (Trial 3)", "open window", "open window to open.", "Verb repetition due to small 400-pair fine-tune; lacked “Please”."],
        ["Weak (Trial 5)", "call mother", "Call mother to call her.", "Redundant phrasing; still kept core keywords (needs more data)."],
        ["Error (FP-17)", "prefix: I am", "I am a student at the Univ. of Michigan.", "Under-specified 2-word prefix caused hallucinated entity."],
    ]
    add_styled_table(
        doc,
        ["Case", "Input Prompt", "T5-Small Output", "Error Analysis / Observation"],
        err_rows,
        "Table 7.6: Representative correct predictions and failure cases on held-out inputs.",
        col_widths=[1.05, 1.4, 1.9, 2.15],
        font_size=8.5,
    )

    add_h2(doc, "7.9 Discussion")
    add_body(
        doc,
        "The experimental evidence answered both the problem statement and the research gap. "
        "First, neural generation dramatically outperformed static retrieval: on the 50 frozen "
        "held-out prompts, T5-Small raised best-of-3 ROUGE-L from 0.3419 to 0.5892 (+72.3% "
        "relative) and keyword recall from 0.5726 to 0.9278 (+35.5 pp) while answering in "
        "400.4 ms median CPU time. Retrieval frequently returned irrelevant sentences sharing "
        "one keyword (such as “Owls can’t even make coffee.” for “no coffee”), proving why "
        "generative models are essential for open-ended AAC expression."
    )
    add_body(
        doc,
        "Second, comparing LSTM-128 against trigram counting revealed a realistic capacity "
        "trade-off: with 46,009 next-word pairs and 3.89% OOV words, the LSTM slightly led "
        "Top-1 accuracy (+0.25 pp) while trailing Top-3 slightly (−0.25 pp) and running ~90× "
        "slower (though still under 1 ms, imperceptible to humans). Third, the action-saving "
        "gap between accept-as-is (+45.21%) and exact-wording (−0.88%) showed that users "
        "save substantial effort when short intent-equivalent suggestions are acceptable, "
        "whereas echoing keywords verbatim (e.g., “cold water.”) hurts exact-edit savings. "
        "Training T5-Small on all 6,997 pairs via the provided Colab GPU notebook is the "
        "single highest-impact next step to convert concise outputs into full polite sentences."
    )

    # ===================== CHAPTER 8: SYSTEM TESTING =====================
    add_h1(doc, "8. SYSTEM TESTING", page_break=True)

    add_h2(doc, "8.1 Testing Approach")
    add_body(
        doc,
        "End-to-end quality assurance combined 21 automated pytest checks (unit, data-leakage, "
        "model-inference, FastAPI schema, fallback, and privacy tests) with a structured manual "
        "browser walkthrough (docs/week3_test_checklist.md) verifying keyboard navigation, "
        "symbol insertion, offline behavior, and speech confirmation."
    )

    add_h2(doc, "8.2 Test Cases")
    tc_rows = [
        ["TC-01", "Health check", "GET /health", "JSON ok + model flags", "lstm_loaded=true, t5_loaded=true", "Pass"],
        ["TC-02", "Zero split leakage", "train/val/test CSVs", "0 group & target overlap", "0 overlaps asserted", "Pass"],
        ["TC-03", "Valid next word", "POST /predict-word “i would”", "3 words via LSTM", "like, love, appreciate", "Pass"],
        ["TC-04", "Valid keywords", "POST /generate “need help now”", "Up to 3 T5 sentences", "“I need help now.” (t5_small_aac)", "Pass"],
        ["TC-05", "Blank input safety", "POST /generate “   ”", "Quick phrases, no crash", "3 fixed phrases returned", "Pass"],
        ["TC-06", "Boundary 120 chars", "120×“a” text", "HTTP 200 handled", "HTTP 200 returned", "Pass"],
        ["TC-07", "Over-limit 121 chars", "121×“a” text", "HTTP 422 rejected", "HTTP 422 returned", "Pass"],
        ["TC-08", "Invalid task literal", "task=“translate”", "HTTP 422 rejected", "HTTP 422 returned", "Pass"],
        ["TC-09", "Duplicate keywords", "“water water water”", "Deduplicated top-3", "Unique outputs only", "Pass"],
        ["TC-10", "Simulated no models", "lstm=None, t5=None", "Graceful baseline fallback", "trigram / retrieval used", "Pass"],
        ["TC-11", "Privacy / no storage", "Sentinel text request", "No .db/.log files created", "No storage files found", "Pass"],
        ["TC-12", "Live UI + confirm TTS", "“need water tired” (browser)", "Online badges; no auto-TTS", "Fig. 6.2 confirmed live", "Pass"],
    ]
    add_styled_table(
        doc,
        ["ID", "Test Case", "Input", "Expected Result", "Actual Result", "Status"],
        tc_rows,
        "Table 8.1: Automated and live system test cases executed in Week 4 (21/21 pytest passed).",
        col_widths=[0.55, 1.1, 1.35, 1.25, 1.6, 0.65],
        font_size=8.2,
    )

    # ===================== CHAPTER 9: SCOPE AND LIMITATIONS =====================
    add_h1(doc, "9. SCOPE AND LIMITATIONS", page_break=True)

    add_h2(doc, "9.1 Scope")
    add_body(
        doc,
        "SpeakEase AI delivered a complete local English-only AAC research prototype. It "
        "accepted typed text (up to 120 characters), 16 labelled everyday symbol buttons, or "
        "partial prefixes; offered switchable Next-Word (LSTM-128) and Full-Sentence "
        "(T5-Small) modes; returned up to three editable suggestions; included six offline "
        "quick phrases; and spoke only user-confirmed messages through the browser’s "
        "SpeechSynthesis API. The prototype ran on a single Windows laptop via start_app.bat "
        "without databases, user accounts, or external API dependencies."
    )

    add_h2(doc, "9.2 Limitations")
    add_bullet(doc, "Synthetic dataset origin:", "AAC Conversations [7] is LLM-generated rather than recorded from real AAC users, so the reported scores do not establish clinical efficacy.")
    add_bullet(doc, "Small local T5-Small fine-tuning subset:", "Due to 8 GB RAM and slow CDN speeds, the locally evaluated T5 checkpoint trained on 400 pairs (2 epochs), causing occasional short/repetitive phrasing (Table 7.6, Trials 3 & 5) and −0.88% exact-edit savings.")
    add_bullet(doc, "Under-specified prompt hallucination:", "Very short prefixes like “I am” (FP-17) can yield fluent yet unintended guesses, reinforcing the need for mandatory human review before speech.")
    add_bullet(doc, "English-only & deterministic trials:", "No multilingual or Roman Urdu support was built, and the 20 action-saving trials used deterministic edit-distance counting rather than timed clinical participants.")
    add_bullet(doc, "No personalization or eye tracking:", "User accounts, custom phrasebooks, abbreviation expansion, and eye-gaze hardware integration remained outside the solo four-week scope.")

    # ===================== CHAPTER 10: CONCLUSION AND FUTURE WORK =====================
    add_h1(doc, "10. CONCLUSION AND FUTURE WORK", page_break=True)

    add_h2(doc, "10.1 Conclusion")
    add_body(
        doc,
        "SpeakEase AI addressed the slow, tiring nature of manual sentence composition for "
        "people with speech or motor impairments by delivering a local, privacy-preserving "
        "predictive communication prototype built with PyTorch LSTM, T5-Small, FastAPI, "
        "React/Vite, and browser SpeechSynthesis. Careful dataset engineering uncovered and "
        "eliminated 100% upstream conversation-ID overlap and 512 meta-description records, "
        "yielding 9,997 leakage-free sentence-generation pairs and 66,588 next-word pairs."
    )
    add_body(
        doc,
        "On untouched held-out tests, PyTorch LSTM-128 edged out trigram backoff on Top-1 "
        "next-word accuracy (17.45% vs. 17.20%) at 0.97 ms latency, while fine-tuned T5-Small "
        "improved best-of-3 ROUGE-L over keyword retrieval by +72.3% relative (0.5892 vs. "
        "0.3419) and raised keyword recall to 0.9278 at 400.4 ms median latency. Across 20 "
        "scripted communication trials, accepting intent-equivalent suggestions reduced actions "
        "by 45.21% (versus −0.88% under strict exact-wording edit costs). All 21 automated "
        "tests passed and the live web application worked end-to-end with one-click launch "
        "via start_app.bat."
    )

    add_h2(doc, "10.2 Achievement of Objectives")
    obj_rows = [
        ["Obj. 1: Prepare ~10,000 clean, group-disjoint pairs", "Achieved", "9,997 pairs + 66,588 next-word; Table 4.1, TC-02"],
        ["Obj. 2: Fine-tune T5-Small & train LSTM", "Partly achieved", "Both trained locally (400-pair T5 due to 8 GB RAM); Colab notebook ready; Sec. 4.5, 7.2"],
        ["Obj. 3: Compare vs. baselines & 30% action target", "Partly achieved", "Full test comparisons done; 45.21% accept-as-is vs. −0.88% exact edit; Tables 7.1–7.4"],
        ["Obj. 4: Deploy accessible React/FastAPI + TTS app", "Achieved", "16 symbols, offline phrases, confirmed TTS, start_app.bat; Figs. 6.1–6.2, Ch. 8"],
    ]
    add_styled_table(
        doc,
        ["Objective (from Section 3.2)", "Status", "Evidence"],
        obj_rows,
        "Table 10.1: Achievement of the project objectives.",
        col_widths=[2.55, 1.15, 2.8],
        font_size=9.0,
    )

    add_h2(doc, "10.3 Future Work")
    add_bullet(doc, "1. Full-dataset GPU fine-tuning:", "Run notebooks/04_colab_t5_full_training.ipynb on all 6,997 training pairs (3 epochs) to eliminate repetition on short prompts (e.g., “open window”) and expand into polite complete sentences.")
    add_bullet(doc, "2. Blind manual meaning rubric & volunteer trials:", "Conduct structured human scoring of the 50 frozen prompts and timed trials with student volunteers (never claiming clinical validation without ethics-approved AAC user studies).")
    add_bullet(doc, "3. Multilingual / Roman Urdu support:", "Fine-tune mT5-Small or bilingual corpora so local users can compose Urdu and English-mixed messages.")
    add_bullet(doc, "4. On-device quantization & caching:", "Export T5-Small to ONNX INT8 to reduce startup time from ~36 s to < 5 s and cut CPU inference latency below 150 ms.")
    add_bullet(doc, "5. Optional local phrasebook:", "Store user-approved favorite phrases solely in browser localStorage with explicit opt-in and delete controls.")

    # ===================== CHAPTER 11: REFERENCES =====================
    add_h1(doc, "11. REFERENCES", page_break=True)
    refs = [
        '[1] S. Valencia, R. Cave, K. Kallarackal, K. Seaver, M. Terry, and S. Kane, “The less I type, the better”: How AI language models can enhance or impede communication for AAC users, in Proc. ACM CHI Conf. Human Factors Comput. Syst., 2023, pp. 1–14, doi: 10.1145/3544548.3581560.',
        '[2] S. Cai et al., “Using large language models to accelerate communication for eye gaze typing users with ALS,” Nature Communications, vol. 15, Art. no. 9449, 2024, doi: 10.1038/s41467-024-53873-3.',
        '[3] J. Shen, B. Yang, J. J. Dudley, and P. O. Kristensson, “KWickChat: A multi-turn dialogue system for AAC using context-aware sentence generation by bag-of-keywords,” in Proc. ACM IUI, 2022, pp. 853–867, doi: 10.1145/3490099.3511145.',
        '[4] J. A. Pereira, D. Macêdo, C. Zanchettin, A. L. I. de Oliveira, and R. N. Fidalgo, “PictoBERT: Transformers for next pictogram prediction,” Expert Systems with Applications, vol. 202, Art. no. 117231, 2022, doi: 10.1016/j.eswa.2022.117231.',
        '[5] B. Y. Lin et al., “CommonGen: A constrained text generation challenge for generative commonsense reasoning,” in Findings of EMNLP, 2020, pp. 1823–1840, doi: 10.18653/v1/2020.findings-emnlp.165.',
        '[6] C. Raffel et al., “Exploring the limits of transfer learning with a unified text-to-text Transformer,” Journal of Machine Learning Research, vol. 21, no. 140, pp. 1–67, 2020.',
        '[7] W. Wade, “AAC Conversations Dataset,” Hugging Face, 2024. [Online]. Available: https://huggingface.co/datasets/willwade/AACConversations. [Accessed: 03-Dec-2026].',
        '[8] AllenAI, “CommonGen,” Hugging Face. [Online]. Available: https://huggingface.co/datasets/allenai/common_gen. [Accessed: 03-Dec-2026].',
        '[9] Google, “google-t5/t5-small model card,” Hugging Face. [Online]. Available: https://huggingface.co/google-t5/t5-small. [Accessed: 31-Dec-2026].',
        '[10] S. Hochreiter and J. Schmidhuber, “Long short-term memory,” Neural Computation, vol. 9, no. 8, pp. 1735–1780, 1997.',
        '[11] W3C, “Web Content Accessibility Guidelines (WCAG) 2.1 — Keyboard Accessible,” W3C Recommendation, 2023. [Online]. Available: https://www.w3.org/WAI/WCAG21/Understanding/keyboard-accessible. [Accessed: 31-Dec-2026].',
        '[12] MDN Web Docs, “SpeechSynthesis — Web Speech API,” Mozilla. [Online]. Available: https://developer.mozilla.org/en-US/docs/Web/API/SpeechSynthesis. [Accessed: 31-Dec-2026].',
    ]
    for ref in refs:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.left_indent = Inches(0.32)
        p.paragraph_format.first_line_indent = Inches(-0.32)
        p.paragraph_format.line_spacing = 1.25
        p.paragraph_format.space_after = Pt(5)
        r = p.add_run(ref)
        style_run(r, size=10.5)

    # ===================== APPENDICES =====================
    add_h1(doc, "APPENDICES", page_break=True)

    add_h2(doc, "Appendix A: Source Code and Dataset")
    add_bullet(doc, "GitHub Repository:", "https://github.com/ua1891/SpeakEase-AI")
    add_bullet(doc, "Primary Dataset:", "AAC Conversations (CC BY 4.0) — https://huggingface.co/datasets/willwade/AACConversations")
    add_bullet(doc, "Secondary Dataset:", "CommonGen (MIT) — https://huggingface.co/datasets/allenai/common_gen")
    add_bullet(doc, "Reproducibility Scripts:", "src/inspect_raw.py, src/clean_data.py, src/build_splits.py, src/baselines.py, src/train_lstm.py, src/train_t5.py, src/predict.py, src/evaluate_week4.py")
    add_bullet(doc, "Colab GPU Upgrade Notebook:", "notebooks/04_colab_t5_full_training.ipynb (trains T5-Small on all 6,997 pairs)")

    add_h2(doc, "Appendix B: User Manual")
    add_bullet(doc, "1. Requirements:", "Windows 10/11, Python 3.11+ (tested on 3.13.12), Node.js 18+ (tested on v24.15.0), modern browser (Chrome/Edge/Firefox).")
    add_bullet(doc, "2. One-Time Setup:", "Clone the repository, create .venv, install requirements.txt, and run `npm install` inside frontend/. Place trained checkpoints inside models/lstm/ and models/t5_small_aac/ (if absent, baselines act as automatic fallback).")
    add_bullet(doc, "3. Launching:", "Double-click start_app.bat in the project root. Wait ~35–40 seconds until the launcher prints “[OK] Backend API and AI models are online!” and opens http://localhost:5173.")
    add_bullet(doc, "4. Using SpeakEase AI:", "Choose “Next word” or “Full sentence” mode, type keywords or tap any of the 16 symbol buttons, and press “Generate suggestions”. Click a suggestion to append a word or load a sentence into the editable review box. Press “SPEAK (confirm)” to read aloud or “STOP” to cancel. Six fixed Quick Phrases always work even offline.")
    add_bullet(doc, "5. Running Automated Tests:", "From the repository root, run `.\\.venv\\Scripts\\python.exe -m pytest -v` (21 tests).")

    add_h2(doc, "Appendix C: Project Timeline — Planned and Actual")
    tl_rows = [
        ["Plan W1 (Proposal)", "Topic finalisation, literature review", "Approved proposal", "Completed", "On schedule"],
        ["Plan W2 / Sprint W1", "Setup, PyTorch basics, dataset audit/cleaning, 70/15/15 splits, baselines", "Clean data, 50 frozen prompts, baseline JSON", "Completed (Sprint W1)", "12 atomic commits pushed"],
        ["Plan W3–4 / Sprint W2", "LSTM-128 training, T5-Small fine-tuning, unified predict.py", "Checkpoints, loss chart, Colab notebook", "Completed (Sprint W2)", "Local T5 used 400 pairs (8 GB RAM / slow CDN)"],
        ["Plan W5 / Sprint W3", "FastAPI API, React/Vite UI, 16 symbols, confirmed TTS, start_app.bat", "Working full-stack MVP", "Completed (Sprint W3)", "Fixed 36 s startup health polling"],
        ["Plan W6–7 / Sprint W4", "Held-out eval, 20 action trials, QA tests, Final Report & slides prep", "Metrics, charts, 21 tests, Final Report", "Completed (Sprint W4)", "On schedule"],
    ]
    add_styled_table(
        doc,
        ["Week(s)", "Activity", "Deliverable", "Actual Status", "Notes / Reason for Adjustment"],
        tl_rows,
        "Table C.1: Planned and actual project timeline.",
        col_widths=[1.2, 1.75, 1.35, 1.0, 1.2],
        font_size=8.4,
    )

    try:
        doc.save(str(OUT_PATH))
        saved = OUT_PATH
    except PermissionError:
        saved = DOCS_DIR / "2025(S)-CS-83_ProjectReport_v2.docx"
        doc.save(str(saved))
    print(f"Saved Final Report -> {saved} ({saved.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
