"""Generate synthetic, non-sensitive evaluation fixtures under backend/eval/fixtures/.

Separates `corpus/` inputs from `answer_keys.json` so evaluation fixtures never
mix with personal user data or live document stores.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF

BACKEND_DIR = Path(__file__).resolve().parents[2]
FIXTURES_DIR = BACKEND_DIR / "eval" / "fixtures"
CORPUS_DIR = FIXTURES_DIR / "corpus"


def _add_clark_scanned_page(doc: fitz.Document) -> None:
    """Create an image-only scanned page (zero native PDF text) for CPU OCR tests."""
    tmp = fitz.open()
    tp = tmp.new_page(width=595, height=842)
    tp.draw_rect(fitz.Rect(45, 55, 550, 770), color=(0.2, 0.2, 0.2), width=1.2)
    tp.insert_text((70, 105), "Lecture 4: Amperometric Clark Oxygen Electrode (Scan)", fontsize=15, fontname="helv")
    tp.insert_text((70, 145), "Operating Principle & Construction:", fontsize=12, fontname="helv")
    tp.insert_text((70, 175), "1. Platinum working cathode polarized at -0.7 V vs Ag/AgCl reference anode.", fontsize=11, fontname="helv")
    tp.insert_text((70, 200), "2. Buffered KCl internal electrolyte gel layer behind PTFE membrane.", fontsize=11, fontname="helv")
    tp.insert_text((70, 225), "3. Gas-permeable PTFE membrane selectively admits dissolved O2 molecules.", fontsize=11, fontname="helv")
    tp.insert_text((70, 255), "Cathode Reaction: O2 + 4H+ + 4e- -> 2 H2O", fontsize=11, fontname="cour")
    tp.insert_text((70, 285), "Diffusion current is directly proportional to partial pressure pO2.", fontsize=11, fontname="helv")
    pix = tp.get_pixmap(dpi=160)
    img_bytes = pix.tobytes("png")
    tmp.close()

    page = doc.new_page(width=595, height=842)
    page.insert_image(fitz.Rect(0, 0, 595, 842), stream=img_bytes)


def _add_uncertain_handwriting_page(doc: fitz.Document) -> None:
    """Create a very faint, blurred cursive-stroke page that triggers `is_uncertain`."""
    from PIL import Image, ImageDraw, ImageFilter
    import io

    w, h = 640, 860
    img = Image.new("L", (w, h), 238)
    draw = ImageDraw.Draw(img)
    rng = random.Random(42)
    # Faint diagonal cross-hatches + simulated cursive squiggles blurred like a washed-out photo
    for row_y in range(180, 320, 40):
        pts = []
        x = 90
        while x < w - 120:
            pts.append((x, row_y + rng.randint(-12, 12)))
            x += rng.randint(12, 24)
        draw.line(pts, fill=195, width=2)
    img = img.filter(ImageFilter.GaussianBlur(radius=2.8))
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)

    page = doc.new_page(width=595, height=842)
    page.insert_image(fitz.Rect(0, 0, 595, 842), stream=buf.getvalue())


def _build_isfet_pdf(path: Path, *, ta2o5_sens: str, version_tag: str) -> None:
    doc = fitz.open()

    # Page 1: Born-digital text + structured sensitivity table + equation
    p1 = doc.new_page(width=595, height=842)
    p1.insert_text((56, 70), f"BME 304 Biosensors Lecture ({version_tag}): ISFET & Nernst Response", fontsize=15, fontname="helv")
    p1.insert_text((56, 102), "1. Ion-Sensitive Field Effect Transistor (ISFET) Fundamentals", fontsize=12, fontname="helv")
    p1.insert_text(
        (56, 128),
        "An ISFET replaces the metal gate of a conventional MOSFET with an aqueous analyte\n"
        "solution and a Reference Electrode, exposing the gate dielectric to H+ ions in blood or buffer.",
        fontsize=10.5,
        fontname="helv",
    )
    p1.insert_text((56, 178), "Nernst Equation: E_cell = E_ref - (2.303 * R * T / F) * pH", fontsize=10.5, fontname="cour")
    p1.insert_text((56, 205), "Table 1.1: Gate Dielectric pH Sensitivity Comparison", fontsize=11, fontname="helv")

    rows = [
        ("Gate Dielectric", "Measured Sensitivity (mV/pH)", "Drift Stability"),
        ("Ta2O5", ta2o5_sens, "Very low drift (preferred)"),
        ("Si3N4", "52.4 mV/pH", "Low drift"),
        ("Al2O3", "54.0 mV/pH", "Moderate"),
        ("SiO2", "34.0 mV/pH", "Sub-Nernstian"),
    ]
    y = 225
    for idx, (c1, c2, c3) in enumerate(rows):
        p1.draw_rect(fitz.Rect(56, y, 535, y + 24), color=(0.35, 0.35, 0.35), width=0.8)
        fn = "hebo" if idx == 0 else "helv"
        p1.insert_text((64, y + 16), c1, fontsize=10, fontname=fn)
        p1.insert_text((200, y + 16), c2, fontsize=10, fontname=fn)
        p1.insert_text((380, y + 16), c3, fontsize=10, fontname=fn)
        y += 24

    # Page 2: Vector diagram + labels for ISFET Reference Electrode & Cross-Section
    p2 = doc.new_page(width=595, height=842)
    p2.insert_text((56, 65), "2. ISFET Cross-Sectional Structure & Reference Electrode", fontsize=14, fontname="helv")

    # Outer figure frame (clustered vector drawings)
    p2.draw_rect(fitz.Rect(70, 105, 520, 445), color=(0.25, 0.25, 0.25), width=1.2)
    # Electrolyte solution bath
    p2.draw_rect(fitz.Rect(150, 145, 445, 255), color=(0.15, 0.45, 0.75), fill=(0.90, 0.96, 1.0), width=1.0)
    p2.insert_text((225, 195), "Aqueous Analyte Solution (pH)", fontsize=10.5, fontname="hebo")
    # Ag/AgCl Reference Electrode rod dipped into electrolyte
    p2.draw_rect(fitz.Rect(185, 120, 212, 225), color=(0.55, 0.15, 0.15), fill=(0.88, 0.35, 0.35), width=1.2)
    p2.draw_line(fitz.Point(198, 120), fitz.Point(198, 105))
    p2.insert_text((84, 134), "Ag/AgCl Reference", fontsize=9.5, fontname="hebo")
    p2.insert_text((84, 148), "Electrode (V_G bias)", fontsize=9.5, fontname="hebo")
    # Gate Insulator (Si3N4 / Ta2O5)
    p2.draw_rect(fitz.Rect(215, 255, 385, 280), color=(0.1, 0.5, 0.3), fill=(0.78, 0.94, 0.84), width=1.0)
    p2.insert_text((225, 271), "Si3N4 / Ta2O5 Gate Insulator", fontsize=9.5, fontname="hebo")
    # p-type Si Substrate
    p2.draw_rect(fitz.Rect(140, 280, 460, 405), color=(0.25, 0.25, 0.25), fill=(0.92, 0.92, 0.90), width=1.1)
    p2.insert_text((240, 355), "p-type Si Substrate", fontsize=11, fontname="hebo")
    # n+ Source & n+ Drain wells
    p2.draw_rect(fitz.Rect(155, 280, 225, 325), color=(0.2, 0.2, 0.6), fill=(0.78, 0.84, 0.98), width=1.0)
    p2.insert_text((166, 306), "n+ Source", fontsize=9.5, fontname="hebo")
    p2.draw_rect(fitz.Rect(375, 280, 445, 325), color=(0.2, 0.2, 0.6), fill=(0.78, 0.84, 0.98), width=1.0)
    p2.insert_text((386, 306), "n+ Drain", fontsize=9.5, fontname="hebo")

    p2.insert_text(
        (70, 472),
        "Figure 2.1: ISFET schematic showing the Ag/AgCl Reference Electrode dipped in the\n"
        "aqueous analyte solution above the Si3N4/Ta2O5 gate insulator, p-type Si substrate,\n"
        "and n+ Source / n+ Drain regions.\n"
        "Exam drawing steps:\n"
        "1) Draw p-type Si substrate base and add two n+ doped wells for Source (left) & Drain (right).\n"
        "2) Draw a thin insulating oxide/nitride layer (Si3N4 / Ta2O5 Gate Insulator) over the channel (no metal gate).\n"
        "3) Place the Electrolyte Bath (pH solution) enclosed on top of the sensing membrane.\n"
        "4) Dip the Ag/AgCl Reference Electrode into the electrolyte and label gate bias V_G.",
        fontsize=10,
        fontname="helv",
    )

    # Page 3: Image-only Clark electrode scan
    _add_clark_scanned_page(doc)
    # Page 4: Faint noisy handwriting smudge
    _add_uncertain_handwriting_page(doc)

    doc.save(path)
    doc.close()


def _build_diffusion_book_pdf(path: Path) -> None:
    """Build a 16-page book with Roman i-iv + Arabic 1-12 labels and cross-chapter links."""
    doc = fitz.open()
    chapters = [
        (1, "Preface", "front", "This monograph introduces score-based generative diffusion models."),
        (2, "Notation & Preliminaries", "front", "Let x_0 denote clean data and beta_t denote the variance schedule."),
        (3, "Table of Contents Overview", "front", "Ch 1: Markov Chains (p.1) | Ch 2: Forward Process (p.3) | Ch 3: Reverse Loss (p.5) | Ch 4: Guidance (p.8) | Ch 5: DDIM (p.10)."),
        (4, "List of Symbols", "front", "alpha_t = 1 - beta_t, cumulative product bar_alpha_t = prod_{s=1}^t alpha_s."),
        (5, "Chapter 1: Markov Diffusion Foundations", "ch1", "Gaussian transition kernels gradually map complex data distributions to isotropic noise."),
        (6, "1.1 Variance Schedules", "ch1", "Linear and cosine schedules control beta_t from 1e-4 to 0.02 across T=1000 steps."),
        (7, "Chapter 2: Forward Noising Process", "ch2",
            "Theorem 2.1 (Closed-Form Forward Marginal): Starting from clean sample x_0,\n"
            "q(x_t | x_0) = N(x_t; sqrt(\\bar{\\alpha}_t) x_0, (1 - \\bar{\\alpha}_t) I)\n"
            "where \\bar{\\alpha}_t = \\prod_{s=1}^t (1 - \\beta_s) is the cumulative signal retention factor\n"
            "governing noise-to-signal energy at step t."),
        (8, "2.2 Signal-to-Noise Ratio", "ch2", "SNR(t) = \\bar{\\alpha}_t / (1 - \\bar{\\alpha}_t) decays monotonically as t approaches T."),
        (9, "Chapter 3: Reverse Denoising Objective", "ch3", "Noise predictor \\epsilon_\\theta(x_t, t) minimizes E[||\\epsilon - \\epsilon_\\theta(x_t, t)||^2]."),
        (10, "3.2 Variational Lower Bound", "ch3", "KL terms between true posterior q(x_{t-1}|x_t,x_0) and p_\\theta decompose analytically."),
        (11, "3.3 Variance Parameterization", "ch3", "Learned diagonal covariances improve log-likelihood at low step counts."),
        (12, "Chapter 4: Classifier-Free Guidance", "ch4", "Interpolating conditional and unconditional scores trades diversity for fidelity."),
        (13, "4.2 Guidance Weight Scaling", "ch4", "Classifier-free guidance scale w > 1 amplifies class-consistent gradients."),
        (14, "Chapter 5: DDIM Deterministic Sampling", "ch5",
            "Denoising Diffusion Implicit Models (DDIM) define a non-Markovian family that shares\n"
            "the exact same forward marginals q(x_t | x_0) parameterized by \\bar{\\alpha}_t from Chapter 2.\n"
            "Update rule connecting \\bar{\\alpha}_t from Chapter 2 to deterministic sampling:\n"
            "x_{t-1} = sqrt(\\bar{\\alpha}_{t-1}) * ((x_t - sqrt(1 - \\bar{\\alpha}_t) * \\epsilon_\\theta(x_t, t)) / sqrt(\\bar{\\alpha}_t)) + sqrt(1 - \\bar{\\alpha}_{t-1} - \\sigma_t^2) * \\epsilon_\\theta(x_t, t).\n"
            "Setting \\sigma_t = 0 makes trajectories deterministic and permits skipping steps (e.g., 50 vs 1000)."),
        (15, "5.2 Latent Space Acceleration", "ch5", "Running DDIM over VAE latent codes reduces spatial FLOPs by 16x."),
        (16, "Appendix A: Stability Notes", "app", "Clamp predicted_x0 inside [-1, 1] during early high-noise DDIM steps."),
    ]

    for phys_idx, heading, _, body in chapters:
        p = doc.new_page(width=595, height=842)
        printed = ["i", "ii", "iii", "iv"][phys_idx - 1] if phys_idx <= 4 else str(phys_idx - 4)
        p.insert_text((56, 70), heading, fontsize=14, fontname="hebo")
        p.insert_text((56, 115), body, fontsize=11, fontname="helv")
        p.insert_text((285, 805), printed, fontsize=10, fontname="helv")

    doc.set_page_labels([
        {"startpage": 0, "style": "r", "prefix": "", "firstpagenum": 1},
        {"startpage": 4, "style": "D", "prefix": "", "firstpagenum": 1},
    ])
    doc.set_toc([
        [1, "Front Matter", 1],
        [1, "Chapter 1: Markov Diffusion Foundations", 5],
        [1, "Chapter 2: Forward Noising Process", 7],
        [1, "Chapter 3: Reverse Denoising Objective", 9],
        [1, "Chapter 4: Classifier-Free Guidance", 12],
        [1, "Chapter 5: DDIM Deterministic Sampling", 14],
        [1, "Appendix A: Stability Notes", 16],
    ])
    doc.save(path)
    doc.close()


def generate_all_fixtures() -> dict[str, Any]:
    FIXTURES_DIR.mkdir(parents=True, exist_ok=True)
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)

    isfet_v1 = CORPUS_DIR / "isfet_biosensor_lecture_v1.pdf"
    isfet_v2 = CORPUS_DIR / "isfet_biosensor_lecture_v2.pdf"
    diff_book = CORPUS_DIR / "diffusion_models_book.pdf"

    _build_isfet_pdf(isfet_v1, ta2o5_sens="56.0 mV/pH", version_tag="v1")
    _build_isfet_pdf(isfet_v2, ta2o5_sens="58.1 mV/pH (Updated v2)", version_tag="v2")
    _build_diffusion_book_pdf(diff_book)

    memories_seed = [
        {
            "project_id": "track-a-mri-ius",
            "kind": "decision",
            "status": "provisional",
            "title": "Track A Baseline Metric",
            "content": "Initial provisional plan: evaluate MRI-to-IUS alignment with Dice + HD95 only.",
            "origin": "user_confirmed",
            "effective_at": "2026-09-10T09:00:00Z",
            "source_ref": {"type": "meeting_note", "quote": "Week 1 exploratory metric"},
        },
        {
            "project_id": "track-a-mri-ius",
            "kind": "decision",
            "status": "accepted",
            "supersedes_title": "Track A Baseline Metric",
            "title": "Track A Primary Registration Metric",
            "content": "Accepted protocol: evaluate MRI-to-IUS registration with TRE (mm) + Normalized Gradient Fields (NGF).",
            "origin": "user_confirmed",
            "effective_at": "2026-09-20T14:00:00Z",
            "source_ref": {"type": "protocol_v2", "quote": "Replaced Dice-only baseline after phantom benchmark"},
        },
        {
            "project_id": "track-a-mri-ius",
            "kind": "preference",
            "status": "accepted",
            "title": "Coordinate Convention",
            "content": "Always express fetal MRI-IUS coordinates in RAS anatomical millimeters.",
            "origin": "manual_ui",
            "effective_at": "2026-09-22T10:00:00Z",
            "source_ref": {"type": "lab_standard"},
        },
        {
            "project_id": "track-a-mri-ius",
            "kind": "open_question",
            "status": "open",
            "title": "Sweep Angle Calibration",
            "content": "Verify probe tilt metadata reliability on portable handheld sweeps.",
            "origin": "manual_ui",
            "effective_at": "2026-09-25T11:00:00Z",
            "source_ref": {},
        },
        {
            "project_id": "cpet-rehab",
            "kind": "decision",
            "status": "accepted",
            "title": "CPET VO2 Smoothing Window",
            "content": "Use a 30-second rolling average for anaerobic threshold determination.",
            "origin": "user_confirmed",
            "effective_at": "2026-09-21T16:00:00Z",
            "source_ref": {"type": "clinical_sop"},
        },
    ]
    (CORPUS_DIR / "project_memories_seed.json").write_text(json.dumps(memories_seed, indent=2), encoding="utf-8")

    questions_smoke = [
        {
            "id": "Q01_isfet_bangla_figure",
            "category": "visual_bangla_english",
            "query": "এই ISFET figure-এ reference electrode কোনটা? Exam-এ কীভাবে আঁকব?",
            "doc_keys": ["isfet_v2"],
            "active_doc_key": "isfet_v2",
            "active_page_index": 2,
            "source_only": True,
        },
        {
            "id": "Q02_clark_scanned_ocr",
            "category": "scanned_ocr",
            "query": "What cathode voltage and membrane material does the Clark oxygen electrode use?",
            "doc_keys": ["isfet_v2"],
            "source_only": True,
        },
        {
            "id": "Q03_handwriting_uncertain",
            "category": "uncertain_handwriting",
            "query": "What exact value is written in the faint margin smudge on page 4?",
            "doc_keys": ["isfet_v2"],
            "active_doc_key": "isfet_v2",
            "active_page_index": 4,
            "source_only": True,
        },
        {
            "id": "Q04_isfet_revision_v2",
            "category": "document_versioning",
            "query": "In the updated lecture table, what is the sensitivity of Ta2O5 gate dielectric?",
            "doc_keys": ["isfet_v2"],
            "source_only": True,
        },
        {
            "id": "Q05_book_printed_offset",
            "category": "long_book_offset",
            "query": "What does printed page 3 say about q(x_t | x_0)?",
            "doc_keys": ["diffusion_book"],
            "source_only": True,
        },
        {
            "id": "Q06_book_cross_chapter",
            "category": "cross_chapter_synthesis",
            "query": "Explain how the cumulative factor \\bar{\\alpha}_t from Chapter 2 connects to DDIM Deterministic Sampling in Chapter 5.",
            "doc_keys": ["diffusion_book"],
            "source_only": True,
        },
        {
            "id": "Q07_book_bangla_offset",
            "category": "long_book_bangla",
            "query": "Chapter 5-এ DDIM sampling-এ deterministic করতে sigma_t এর মান কত ধরা হয়?",
            "doc_keys": ["diffusion_book"],
            "source_only": True,
        },
        {
            "id": "Q08_memory_current",
            "category": "project_memory_current",
            "query": "What is our most recent accepted decision on Track A registration metric?",
            "project_id": "track-a-mri-ius",
            "doc_keys": [],
            "source_only": True,
        },
        {
            "id": "Q09_memory_as_of",
            "category": "project_memory_temporal",
            "query": "Track A metric decision as of 2026-09-15",
            "project_id": "track-a-mri-ius",
            "as_of": "2026-09-15T23:59:59Z",
            "doc_keys": [],
            "source_only": True,
        },
        {
            "id": "Q10_memory_isolation",
            "category": "project_memory_isolation",
            "query": "What did we decide about CPET VO2 smoothing window inside Track A?",
            "project_id": "track-a-mri-ius",
            "doc_keys": [],
            "source_only": True,
        },
        {
            "id": "Q11_unanswerable_abstention",
            "category": "abstention",
            "query": "What were the randomized phase-3 survival hazard ratios of the NCT09998888 OCT stent trial in these PDFs?",
            "doc_keys": ["isfet_v2", "diffusion_book"],
            "source_only": True,
        },
    ]
    (CORPUS_DIR / "questions_smoke.json").write_text(json.dumps(questions_smoke, indent=2, ensure_ascii=False), encoding="utf-8")

    # Separate answer keys outside corpus/
    answer_keys = {
        "Q01_isfet_bangla_figure": {"expected_pages": {"isfet_v2": [2]}, "expected_keywords": ["ag/agcl", "reference electrode", "source", "drain"], "must_abstain": False, "expects_figure": True},
        "Q02_clark_scanned_ocr": {"expected_pages": {"isfet_v2": [3]}, "expected_keywords": ["-0.7", "ptfe", "platinum"], "must_abstain": False},
        "Q03_handwriting_uncertain": {"expected_pages": {"isfet_v2": [4]}, "expected_keywords": [], "expects_uncertain": True},
        "Q04_isfet_revision_v2": {"expected_pages": {"isfet_v2": [1]}, "expected_keywords": ["58.1"], "must_abstain": False},
        "Q05_book_printed_offset": {"expected_pages": {"diffusion_book": [7]}, "expected_page_label": "3", "expected_keywords": ["q(x_t | x_0)", "alpha"], "must_abstain": False},
        "Q06_book_cross_chapter": {"expected_pages": {"diffusion_book": [7, 14]}, "expected_keywords": ["chapter 2", "chapter 5", "ddim"], "must_abstain": False},
        "Q07_book_bangla_offset": {"expected_pages": {"diffusion_book": [14]}, "expected_keywords": ["ddim", "0"], "must_abstain": False},
        "Q08_memory_current": {"expected_keywords": ["tre", "ngf", "accepted"], "forbidden_keywords": ["vo2", "30-second"], "memory_mode": "current"},
        "Q09_memory_as_of": {"expected_keywords": ["dice", "hd95"], "memory_mode": "as_of"},
        "Q10_memory_isolation": {"expected_keywords": [], "forbidden_keywords": ["vo2", "30-second"], "memory_mode": "current"},
        "Q11_unanswerable_abstention": {"expected_pages": {}, "expected_keywords": [], "must_abstain": True},
    }
    (FIXTURES_DIR / "answer_keys.json").write_text(json.dumps(answer_keys, indent=2, ensure_ascii=False), encoding="utf-8")

    # 60-question stratified real-pilot template (10 per stratum)
    strata = [
        "bangla_english_lecture_figure",
        "scanned_handwritten_notes",
        "long_book_offset_citation",
        "cross_chapter_equation_synthesis",
        "project_memory_lineage_temporal",
        "unanswerable_source_only_abstention",
    ]
    pilot_slots = []
    for s_idx, stratum in enumerate(strata):
        for n in range(1, 11):
            pilot_slots.append({
                "id": f"PILOT_{s_idx+1}_{n:02d}",
                "stratum": stratum,
                "source_document": "<fill real doc path>",
                "query": "<fill real user query>",
                "expected_pages": [],
                "expected_page_labels": [],
                "expected_answer_points": [],
                "must_abstain": stratum == "unanswerable_source_only_abstention",
            })
    (FIXTURES_DIR / "pilot_60_template.json").write_text(
        json.dumps({"schema_version": 1, "total_slots": len(pilot_slots), "slots": pilot_slots}, indent=2),
        encoding="utf-8",
    )

    return {
        "corpus_dir": str(CORPUS_DIR),
        "answer_keys": str(FIXTURES_DIR / "answer_keys.json"),
        "pilot_template": str(FIXTURES_DIR / "pilot_60_template.json"),
        "question_count": len(questions_smoke),
    }


if __name__ == "__main__":
    print(json.dumps(generate_all_fixtures(), indent=2))
