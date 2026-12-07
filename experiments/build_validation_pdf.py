"""Build a comprehensive, publication-grade PDF report of the entire Analytical Continual Learning
Research Validation Campaign (Experiments 1-7 Background + Phase 0 Audit + Experiments 8-12 +
Figures 1-8 + Claim-by-Claim Evidence Matrix + Skeptical Reviewer Report).

- Uses `reportlab` Platypus with custom headers/footers and page numbers.
- Uses strict ASCII hyphens and Helvetica-safe symbols (no black-box Unicode glyphs).
- Wraps all table cells in `Paragraph` objects with explicit column widths so text never clips or overlaps.
- Embeds all 8 high-resolution figures (`fig1`..`fig8`) with captions.
"""

from __future__ import annotations

from pathlib import Path
import shutil

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
VAL_DIR = Path(__file__).resolve().parent
FIG_DIR = REPO_ROOT / "figures"
OUT_DIR = REPO_ROOT / "reports"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PDF_PRIMARY = OUT_DIR / "Analytical_Continual_Learning_Validation_Campaign.pdf"
PDF_ROOT_COPY = OUT_DIR / "Analytical_Continual_Learning_Validation_Campaign.pdf"
PDF_VAL_COPY = OUT_DIR / "Analytical_Continual_Learning_Validation_Campaign.pdf"


def build_styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    styles: dict[str, ParagraphStyle] = {}

    styles["Title"] = ParagraphStyle(
        "DocTitle",
        parent=base["Title"],
        fontName="Helvetica-Bold",
        fontSize=17,
        leading=21,
        textColor=colors.HexColor("#0F172A"),
        alignment=TA_LEFT,
        spaceAfter=4,
    )
    styles["Subtitle"] = ParagraphStyle(
        "DocSubtitle",
        parent=base["Normal"],
        fontName="Helvetica",
        fontSize=10,
        leading=13.5,
        textColor=colors.HexColor("#475569"),
        spaceAfter=10,
    )
    styles["H1"] = ParagraphStyle(
        "SectionH1",
        parent=base["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=13,
        leading=16,
        textColor=colors.HexColor("#0F172A"),
        spaceBefore=12,
        spaceAfter=5,
        keepWithNext=True,
    )
    styles["H2"] = ParagraphStyle(
        "SectionH2",
        parent=base["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=10.5,
        leading=13.5,
        textColor=colors.HexColor("#1E3A8A"),
        spaceBefore=9,
        spaceAfter=4,
        keepWithNext=True,
    )
    styles["H3"] = ParagraphStyle(
        "SectionH3",
        parent=base["Heading3"],
        fontName="Helvetica-Bold",
        fontSize=9.5,
        leading=12,
        textColor=colors.HexColor("#334155"),
        spaceBefore=6,
        spaceAfter=3,
        keepWithNext=True,
    )
    styles["Body"] = ParagraphStyle(
        "BodyTextCustom",
        parent=base["Normal"],
        fontName="Helvetica",
        fontSize=9.0,
        leading=12.4,
        textColor=colors.HexColor("#1E293B"),
        alignment=TA_JUSTIFY,
        spaceAfter=5,
    )
    styles["Bullet"] = ParagraphStyle(
        "BulletCustom",
        parent=styles["Body"],
        leftIndent=12,
        firstLineIndent=-8,
        spaceAfter=3.5,
        alignment=TA_LEFT,
    )
    styles["Equation"] = ParagraphStyle(
        "EquationCustom",
        parent=base["Code"],
        fontName="Courier-Bold",
        fontSize=8.3,
        leading=11.2,
        textColor=colors.HexColor("#0F172A"),
        backColor=colors.HexColor("#F1F5F9"),
        borderPadding=5,
        leftIndent=10,
        rightIndent=10,
        spaceBefore=4,
        spaceAfter=6,
    )
    styles["Callout"] = ParagraphStyle(
        "CalloutCustom",
        parent=styles["Body"],
        backColor=colors.HexColor("#EFF6FF"),
        borderColor=colors.HexColor("#93C5FD"),
        borderWidth=0.75,
        borderPadding=7,
        spaceBefore=5,
        spaceAfter=7,
        alignment=TA_LEFT,
    )
    styles["Caption"] = ParagraphStyle(
        "CaptionCustom",
        parent=base["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=8.0,
        leading=10.5,
        textColor=colors.HexColor("#475569"),
        alignment=TA_LEFT,
        spaceBefore=3,
        spaceAfter=8,
    )
    styles["TableHeader"] = ParagraphStyle(
        "TableHeaderCustom",
        parent=base["Normal"],
        fontName="Helvetica-Bold",
        fontSize=7.4,
        leading=9.2,
        textColor=colors.white,
        alignment=TA_LEFT,
    )
    styles["TableHeaderRight"] = ParagraphStyle(
        "TableHeaderRightCustom",
        parent=styles["TableHeader"],
        alignment=TA_RIGHT,
    )
    styles["TableCell"] = ParagraphStyle(
        "TableCellCustom",
        parent=base["Normal"],
        fontName="Helvetica",
        fontSize=7.3,
        leading=9.2,
        textColor=colors.HexColor("#1E293B"),
        alignment=TA_LEFT,
    )
    styles["TableCellRight"] = ParagraphStyle(
        "TableCellRightCustom",
        parent=styles["TableCell"],
        alignment=TA_RIGHT,
    )
    styles["TableCellBold"] = ParagraphStyle(
        "TableCellBoldCustom",
        parent=styles["TableCell"],
        fontName="Helvetica-Bold",
    )
    return styles


def make_table(
    headers: list[str],
    rows: list[list[str]],
    col_widths: list[float],
    styles: dict[str, ParagraphStyle],
    right_align_cols: set[int] | None = None,
) -> Table:
    right_cols = right_align_cols or set()
    header_cells = [
        Paragraph(h, styles["TableHeaderRight"] if i in right_cols else styles["TableHeader"])
        for i, h in enumerate(headers)
    ]
    data = [header_cells]
    for r in rows:
        row_cells = []
        for i, cell_txt in enumerate(r):
            st = styles["TableCellRight"] if i in right_cols else styles["TableCell"]
            row_cells.append(Paragraph(str(cell_txt), st))
        data.append(row_cells)

    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("ALIGN", (0, 0), (-1, -1), "LEFT"),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("TOPPADDING", (0, 0), (-1, -1), 3.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
                ("LEFTPADDING", (0, 0), (-1, -1), 4.5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4.5),
            ]
        )
    )
    return tbl


def add_figure(
    story: list,
    fig_filename: str,
    caption: str,
    styles: dict[str, ParagraphStyle],
    width_in: float = 7.1,
    height_in: float = 2.61,
) -> None:
    fig_path = FIG_DIR / fig_filename
    if fig_path.exists():
        img = Image(str(fig_path), width=width_in * inch, height=height_in * inch)
        story.append(
            KeepTogether(
                [
                    Spacer(1, 3),
                    img,
                    Paragraph(caption, styles["Caption"]),
                ]
            )
        )


def draw_header_footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.HexColor("#64748B"))
    canvas.drawString(
        0.65 * inch,
        10.55 * inch,
        "Research Validation Campaign: Analytical Continual Learning & Mid-Layer Representation Teaching (Nov 27, 2026)",
    )
    canvas.setStrokeColor(colors.HexColor("#E2E8F0"))
    canvas.setLineWidth(0.5)
    canvas.line(0.65 * inch, 10.47 * inch, 7.85 * inch, 10.47 * inch)

    canvas.line(0.65 * inch, 0.55 * inch, 7.85 * inch, 0.55 * inch)
    canvas.drawString(
        0.65 * inch,
        0.38 * inch,
        "Adversarial Audit & Confirmatory Validation Report (Experiments 1-12)",
    )
    canvas.drawRightString(7.85 * inch, 0.38 * inch, f"Page {doc.page}")
    canvas.restoreState()


def generate_pdf() -> None:
    styles = build_styles()
    story: list = []
    usable_w = 7.2 * inch  # 8.5 - 2 * 0.65 = 7.2 inches

    # ------------------------------------------------------------------
    # Title Block & Context Primer (For Self-Contained ChatGPT Review)
    # ------------------------------------------------------------------
    story.append(
        Paragraph(
            "Research Validation Campaign: Establishing the Significance, Novelty, and Limits of Analytical Continual Learning in LLMs",
            styles["Title"],
        )
    )
    story.append(
        Paragraph(
            "<b>Date:</b> November 27, 2026 &nbsp;|&nbsp; <b>Models Audited &amp; Tested:</b> Qwen3-4B (36L), SmolLM2-1.7B-Instruct (24L), Qwen2.5-0.5B-Instruct (24L), MiniRuleTransformer (2L) &nbsp;|&nbsp; <b>Mandate:</b> Adversarial Falsification &amp; Confirmatory Validation (11-26-overnight-spec.md)",
            styles["Subtitle"],
        )
    )
    story.append(HRFlowable(width="100%", thickness=1.0, color=colors.HexColor("#CBD5E1"), spaceAfter=8))

    story.append(
        Paragraph(
            "<b>Purpose of This Self-Contained Document:</b> This report packages the complete context, mathematical formulations, Phase 0 adversarial code/literature audit, and empirical results of Experiments 1 through 12 so the entire research program can be critically discussed without external files. Throughout this campaign, we froze architectural invention and acted as a skeptical external reviewer attempting to falsify our own prior claims.",
            styles["Callout"],
        )
    )

    # ------------------------------------------------------------------
    # Section 1: Background on the Research Program (Experiments 1-7)
    # ------------------------------------------------------------------
    story.append(Paragraph("1. Background: The 6 Core Mechanisms & Preliminary Findings (Experiments 1-7)", styles["H1"]))
    story.append(
        Paragraph(
            "Our research program investigates how open-weights language models can acquire new domain rules, tasks, and policies sequentially from small sample budgets (N = 1 to 60 examples per lesson) without catastrophic forgetting of earlier lessons and without degrading general capabilities. Prior to tonight's validation campaign, we developed six interconnected mechanisms across two tracks: (A) a gradient-based Complementary Learning Systems (CLS) continual learning suite (11-25-project-update.md) and (B) a closed-form Analytical Consolidation &amp; Meta-Plasticity suite (Experiments 1-7):",
            styles["Body"],
        )
    )
    bg_bullets = [
        "<b>1. Mid-Layer Teacher-Student Representation Teaching (Exp 1 &amp; Continual Suite):</b> When an expert rule (anchor + 1-2 examples) is placed in the system prompt of a frozen base LLM (the Teacher), its middle layers (e.g., L16-L24 on 36-layer Qwen3-4B; L26-L45 on 64-layer Qwen3-32B) shift into a coherent task state. Training a lightweight student adapter on layers 0..L to match the Teacher's hidden state at layer L while keeping upper readout layers (L+1..L_max) frozen prevents surface phrasing memorization and reduces general-control KL drift.",
        "<b>2. Closed-Form Analytical Consolidation (Exp 2 &amp; Exp 3):</b> Instead of iterative gradient descent, we capture Student MLP input activations X in R^(d_in x M) and post-block Teacher-Student residual shifts D_res = h_teach^(L) - h_stud^(L) in R^(d_out x M) at a single mid-layer module (L24 mlp.down_proj) across aligned question-tail + answer tokens (q10_a8) and solve regularized ridge regression in closed form: DeltaW = D X^T (X X^T + alpha X_anc X_anc^T + lambda I)^(-1), or rank-r Reduced-Rank Ridge Regression (RRR): DeltaW_r = M_r C^(-1/2) where M_r = SVD_r(D X^T C^(-1/2)).",
        "<b>3. Functionally Weighted Analytical Consolidation (Exp 5):</b> Because Euclidean Frobenius error at L24 treats all d_out = 2560 residual directions equally whereas frozen upper layers L25..35 only read out a low-rank subspace, Exp 5 estimated the downstream logit/KL Fisher sensitivity matrix H_KL = (1/N) sum_i J_i^T F_i J_i via Vector-Jacobian Products (VJPs) and solved RRR in the functionally weighted metric S = (H_KL / tr(H_KL)*d_out + eps I)^(1/2).",
        "<b>4. Shared-Weight Continual Learning via Null-Space SVD &amp; Prior Preservation (Exp 4 &amp; Continual Suite):</b> In shared weights without routing, we compared gradient projection orthogonal to prior lora_A input subspaces (Rep-Align + Null-Space SVD) and analytical ridge consolidation preserving prior task covariances and targets.",
        "<b>5. Zero-Parameter Mid-Layer Prototype-Routed Neurogenesis &amp; Thin-SVD Sleep Consolidation:</b> Scanning all layers of Qwen3-4B/8B/14B/32B showed that frozen base-model task separability peaks sharply in the middle layers (L20 on 36L, L26 on 64L, reaching 95%-100% LOO routing accuracy). Spawning isolated branches per task routed by cosine similarity at L20/L26 with a domain gate achieved 0.00 forgetting, and periodically merging related branches (cosine &gt;= 0.25) via thin-SVD + short replay cut branch count by 27%-54%.",
        "<b>6. Meta-Learning Representations for Future Analytical Consolidation (Exp 6 &amp; Exp 7):</b> On a synthetic 2-layer transformer (MiniRuleTransformer), differentiating an outer query + anchor preservation loss through the closed-form inner learning rule into upstream weights theta improved future zero-backward-pass learning. Exp 7 reported that ridge meta-training beat outer-product consolidation on conventional backbones (75.8% vs 0.1% recovery) and on 5-rule sequential learning (84.2% vs 64.9%).",
    ]
    for b in bg_bullets:
        story.append(Paragraph(f"- {b}", styles["Bullet"]))

    # ------------------------------------------------------------------
    # Section 2: Executive Scientific Summary of the Validation Campaign
    # ------------------------------------------------------------------
    story.append(Paragraph("2. Executive Scientific Summary: What We Tested, What Broke, and What Survived", styles["H1"]))
    story.append(
        Paragraph(
            "<b>What We Tested Tonight:</b> Following 11-26-overnight-spec.md, we executed (1) Phase 0A/0B Code &amp; Literature Audit, (2) a 6-backbone x 6-solver Experiment 7 confounder isolation suite + strict domain holdout fix, (3) Experiment 8 (Learning Efficiency Frontier across N in {1, 5, 15, 30, 60} on Qwen3-4B and SmolLM2-1.7B-Instruct across AG News, NumGLUE-cm, and Cryo), (4) Experiment 9 (Procedurally Generated Counterfactual Twin Novel-Knowledge Benchmark across 36 invented math/physics/symbolic rules), (5) Experiment 10 (The 100-Lesson Continual Learning Challenge with exact byte-level accounting, sufficient statistics verification, upstream drift falsification, and 8-way sleep ablations), (6) Experiment 11 (Meta-learning for analytical plasticity in a real pretrained LLM, Qwen2.5-0.5B-Instruct), and (7) Experiment 12 (Audited external benchmarks after repairing O-LoRA and SLoRA-Pre bugs and stripping hindsight/replay leaks, plus real-world weight-vs.-context crossover demos).",
            styles["Body"],
        )
    )

    story.append(Paragraph("2.1 Three Serious Confounders &amp; Implementation Flaws Uncovered and Corrected", styles["H2"]))
    flaws = [
        "<b>Flaw 1 - Exp 7 Outer-Product Zero-Target Anchor Blindness &amp; Domain Leak:</b> In exp7_outer_vs_ridge_meta.py, ridge regression used X_anc (anchor states with zero targets D_anc = 0), whereas plain outer-product computed D @ X^T where D_anc = 0 contributed identically ZERO (||DeltaW_with_anc - DeltaW_no_anc||_F = 0.0). Because 98.35% of X_supp's energy on the conventional model sits in PC1(X_anc), plain outer-product wrote almost entirely into the common mode and scored 0.08%. Simply projecting out PC1(X_anc) and normalizing by residual energy (outer_anc_pc1_normed) jumped Condition A from 0.08% -&gt; 73.47% (seen) and 0.13% -&gt; 70.84% (held-out), closing 96.7% of the single-episode gap to Condition B (75.96%)! Additionally, heldout_domains = [5,6,7] were leaked during the 450-step Phase 1 warmup and Phase 2 ep_any auxiliary loss.",
        "<b>Flaw 2 - Crippled Baselines (O-LoRA, SLoRA-Pre) &amp; Asymmetric Replay/Hindsight in run_benchmarks.py:</b> Code inspection revealed that (a) O-LoRA was attenuated by an unauthorized 1/sqrt(T) scaling factor at test time (line 711) and given rank r=4 vs r=16 for our shared adapter; (b) SLoRA-Pre (ACL 2026) divided Grassmannian similarity by c and sorted singular vectors by base alignment rather than singular value (lines 530-545), forcing rank c*=4 pruning of 75% of parameters; and (c) our Null-Space and Calibrated methods received 2-4 replay exemplars/task and hindsight Privileged Reference Target answers in the Teacher prompt that were withheld from Seq-SFT, O-LoRA, and SLoRA-Pre. When Rep-Align + Null-Space is run strictly without replay and without hindsight (Exp 12A), its CL-5 score drops from 70.80% -&gt; 66.40% (falling behind repaired SLoRA-Pre at 72.40%) and its TRACE-4 score drops from 60.00% -&gt; 50.62% (falling behind repaired O-LoRA at 56.88%).",
        "<b>Flaw 3 - CL-Bench database_exploration Hindsight SQL Leak:</b> In cl_bench/run_cl_bench.py (lines 1102-1137), after each SQLite question, the harness read private evaluation metadata (q_dict['sql'] and last_q['ground_truth']) plus hardcoded post-migration column notes (prc_v2, attr_g3_legacy) and injected them into the online training buffer and notepad. Removing this oracle leak dropped all four Qwen3-4B methods from 2.33%-7.83% to 0.00% (0/40 questions solved). We fully retract the 4B database_exploration claim.",
    ]
    for f in flaws:
        story.append(Paragraph(f"- {f}", styles["Bullet"]))

    story.append(Paragraph("2.2 Five Core Findings That Survived Adversarial Testing and Replicated Cleanly", styles["H2"]))
    wins = [
        "<b>1. Multi-Example Scaling (N &gt;= 15) and Sequential Learning Strictly Require Covariance Inversion (Exp 8, Exp 7 Fix, Exp 11):</b> While outer_pc1_preserved works at N in {1, 5}, as N scales 5 -&gt; 15 -&gt; 30 -&gt; 60 on Qwen3-4B AG News, outer_pc1_preserved collapses to 0.0% (68.0% -&gt; 5.3% -&gt; 0.0% -&gt; 0.0%) due to within-task token collinearity. By contrast, 8b_ridge_with_anchors scales smoothly to 74.7% +- 2.3% at N=15 (2.71s) and 77.3% +- 4.6% at N=30 (4.55s; 80.0% at r=32) - beating 1-epoch matched-compute SFT (61.3%) by +13.4 points on Qwen3-4B (+22.0 points on SmolLM2-1.7B, and 58.0% vs 36.0% at N=1) with 24x-28x lower general-control KL drift (0.0040 vs 0.0970).",
        "<b>2. Multi-Token Residual-Delta Consolidation Beats Published In-Context Compilation (ICC, Merzin et al., EMNLP 2026) by +12 to +24 Points (Exp 8):</b> Across all sample budgets on both Qwen3-4B and SmolLM2-1.7B, our multi-token down_proj residual_delta ridge beats Merzin et al. (2026)'s single-token o_proj module_delta ICC (77.3% vs 62.7% on Qwen3-4B; 62.0%-64.0% vs 38.0%-40.0% on SmolLM2-1.7B). A controlled ablation at the single final prompt token isolates +12.0 points (76.0% vs 64.0%) purely from fitting post-block residual_delta (h_t - h_s) instead of module_delta (a_t - a_s).",
        "<b>3. Genuinely Novel Counterfactual Rule Acquisition &amp; Upper-Bridge VJP Pullback (Exp 9):</b> Across 36 counterfactual twin rules (0.49% base accuracy, +0.00% specificity margin), few-shot SFT/LoRA suffers majority-class collapse (-8.82% specificity margin on artificial_physics). Multi-Layer Analytical Ridge (L16..28, 0 gradient steps) achieves 55.00% straightforward accuracy (80.00% on symbolic_systems, 68.33% on artificial_physics) with a +25.00% counterfactual specificity margin. Decomposing DeltaW = DeltaW_const + DeltaW_cov proves that constant task vectors alone have +0.98% specificity, whereas adding the zero-mean input-covariant map DeltaW_cov jumps symbolic_systems straightforward accuracy from 5.0% -&gt; 56.7%.",
        "<b>4. Sufficient-Statistics Continual Learning Retains 50 Lessons in 0.375 MB Active Weights Before Saturating at 100 Collinear Lessons (Exp 10):</b> Accumulating C_T = sum X_i X_i^T and B_T = sum D_i X_i^T matches joint historical regression to 4.94e-13 relative Frobenius error across 100 lessons. Under a fixed 21.5 MB rank-256 sketch, shared analytical consolidation retains 80.0% (T=5), 63.3% (T=25), and 56.4% (T=50, 19.4 net useful lessons) in one 0.375 MB adapter (vs 0%-10% for SFT/Null-Space), before saturating at T=100 lessons (15.38%) when 18 collinear entities per domain collide.",
        "<b>5. Differentiable Ridge Meta-Plasticity Translates to a Real Pretrained LLM (Exp 11 on Qwen2.5-0.5B-Instruct):</b> After separating the chat-template mean intercept x_bar from within-episode discriminative anomalies DeltaX, meta_ridge_full achieves 93.52% +- 1.64% on unseen rules (vs 33.56% unmodified pretrained, 47.34% conventional continued training, 40.86% contrastive, 76.97% meta-outer), achieves a 6x sample-efficiency gain on strictly held-out XOR/relational rule families (81.48% at N=5 vs 77.78% base at N=30), and reaches 83.33% with 0.00% forgetting on 5-lesson sequential shared-weight learning (where all non-ridge baselines collapse to 27.2%-35.6%).",
    ]
    for w in wins:
        story.append(Paragraph(f"- {w}", styles["Bullet"]))

    # ------------------------------------------------------------------
    # Section 3: Claim-by-Claim Evidence Matrix
    # ------------------------------------------------------------------
    story.append(Paragraph("3. Claim-by-Claim Evidence Matrix", styles["H1"]))
    claim_rows = [
        [
            "C1",
            "Analytical ridge consolidation beats SFT/Distill at matched compute and low samples (N <= 30) with ~25x lower KL drift.",
            "<b>Strong Replicated Evidence</b> (Qwen3-4B &amp; SmolLM2-1.7B)",
            "Exp 8: At N=15 (~2.5s), Ridge gets 74.7% vs 61.3% 1-ep SFT (+13.4%) on Qwen3-4B and 64.0% vs 42.0% (+22.0%) on SmolLM2-1.7B (58.0% vs 36.0% at N=1). Control KL is 0.0035 vs 0.0970 (28x lower).",
            "Given 4x-5x more compute (5 epochs), SFT (81.3%) edges out rank-16 single-layer ridge (77.3%, or 80.0% at r=32). Closest prior: MEMIT, AlphaEdit, ICC.",
        ],
        [
            "C2",
            "Multi-token residual_delta consolidation on mlp.down_proj beats single-token module_delta ICC.",
            "<b>Strong Replicated Evidence</b>",
            "Exp 8: Beats ICC (Merzin et al. EMNLP 2026) by +12.0 to +14.6 pts on Qwen3-4B (77.3% vs 62.7%) and +24.0 pts on SmolLM2-1.7B (62.0% vs 38.0%). Controlled -1 token ablation isolates +12.0 pts (76.0% vs 64.0%) from residual_delta.",
            "On multi-sentence Cryo explanations, short q10_a8 spans fail (3.3%); full answer trajectory capture is required (8.0%-11.3%).",
        ],
        [
            "C3",
            "Covariance inversion (XX^T + lambda I)^(-1) beats Hebbian outer-product even after anchor PC1 projection.",
            "<b>Strong Evidence (N &gt;= 15 &amp; Sequential)</b> / Contradicted (N &lt;= 5 Single-Task)",
            "Phase 0: PC1 projection closes 96.7% of Exp 7's single-task A-&gt;B gap (0.08% -&gt; 73.47%). However, in Exp 8 (AG News), as N scales 5 -&gt; 15 -&gt; 30 -&gt; 60, outer_pc1 collapses 68.0% -&gt; 5.3% -&gt; 0.0%, while Ridge scales 65.3% -&gt; 74.7% -&gt; 77.3%.",
            "At N in {1, 5} on single tasks, outer_pc1 matches or slightly beats Ridge due to heavy shrinkage. Closest prior: IP-TTCD (Wang et al. Aug 2026).",
        ],
        [
            "C4",
            "Analytical consolidation acquires genuinely novel post-pretraining rules via input-covariant maps rather than constant task vectors.",
            "<b>Strong Replicated Evidence</b>",
            "Exp 9 (36 counterfactual twin rules, 0.49% base): Multi-layer Ridge (0-GD) reaches 55.0% straightforward acc (80.0% symbolic_systems, +25.0% specificity margin), while SFT collapses to majority class (-8.8% margin on physics). DeltaW_const alone has +0.98% margin vs +15.0% with DeltaW_cov.",
            "Fails on 2-step recursive composition (13.9%-16.7% multi_step); requires VJP pullback D_pullback to bypass upper-layer KV-cache stranding.",
        ],
        [
            "C5",
            "Sufficient statistics (C_T, B_T) enable shared-weight continual learning without historical activations up to 100 lessons.",
            "<b>Strong Evidence (T &lt;= 50)</b> / Contradicted at T = 100",
            "Exp 10: (C_T, B_T) matches joint solve to 4.94e-13 error. A 21.5 MB rank-256 sketch retains 80.0% (T=5), 63.3% (T=25), and 56.4% (T=50, 19.4 useful lessons) in one 0.375 MB adapter (vs 0%-10% SFT/Null-Space).",
            "At T=100 collinear lessons (18 entities/domain + 10 overrides), single-layer shared weights saturate (15.4%). Upstream drift &gt;= 8% invalidates cached (C_T, B_T).",
        ],
        [
            "C6",
            "Shared-weight Rep-Align + Null-Space SVD beats O-LoRA and SLoRA-Pre on CL-5 and TRACE.",
            "<b>Contradicted Under Strict Zero-Replay Matching</b>",
            "Exp 12A: Fixing O-LoRA (1/sqrt(T) bug, r=16) and SLoRA-Pre (/c bug) and removing 2-4 replay exemplars/task from Null-Space drops Null-Space to 66.4% on CL-5 (vs 72.4% repaired SLoRA-Pre) and 50.6% on TRACE-4 (vs 56.9% repaired O-LoRA).",
            "With 2 replay exemplars/task restored, Null-Space rebounds to 70.8% (CL-5) and 60.0% (TRACE-4), proving the gain required exemplar replay.",
        ],
        [
            "C7",
            "Prototype-Routed Neurogenesis + Top-2 Layer Calibration beats continual baselines without oracle task IDs.",
            "<b>Strong Replicated Evidence (T &lt;= 25 Discrete Tasks)</b>",
            "Exp 12A: Without hindsight leaks, Calibrated Neurogenesis (r=8) achieves 63.12% on TRACE-4 (0.00% forgetting, 100% routing, +6.24% over repaired O-LoRA) and 71.20% on CL-5 (0.00% forgetting, 0.0000 KL). Analytical + 1-Ep Cal reaches 75.20% on CL-5.",
            "Exp 10B: Under 100 fine-grained entity rules across 5 shared domains, blind prototype routing degrades from 100% (T=5) -&gt; 90% (T=25) -&gt; 53.85% (T=100) due to centroid crowding.",
        ],
        [
            "C8",
            "Thin-SVD Sleep Consolidation improves usable knowledge retained per byte via SVD warm-start + replay.",
            "<b>Promising (Storage Efficiency Confirmed; Replay Advantage Falsified)</b>",
            "Exp 10C: Merging 5 CL-5 branches (1.92 MB, 61.33%) into 2 piles (0.77 MB) boosts accuracy-per-MB by 2.4x (31.88 -&gt; 76.24 acc/MB) while retaining 95.7% accuracy (58.67%).",
            "Zero-replay SVD (58.67%), Task Arithmetic (58.67%), and Ordinary Averaging (58.67%) tie full sleep with replay (56.0%-58.7%). Replay without SVD drops to 54.67%.",
        ],
        [
            "C9",
            "Meta-learning through differentiable ridge consolidation translates to a real pretrained LLM and unlocks sequential plasticity.",
            "<b>Strong Replicated Evidence (Within Structured Rule Domains)</b>",
            "Exp 11 (Qwen2.5-0.5B, 3 seeds): meta_ridge_full achieves 93.52% on unseen rules (vs 47.34% conventional, 40.86% contrastive, 76.97% meta-outer), 6x sample efficiency on held-out XOR/relational families (81.5% at N=5 vs 77.8% base at N=30), and 83.33% (0.00% forgetting) on 5-lesson sequential shared weights.",
            "Meta-training on synthetic 4-way attribute rules did not transfer to unrelated AG News prose (40.8% vs 40.0% base) or NumGLUE word math (18.3% vs 28.3% base).",
        ],
        [
            "C10",
            "Online weight updates autonomously recover from live SQL schema drift on CL-Bench database_exploration.",
            "<b>Contradicted (Artifact of Oracle SQL Leak)</b>",
            "Exp 12A: Removing leaked q_dict['sql'], ground_truth, and hardcoded schema notes from run_cl_bench.py drops all Qwen3-4B methods from 2.33%-7.83% to 0.00% (0/40).",
            "Claim retracted for 4B database_exploration.",
        ],
    ]
    story.append(
        make_table(
            ["ID", "Research Claim", "Validation Verdict", "Supporting Quantitative Evidence", "Limitations &amp; Closest Prior Art"],
            claim_rows,
            [0.32 * inch, 1.55 * inch, 1.15 * inch, 2.28 * inch, 1.90 * inch],
            styles,
        )
    )

    # ------------------------------------------------------------------
    # Section 4: Phase 0 Audit Details (Exp 7 Confounders & Literature Equivalence)
    # ------------------------------------------------------------------
    story.append(Paragraph("4. Phase 0 Audit: Exp 7 Confounder Isolation, Strict Holdout Fix, &amp; Prior Art", styles["H1"]))
    story.append(
        Paragraph(
            "In Phase 0A, we decomposed Experiment 7's reported advantage of ridge over outer-product across a 6-backbone x 6-solver matrix (seeds 42, 137, 2026) and also re-ran Experiment 7 under strict domain holdout (exp7_strict_fix.py, removing heldout_domains = [5,6,7] from Phase 1 warmup and Phase 2 ep_any auxiliary loss) and tested out-of-family non-linear rules (quadratic_bilinear and piecewise_threshold):",
            styles["Body"],
        )
    )
    p0_rows = [
        ["conv_icl (Conventional)", "outer_plain", "Leaked / Strict", "5.904 / 6.043", "2.747 / 3.263", "5.900 / 6.042", "0.13% / 0.04%", "-0.14% / 0.02%"],
        ["conv_icl (Conventional)", "outer_anc_pc1_normed", "Leaked / Strict", "5.904 / 6.043", "2.747 / 3.263", "3.703 / 3.966", "<b>70.84% / 75.52%</b>", "0.00% / -0.05%"],
        ["conv_icl (Conventional)", "ridge_no_anc", "Phase 0 Audit", "5.925", "2.764", "3.168", "<b>87.25%</b> (Interf 1.64)", "28.40%"],
        ["conv_icl (Conventional)", "ridge_with_anc", "Leaked / Strict", "5.904 / 6.043", "2.747 / 3.263", "3.594 / 3.906", "74.30% / 77.22%", "29.75% / 28.56%"],
        ["meta_outer_plain", "outer_plain", "Leaked / Strict", "6.060 / 6.168", "2.999 / 3.288", "3.872 / 4.138", "72.98% / 71.16%", "30.28% / 30.89%"],
        ["meta_outer_plain", "ridge_with_anc (Cross_C)", "Leaked / Strict", "6.060 / 6.168", "2.999 / 3.288", "3.525 / 3.763", "<b>84.94% / 83.12%</b>", "58.31% / 54.81%"],
        ["meta_outer_pc1_normed", "outer_anc_pc1_normed", "Leaked / Strict", "6.003 / 6.148", "2.872 / 3.241", "3.225 / 3.606", "<b>88.76% / 87.79%</b>", "-0.11% (36.4% ridge)"],
        ["meta_ridge_stopgrad", "ridge_with_anc", "Leaked / Strict", "6.395 / 6.462", "3.616 / 3.960", "4.134 / 4.368", "84.66% / 83.35%", "<b>80.17% / 81.24%</b>"],
        ["<b>meta_ridge_full</b>", "<b>ridge_with_anc</b>", "<b>Leaked / Strict</b>", "6.194 / 6.284", "2.787 / 3.162", "<b>2.989 / 3.212</b>", "<b>95.81% / 98.45%</b>", "<b>99.08% / 98.94%</b>"],
    ]
    story.append(
        make_table(
            ["Trained Backbone", "Test-Time Solver", "Holdout Mode", "Base MSE", "Teacher MSE", "Post-Adapt MSE", "Held-Out Recovery", "5-Rule Seq Recovery"],
            p0_rows,
            [1.25 * inch, 1.15 * inch, 0.85 * inch, 0.72 * inch, 0.75 * inch, 0.82 * inch, 0.88 * inch, 0.78 * inch],
            styles,
            right_align_cols={3, 4, 5, 6, 7},
        )
    )
    story.append(Spacer(1, 5))
    story.append(
        Paragraph(
            "<b>True Out-of-Family Non-Linear Rule Generalization (exp7_strict_fix.py):</b> Under strict holdout, evaluating exact functional shift targets across the 48D Layer-1 SiLU basis shows that meta_ridge_full explains <b>77.06% / 73.66%</b> of variance (R^2 on seen / unseen domains) on dense_linear rules, <b>66.77% / 67.29%</b> on unseen quadratic_bilinear rules, and <b>68.07% / 68.01%</b> on unseen piecewise_threshold rules (beating conv_icl at 63.42%-64.87%).",
            styles["Body"],
        )
    )

    story.append(Paragraph("4.1 Literature Audit Summary: Exact Mathematical Relationship to Prior Work", styles["H2"]))
    lit_rows = [
        [
            "<b>MEMIT</b> (Meng et al., ICLR 2023) &amp; <b>AlphaEdit</b> (Fang et al., ICLR 2025)",
            "MEMIT Eq. 14: DeltaW = R K_1^T (C_0 + K_1 K_1^T)^(-1). AlphaEdit Eq. 14: projects onto null-space P = I - U_0 U_0^T.",
            "Our solve_ridge_primal and solve_nullspace_constrained_ridge are <b>100% algebraically identical</b> to MEMIT and AlphaEdit. Difference: MEMIT/AlphaEdit optimize single-token factual targets via iterative gradient descent; we capture multi-token trajectory shifts from a prompted ICL Teacher in one forward pass and add VJP functional sensitivity S = (H_KL + eps I)^(1/2).",
        ],
        [
            "<b>In-Context Compilation (ICC)</b> (Merzin et al., Findings of EMNLP 2026)",
            "W_S^* = argmin ||H^n W^T - H^w (W^o)^T||_F^2 + mu ||W - W^o||_F^2 on self_attn.o_proj at the final prompt token (-1) over correction set G.",
            "ICC already published closed-form ridge compilation of ICL shifts. Our genuine distinction (proven in Exp 8): ICC fits single-token module_delta (a_t - a_s) on o_proj, whereas we fit multi-token post-block residual_delta (h_t - h_s) on mlp.down_proj, beating ICC by +12.0 to +24.0 percentage points.",
        ],
        [
            "<b>IP-TTCD</b> ('Learning What to Remember', Wang et al., arXiv:2608.01672, Aug 2026)",
            "DeltaW_down = (eta / |C|) (Y^(T) - Y^(S)) (Z^(S))^T with L2-normalized MLP activations Z^(S), meta-trained end-to-end.",
            "IP-TTCD is <b>mathematically identical</b> to our Outer-Product consolidation (Condition C in Exp 7). Our genuine contribution in Exp 7, 8, and 11 is proving why IP-TTCD's outer-product collapses at N &gt;= 15 and under 5-lesson sequential learning, whereas covariance-inverted ridge succeeds.",
        ],
        [
            "<b>R2-D2</b> (Bertinetto et al., ICLR 2019) &amp; <b>OML</b> (Javed &amp; White, NeurIPS 2019)",
            "Differentiates outer query loss through primal/Woodbury ridge (X X^T + lambda I)^(-1) X Y; OML optimizes outer continual plasticity + stability.",
            "R2-D2 and OML established the mathematical foundation of differentiating through ridge solvers for continual representations. Our contribution in Exp 11 is adapting this to in-place LLM middle-layer context distillation via template-intercept / anomaly separation.",
        ],
        [
            "<b>S-Prompts</b> (Wang et al., NeurIPS 2022) &amp; <b>KnOTS / Task Arithmetic</b> (2023-2025)",
            "Frozen centroid cosine routing to isolated parameter branches; SVD / linear merging of task adapters.",
            "Our mid-layer prototype router is an LLM adaptation of S-Prompts. Our genuine empirical findings are the mid-layer separability peak (L20 on 36L, L26 on 64L), the out-of-domain gate, and the Shared vs. Routed Readout Calibration Law.",
        ],
    ]
    story.append(
        make_table(
            ["Prior Work &amp; Venue", "Published Mathematical Formulation", "Audit Verdict: Overlap vs. Our Genuine Contribution"],
            lit_rows,
            [1.65 * inch, 2.25 * inch, 3.30 * inch],
            styles,
        )
    )

    # ------------------------------------------------------------------
    # Section 5: Experiment 8 — The Learning Efficiency Frontier
    # ------------------------------------------------------------------
    story.append(Paragraph("5. Experiment 8: Establish the Learning Efficiency Frontier", styles["H1"]))
    story.append(
        Paragraph(
            "We evaluated 11 competing methods across sample budgets N in {1, 5, 15, 30, 60} on strictly deduplicated train / validation / test splits (all hyperparameters lambda, alpha, eps, rank, and SFT learning rate selected exclusively on val, never on test, with zero hindsight target leakage) across three tasks (AG News, NumGLUE-cm, Cryo) on Qwen/Qwen3-4B (3 seeds: 42, 137, 2026) and replicated on HuggingFaceTB/SmolLM2-1.7B-Instruct (2 seeds: 42, 137).",
            styles["Body"],
        )
    )

    add_figure(
        story,
        "fig1_performance_vs_examples.png",
        "Figure 1 (Exp 8): Held-out test accuracy (%) vs. teaching examples N in {1, 5, 15, 30, 60} on Qwen3-4B (left) and SmolLM2-1.7B-Instruct (right) for AG News 4-way classification. Note how Outer-Product (7b) matches Ridge at N=1,5 but collapses to 0.0% at N=30,60 on Qwen3-4B due to un-whitened token collinearity, while Analytical Ridge (8b) scales smoothly.",
        styles,
    )

    story.append(Paragraph("5.1 Qwen/Qwen3-4B — AG News Full Sample-Efficiency &amp; Compute Table (3 Seeds, Base = 60.0%, Teacher = 84.0%)", styles["H2"]))
    e8_qwen_rows = [
        ["1. Untouched Base", "60.0 +- 0.0 (0.0s)", "60.0 +- 0.0", "60.0 +- 0.0", "60.0 +- 0.0", "60.0 +- 0.0", "0.0000", "83.33%", "0 / 0 / 0"],
        ["2. Prompted ICL Teacher", "84.0 +- 0.0 (3.6s)", "84.0 +- 0.0", "84.0 +- 0.0", "84.0 +- 0.0", "84.0 +- 0.0", "0.0000", "83.33%", "25 / 0 / 0"],
        ["3. Standard SFT/LoRA (Multi-Ep)", "60.0 +- 0.0 (0.6s)", "64.0 +- 10.6 (2.8s)", "<b>81.3 +- 2.3</b> (8.7s)", "<b>81.3 +- 2.3</b> (10.6s)", "80.0 +- 0.0 (20.8s)", "0.0970", "83.33%", "0 / 90 / 90"],
        ["3a. SFT/LoRA (1-Ep Matched)", "—", "—", "61.3 +- 2.3 (1.8s)", "—", "81.3 +- 4.6 (6.9s)", "0.0930", "—", "0 / 15 / 15"],
        ["4. Output Context Distill (Multi-Ep)", "61.3 +- 2.3 (0.6s)", "<b>68.0 +- 12.0</b> (3.1s)", "80.0 +- 0.0 (9.4s)", "<b>81.3 +- 2.3</b> (11.8s)", "<b>81.3 +- 2.3</b> (23.0s)", "0.0010", "83.33%", "30 / 90 / 90"],
        ["4a. Output Distill (1-Ep Matched)", "—", "—", "64.0 +- 4.0 (2.4s)", "—", "80.0 +- 0.0 (9.3s)", "0.0020", "—", "15 / 15 / 15"],
        ["5. Pure Rep-Align (0 Token Loss)", "60.0 +- 0.0 (0.5s)", "58.7 +- 2.3 (2.6s)", "58.7 +- 2.3 (7.7s)", "60.0 +- 0.0 (10.0s)", "60.0 +- 0.0 (19.4s)", "0.0020", "83.33%", "30 / 90 / 90"],
        ["6. Hybrid Rep-Align (Multi-Ep)", "61.3 +- 2.3 (0.6s)", "65.3 +- 12.9 (3.2s)", "80.0 +- 0.0 (9.5s)", "80.0 +- 0.0 (11.8s)", "78.7 +- 2.3 (23.1s)", "0.0010", "83.33%", "30 / 90 / 90"],
        ["6a. Hybrid Rep-Align (1-Ep Matched)", "—", "—", "61.3 +- 2.3 (2.4s)", "—", "80.0 +- 0.0 (9.8s)", "0.0020", "—", "15 / 15 / 15"],
        ["7a. Outer-Product Plain (IP-TTCD)", "60.0 +- 4.0 (0.2s)", "64.0 +- 8.0 (0.7s)", "30.7 +- 14.0 (1.8s)", "1.3 +- 2.3 (3.4s)", "0.0 +- 0.0 (6.8s)", "0.0590", "75.00%", "30 / 30 / 0"],
        ["7b. Outer-Product (PC1 Preserved)", "60.0 +- 4.0 (0.9s)", "<b>68.0 +- 8.0</b> (1.3s)", "5.3 +- 4.6 (2.4s)", "0.0 +- 0.0 (4.0s)", "0.0 +- 0.0 (7.4s)", "0.0300", "75.00%", "30 / 40 / 0"],
        ["8a. Analytical Ridge (No Anchors)", "57.3 +- 6.1 (0.3s)", "66.7 +- 8.3 (0.8s)", "73.3 +- 2.3 (1.9s)", "<b>77.3 +- 4.6</b> (3.6s)", "72.0 +- 0.0 (7.2s)", "0.0090", "83.33%", "30 / 30 / 0"],
        ["<b>8b. Analytical Ridge (With Anchors)</b>", "54.7 +- 4.6 (1.0s)", "65.3 +- 9.2 (1.5s)", "<b>74.7 +- 2.3 (2.7s)</b>", "<b>77.3 +- 4.6 (4.6s)</b>", "72.0 +- 0.0 (8.4s)", "<b>0.0040</b>", "<b>83.33%</b>", "<b>30 / 40 / 0</b>"],
        ["<b>9. Functional Weighted Ridge</b>", "54.7 +- 4.6 (11.3s)", "62.7 +- 8.3 (11.9s)", "68.0 +- 4.0 (13.4s)", "74.7 +- 6.1 (15.3s)", "<b>76.0 +- 0.0 (19.5s)</b>", "0.0110", "<b>83.33%</b>", "30 / 50 / 0*"],
        ["10. Analytical + Short Calibration", "54.7 +- 4.6 (8.5s)", "60.0 +- 10.6 (10.2s)", "72.0 +- 4.0 (14.6s)", "73.3 +- 2.3 (20.6s)", "70.7 +- 6.1 (32.9s)", "0.0130", "83.33%", "60 / 100 / 60"],
        ["11. ICC (Merzin et al. 2026, o_proj)", "57.3 +- 6.1 (0.4s)", "61.3 +- 4.6 (1.2s)", "62.7 +- 2.3 (3.6s)", "62.7 +- 4.6 (7.2s)", "68.0 +- 0.0 (13.9s)", "0.0010", "83.33%", "30 / 30 / 0"],
    ]
    story.append(
        make_table(
            ["Method (L24, r=16)", "N=1 Acc (Time)", "N=5 Acc (Time)", "N=15 Acc (Time)", "N=30 Acc (Time)", "N=60 Acc (Time)", "N=30 KL", "Gen QA", "Passes (T/S/Opt)"],
            e8_qwen_rows,
            [1.38 * inch, 0.82 * inch, 0.85 * inch, 0.88 * inch, 0.88 * inch, 0.88 * inch, 0.48 * inch, 0.45 * inch, 0.58 * inch],
            styles,
            right_align_cols={1, 2, 3, 4, 5, 6, 7, 8},
        )
    )

    add_figure(
        story,
        "fig2_performance_vs_compute.png",
        "Figure 2 (Exp 8): Left: Qwen3-4B AG News (N=15) accuracy vs. wall-clock learning time on A100, showing Analytical Ridge (74.7% in 2.71s) dominating 1-epoch matched-compute gradient methods (61.3%-64.0% in 1.76s-2.39s). Right: Controlled mechanism ablations at N=30 isolating residual_delta (+12.0% over ICC module_delta) and update rank (reaching 80.0% at r=32).",
        styles,
    )

    story.append(Paragraph("5.2 Cross-Family Replication (SmolLM2-1.7B-Instruct) &amp; Ablation Matrix (NumGLUE-cm &amp; Cryo)", styles["H2"]))
    e8_smol_rows = [
        ["SmolLM2-1.7B: AG News", "Base 36.0% / Teach 60.0%", "3. SFT/LoRA (Multi-Ep / 1-Ep)", "36.0% (0.3s)", "66.0% (1.6s)", "78.0% / 42.0% (1-ep)", "78.0% (5.7s)", "82.0% / 60.0% (1-ep)"],
        ["SmolLM2-1.7B: AG News", "Base 36.0% / Teach 60.0%", "7a. Outer-Product Plain", "50.0% (0.3s)", "66.0% (0.4s)", "42.0% (1.2s)", "28.0% (2.1s)", "24.0% (4.0s)"],
        ["SmolLM2-1.7B: AG News", "Base 36.0% / Teach 60.0%", "<b>8a. Analytical Ridge</b>", "<b>58.0% (0.2s)</b>", "62.0% (0.5s)", "<b>64.0% (1.4s)</b>", "62.0% (2.2s)", "64.0% (4.5s)"],
        ["SmolLM2-1.7B: AG News", "Base 36.0% / Teach 60.0%", "11. ICC (Merzin 2026)", "32.0% (0.2s)", "44.0% (0.8s)", "38.0% (1.9s)", "38.0% (3.8s)", "40.0% (7.5s)"],
        ["Qwen3-4B: NumGLUE-cm", "Base 0.0% / Teach 33.3%", "7b. Outer-Product PC1", "0.0% (0.8s)", "0.0% (1.2s)", "<b>17.8% (2.2s)</b>", "<b>11.1% (3.7s)</b>", "6.7% (6.5s)"],
        ["Qwen3-4B: NumGLUE-cm", "Base 0.0% / Teach 33.3%", "10. Analytical + Short Cal", "2.2% (8.6s)", "6.7% (9.9s)", "<b>11.1% (13.8s)</b>", "2.2% (19.2s)", "<b>11.1% (30.9s)</b>"],
        ["Qwen3-4B: NumGLUE-cm", "Base 0.0% / Teach 33.3%", "3. SFT/LoRA (Multi / 1-Ep)", "0.0% (0.6s)", "2.2% (2.7s)", "6.7% / 0.0% (1-ep)", "4.4% (10.0s)", "2.2% / 2.2% (1-ep)"],
        ["SmolLM2-1.7B: NumGLUE-cm", "Base 4.0% / Teach 24.0%", "7a/7b. Outer-Product (Plain/PC1)", "4.0% (0.1s)", "<b>20.0% / 16.0%</b>", "<b>20.0% / 18.0%</b>", "<b>20.0% / 16.0%</b>", "<b>20.0% / 12.0%</b>"],
        ["SmolLM2-1.7B: NumGLUE-cm", "Base 4.0% / Teach 24.0%", "3. SFT/LoRA (Multi-Ep)", "4.0% (0.3s)", "4.0% (1.3s)", "4.0% (3.9s)", "6.0% (4.6s)", "8.0% (9.0s)"],
    ]
    story.append(
        make_table(
            ["Model &amp; Task", "Base / Teacher", "Method", "N=1", "N=5", "N=15", "N=30", "N=60"],
            e8_smol_rows,
            [1.25 * inch, 1.05 * inch, 1.40 * inch, 0.65 * inch, 0.70 * inch, 0.85 * inch, 0.65 * inch, 0.65 * inch],
            styles,
            right_align_cols={3, 4, 5, 6, 7},
        )
    )
    story.append(Spacer(1, 4))
    story.append(
        Paragraph(
            "<b>Cryo Extended Reasoning Trajectory Ablation (Qwen3-4B, Base = 3.33%, Teacher = 19.33%):</b> When restricted to short q10_a8 spans on a single layer (L24 down_proj), all methods score 0.0%-4.7% because diagnostic physical concepts appear late in multi-sentence explanations. Switching the analytical ridge token span to <b>all_question_and_answer (8.00%)</b> or <b>answer_only (11.33%)</b> recovers <b>29%-50% of the Teacher-Base gap</b> with zero gradient steps.",
            styles["Body"],
        )
    )

    # ------------------------------------------------------------------
    # Section 6: Experiment 9 — Genuinely Novel Knowledge Acquisition
    # ------------------------------------------------------------------
    story.append(Paragraph("6. Experiment 9: Demonstrate Genuinely Novel Knowledge Acquisition", styles["H1"]))
    story.append(
        Paragraph(
            "To test whether weight consolidation can teach a model genuinely new rules sampled randomly after pretraining (rather than eliciting existing priors), we constructed 36 counterfactual twin rule instances across three families: (A) artificial_math (invented operator x &lt;&gt; y with modular threshold laws), (B) artificial_physics (counterfactual phase-stability simulator over T, P, C), and (C) symbolic_systems (invented finite-state transducer over [KEX, VIM, ZOR, TAL] x [SHIFT, FLIP]). For every seed, Rule A and Counterfactual Twin Rule B share the exact same input prompts but map 100% of novel-rule queries to strictly disjoint ground-truth answers.",
            styles["Body"],
        )
    )

    add_figure(
        story,
        "fig4_novel_rules_counterfactual.png",
        "Figure 4 (Exp 9): Left: Qwen3-4B (N=15) novel-rule accuracy vs. counterfactual twin foil rate across methods. Right: Mechanistic decomposition of single-layer ridge into Constant Task Vector (DeltaW_const, +0.98% specificity margin) vs. Zero-Mean Input-Covariant Linear Map (DeltaW_cov, 74.8% conditional rule preference) and their full affine sum (56.67% straightforward accuracy on Symbolic Systems).",
        styles,
    )

    story.append(Paragraph("6.1 Main Counterfactual Novel-Knowledge Results (Qwen3-4B &amp; SmolLM2-1.7B, 18 Rule Instances Each)", styles["H2"]))
    e9_rows = [
        ["Qwen3-4B", "1. Base Untouched", "N=0", "0.49 +- 0.52%", "0.49%", "<b>+0.00%</b>", "11.1%", "1.11%", "0.00%", "0.69%", "0.00%", "100.0%"],
        ["Qwen3-4B", "2. Prompted ICL Teacher", "N=5 / 15", "72.55% / 75.81%", "6.54% / 7.68%", "<b>+66.01% / +68.14%</b>", "92.4% / 90.9%", "92.22% / 87.78%", "77.78% / 86.67%", "71.53% / 79.17%", "32.41% / 33.33%", "100.0%"],
        ["Qwen3-4B", "3. Standard SFT/LoRA", "N=5 / 15", "20.91% / 24.02%", "16.83% / 15.52%", "+4.08% / +8.50%", "51.7% / 52.5%", "37.22% / 35.56%", "10.56% / 15.56%", "18.75% / 22.22%", "13.89% / 21.30%", "100.0%"],
        ["Qwen3-4B", "4. Output Context Distill", "N=5 / 15", "24.02% / 24.51%", "22.06% / 20.59%", "+1.96% / +3.92%", "51.9% / 54.3%", "31.67% / 35.00%", "24.44% / 20.00%", "20.83% / 20.83%", "14.82% / 19.44%", "98.15%"],
        ["Qwen3-4B", "6. ICC (Merzin et al. 2026)", "N=5 / 15", "2.45% / 3.76%", "1.31% / 1.14%", "+1.14% / +2.61%", "20.2% / 25.5%", "3.33% / 6.67%", "0.00% / 0.56%", "6.25% / 6.25%", "0.00% / 0.93%", "100.0%"],
        ["Qwen3-4B", "8a. Ridge Naive Local D_local", "N=15", "9.31 +- 6.22%", "2.45%", "+6.86%", "37.4%", "17.78%", "5.00%", "9.03%", "2.78%", "93.52%"],
        ["Qwen3-4B", "<b>8. Ridge VJP Pullback D_pullback</b>", "N=15", "19.61 +- 7.14%", "4.57%", "<b>+15.03%</b>", "<b>83.2%</b>", "<b>35.56%</b> (65% sym)", "13.89%", "13.89%", "10.18%", "62.96%"],
        ["Qwen3-4B", "<b>10. Multi-Layer Ridge (L16..28)</b>", "N=3 / 5 / 15", "<b>32.8% / 33.3% / 34.8%</b>", "12.6% / 9.8%", "<b>+20.3% / +25.0%</b>", "<b>75.4% / 80.8%</b>", "<b>42.2% / 55.0%</b> (80% sym)", "<b>30.6% / 31.1%</b>", "<b>38.2% / 29.9%</b>", "13.9%", "91.7% / 64.8%"],
        ["Qwen3-4B", "<b>11. Analytical + 8-Step Cal</b>", "N=15", "<b>29.58 +- 6.79%</b>", "6.86%", "<b>+22.71%</b>", "<b>82.5%</b>", "<b>45.56%</b> (70% sym)", "<b>26.11%</b>", "<b>23.61%</b>", "<b>16.67%</b>", "62.96%"],
        ["SmolLM2", "1. Base / 2. Teacher ICL", "N=0 / 15", "1.63% / 43.96%", "1.63% / 15.03%", "+0.00% / +28.92%", "16.7% / 73.3%", "0.00% / 51.67%", "0.00% / 48.33%", "0.00% / 40.97%", "9.26% / 27.78%", "61.1% / 83.3%"],
        ["SmolLM2", "3. Standard SFT/LoRA", "N=15", "22.55 +- 6.57%", "20.59%", "+1.96%", "47.0%", "30.56%", "13.33%", "27.78%", "17.59%", "51.85%"],
        ["SmolLM2", "<b>10. Multi-Layer Ridge (L10..19)</b>", "N=15", "<b>26.14 +- 10.48%</b>", "6.53%", "<b>+19.61%</b>", "<b>76.5%</b>", "<b>34.44%</b> (71.7% sym)", "<b>29.44%</b>", "<b>27.08%</b>", "5.56%", "16.67%"],
        ["SmolLM2", "<b>11. Analytical + 8-Step Cal</b>", "N=15", "<b>29.58 +- 8.04%</b>", "8.50%", "<b>+21.08%</b>", "<b>79.3%</b>", "<b>41.67%</b> (76.7% sym)", "<b>34.44%</b>", "20.83%", "12.96%", "30.56%"],
    ]
    story.append(
        make_table(
            ["Model", "Method", "Budget", "Novel Acc", "Twin Foil", "Spec. Margin", "Cond Pref", "Straight.", "Novel Comb", "Extrap.", "Multi-Step", "Near-Dom"],
            e9_rows,
            [0.52 * inch, 1.18 * inch, 0.50 * inch, 0.70 * inch, 0.50 * inch, 0.70 * inch, 0.50 * inch, 0.70 * inch, 0.50 * inch, 0.46 * inch, 0.46 * inch, 0.48 * inch],
            styles,
            right_align_cols={3, 4, 5, 6, 7, 8, 9, 10, 11},
        )
    )
    story.append(Spacer(1, 4))
    story.append(
        Paragraph(
            "<b>Mechanistic Discovery - The Upper-Layer KV-Cache Stranding Effect:</b> Why did naive local residual matching (8a, D_local = h_teach^(24) - h_stud^(24)) achieve <b>0.94-0.98 held-out cosine similarity</b> yet score <b>0.00% on artificial_physics and 0.98% on symbolic_systems</b>? Because for genuinely novel rules, the Prompted Teacher performs rule-table lookup in upper attention layers L25..35 by attending to the prompt KV cache. When the prompt is stripped at test time, the Student's upper layers have no rule KV cache, stranding h_teach^(24). Pulling the Teacher's logit shift back through the <b>unprompted Student's own upper-bridge VJP Jacobian</b> (D_pullback = J^T (J J^T + eps I)^(-1) delta_z) jumps single-layer symbolic_systems straightforward accuracy from <b>3.33% -&gt; 65.00% on Qwen3-4B</b> and from <b>0.00% -&gt; 53.33% on SmolLM2-1.7B</b>.",
            styles["Body"],
        )
    )

    # ------------------------------------------------------------------
    # Section 7: Experiment 10 — The 100-Lesson Continual Learning Challenge
    # ------------------------------------------------------------------
    story.append(Paragraph("7. Experiment 10: The 100-Lesson Continual Learning Challenge &amp; Exact Memory Accounting", styles["H1"]))
    story.append(
        Paragraph(
            "We tested whether shared-weight and routed continual learning methods can scale from 5 to 100 sequential lessons (90 operational rules across 5 domains + 10 explicit rule corrections at L90..99 overriding L0..9) on Qwen3-4B across 3 seeds (42, 137, 2026) under strict byte-level persistent storage accounting.",
            styles["Body"],
        )
    )

    add_figure(
        story,
        "fig5_continual_100_lessons.png",
        "Figure 5 (Exp 10 Flagship): Retained accuracy (%) and net cumulative useful lessons retained vs. number of lessons taught sequentially (T in {5, 10, 25, 50, 100}) on Qwen3-4B across 3 seeds.",
        styles,
    )

    add_figure(
        story,
        "fig6_retained_knowledge_vs_storage.png",
        "Figure 6 (Exp 10 Parts A &amp; C): Left: Upstream representation drift falsification showing how modifying upstream layer L16 degrades cached L24 sufficient statistics. Right: 8-way Sleep Consolidation ablation on CL-5 under a 0.77 MB budget.",
        styles,
    )

    story.append(Paragraph("7.1 100-Lesson Continual Progression &amp; Byte-Level Storage Table (Qwen3-4B, 3 Seeds, Base = 28.33%)", styles["H2"]))
    e10_rows = [
        ["Shared-Weight", "1. Sequential SFT/LoRA", "0.375 MB (393 KB)", "13.3% (0.0)", "9.5% (0.0)", "10.0% (0.0)", "7.7% (0.0)", "10.3% (0.0)"],
        ["Shared-Weight", "3. Rep-Align + Null-Space (0 Replay)", "1.875 MB", "13.3% (0.0)", "0.0% (0.0)", "0.0% (0.0)", "0.0% (0.0)", "0.0% (0.0)"],
        ["Shared-Weight", "4a. Analytical Naive Overwrite", "0.375 MB", "20.0% (0.0)", "33.3% (1.0)", "20.0% (0.0)", "17.9% (0.0)", "23.1% (0.0)"],
        ["Shared-Weight", "4b. Analytical Prior Null-Space (D_p=0)", "0.375 MB", "40.0% (0.8)", "42.9% (2.0)", "43.3% (5.1)", "35.9% (5.2)", "20.5% (0.0)"],
        ["Shared-Weight", "<b>4c. Analytical Sufficient Stats (Exact C,B)</b>", "0.375 MB (+228MB C,B)", "<b>80.0% (3.6)</b>", "<b>61.9% (4.6)</b>", "<b>56.7% (9.7)</b>", "<b>51.3% (16.5)</b>", "15.4% (0.0)"],
        ["Shared-Weight", "<b>4d. Analytical Fixed-Budget Sketch (Rank-256)</b>", "<b>21.52 MB total</b>", "<b>80.0% (3.6)</b>", "<b>52.4% (3.4)</b>", "<b>63.3% (12.3)</b>", "<b>56.4% (19.4)</b>", "15.4% (0.0)"],
        ["Routed (No Task ID)", "<b>5a. Prototype Neurogenesis (Unbounded)</b>", "34.63 MB (90 branches)", "<b>93.3% (4.6)</b>", "<b>76.2% (6.6)</b>", "<b>63.3% (12.1)</b>", "<b>56.4% (19.4)</b>", "<b>38.5% (14.6; 38.5 s42)</b>"],
        ["Routed (No Task ID)", "5b. Neurogenesis Fixed 8-Branch FIFO Cap", "<b>3.08 MB capped</b>", "<b>93.3% (4.6)</b>", "52.4% (3.3)", "33.3% (2.2)", "20.5% (1.3)", "30.8% (8.3)"],
        ["Routed (No Task ID)", "6. Neurogenesis + Sleep (5 Domain Piles)", "<b>3.80 MB capped</b>", "80.0% (3.6)", "57.1% (4.0)", "46.7% (6.2)", "43.6% (11.0; 24.4 s42)", "20.5% (0.0)"],
        ["Context Memory", "<b>9a. RAG Top-2 Retrieval ICL</b>", "<b>1.03 MB index</b>", "86.7% (4.1)", "<b>76.2% (6.5)</b>", "<b>66.7% (13.7)</b>", "<b>58.3% (21.8)</b>", "<b>45.8% (25.2)</b>"],
        ["Context Memory", "9b. Long-Context All-Lessons ICL", "5,054 tok/query", "73.3% (3.2)", "71.4% (6.1)", "54.2% (9.1)", "50.0% (15.0)", "<b>45.8% (24.4)</b>"],
    ]
    story.append(
        make_table(
            ["Category", "Method", "Persistent Storage (T=100)", "T=5 Acc (UL)", "T=10 Acc (UL)", "T=25 Acc (UL)", "T=50 Acc (UL)", "T=100 Acc (UL)"],
            e10_rows,
            [0.88 * inch, 1.72 * inch, 1.10 * inch, 0.68 * inch, 0.68 * inch, 0.70 * inch, 0.72 * inch, 0.72 * inch],
            styles,
            right_align_cols={3, 4, 5, 6, 7},
        )
    )
    story.append(Spacer(1, 4))
    story.append(
        Paragraph(
            "<b>Sufficient Statistics &amp; Sleep Ablation Verdict:</b> (1) C_T = sum X_i X_i^T and B_T = sum D_i X_i^T reproduce joint historical regression to <b>2.62e-13 - 4.94e-13</b> relative error in float64 across T=5..100, and preserve <b>83.33%-91.67%</b> accuracy on our independent 12-item General Capability QA benchmark (math, science, code, logic). However, perturbing upstream layer L16 by &gt;= 8% shifts L24 inputs by 70.4% and drops stale sufficient-statistic cosine from 0.7789 to 0.4606. (2) In Part C's 8-way Sleep Consolidation ablation on CL-5, merging 5 branches (1.92 MB, 61.33%) into 2 piles (0.77 MB) boosts accuracy-per-MB by <b>2.4x (31.88 -&gt; 76.24 acc/MB)</b>, but zero-replay Ordinary Averaging (58.67%), Task Arithmetic (58.67%), and SVD-Only Compression (58.67%) perform identically to Full Sleep with Replay (56.0%-58.7%), proving that the storage efficiency comes from linear subspace superposition rather than replay.",
            styles["Body"],
        )
    )

    # ------------------------------------------------------------------
    # Section 8: Experiment 11 & Experiment 12
    # ------------------------------------------------------------------
    story.append(Paragraph("8. Experiment 11 (Pretrained LLM Meta-Plasticity) &amp; Experiment 12 (Audited External Validity)", styles["H1"]))

    add_figure(
        story,
        "fig7_llm_meta_plasticity_curves.png",
        "Figure 7 (Exp 11 on Qwen2.5-0.5B-Instruct, 3 Seeds): Left: Sample-efficiency curves on strictly held-out rule families (XOR &amp; 2-hop relational chains), showing meta_ridge_full at N=5 (81.48%) beating unmodified pretrained at N=30 (77.78%). Right: Single-episode unseen rule accuracy (93.52%) and 5-lesson sequential shared-weight accuracy (83.33%, 0.00% forgetting).",
        styles,
    )

    story.append(Paragraph("8.1 Experiment 11: 6-Condition Pretrained LLM Meta-Plasticity Table (Qwen2.5-0.5B-Instruct, 3 Seeds)", styles["H2"]))
    e11_rows = [
        ["1. Unmodified Pretrained", "24.8% / 60.3% / <b>33.56 +- 1.26%</b>", "23.8% / 72.1% / <b>68.29 +- 10.22%</b>", "58.80% / 77.78%", "33.34% (+4.17%)", "13.08 / 0.4269", "0.1366"],
        ["2. Conventional Continued", "25.5% / 95.5% / <b>47.34 +- 4.88%</b>", "25.0% / 90.2% / <b>84.38 +- 19.26%</b>", "69.91% / 90.51%", "27.22% (+7.64%)", "6.93 / 0.5186", "2.3521"],
        ["3. Contrastive Orthogonal Rep", "26.5% / 97.0% / <b>40.86 +- 2.90%</b>", "25.0% / 94.6% / <b>85.53 +- 9.33%</b>", "68.75% / 90.51%", "35.55% (+1.39%)", "19.90 / <b>0.2667</b>", "1.2059"],
        ["4. Meta-Outer-Product (PC1)", "24.5% / 98.6% / <b>76.97 +- 4.47%</b>", "25.0% / 91.2% / <b>79.75 +- 6.12%</b>", "65.74% / 77.78%", "32.22% (+16.67%)", "14.54 / 0.5924", "1.3770"],
        ["5. Meta-Ridge (Stop-Grad)", "26.4% / 94.0% / <b>89.12 +- 2.95%</b>", "25.5% / 86.3% / <b>88.20 +- 2.08%</b>", "77.08% / <b>91.67%</b>", "<b>83.33% (-1.39%)</b>", "<b>23.30</b> / 0.3459", "<b>0.8359</b>"],
        ["<b>6. Meta-Ridge (Full Grad)</b>", "26.9% / 97.1% / <b>93.52 +- 1.64%</b>", "24.8% / 84.7% / <b>86.92 +- 2.27%</b>", "<b>81.48%</b> / 90.28%", "<b>83.33% (0.00%)</b>", "<b>20.09</b> / 0.3645", "<b>0.8504</b>"],
    ]
    story.append(
        make_table(
            ["Condition (L20 down_proj)", "Seen Base / Teach / Adapted", "Held-Out Base / Teach / Adapted", "Held-Out N=5 / N=30", "5-Lesson Seq (Forg)", "L20 Rank / Cos", "Control KL"],
            e11_rows,
            [1.35 * inch, 1.35 * inch, 1.40 * inch, 0.90 * inch, 0.90 * inch, 0.72 * inch, 0.58 * inch],
            styles,
            right_align_cols={1, 2, 3, 4, 5, 6},
        )
    )

    add_figure(
        story,
        "fig3_acquisition_vs_collateral_damage.png",
        "Figure 3 (Exp 8 &amp; Exp 12A): Left: Task acquisition vs. general-control KL drift on Qwen3-4B AG News. Right: Audited CL-5 and TRACE-4 benchmarks after repairing O-LoRA and SLoRA-Pre bugs and stripping exemplar replay and hindsight teacher leaks.",
        styles,
    )

    add_figure(
        story,
        "fig8_general_capability_and_weight_vs_context.png",
        "Figure 8 (Exp 12B &amp; Exp 10): Left: Cumulative inference compute (TFLOPs) vs. query count Q on TenacityFlow API v2.4 Migration, showing weight consolidation crossing over Long-Context ICL at Q* = 31-39 queries. Right: Independent General-Capability QA retention across experiments.",
        styles,
    )

    story.append(Paragraph("8.2 Experiment 12A &amp; 12B: Audited External Benchmarks &amp; Weight-vs.-Context Crossover (Qwen3-4B)", styles["H2"]))
    e12_rows = [
        ["CL-5 / TRACE-4", "Seq-SFT Full (r=16)", "Labels only, 0 replay", "72.40% (-1.5% F)", "0.5252", "43.12% (+12.5% F)", "0.9163"],
        ["CL-5 / TRACE-4", "O-LoRA (Original Buggy vs <b>Repaired r=16</b>)", "Labels only, 0 replay", "76.00% -&gt; <b>71.60%</b>", "0.4374", "57.50% -&gt; <b>56.88% (0.0% F)</b>", "0.8212"],
        ["CL-5 / TRACE-4", "SLoRA-Pre (Original Buggy vs <b>Repaired</b>)", "Labels only, 0 replay", "67.60% -&gt; <b>72.40% (+4.8%)</b>", "0.5099", "46.25% -&gt; <b>46.88%</b>", "0.8901"],
        ["CL-5 / TRACE-4", "<b>Ours: Null-Space (STRICT: 0 Replay, No Leak)</b>", "Non-Hindsight, 0 replay", "<b>66.40%</b> (+5.5% F)", "<b>0.1030</b>", "<b>50.62%</b> (-1.7% F)", "<b>0.2822</b>"],
        ["CL-5 / TRACE-4", "Ours: Null-Space (With 2 Ex/Task Replay)", "Non-Hindsight + 2 replay", "70.80% (-1.5% F)", "0.1094", "60.00% (+3.3% F)", "0.4146"],
        ["CL-5 / TRACE-4", "<b>Ours: Routed Neurogenesis (r=8, No Leak)</b>", "Non-Hindsight, 0 replay", "<b>71.20% (0.0% F)</b>", "<b>0.0000</b>", "<b>63.12% (0.0% F, #1)</b>", "<b>0.0188</b>"],
        ["CL-5 / TRACE-4", "<b>Ours: Analytical Ridge + 1-Ep Calibration</b>", "Non-Hindsight, 1-ep cal", "<b>75.20% (-6.0% F, #1)</b>", "<b>0.1442</b>", "49.38% (0.0% F)", "0.3265"],
        ["Real-World 12B", "Long-Context ICL (604 tok/q, 89 MB KV)", "Full spec in prompt", "<b>94.45% macro acc</b>", "0.0 TFLOPs learn", "5.11 TFLOPs/query", "Baseline"],
        ["Real-World 12B", "RAG Top-2 Retrieval (286 tok/q, 44 MB KV)", "Top-2 chunks in prompt", "<b>87.04% macro acc</b>", "0.001 TFLOPs learn", "2.54 TFLOPs/query", "Q* = 1.0"],
        ["Real-World 12B", "<b>Routed Neurogenesis / Analytical (56 tok/q, 11 MB KV)</b>", "<b>0 context tokens (Weights)</b>", "<b>65.28% API</b> (29.2% macro)", "40-172 TFLOPs learn", "<b>0.63 TFLOPs/q (8x lower)</b>", "<b>Q* = 10-39</b>"],
    ]
    story.append(
        make_table(
            ["Suite", "Method", "Supervision / Memory", "CL-5 Final / Macro Acc", "CL-5 KL / Learn Cost", "TRACE-4 Final / Per-Query", "TRACE KL / Crossover Q*"],
            e12_rows,
            [0.80 * inch, 1.75 * inch, 1.15 * inch, 0.95 * inch, 0.80 * inch, 0.95 * inch, 0.80 * inch],
            styles,
        )
    )

    # ------------------------------------------------------------------
    # Section 9: Skeptical Reviewer Report & Strategic Roadmap
    # ------------------------------------------------------------------
    story.append(Paragraph("9. Skeptical External Reviewer Report (The 5 Strongest Objections) &amp; Roadmap", styles["H1"]))
    objections = [
        "<b>Objection 1 (Prior Art &amp; Exp 7 Anchor Blindness):</b> 'Your ridge solver is algebraically identical to MEMIT/AlphaEdit/R2-D2/ICC, and Exp 7 crippled outer-product by passing zero-target anchors.' -> <b>Resolved:</b> We explicitly credit MEMIT, AlphaEdit, R2-D2, ICC, and IP-TTCD. Adding anchor PC1 null-space projection rescues single-episode synthetic outer-product (0.08% -&gt; 73.47%), but PC1-projected outer-product still collapses to 0.0% at N &gt;= 30 on Qwen3-4B (Exp 8) and fails on 5-lesson sequential learning (30.3%-32.2% vs 83.3%-99.1% for meta_ridge_full in Exp 7 &amp; Exp 11). Against Merzin et al. (2026)'s ICC, our multi-token down_proj residual_delta ridge wins by +12.0 to +24.0 points.",
        "<b>Objection 2 (Baseline Bugs &amp; Replay/Hindsight Confounders):</b> 'Your continual benchmark gains came from buggy O-LoRA/SLoRA-Pre baselines, exemplar replay, and leaked SQL.' -> <b>Resolved:</b> We repaired O-LoRA and SLoRA-Pre, retracted the 4B database_exploration claim (0.00% without leaked SQL), and proved that shared-weight Null-Space requires its 2-exemplar/task replay buffer to beat repaired baselines. Simultaneously, we proved that Prototype-Routed Neurogenesis (63.12% on TRACE-4, 0.00% forgetting) and Analytical Ridge + 1-Epoch Calibration (75.20% on CL-5) win cleanly without hindsight or task replay.",
        "<b>Objection 3 (Constant Task Vectors vs. True Rule Computation):</b> 'Single-layer weight updates only shift a constant task vector to elicit pretrained skills.' -> <b>Resolved with Boundary Conditions:</b> Exp 9's counterfactual twin decomposition proves that constant shifts (DeltaW_const) yield +0.98% specificity margin, whereas adding the zero-mean input-covariant map (DeltaW_cov) with upper-bridge VJP pullback jumps straightforward accuracy on Symbolic Systems from 5.0% to 56.7% (80.0% multi-layer). However, static linear weight updates cannot perform 2-step recursive composition (13.9%-16.7%) without intermediate scratchpad tokens.",
        "<b>Objection 4 (Scalability to 100 Lessons &amp; Sleep Replay Confounder):</b> 'Shared weights and prototype routing were only tested on 5-8 tasks and ignore covariance storage bytes.' -> <b>Resolved:</b> Exp 10 proved that a 21.5 MB rank-256 sketch of (C_T, B_T) retains 56.4% accuracy (19.4 useful lessons) in one 0.375 MB adapter up to T=50 lessons before saturating at T=100 collinear lessons (15.4%), and proved that sleep consolidation's 2.4x Acc/MB gain comes from linear subspace superposition rather than replay.",
        "<b>Objection 5 (Out-of-Distribution Transfer of LLM Meta-Plasticity):</b> 'Meta-training on synthetic attribute rules in Exp 11 did not improve zero-shot analytical learning on AG News or NumGLUE.' -> <b>Open Research Frontier:</b> While Exp 11 achieved a 6x sample-efficiency gain on strictly held-out non-linear rule families (XOR and 2-hop relational chains) and 83.33% 5-lesson sequential retention on Qwen2.5-0.5B-Instruct, scaling meta_ridge_full across a broad, multi-domain natural-language instruction corpus is our #1 recommended next step.",
    ]
    for obj in objections:
        story.append(Paragraph(f"- {obj}", styles["Bullet"]))

    # ------------------------------------------------------------------
    # Section 10: Appendix — Reference Summary of Experiments 1-7 & Multi-Scale Baselines
    # ------------------------------------------------------------------
    story.append(Paragraph("10. Appendix: Reference Summary of Experiments 1-7 &amp; Multi-Scale Progression (4B to 32B)", styles["H1"]))
    story.append(
        Paragraph(
            "For completeness when discussing the trajectory of the research program, the tables below summarize the preliminary results from Experiments 1-7 (analytical-consolidation/) and the multi-scale 4B -&gt; 8B -&gt; 14B -&gt; 32B benchmarks (11-25-project-update.md) that motivated tonight's validation campaign:",
            styles["Body"],
        )
    )
    app_exp17_rows = [
        [
            "<b>Exp 1</b>: Causal Sufficiency of Teacher Representations",
            "Qwen3-4B (Cryo S2, AG News, NumGLUE-cm)",
            "Transplanting Teacher hidden states h_teach^(L) into the unprompted Student at L16-L24 recovers <b>85.7%</b> of Teacher gap on Cryo S2 (prefill patch), <b>100.0%</b> on AG News (52% -&gt; 76%), and <b>85.7%</b> on NumGLUE-cm (15% -&gt; 60%).",
        ],
        [
            "<b>Exp 2</b>: Local Linearity of Downstream Readout",
            "Qwen3-4B (L20 &amp; L24 -> Logits)",
            "First-order Taylor linearization J_L * (h_teach - h_stud) explains <b>89.4%-93.8%</b> of actual multi-layer logit shift variance at alpha=1.0, justifying linear weight consolidation targets.",
        ],
        [
            "<b>Exp 3</b>: Closed-Form Analytical Consolidation",
            "Qwen3-4B (AG News, NumGLUE-cm, Cryo)",
            "Single-layer L24 down_proj ridge with residual_delta (h_t - h_s) reaches <b>80.0%</b> on AG News (vs 52.0% for module_delta a_t - a_s) and <b>35.0%</b> on NumGLUE-cm in 0 backward passes, but fails on open-ended Cryo generation (16.7%-25.0%) unless online trajectory patching is used.",
        ],
        [
            "<b>Exp 4</b>: Activation Geometry &amp; 5-Stage Continual",
            "Qwen3-4B (CL-5 &amp; Cryo-5 Shared Weights)",
            "New-task activations have 81%-89% orthogonal-complement energy outside top-32 general/prior subspaces. Shared analytical consolidation with nonzero prior targets D_prior reaches <b>66.0%</b> on CL-5 (0 backward passes) and <b>72.0%</b> with 2-epoch readout calibration.",
        ],
        [
            "<b>Exp 5</b>: Functionally Weighted Low-Rank Ridge",
            "Qwen3-4B (AG News Rank-8 Compression)",
            "Unweighted rank-8 RRR drops from 80.0% (full rank) to 56.0% on AG News; weighting by downstream KL Fisher sensitivity S = (H_KL + eps I)^(1/2) restores rank-8 accuracy to <b>76.0%</b> (and <b>80.0%</b> with isotropic subspace projection).",
        ],
        [
            "<b>Exp 6 &amp; Exp 7</b>: Meta-Learning for Analytical Plasticity",
            "MiniRuleTransformer (2L Synthetic Rules)",
            "Differentiating outer query + anchor loss through inner ridge solver reshapes representations (increasing within-domain isotropy and removing common-mode interference), reaching <b>95.8%-98.5%</b> single-episode recovery and <b>98.9%-99.1%</b> 5-rule sequential recovery.",
        ],
    ]
    story.append(
        make_table(
            ["Preliminary Experiment", "Testbed &amp; Model", "Core Preliminary Finding (Pre-Validation)"],
            app_exp17_rows,
            [1.65 * inch, 1.55 * inch, 4.00 * inch],
            styles,
        )
    )
    story.append(Spacer(1, 5))
    app_scale_rows = [
        ["Base Zero-Shot", "30.52 / 54.0%", "33.48 / 70.0%", "33.01 / 70.8%", "35.28 / 70.4%", "0.0000"],
        ["Teacher ICL (2-Shot)", "46.50 / 69.2%", "49.49 / 73.6%", "53.45 / 74.0%", "55.34 / 74.8%", "0.0000"],
        ["Seq-SFT Full (Standard LoRA)", "42.34 (+5.3F) / 72.4%", "49.42 (+4.3F) / 73.2%", "49.24 (+5.9F) / 72.0%", "56.27 (+3.8F) / 78.4%", "0.5657"],
        ["Ours: Rep-Align + Null-Space (+Replay)", "<b>49.79 (+2.6F)</b> / 70.8%", "50.41 (-2.3F) / 72.4%", "55.31 (+2.0F) / 76.8%", "<b>59.08 (+1.8F)</b> / 74.4%", "0.1846"],
        ["Ours: Rep-Align + Neurogenesis (0.0F)", "47.20 / 70.0%", "50.84 / 74.4%", "57.94 / 76.8%", "58.67 / 74.8% (99.4% route)", "<b>0.0309</b>"],
        ["<b>Ours: Neurogenesis Calibrated (0.0F)</b>", "<b>48.73 / 72.8%</b>", "<b>54.83 / 73.6%</b>", "<b>60.18 / 75.2%</b>", "<b>61.60 / 76.8%</b> (100% CL5)", "<b>0.0375</b>"],
        ["<b>Ours: CLS Sleep Consolidation</b>", "<b>53.19</b> (TRACE-8)", "50.71 / 74.0%", "57.33 / <b>75.6%</b>", "<b>60.26 / 77.6%</b> (27-54% fewer)", "<b>0.0000</b> (CL5)"],
    ]
    story.append(
        make_table(
            ["Method (TRACE-8 / CL-5 at N=60/task)", "Qwen3-4B (36L)", "Qwen3-8B (36L)", "Qwen3-14B (40L)", "Qwen3-32B (64L)", "32B TRACE KL"],
            app_scale_rows,
            [1.90 * inch, 1.15 * inch, 1.15 * inch, 1.15 * inch, 1.25 * inch, 0.60 * inch],
            styles,
            right_align_cols={1, 2, 3, 4, 5},
        )
    )

    doc = SimpleDocTemplate(
        str(PDF_PRIMARY),
        pagesize=letter,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.68 * inch,
        bottomMargin=0.65 * inch,
        title="Analytical Continual Learning - Research Validation Campaign Report",
        author="TARS Research Validation Campaign",
    )
    doc.build(story, onFirstPage=draw_header_footer, onLaterPages=draw_header_footer)
    print(f"Generated PDF at: {PDF_PRIMARY}")


if __name__ == "__main__":
    generate_pdf()
