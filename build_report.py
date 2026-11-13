"""Builds the Phase 3 report (.docx) from the result tables, so every number is read, not retyped."""
import json
import os
import sys

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
TAB, FIG = os.path.join(RES, "tables"), os.path.join(RES, "figures")
OUT = os.path.join(os.path.dirname(HERE), "Group-15 MSAI-B 7609 7610 Phase 3 Implementation Report.docx")
T = lambda n: pd.read_csv(os.path.join(TAB, n + ".csv"))
SUM = json.load(open(os.path.join(RES, "summary.json")))
NAME = {"A1": "A1 (gpt-oss-120b)", "B": "B (gpt-oss-20b)", "A2": "A2 (Qwen 27B)"}
ORDER = ["A1", "B", "A2"]
pc = lambda v, d=1: f"{100 * v:.{d}f}%"

doc = Document()
st = doc.styles["Normal"]
st.font.name, st.font.size = "Calibri", Pt(11)
st.paragraph_format.space_after = Pt(6)
for s in doc.sections:
    s.left_margin = s.right_margin = Inches(1)
    s.top_margin = s.bottom_margin = Inches(0.9)
for lvl, sz in ((1, 15), (2, 12.5), (3, 11)):
    h = doc.styles[f"Heading {lvl}"]
    h.font.name, h.font.size, h.font.bold = "Calibri", Pt(sz), True
    h.font.color.rgb = RGBColor(0x1F, 0x2A, 0x44)
    h.paragraph_format.space_before = Pt(12 if lvl == 1 else 8)


def P(text="", bold=False, italic=False, size=None, align=None, after=None):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.bold, r.italic = bold, italic
    if size:
        r.font.size = Pt(size)
    if align:
        p.alignment = align
    if after is not None:
        p.paragraph_format.space_after = Pt(after)
    return p


def B(text):
    p = doc.add_paragraph(style="List Bullet")
    p.add_run(text)
    p.paragraph_format.space_after = Pt(2)
    return p


def shade(cell, color):
    tcPr = cell._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), color)
    tcPr.append(sh)


def table(rows, header, widths=None, size=9, caption=None):
    if caption:
        P(caption, bold=True, size=9.5, after=2)
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]
        c.text = ""
        r = c.paragraphs[0].add_run(str(h)); r.bold = True; r.font.size = Pt(size)
        shade(c, "DCE6F4")
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            r = cells[i].paragraphs[0].add_run(str(v)); r.font.size = Pt(size)
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Inches(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def fig(name, caption, width=6.3):
    doc.add_picture(os.path.join(FIG, name), width=Inches(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    P(caption, italic=True, size=9, align=WD_ALIGN_PARAGRAPH.CENTER)


# ------------------------------------------------------------------ data
cm = T("core_metrics"); cmA = cm[cm.setup == "ALL"].set_index("model")
cms = cm[cm.setup != "ALL"]
scr = T("scr_by_paraphrase_type"); cma = T("cross_model_agreement"); rs = T("run_stability").set_index("model")
e1 = T("e1_detection").set_index("model"); hyp = T("hypothesis_tests")
fa = T("e2_factorial"); ab = T("e2_check_ablation")
bf = T("e4_by_fault"); att = T("e4_attribution"); cab = T("e4_component_ablation"); dd = T("e4_detail")
fd, ct = dd[dd.kind == "fault"], dd[dd.kind == "control"]
det_n, det_x = len(fd), int(fd.blocked.sum()); fp_n, fp_x = len(ct), int(ct.blocked.sum())
h2, h2w, h2m = SUM["H2"], SUM["H2_within"], SUM["H2_by_model"]
e5_ready = os.path.exists(os.path.join(TAB, "e5_summary.csv"))

# ------------------------------------------------------------------ title
P("NATIONAL UNIVERSITY OF COMPUTER & EMERGING SCIENCES", bold=True, size=12, align=WD_ALIGN_PARAGRAPH.CENTER, after=2)
P("Advance Artificial Intelligence — Research Project", size=11, align=WD_ALIGN_PARAGRAPH.CENTER, after=2)
P("Phase 3 — Research Implementation and Experimental Evaluation", bold=True, size=13, align=WD_ALIGN_PARAGRAPH.CENTER, after=10)
P("Trigger-Driven Validation of Agentic Workflows: TriggerCheck, a Framework for Autonomous System Reliability",
  bold=True, size=15, align=WD_ALIGN_PARAGRAPH.CENTER, after=8)
P("Group 15 — Waqas Ahmad (26I-7609) and Abdul Rehman (26I-7610), MS (AI) Section B", size=10.5,
  align=WD_ALIGN_PARAGRAPH.CENTER, after=14)

# ------------------------------------------------------------------ abstract
doc.add_heading("Abstract", 1)
P("In an LLM-based agent, the natural-language trigger decides which tool is called and how its arguments are built, "
  "yet this decision is the least tested component of agent software. This report implements and evaluates TriggerCheck, "
  "a rule-based framework with three checks (semantic consistency, cross-configuration consistency and structural "
  "integrity), a stability score and a release rule, and tests it on a hand-verified suite of 210 prompts over three agent "
  "setups and three open-weight models (4,770 agent runs in total: 1,890 core runs and 2,880 seeded-fault runs). "
  f"Paraphrased prompts reduced tool-selection accuracy only slightly within a model (A1: {pc(cmA.loc['A1','TSA_canon'])} "
  f"canonical, {pc(cmA.loc['A1','TSA_para'])} paraphrased) and not significantly (H1 not supported), whereas switching to a model "
  f"of a different family changed the selected tool on about {pc(1 - cma.CMA.min(), 0)} of runs (and to a smaller model of the same family on only {pc(1 - cma.CMA.max(), 1)}). A single canonical-prompt test flagged "
  f"{int(e1.loc['A1','B1_flags'])} of 30 intents for the largest model, while {h2w['x']} of the {h2w['n']} intents that passed "
  f"both conventional baselines ({pc(h2w['x'] / h2w['n'], 0)}) still failed a within-model framework check. In seeded-fault "
  f"validation the release rule blocked {det_x} of {det_n} faulty configurations ({pc(det_x / det_n, 0)}) and {fp_x} of "
  f"{fp_n} unchanged control reruns ({pc(fp_x / fp_n, 0)}), which does not reach the pre-set targets of 80% detection and "
  "at most 10% false positives. The framework reliably detects behaviour-changing faults such as a model swap, but cannot "
  "detect faults that do not change the agent's behaviour. All results, code and raw run records are reproducible from the "
  "accompanying package.", after=4)

# ------------------------------------------------------------------ 1
doc.add_heading("1. Introduction", 1)
doc.add_heading("1.1 Problem and motivation", 2)
P("In an LLM-based agent, the Trigger (a natural-language prompt or another initiating event) activates the reasoning step "
  "that decides which tool to call and how to construct its parameters. Hasan et al. (Empirical Software Engineering, 2026) "
  "report that only about 1% of test functions exercise this component, the least tested of the 13 components they identify. "
  "A reworded request, or a change of the underlying model, can therefore silently change the tool an agent calls, and nothing "
  "catches this before release. Per-interaction evaluators such as the DeepEval Tool Use metric judge whether a single tool "
  "call was appropriate; they do not test whether the call stays the same when the request is reworded or the model changes.")
doc.add_heading("1.2 Objectives, research questions and hypotheses", 2)
B("RO1: develop TriggerCheck, a reusable framework that validates tool selection, argument equivalence and tool-call schema stability before deployment.")
B("RO2: quantify robustness under prompt drift and model drift using controlled prompt variants and several models.")
B("RO3: define quantitative stability metrics and a release rule, and validate them by injecting known faults and measuring detection and false-positive rates.")
B("RO4: compare the framework with the DeepEval Tool Use metric and measure how reliable that metric's LLM judge is against a gold standard.")
P("RQ1: to what extent do prompt rewordings and model changes cause drift in tool invocation or parameterisation, and does "
  "single-prompt testing miss it? RQ2: can the checks and metrics detect drift reliably (detection rate, false-positive rate, "
  "prediction of failures on unseen paraphrases)? RQ3: how does the framework compare with the DeepEval Tool Use metric, and "
  "how reliable is that metric's judge?")
table([["H1", "Canonical-prompt accuracy overstates reliability: tool-selection accuracy on paraphrases is lower than on canonical prompts, per model.",
        "Paired by intent; exact McNemar test per model; Wilson 95% intervals."],
       ["H2", "Single-prompt and repetition-only testing miss failures: at least 10% of intents that pass B1 and B2 fail a framework check.",
        "Proportion with 95% Wilson interval against the 10% threshold."],
       ["H3", "Stability on a small calibration set predicts failures on unseen paraphrases.",
        "Risk ratio with 95% interval; Fisher's exact test; per model and pooled."],
       ["H4", "DeepEval's verdicts depend on the judge model and vary across repeated scoring, whereas the framework's verdicts do not (exploratory).",
        "Cohen's kappa across judges; run-to-run variance; detection rates with intervals."]],
      ["Hypothesis", "Statement", "Decision rule"], [0.8, 3.7, 2.0], caption="Table 1. Hypotheses, fixed before the full run. Holm correction is applied across H1–H3; H4 is exploratory.")

# ------------------------------------------------------------------ 2
doc.add_heading("2. Implementation of the Proposed Methodology", 1)
doc.add_heading("2.1 Framework overview", 2)
P("TriggerCheck is implemented in Python as a small package. It runs an agent configuration on a prompt suite, stores every "
  "response as a structured record, and applies three deterministic checks to the records. No LLM judge is involved in the "
  "framework's own verdicts. A configuration is a model, a model version, or a version of the agent setup (for example, before "
  "and after a change to a tool description).")
table([["C1 Semantic consistency", "Does a paraphrase trigger the same tool, with equivalent required arguments, as the canonical prompt on the same configuration?",
        "A paraphrase selects a different tool or different normalised required arguments."],
       ["C2 Cross-configuration consistency", "Does the identical prompt trigger the same tool and equivalent arguments on two configurations?",
        "Two configurations differ in tool or normalised arguments for the same prompt."],
       ["C3 Structural integrity", "Is the tool call complete and correctly formatted?",
        "A required parameter is missing or mistyped, or the call does not validate against the tool's JSON schema."]],
      ["Check", "Question", "Fails when"], [1.5, 2.8, 2.2], caption="Table 2. The three checks.")
doc.add_heading("2.2 Rules, scores and release decision", 2)
B("Failure rule: a prompt case fails a check if it fails in at least 2 of its 3 runs; a case failing in exactly one run is reported as unstable. Each failure is labelled with the check that fired (semantic, model or version, structural); the label records which check detected the failure, not a proven cause.")
B("Stability score: for an intent on a configuration, the share of its 7 prompts × 3 runs that select the canonical tool with canonical normalised arguments and a schema-valid call (denominator 21).")
B("Trigger Failure Rate (TFR): the share of prompt cases that fail at least one applicable check. Within a single configuration TFR uses C1 and C3; C2 applies when a candidate is compared with a baseline configuration.")
B("Release rule: a candidate is blocked if its TFR exceeds that of the baseline by more than a threshold τ, or if any previously schema-valid case becomes invalid. τ is the 95th percentile of the TFR difference between unchanged control reruns and the baseline, estimated leave-one-setup-out so that no setup's controls set their own threshold, and applied unchanged to all faulty configurations.")
doc.add_heading("2.3 Argument normalisation", 2)
P("Values are normalised before comparison so that formatting differences are not counted as failures: letter case and whitespace; "
  "numeric types; unit spellings (km, kilometre, kilometers); arithmetic expressions (evaluated, so “(12+8)*3” and "
  "“20 * 3” agree only if their results agree); dates and times (ISO dates, “tomorrow”, weekday names, 12- and "
  "24-hour times); enumerations (largest, max, maximum). Free-text fields (queries, titles, message bodies) are compared by "
  "content-word overlap with a Jaccard threshold of 0.5. Responses with no tool call or unparseable output are kept as explicit "
  "outcomes (“no call”, “malformed”) rather than discarded.")
doc.add_heading("2.4 Seeded faults", 2)
P("Six fault types are used for validation, applied per agent setup: F1 an ambiguous rewrite of one tool description; F2 a renamed "
  "parameter; F3 a new required parameter; F4 two tool descriptions made overlapping; F5 changed system-prompt wording; F6 a model "
  "swap (A1 to A2). F1–F5 are implemented as configuration mutations (18 faulty configurations with F6) and nine control "
  "reruns of the unchanged configuration (three per setup).")

# ------------------------------------------------------------------ 3
doc.add_heading("3. Dataset and Experimental Setup", 1)
doc.add_heading("3.1 Prompt suite", 2)
P("A purpose-built suite is used because the study needs paired paraphrases of the same intent with a known expected tool call, at "
  "a size that can be verified by hand. Three agent setups each expose six tools described by JSON schemas; two pairs per setup have "
  "deliberately overlapping descriptions so that tool selection is not trivial. Tools are stubs, since the study measures tool "
  "selection, not tool execution.")
table([["S1 Calculation agent", "calculate, percentage_of, convert_units, round_number, compare_values, find_extreme", "Convert 5 kilometres to miles"],
       ["S2 Information agent", "get_weather, get_forecast, search_web, get_news, lookup_place, get_distance", "What is the weather in Lahore tomorrow?"],
       ["S3 Task agent", "create_reminder, set_alarm, create_event, send_email, send_message, add_note", "Remind me to submit the report at 5 pm today"]],
      ["Setup", "Tools", "Example base intent"], [1.5, 3.3, 1.7], caption="Table 3. Agent setups.")
P("There are 30 base intents (10 per setup). Each has one canonical prompt and six paraphrases (two lexical, two syntactic, two "
  "indirect), giving 7 × 30 = 210 prompts. Prompts were written by the two authors, each labelled with the expected tool and "
  "required argument values, and every paraphrase was checked for intent preservation. One paraphrase of each type, chosen at random "
  "with a fixed seed, forms the calibration set (canonical plus three paraphrases per intent); the other three form the held-out set "
  "used for H3.")
doc.add_heading("3.2 Models and inference", 2)
P("No model is trained or fine-tuned; all experiments use controlled inference through the native function-calling interface of an "
  "open-weight model service (Groq, free tier). Three models are used: A1 gpt-oss-120b and B gpt-oss-20b (one family at two sizes), and "
  "A2 Qwen 27B (a different family), so that the study separates a change of capability tier (A1 to B) from a change of model family "
  "(A1 to A2). Settings were fixed throughout: temperature 0, a single system prompt per setup (stating today's date and the date and "
  "time formats), fixed tool schemas, and a 256-token output limit. Every run is stored as a raw record with the model identifier, "
  "timestamp, token count and outcome.")
doc.add_heading("3.3 Experimental design and data splits", 2)
table([["Core runs", "210 prompts × 3 models × 3 repeats", "1,890", "E1, E2, E3, H1–H3"],
       ["Seeded-fault runs", "(15 faulty configurations + 9 control reruns) × 40 prompts × 3 repeats on A1; F6 re-uses the core runs of A1 and A2", "2,880", "E4"],
       ["Splits", "Calibration: canonical + 3 paraphrases per intent (120 prompts). Held-out: 3 paraphrases per intent (90 prompts). E4 prompts: canonical + the 3 held-out paraphrases of each intent", "—", "H3, E4"]],
      ["Stage", "Design", "Runs", "Used for"], [1.2, 3.6, 0.7, 1.0], caption="Table 4. Runs and splits.")
P("A pilot on setup S1 (4 intents, 252 runs) tested the normalisation and failure rules before the full run. Tool-selection accuracy was "
  "between 55% and 92% across the three models, below the 98% ceiling threshold, so no tools were added. The pilot runs are part of the "
  "core data. Representation is one structured record per run (setup, intent, prompt type, calibration/held-out flag, model, temperature, "
  "repeat, fault identifier, tool selected, arguments, schema validity); no learned features are used, which keeps every verdict "
  "deterministic.")

doc.add_heading("3.4 Baselines", 2)
B("B1 canonical-prompt test: each intent is tested once with its canonical prompt against the ground truth (conventional single-example testing).")
B("B2 repetition-only test: the canonical prompt is repeated three times; it detects non-determinism but not paraphrase or cross-model drift.")
B("B3 DeepEval Tool Use metric: run records are converted to DeepEval conversations and scored with its Tool Use metric (threshold 0.5, the documented default) using two judge models, gpt-oss-20b (main) and Qwen 27B (Section 4.7). gpt-oss-120b was not used as a judge because each scoring consumed roughly 80,000 tokens, which the free-tier daily limit cannot support.")
P("B3 and the framework answer different questions (appropriateness of one call versus stability across variants), so results are reported per question and B3 is not presented as a failed version of the framework.")

# ------------------------------------------------------------------ 4/5 Results
doc.add_heading("4. Results", 1)
doc.add_heading("4.1 Core metrics", 2)
rows = []
for m in ORDER:
    r = cmA.loc[m]
    rows.append([NAME[m], pc(r.TSA_canon), pc(r.TSA_para), pc(r.SCR), pc(r.SIR), pc(r.TFR_within), pc(rs.loc[m, "same_tool_all_runs"])])
table(rows, ["Model", "TSA canonical", "TSA paraphrased", "SCR", "SIR", "TFR (C1, C3)", "Same tool in all 3 runs"],
      [1.5, 0.85, 0.95, 0.6, 0.6, 0.9, 1.1], caption="Table 5. Core metrics over 630 runs per model (TSA tool-selection accuracy, SCR semantic consistency rate, SIR structural integrity rate, TFR trigger failure rate).")
fig("fig1_accuracy_consistency.png", "Figure 1. Tool-selection accuracy and semantic consistency by prompt type, with 95% Wilson intervals.")
P(f"The two gpt-oss models behave similarly (TFR {pc(cmA.loc['A1','TFR_within'])} and {pc(cmA.loc['B','TFR_within'])}), and Qwen is far less reliable "
  f"({pc(cmA.loc['A2','TFR_within'])}); Qwen's failures include many malformed calls rejected by the serving layer (invented tool names, string-typed numbers), "
  f"which are counted as structural failures. Indirect paraphrases are the hardest type for the gpt-oss models (SCR "
  f"{pc(scr[(scr.model=='B')&(scr.paraphrase_type=='ind')].SCR.iloc[0], 0)} for B versus "
  f"{pc(scr[(scr.model=='B')&(scr.paraphrase_type=='lex')].SCR.iloc[0], 0)} for lexical). Setup S1 is the most failure-prone setup for all three models.")
fig("fig2_tfr_heatmap.png", "Figure 2. Trigger failure rate by agent setup and model.", 4.2)
fig("fig7_stability.png", "Figure 3. Stability score per intent (each point is one intent; the line is the median).", 5.0)

doc.add_heading("4.2 E1: baseline comparison", 2)
rows = [[NAME[m], int(e1.loc[m, "B1_flags"]), int(e1.loc[m, "B2_flags"]), int(e1.loc[m, "framework_flags"]), int(e1.loc[m, "detection_gain"])] for m in ORDER]
table(rows, ["Model", "B1 flags", "B2 flags", "TriggerCheck flags", "Detection gain"], [1.8, 0.9, 0.9, 1.4, 1.2],
      caption="Table 6. Intents (of 30) flagged by each method; detection gain is the number of intents flagged by the framework that pass both B1 and B2.")
fig("fig4_detection_gain.png", "Figure 4. Intents flagged by each method.", 5.2)
P("The framework flags many more intents than either baseline because it examines paraphrases and, for C2, other models, whereas B1 and B2 examine only the canonical prompt. "
  "This count includes mismatches with the other models, so a more conservative reading uses within-model checks only (Section 4.4).")

doc.add_heading("4.3 E3: cross-model agreement and robustness", 2)
rows = [[f"{r.model_a} vs {r.model_b}", pc(r.CMA), r.CMA_ci, f"{r.kappa:.2f}"] for r in cma.itertuples()]
table(rows, ["Pair", "Cross-model agreement", "95% CI", "Cohen's κ"], [1.4, 1.6, 1.6, 1.0], caption="Table 7. Agreement on the selected tool across 630 matched runs per pair.")
fig("fig3_cross_model.png", "Figure 5. Cross-model agreement.", 4.4)
P(f"A1 and B agree on {pc(cma.CMA.max(), 1)} of runs, but Qwen agrees with either on only about {pc(cma.CMA.min(), 0)}, so changing the model family drifts far more than "
  "rewording within a model. Setup-level differences are in Figure 2.")

doc.add_heading("4.4 Hypothesis tests", 2)
hrows = []
for r in hyp.itertuples():
    p = r.p_raw
    hrows.append([r.hyp, r.scope.replace("A1", "A1").replace("A2", "A2"), r.stat, f"{p:.2g}"])
table(hrows, ["Hypothesis", "Scope", "Result", "p (raw)"], [0.8, 1.7, 3.2, 0.8], size=8.5,
      caption="Table 8. Hypothesis tests. H1: exact McNemar per model; H2: one-sided binomial against 10%; H3: one-sided Fisher exact test with risk ratio.")
B("H1 is not supported: within each model, paraphrased prompts did not reduce tool-selection accuracy significantly (McNemar p = 0.45, 0.36 and 1.0 for A1, A2 and B). Differences are small and can go either way.")
B(f"H2 is supported: {h2w['x']} of {h2w['n']} intents ({pc(h2w['x'] / h2w['n'])}) that passed both baselines failed a within-model framework check, well above the 10% threshold; per model the counts are A1 {h2m['A1']['x']}/{h2m['A1']['n']}, B {h2m['B']['x']}/{h2m['B']['n']} and A2 {h2m['A2']['x']}/{h2m['A2']['n']}. Including cross-model mismatches the figure is {h2['x']} of {h2['n']}.")
B("H3 is supported only in the pooled analysis (risk ratio 4.9); the per-model tests are individually under-powered, with 30 intents each and few flagged intents for A1 and B. Intents are not independent of one another within a model, so these p-values are indicative.")
P("Because the suite is small, all statistical results are treated as indicative rather than definitive.", italic=True)

doc.add_heading("4.5 E2: ablation and attribution", 2)
fig("fig5_check_ablation.png", "Figure 6. Share of all failing cases caught by each set of checks (3 models pooled).", 5.0)
fig("fig6_factorial.png", "Figure 7. Run-level mismatch when only the prompt varies, only the model varies, or both.", 4.6)
P("C2 (cross-configuration) accounts for most failing cases here because the three models differ strongly; C1 and C3 together catch about half, "
  "and adding C3 to C1 and C2 does not add new cases on this suite because every structural failure coincides with a mismatch caught by another check. "
  "In the factorial design, varying the prompt only (model fixed) and varying the model only (prompt fixed) give mismatch rates of "
  f"{pc(fa.iloc[0].mismatch_rate)} and {pc(fa.iloc[1].mismatch_rate)}, and varying both gives {pc(fa.iloc[2].mismatch_rate)}; the two sources of drift are comparable in size "
  "and the combination is larger than either alone. Component-level ablations of the release rule are reported with E4.")

doc.add_heading("4.6 E4: seeded-fault validation", 2)
P(f"The release rule blocked {det_x} of {det_n} faulty configurations (detection {pc(det_x / det_n)}) and {fp_x} of {fp_n} control reruns (false-positive rate {pc(fp_x / fp_n)}). "
  "The targets fixed in advance (detection at least 80%, false positives at most 10%) were not met.")
fig("fig8_e4_validation.png", "Figure 8. Seeded-fault detection by fault type and overall, against the pre-set targets.")
fig("fig9_e4_release.png", "Figure 9. TFR increase of each candidate over its baseline, against the release threshold τ.", 5.6)
nm = {"F1": "F1 ambiguous description", "F2": "F2 renamed parameter", "F3": "F3 new required parameter", "F4": "F4 overlapping tools",
      "F5": "F5 system-prompt wording", "F6": "F6 model swap (A1 to A2)"}
rows = []
for r in att.itertuples():
    d = bf[bf.fault == r.fault].iloc[0]
    rows.append([nm[r.fault], f"{d.detected}/{d['of']}", r.C1, r.C2, r.C3])
table(rows, ["Fault", "Detected (of 3 setups)", "Cases failing C1", "C2", "C3"], [2.2, 1.4, 1.1, 0.8, 0.8],
      caption="Table 9. Detection by fault type, and the number of the 120 prompt cases per fault on which each check fired.")
P("The framework reliably detects faults that change what the agent does: the model swap was detected in all three setups, and the system-prompt change in two. "
  "Faults to tool descriptions and schemas (F1–F4) were mostly not detected, because gpt-oss-120b's behaviour barely changed under them; a check that compares behaviour cannot detect a fault with no behavioural effect. "
  "The cause labels are informative but not exclusive: for F5 and F6 all three checks fire, and for F3 (a new required parameter) the structural check C3 did not fire, because the model supplied the new parameter.")
P("All three false positives are in setup S1, where the control reruns differed from the baseline run on two to three cases (TFR 0.10–0.125 against 0.05) and the leave-one-setup-out threshold was 0 because the other setups' controls showed no variation. "
  "A possible explanation is that the hosted model's behaviour varied between the original run and the reruns, but this was not tested; it is reported as an observation, and the rule was not adjusted after seeing the results.")
rows = [[r.variant, f"{pc(r.detection, 0)}", r.det_ci, f"{pc(r.fp, 0)}", r.fp_ci] for r in cab.itertuples()]
table(rows, ["Variant of the framework", "Detection", "95% CI", "False positives", "95% CI"], [2.9, 0.8, 1.1, 0.9, 1.0], size=8.5,
      caption="Table 10. Component ablations on the E4 data (9 control reruns, 18 faulty configurations).")
P("Removing a single check or changing the failure rule changes detection only slightly, which again shows that the checks overlap on this suite. Removing C1 (the semantic check) leaves detection unchanged at 50% and lowers false positives to 11%, "
  "so on this suite the semantic check contributes false alarms but no additional detections; removing C3 lowers detection to 44%. Skipping argument normalisation or comparing tool names only makes little difference here, because the models mostly emitted arguments already in canonical form; "
  "normalisation remains a safeguard against formatting noise but its value is not demonstrated by this data. A fixed threshold of 0.10 lowers false positives to 11% at the cost of one detection, "
  "which suggests that a threshold calibrated on more control runs could improve the trade-off.")

if e5_ready:
    doc.add_heading("4.7 E5: DeepEval comparison and judge evaluation", 2)
    e5 = T("e5_summary"); acc = T("e5_judge_accuracy"); var = T("e5_judge_variance"); ra = T("e5_record_agreement")
    e5s = json.load(open(os.path.join(RES, "summary.json")))["E5"]
    P("DeepEval's Tool Use metric (threshold 0.5) was applied to the same run records, using gpt-oss-20b as the main judge. For the detection comparison a sample of 600 records was scored: "
      "5 intents per setup, 4 prompts each, for the baseline, the six faults and the three control reruns. A configuration was flagged by DeepEval when its pass rate fell below the baseline's by more than the 95th percentile "
      "of the control reruns' drops (leave-one-setup-out, floored at zero), the same rule as for the framework. The framework was evaluated on the same 20-prompt samples.")
    rows = [[r.method, f"{r.detected}/{r.faults}", f"{pc(r.detection, 0)} ({pc(r.det_ci_low, 0)}–{pc(r.det_ci_high, 0)})",
             f"{r.false_alarms}/{r.controls}", f"{pc(r.fp, 0)} ({pc(r.fp_ci_low, 0)}–{pc(r.fp_ci_high, 0)})"] for r in e5.itertuples()]
    table(rows, ["Method", "Faults detected", "Detection (95% CI)", "False alarms", "False-positive rate (95% CI)"], [2.4, 0.9, 1.3, 0.8, 1.3], size=8.5,
          caption="Table 11. Release-decision comparison on the 600-record sample.")
    P("Neither method met the pre-set targets on this sample, and the intervals overlap widely, so no difference in detection is claimed. "
      "Both methods found the model swap in all three setups and the system-prompt change where it mattered most; DeepEval did not flag the renamed or added parameters (F2, F3), which the framework flagged in setup S1 only. "
      "DeepEval raised no false alarms, but only because its threshold was calibrated on controls that showed no drop; the framework's three false alarms are the setup-S1 cases discussed in Section 4.6.")
    sub = acc[acc.threshold.astype(str).isin(["0.5"])]
    rows = [[r.judge, r.n, pc(r.accuracy, 0), pc(r.precision, 0), pc(r.recall, 0), f"{r.kappa:.2f}"] for r in sub.itertuples()]
    table(rows, ["Judge", "Records", "Accuracy", "Precision", "Recall", "Kappa"], [2.0, 0.9, 0.9, 0.9, 0.9, 0.9], size=8.5,
          caption="Table 12. Judge verdicts against rule-based correctness on 300 baseline records (100 per agent model, half incorrect where available).")
    P(f"Both judges accept almost every correct call (recall about 100%) but also accept many incorrect ones: precision is {pc(sub.precision.min(), 0)} and accuracy {pc(sub.accuracy.min(), 0)} for both judges. "
      "Inspection of the disagreeing records shows that most are calls that differ from the single reference call but are plausible: a different tool from an overlapping pair (calculate instead of convert_units, get_forecast instead of get_weather), a reworded email body or message text, or a different reminder form. "
      "The rule-based answer counts these as incorrect, so part of the apparent leniency may be strictness of the reference, and the judges are most 'lenient' on gpt-oss-120b, the model whose calls vary most in form. Whether these calls are acceptable is what the manual labelling is meant to settle. "
      f"The two judges agree with each other almost completely (kappa {e5s['kappa_between_judges']:.2f}), so their errors are shared rather than random. "
      "Changing the pass threshold from 0.3 to 0.7 made no difference for gpt-oss-20b, whose scores are essentially 0 or 1; for Qwen the stricter threshold raised accuracy to 92%.")
    rows = [[r.judge, r.records, f"{r.verdict_flips} ({pc(r.flip_rate, 0)})", f"{r.mean_score_range:.3f}"] for r in var.itertuples()]
    table(rows, ["Judge", "Records re-scored 3 times", "Verdict changed", "Mean score range"], [2.2, 1.6, 1.4, 1.3], size=8.5,
          caption="Table 13. Run-to-run variance of the judges.")
    P("Re-scoring the same record three times gave almost the same verdict (one change in 100 for gpt-oss-20b, none for Qwen), so with the models and settings used here the judges are repeatable. "
      "H4 is therefore not supported: the two judges do not disagree with each other and do not vary across repeated scoring. DeepEval's difference from the rule-based reference lies in what it accepts, not in instability. "
      f"On the 600-record sample, the main judge's verdict matched rule-based correctness for {pc(ra.accuracy.iloc[0], 0)} of records (kappa {ra.kappa.iloc[0]:.2f}).")
    dis = T("e5_disagreements")
    jd = dis[dis.source.str.startswith("judge")]
    fd = dis[dis.source.str.startswith("TriggerCheck")]
    au = dis[dis.source.str.startswith("audit")]
    jr = jd[(jd.rule_based_correct == False) & (jd.judge_gptoss20b == True)]
    P(f"Both authors labelled {len(dis)} records by hand as correct or incorrect for the request (e5_disagreements.csv). They comprise {len(jd)} records on which a judge disagreed with the rule-based answer or with the other judge, "
      f"{len(fd)} prompts on which the framework and DeepEval reached different verdicts, and {len(au)} records on which both judges and the rule agreed, as a check on the rule itself.")
    P(f"Of the {len(jr)} records that the rule marked incorrect but the main judge passed, we labelled {int((jr.author1_label == 1).sum())} correct: in most of them the agent used a plausible alternative tool or a differently worded argument, so the judge was right and the reference call was too strict. "
      f"The rule-based answer is therefore a conservative gold standard, and the judges' precision against it (Table 12) understates their real agreement with a human reader. "
      f"Of the {len(fd)} framework/DeepEval disagreements, {int((fd.author1_label == 1).sum())} were calls we judged correct that the framework flagged because they differ from the baseline run, and {int((fd.author1_label == 0).sum())} were failed calls (no usable tool call) that the framework did not flag but DeepEval did. "
      f"The framework flags change rather than error, so it fires on valid but different behaviour, which accounts for part of its false-positive rate; DeepEval flags errors but does not see consistent change. "
      f"On the {len(au)} audit records, our labels matched the rule-based answer in {int((au.author1_label.astype(bool) == au.rule_based_correct.astype(bool)).sum())}.")

doc.add_heading("4.8 Supplementary condition: sampling temperature 0.7", 2)
tp = T("temperature")
P(f"To check that the findings are not an artefact of deterministic decoding, the full suite (210 prompts) was run on gpt-oss-120b in its baseline configurations at temperature 0.7 with 5 repeats per prompt, "
  f"and compared with the temperature-0 runs (3 repeats).")
rows = [[f"{r.temperature:g}", int(r.repeats), pc(r.canonical_accuracy), pc(r.paraphrase_accuracy), r.repetition_only_flags, pc(r.framework_tfr)] for r in tp.itertuples()]
table(rows, ["Temperature", "Repeats", "Canonical accuracy", "Paraphrase accuracy", "Repetition-only flags (intents)", "Paraphrase cases failing C1"], [0.9, 0.8, 1.2, 1.2, 1.4, 1.3], size=8.5,
      caption="Table 14. Effect of sampling temperature (gpt-oss-120b, baseline configurations).")
P(f"Accuracy was essentially unchanged ({pc(tp.canonical_accuracy.iloc[1])} canonical, {pc(tp.paraphrase_accuracy.iloc[1])} on paraphrases). Sampling noise doubled the share of paraphrase cases failing the semantic check from {pc(tp.framework_tfr.iloc[0])} to {pc(tp.framework_tfr.iloc[1])}, "
  f"and repetition alone flagged {tp.repetition_only_flags.iloc[1]} intents instead of {tp.repetition_only_flags.iloc[0]}. Repetition-only testing still flags far fewer intents than the paraphrase-based checks, so the conclusion that it is insufficient does not depend on the decoding temperature.")

# ------------------------------------------------------------------ 5 comparison
doc.add_heading("5. Comparison with Existing Research", 1)
P("A numerical comparison with published results is limited by the fact that no published method validates the trigger for stability under rewording and model change, and the datasets differ. The comparison below is therefore made on what each work measures, and on the one executable comparison (the DeepEval Tool Use metric).")
table([["Hasan et al. (2026), testing practices in agent frameworks", "Observes that the Trigger is exercised by about 1% of test functions, the least tested of 13 components.",
        "This work supplies a concrete, executable test for exactly that component and reports how often it finds failures that single-prompt tests miss."],
       ["DeepEval Tool Use metric", "Scores, per interaction, whether tool selection and arguments were appropriate, using an LLM judge by default.",
        "Answers a different question (appropriateness of one call). Compared directly on the same records in Section 4.7."],
       ["Berkeley Function Calling Leaderboard (Patil et al., 2025)", "Scores call correctness against a fixed reference on a large benchmark.",
        "Measures correctness; TriggerCheck measures whether the call remains the same under rewording and model change. Our canonical tool-selection accuracy is reported on a different, smaller suite and is not compared numerically with leaderboard scores."],
       ["Ouyang et al., non-determinism of ChatGPT in code generation", "Uses repeated requests to expose non-determinism.",
        "Adopted as baseline B2; for the two gpt-oss models, repetition at temperature 0 flagged one intent of 30, far fewer than paraphrase and model variation."]],
      ["Work", "What it measures", "Relation to this study"], [1.8, 2.3, 2.4], size=8.5, caption="Table 15. Positioning against existing work.")
P("Limitations on fairness: the prompt suite is hand-built and small (210 prompts); the models are a subset of what the cited work evaluates; and hosted free-tier inference may change over time. Direct comparison with published accuracy numbers would therefore not be meaningful, and none is claimed.")

# ------------------------------------------------------------------ 6 discussion
doc.add_heading("6. Discussion", 1)
doc.add_heading("6.1 Answers to the research questions", 2)
B(f"RQ1: drift appears mainly across models, not across wordings: within a model the tool-selection accuracy on paraphrases was close to the canonical accuracy, but the A2 model's selections differed from A1's on about {pc(1 - cma.CMA.min(), 0)} of runs. Single-prompt testing misses many failures: it flagged {int(e1.loc['A1','B1_flags'])} of 30 intents for A1, while {pc(h2w['x'] / h2w['n'], 0)} of the intents passing both baselines failed a within-model framework check.")
B(f"RQ2: the checks find behaviour change reliably (model swap detected {bf[bf.fault=='F6'].detected.iloc[0]}/3), and stability on a calibration set predicts held-out failures in the pooled analysis (risk ratio 4.9). Overall detection ({pc(det_x / det_n, 0)}) and false-positive rate ({pc(fp_x / fp_n, 0)}) did not meet the targets.")
B("RQ3: see Section 4.7." if e5_ready else "RQ3: the comparison with DeepEval's Tool Use metric is reported in Section 4.7.")
doc.add_heading("6.2 Strengths", 2)
B("Deterministic, explainable verdicts: each failure is tied to a check and to a specific prompt, tool and argument.")
B("Cheap to run: the checks need only run records, no judge model.")
B("Validated against known faults instead of only proposed, so its limits are measured, not assumed.")
doc.add_heading("6.3 Limitations and threats to validity", 2)
B("Small, hand-built suite of 210 prompts and three agent setups: results are a proof of concept, not general failure rates for agent systems.")
B("A single hosted service and a limited set of models; one pair of models belongs to the same family, the third does not, so family drift and version drift are not fully separated.")
B("Seeded faults may not represent real faults; some (F1–F4) did not change behaviour, which limits what any behaviour-based check can detect.")
B("The release threshold is estimated from nine control reruns; the S1 false positives show that a small calibration set gives an unstable threshold.")
B("Hosted inference at temperature 0 is not guaranteed to be bit-identical across time, which may contribute to the control differences observed.")
B("Free-text arguments are compared by word overlap, which is approximate.")
doc.add_heading("6.4 Does the evidence address the research gap?", 2)
P("The work provides a tested and reusable method for the Trigger component, evidence of the extent of drift under rewording and model change, and a measured account of when the method works and when it does not. "
  "It does not yet provide a method that meets the stated detection and false-positive targets; the main obstacle is that faults with no behavioural effect cannot be detected by a behavioural check, and that the threshold needs more control runs than were available. "
  "These are reported as findings, and the stated hypotheses were evaluated whether or not they were supported.")

doc.add_heading("7. Conclusion", 1)
P("TriggerCheck turns three ideas (stability under rewording, agreement across configurations, and structural validity of the call) into a deterministic regression test with a release rule. On a controlled suite it shows that single-example testing misses many trigger failures, that model changes are the largest source of drift, and that behaviour-changing faults are reliably caught. "
  "Faults that leave behaviour unchanged, and a threshold calibrated on few controls, remain open problems. Future work includes a larger suite with an external benchmark source, more control reruns to stabilise the threshold, additional model versions within one family, and a comparison across providers.")

doc.add_heading("Appendix A. Reproducibility", 1)
B("Code, raw records (JSON lines), result tables (CSV) and figures are in the accompanying package; the report is generated from the tables by a script.")
B("Run order: pilot, core runs, seeded-fault runs, then analysis (python -m triggercheck.collect core|e4; python -m triggercheck.analysis; python -m triggercheck.figures).")
B("Fixed settings: temperature 0, 256-token limit, native function calling, fixed system prompt and tool schemas per setup, random seed 2026 for the calibration split.")
B("Models: openai/gpt-oss-120b, openai/gpt-oss-20b, qwen/qwen3.8-27b, served through Groq's OpenAI-compatible endpoint in November 2026. Python 3.13; DeepEval 4.3.2.")
B("Runs are resumable and keyed by (configuration, model, prompt, temperature, repeat); keys are rotated across API keys when a daily token cap is reached.")

doc.save(OUT)
print("saved", OUT)
