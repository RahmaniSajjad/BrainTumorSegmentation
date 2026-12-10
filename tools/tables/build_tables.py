#!/usr/bin/env python3
"""Rebuild every results table from the frozen artifacts.

The inputs are frozen JSON records under ``artifacts/``. Nothing here trains,
runs a model or touches a GPU: the script only re-aggregates the per-patient
records that the reported results use.

Outputs (under ``artifacts/tables/``):

    table_validation.tex      validation results
    table_test.tex            test results and the fallback chain
    table_fallback.tex        evaluation of the 5->4->3 chain
    table_robustness.tex      ten-point and +/-2 mm analyses
    table_timing.tex          State-5 computational cost
    table_candidates.tex      the twelve candidates on validation
    table_oracle.tex          reference-based selection ceilings
    table_selection.tex       selection accuracy and regret
    table_weights.tex         effective fusion weights
    table_partitions.tex      per-partition characteristics
    tables.md                 all tables in Markdown, for a quick review

Run from anywhere:

    python3 tools/tables/build_tables.py
"""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ART = REPO / "artifacts"
OUT = ART / "tables"


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def load(rel: str):
    with open(ART / rel, encoding="utf-8") as handle:
        return json.load(handle)


def f(value, digits: int = 3) -> str:
    if value is None:
        return "--"
    return f"{value:.{digits}f}"


def pct(value, digits: int = 1) -> str:
    return f"{100.0 * value:.{digits}f}"


def ci(mean: float, low: float, high: float, digits: int = 3) -> str:
    return f"{f(mean, digits)} ({f(low, digits)}--{f(high, digits)})"


def tex_table(caption: str, label: str, header: list[str], rows: list[list[str]],
              align: str | None = None, size: str = "\\small") -> str:
    align = align or ("l" + "c" * (len(header) - 1))
    head = " & ".join(header) + r" \\"
    lines = []
    for row in rows:
        if row and row[0] in (r"\midrule", r"\hline", r"\addlinespace"):
            lines.append(row[0])
        else:
            lines.append(" & ".join(row) + r" \\")
    body = "\n".join(lines)
    return (
        "\\begin{table}[t]\n\\centering\n"
        f"\\caption{{{caption}}}\n\\label{{{label}}}\n{size}\n"
        f"\\begin{{tabular}}{{{align}}}\n\\toprule\n{head}\n\\midrule\n"
        f"{body}\n\\bottomrule\n\\end{{tabular}}\n\\end{{table}}\n"
    )


def md_table(header: list[str], rows: list[list[str]]) -> str:
    line = "| " + " | ".join(header) + " |"
    rule = "|" + "|".join(["---"] * len(header)) + "|"
    body = "\n".join("| " + " | ".join(row) + " |" for row in rows)
    return f"{line}\n{rule}\n{body}\n"


# --------------------------------------------------------------------------- #
# load the frozen evidence once
# --------------------------------------------------------------------------- #
VAL = load("metrics/prod_val_summary.json")["states"]
TEST = {
    2: load("metrics/prod_test_state2_summary.json"),
    3: load("metrics/prod_test_state3_summary.json"),
    4: load("metrics/prod_test_state4_summary.json"),
    5: load("metrics/prod_test_summary.json"),
}
CHAIN = load("metrics/prod_test_fallback_5_4_3_summary.json")
ROBUST = {s: load(f"metrics/robust50_state{s}_summary.json") for s in (3, 4, 5)}
TIMING = load("analysis/final_state5_timing_v1/timing_state5.json")
CAND = load("production/candidate_diagnostics_val_v1/candidate_diagnostics_val_summary.json")
WEIGHTS = load("production/fusion_weight_audit_val_v1/fusion_weight_audit_val_summary.json")
TRAJECTORY = load("production/fusion_uniform_train10_v1/weight_trajectory.json")
SPLIT = load("manifest/split_stats.json")
MANIFEST = load("manifest/manifest_v1.json")


# --------------------------------------------------------------------------- #
# validation and test
# --------------------------------------------------------------------------- #
val_rows = []
for key, label in [
    ("state2", "State 2: frozen model, equal averaging"),
    ("state3", "State 3: adapted model, equal averaging"),
    ("state4", "State 4: learned fusion"),
    ("state5", "State 5: stability-aware fusion"),
]:
    d = VAL[key]
    val_rows.append([
        label,
        ci(d["patient_mean_dice"], *d["patient_mean_dice_ci95"]),
        f(d["patient_mean_hd95_successful"], 2),
        f(d["prompt_failure_rate"], 3),
    ])
val_tex = tex_table(
    "Validation results (125 patients, patient-level). HD95 is computed over "
    "definable outputs only. CI, confidence interval.",
    "tab:val", ["Configuration", "Dice (95\\% CI)", "HD95 (mm)", "Failure rate"],
    val_rows, align="lccc",
)

test_rows = []
for state in (2, 3, 4, 5):
    d = TEST[state]
    allm = d["all_cases_including_failures"]
    defm = d["defined_cases_only"]
    test_rows.append([
        f"State {state}",
        ci(allm["dice"]["mean"], d["metric_ci95"]["dice"]["ci95_low"],
           d["metric_ci95"]["dice"]["ci95_high"]),
        f(allm["iou"]["mean"]),
        f(allm["sensitivity"]["mean"]),
        f(allm["precision"]["mean"]),
        f(allm["volume_rel_err"]["mean"], 2),
        f(defm["hd95"]["mean"], 2),
        f(defm["nsd"]["mean"]),
        f"{d['n_failure']} ({d['failure_rate']:.3f})",
    ])
allm = CHAIN["all_cases_including_failures"]
defm = CHAIN["defined_cases_only"]
test_rows.append([
    "Chain 5$\\rightarrow$4$\\rightarrow$3",
    ci(allm["dice"]["mean"], CHAIN["metric_ci95"]["dice"]["ci95_low"],
       CHAIN["metric_ci95"]["dice"]["ci95_high"]),
    f(allm["iou"]["mean"]),
    f(allm["sensitivity"]["mean"]),
    f(allm["precision"]["mean"]),
    f(allm["volume_rel_err"]["mean"], 2),
    f(defm["hd95"]["mean"], 2),
    f(defm["nsd"]["mean"]),
    f"{CHAIN['n_failure']} ({CHAIN['failure_rate']:.3f})",
])
test_tex = tex_table(
    "Main test results (250 patients, one fixed point per patient). Failures are "
    "counted as Dice, IoU and sensitivity $=0$; precision, HD95 and NSD (2\\,mm "
    "tolerance) are averaged over definable outputs. The fallback chain was "
    "proposed after analysing the results of this same test set.",
    "tab:test",
    ["Configuration", "Dice (95\\% CI)", "IoU", "Sens.", "Prec.",
     "Rel.\\ vol.\\ err.", "HD95 (mm)", "NSD", "Failures (rate)"],
    test_rows, align="lcccccccc", size="\\small",
)


# --------------------------------------------------------------------------- #
# robustness
# --------------------------------------------------------------------------- #
rob_rows = []
for analysis, key in [("Ten points", "sensitivity"), ("$\\pm2$\\,mm shift", "jitter")]:
    first = True
    for state in (3, 4, 5):
        d = ROBUST[state]
        if key == "sensitivity":
            m = d["sensitivity"]["all_metrics"]
            rate = d["sensitivity"]["failure_rate"]
        else:
            m = d["jitter"]["shifted_metrics"]
            rate = d["jitter"]["shifted_failure_rate"]
        rob_rows.append([
            analysis if first else "",
            f"State {state}",
            f(m["dice"]["mean"]),
            f(m["iou"]["mean"]),
            f(m["hd95"]["mean"], 2),
            f(m["nsd"]["mean"]),
            f(m["volume_rel_err"]["mean"]),
            f(rate, 3),
        ])
        first = False
rob_tex_rows = [list(row) for row in rob_rows]
rob_tex_rows.insert(3, [r"\midrule"])
rob_tex = tex_table(
    "Prompt-location and prompt-shift analyses on 50 test patients. Ten-point "
    "rows are patient-level means over 500 prompts; shift rows are means over "
    "300 shifted prompts ($\\pm2$\\,mm along each axis).",
    "tab:stability",
    ["Analysis", "State", "Dice", "IoU", "HD95 (mm)", "NSD",
     "Rel.\\ vol.\\ err.", "Failure rate"],
    rob_tex_rows, align="llcccccc",
)


# --------------------------------------------------------------------------- #
# timing
# --------------------------------------------------------------------------- #
mean = TIMING["seconds_mean"]
total = mean["total_end_to_end"]
time_rows = []
for key, label in [
    ("load_and_normalize_four_modalities", "Load and normalise four sequences"),
    ("sam_candidates_and_24_perturbations",
     "12 candidates + 24 shifted propagations"),
    ("fusion_input_and_inference", "Fusion feature construction and inference"),
    ("postprocess", "Post-processing"),
    ("center_failed_hotfix", "Center-failed repair"),
]:
    time_rows.append([label, f"{mean[key]:.2f}", f"{100.0 * mean[key] / total:.1f}\\%"])
time_rows.append(["\\textbf{Total end-to-end}", f"\\textbf{{{total:.2f}}}", "100.0\\%"])
timing_tex = tex_table(
    "Computational cost of State~5 on one validation patient (one warm-up, "
    "three measured repeats; mean of the repeats).",
    "tab:timing", ["Component", "Seconds", "Share"], time_rows, align="lrr",
)


# --------------------------------------------------------------------------- #
# candidates, oracle, selection
# --------------------------------------------------------------------------- #
cand_rows = []
for name in CAND["candidate_order"]:
    c = CAND["standalone_candidates"][name]
    pm = c["patient_mean"]
    cand_rows.append([
        name.replace("/", "/"),
        f(pm["dice"]["mean"]),
        f(pm["iou"]["mean"]),
        f(pm["hd95"]["mean"], 2),
        f(pm["nsd"]["mean"]),
        f(c["failure_rate_prompt"]),
    ])
cand_tex = tex_table(
    "Independent performance of each of the twelve candidates (adapted model, "
    "125 validation patients, 250 prompts).",
    "tab:candidates",
    ["Candidate", "Dice", "IoU", "HD95 (mm)", "NSD", "Failure rate"],
    cand_rows, align="lccccc", size="\\scriptsize",
)

oracle_rows = []
for mod in ("t1", "t1ce", "t2", "flair"):
    d = CAND["oracle_hierarchical"]["best_view_per_modality"][mod]["patient_mean"]
    oracle_rows.append([
        f"Best {mod} view", f(d["dice"]["mean"]), f(d["iou"]["mean"]),
        f(d["hd95"]["mean"], 2), f(d["nsd"]["mean"]),
        f(d["volume_rel_err"]["mean"]),
    ])
d = CAND["oracle_best_of_12"]["patient_mean"]
oracle_rows.append([
    "Best of twelve candidates", f(d["dice"]["mean"]), f(d["iou"]["mean"]),
    f(d["hd95"]["mean"], 2), f(d["nsd"]["mean"]), f(d["volume_rel_err"]["mean"]),
])
oracle_tex = tex_table(
    "Reference-based (oracle) selection ceilings on validation. Selection uses "
    "the reference label and is therefore not operational.",
    "tab:oracle",
    ["Reference-based selection", "Dice", "IoU", "HD95 (mm)", "NSD",
     "Rel.\\ vol.\\ err."],
    oracle_rows, align="lccccc", size="\\scriptsize",
)

sel_rows = []
for state in ("state4", "state5"):
    d = CAND["fusion_selection_accuracy_and_regret"][state]
    sel_rows.append([
        state.replace("state", "State "),
        pct(d["argmax_candidate_accuracy"]), pct(d["modality_accuracy"]),
        pct(d["view_accuracy"]), f(d["argmax_candidate_regret_dice_mean"]),
        f(d["fusion_output_regret_dice_mean"]),
    ])
sel_tex = tex_table(
    "Selection accuracy and distance to the best reference-based candidate, in "
    "percent for the accuracies and in Dice for the distances.",
    "tab:selection",
    ["State", "Candidate acc.", "Sequence acc.", "View acc.",
     "Candidate distance", "Output distance"],
    sel_rows, align="lccccc", size="\\scriptsize",
)


# --------------------------------------------------------------------------- #
# fusion weights and the uniform-initialisation trajectory
# --------------------------------------------------------------------------- #
w_rows = []
for i, name in enumerate(WEIGHTS["candidate_order"]):
    s4 = WEIGHTS["states"]["state4"]["target"]["effective12_mean"][i]
    s5 = WEIGHTS["states"]["state5"]["target"]["effective12_mean"][i]
    w_rows.append([name, f(s4, 4), f(s5, 4)])
weights_tex = tex_table(
    "Effective fusion weight of each candidate in the target region, averaged "
    "over the validation prompts.",
    "tab:weights", ["Candidate", "State 4 mean", "State 5 mean"],
    w_rows, align="lcc", size="\\scriptsize",
)

traj = TRAJECTORY["history"]
traj_rows = []
for record in traj:
    loss = record.get("train_loss")
    traj_rows.append([
        str(record["epoch"]),
        f(loss, 3) if loss is not None else "--",
        f(record["weight_probe"]["modality4_prompt_mean"][3], 4),
    ])
trajectory_tex = tex_table(
    "Uniform-initialisation diagnostic: FLAIR sequence weight during fusion "
    "training on 88 training patients (not used for any reported result).",
    "tab:uniform",
    ["Epoch", "Fusion loss", "FLAIR sequence weight"],
    traj_rows, align="ccc", size="\\scriptsize",
)


# --------------------------------------------------------------------------- #
# per-partition characteristics of the split
# --------------------------------------------------------------------------- #
part_rows = []
for key, label in [("train", "Training"), ("val", "Validation"), ("test", "Test")]:
    d = SPLIT[key]
    part_rows.append([
        label,
        str(d["n"]),
        f"{d['wt_mL']['median']:.1f} ({d['wt_mL']['iqr'][0]:.1f}--{d['wt_mL']['iqr'][1]:.1f})",
        pct(d["has_et_frac"]), pct(d["has_ncr_frac"]), pct(d["multifocal_frac"]),
        pct(d["span_gt64_frac"]["axial(k)"]),
        pct(d["span_gt64_frac"]["coronal(j)"]),
        pct(d["span_gt64_frac"]["sagittal(i)"]),
    ])
partition_tex = tex_table(
    "Per-partition characteristics of the BraTS 2021 split. WT, whole tumour; "
    "IQR, interquartile range; ET, enhancing tumour; NCR, necrotic/non-enhancing "
    "core. The last three columns give the percentage of patients whose WT "
    "extends over more than 64 slices in that view.",
    "tab:partitions",
    ["Partition", "n", "WT volume, mL, median (IQR)", "ET present (\\%)",
     "NCR present (\\%)", "Multifocal (\\%)", "Span $>$64 axial (\\%)",
     "Span $>$64 coronal (\\%)", "Span $>$64 sagittal (\\%)"],
    part_rows, align="lcccccccc", size="\\scriptsize",
)


# --------------------------------------------------------------------------- #
# write everything
# --------------------------------------------------------------------------- #
OUT.mkdir(parents=True, exist_ok=True)
tables = {
    "table_validation.tex": val_tex,
    "table_test.tex": test_tex,
    "table_robustness.tex": rob_tex,
    "table_timing.tex": timing_tex,
    "table_candidates.tex": cand_tex,
    "table_oracle.tex": oracle_tex,
    "table_selection.tex": sel_tex,
    "table_weights.tex": weights_tex,
    "table_uniform.tex": trajectory_tex,
    "table_partitions.tex": partition_tex,
}
for name, text in tables.items():
    (OUT / name).write_text(text, encoding="utf-8")

md = []
md.append("# Results tables rebuilt from the frozen artifacts\n")
md.append("Generated by `tools/tables/build_tables.py`. Do not edit by hand.\n")

md.append("## Validation (125 patients)\n")
md.append(md_table(["Configuration", "Dice (95% CI)", "HD95 (mm)", "Failure rate"], val_rows))
md.append("\n## Test (250 patients)\n")
md.append(md_table(["Configuration", "Dice (95% CI)", "IoU", "Sens.", "Prec.",
                    "Rel. vol. err.", "HD95 (mm)", "NSD", "Failures (rate)"], test_rows))
md.append("\n## Prompt location and prompt shift (50 patients)\n")
md.append(md_table(["Analysis", "State", "Dice", "IoU", "HD95 (mm)", "NSD",
                    "Rel. vol. err.", "Failure rate"], rob_rows))
md.append("\n## State-5 timing (one validation patient)\n")
md.append(md_table(["Component", "Seconds", "Share"], time_rows))
md.append("\n## The twelve candidates (validation)\n")
md.append(md_table(["Candidate", "Dice", "IoU", "HD95 (mm)", "NSD", "Failure rate"], cand_rows))
md.append("\n## Oracle ceilings (validation)\n")
md.append(md_table(["Reference-based selection", "Dice", "IoU", "HD95 (mm)", "NSD",
                    "Rel. vol. err."], oracle_rows))
md.append("\n## Effective fusion weights (validation target region)\n")
md.append(md_table(["Candidate", "State 4 mean", "State 5 mean"], w_rows))
md.append("\n## Per-partition characteristics\n")
md.append(md_table(["Partition", "n", "WT volume, mL, median (IQR)", "ET present (%)",
                    "NCR present (%)", "Multifocal (%)", "Span >64 axial (%)",
                    "Span >64 coronal (%)", "Span >64 sagittal (%)"], part_rows))

(OUT / "tables.md").write_text("\n".join(md) + "\n", encoding="utf-8")
print(f"wrote {len(tables) + 1} files to {OUT}")
