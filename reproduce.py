"""
One command that reproduces every table and figure of the report from the released checkpoints:

    python reproduce.py

Steps:
  1. Download and export any missing MedMNIST split (src/prepare_dataset.py).
  2. Re-run test-set inference for all nine checkpoints (analysis/evaluate_all_runs.py),
     writing analysis/per_class_results.json.
  3. Redraw every figure (analysis/make_figures.py).
  4. Print Tables 2 to 5 and write them to analysis/tables.md.

This re-evaluates the trained weights; it does not retrain. Retraining a configuration is done
from its notebook in notebooks/ (about 18 CPU-hours for all of them, see README).

    python reproduce.py --tables-only   # step 4 only, from the existing per_class_results.json
"""

import argparse
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(ROOT, "analysis", "per_class_results.json")
DATASETS = ["dermamnist", "bloodmnist", "octmnist"]

# Original paper, Table 1, 28x28 rows: (acc mean, acc sd, auc mean, auc sd)
PAPER = {
    ("dermamnist", True): (77.7, 0.7, 0.937, 0.005),
    ("bloodmnist", True): (96.1, 0.3, 0.975, 0.001),
    ("bloodmnist", False): (95.2, 0.2, 0.976, 0.001),
    ("octmnist", True): (92.7, 0.5, 0.923, 0.004),
    ("octmnist", False): (92.4, 0.7, 0.963, 0.005),
}

DERMA_ROWS = [
    ("dermamnist_baseline", "Uniform α + early stopping (released code)"),
    ("dermamnist_cbam_uniform", "Uniform α, 70 epochs (control)"),
    ("dermamnist_cbam_alpha", "Inverse-frequency α"),
    ("dermamnist_cbam_combined", "Sampler + α"),
    ("dermamnist_nocbam_alpha", "Inverse-frequency α, no CBAM"),
]
SHORT = {
    "dermatofibroma": "df", "vascular_lesions": "vasc",
    "actinic_keratoses_and_intraepithelial_carcinoma": "akiec",
    "basal_cell_carcinoma": "bcc", "benign_keratosis-like_lesions": "bkl",
    "melanoma": "mel", "melanocytic_nevi": "nv",
}


def run(cmd):
    print(f"\n$ {' '.join(cmd)}", flush=True)
    subprocess.run([sys.executable, *cmd], cwd=ROOT, check=True)


def prepare_data():
    for ds in DATASETS:
        if os.path.isdir(os.path.join(ROOT, "data", ds, "test")):
            print(f"data/{ds} present, skipping download")
        else:
            run(["src/prepare_dataset.py", "--dataset", ds, "--size", "28"])


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def build_tables(R):
    out = []

    rows = []
    table2 = ["dermamnist_cbam_uniform", "dermamnist_baseline", "bloodmnist_cbam_alpha",
              "bloodmnist_nocbam_alpha", "octmnist_cbam_alpha", "octmnist_nocbam_alpha"]
    for key in table2:
        r = R.get(key)
        if r is None:
            continue
        p = PAPER[(r["dataset"], r["use_cbam"])]
        rows.append([r["dataset"], "yes" if r["use_cbam"] else "no",
                     f"{r['technique']}, {r['epochs']} ep",
                     f"{p[0]} ± {p[1]}", f"{r['accuracy']:.2f}",
                     f"{p[2]} ± {p[3]}", f"{r['auc']:.4f}"])
    out.append("## Table 2. Paper (3 seeds) vs ours (seed 42)\n\n" + table(
        ["Dataset", "CBAM", "Our run", "Paper acc %", "Our acc %", "Paper AUC", "Our AUC"], rows))

    rows = [[name, r["epochs"], f"{r['accuracy']:.2f}", f"{r['balanced_accuracy']:.2f}",
             f"{r['macro_f1']:.3f}", f"{r['auc']:.4f}"]
            for key, name in DERMA_ROWS if (r := R.get(key))]
    out.append("## Table 3. DermaMNIST, each imbalance strategy\n\n" + table(
        ["Configuration", "Epochs", "Acc %", "Bal. acc %", "Macro F1", "AUC"], rows))

    present = [(k, n) for k, n in DERMA_ROWS if k in R]
    if present:
        classes = sorted(R[present[0][0]]["per_class"].items(), key=lambda kv: kv[1]["support"])
        rows = [[SHORT.get(c, c), v["support"],
                 *(f"{R[k]['per_class'][c]['recall']:.3f}" for k, _ in present)]
                for c, v in classes]
        out.append("## Table 4. DermaMNIST per-class recall\n\n" + table(
            ["Class", "n", *(k.replace("dermamnist_", "") for k, _ in present)], rows))

    rows = []
    for ds in DATASETS:
        a, b = R.get(f"{ds}_cbam_alpha"), R.get(f"{ds}_nocbam_alpha")
        if a and b:
            rows.append([ds, f"{a['accuracy']:.2f}", f"{b['accuracy']:.2f}",
                         f"{a['accuracy'] - b['accuracy']:+.2f}",
                         f"{a['auc']:.4f}", f"{b['auc']:.4f}", f"{a['auc'] - b['auc']:+.4f}"])
    out.append("## Table 5. CBAM ablation, inverse-frequency α\n\n" + table(
        ["Dataset", "Acc CBAM", "Acc none", "Δ acc", "AUC CBAM", "AUC none", "Δ AUC"], rows))

    return "\n\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables-only", action="store_true",
                    help="skip data download, inference and figures; rebuild tables from the JSON")
    args = ap.parse_args()

    if not args.tables_only:
        prepare_data()
        run(["analysis/evaluate_all_runs.py"])
        run(["analysis/make_figures.py"])

    with open(RESULTS, encoding="utf-8") as f:
        R = json.load(f)
    md = build_tables(R)
    path = os.path.join(ROOT, "analysis", "tables.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Tables reproduced from analysis/per_class_results.json\n\n" + md)
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n" + md + f"\nWrote {path}")


if __name__ == "__main__":
    main()
