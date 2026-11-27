#!/usr/bin/env python3
"""Build the revised manuscript / response letter from the experiment bundle.

Every number in the text is pulled from the bundle CSVs through @{...} tokens, and every table is generated from the
bundle table CSVs, so that nothing is typed in by hand.

usage: python3 -I build.py <bundle_dir> <out_dir> <template> <output.tex>
"""
import sys, re, os
import numpy as np, pandas as pd
from scipy import stats

BUNDLE, OUT, TEMPLATE, OUTFILE = sys.argv[1:5]
P = lambda s, n: f"{BUNDLE}/parts/seed{s}_{n}.csv"
SEEDS = list(range(10))
load = lambda n: pd.concat([pd.read_csv(P(s, n)) for s in SEEDS], ignore_index=True)
ATT, CLEAN, TIME, SIM = load("att"), load("clean"), load("time"), load("sim")
T = lambda name: pd.read_csv(f"{BUNDLE}/tables/{name}.csv", dtype=str)
T12 = pd.read_csv(f"{OUT}/data/T12_operating_point_matched.csv", dtype=str)

# facts printed by notebook cell 3 on the real run (the run log), not derivable from the per-seed parts
FACTS = {"dup_train": "74,072", "dup_train_pct": "42.2", "n_train": "175,341", "n_val": "25,834", "n_tr_split": "149,507",
         "val_pct": "14.7", "test_overlap": "7,118", "test_overlap_pct": "8.6", "test_novel": "75,214", "n_test": "82,332",
         "maj": "55.06", "n_feat": "194", "n_num": "39", "n_onehot": "155"}

def fmt(x, d): return f"{x:.{d}f}"
def sd_(v): return float(np.std(v, ddof=1))
def ci95(v):
    v = np.asarray(v, float); h = stats.sem(v) * stats.t.ppf(0.975, len(v) - 1); return v.mean() - h, v.mean() + h

def att_vals(m, atk, eps, metric="acc_all", threat="constrained"):
    g = ATT[(ATT.model == m) & (ATT.attack == atk) & (np.isclose(ATT.eps, float(eps))) & (ATT.threat == threat)].sort_values("seed")
    assert len(g) == 10, (m, atk, eps, threat, len(g))
    return g[metric].values * 100

def resolve(tok):
    parts = tok.split(); d = 2; explicit = False
    if parts[-1].startswith(":"): d = int(parts[-1][1:]); parts = parts[:-1]; explicit = True
    k = parts[0]
    if k == "fact": return FACTS[parts[1]]
    if k == "clean":                       # clean MODEL METRIC [sd]
        v = CLEAN[CLEAN.model == parts[1]][parts[2]].values * 100
        return fmt(sd_(v), d) if len(parts) > 3 and parts[3] == "sd" else fmt(v.mean(), d)
    if k == "att":                         # att MODEL ATTACK EPS METRIC [threat] [sd]
        thr = "constrained"; sd = False
        for x in parts[5:]:
            if x == "sd": sd = True
            else: thr = x
        v = att_vals(parts[1], parts[2], parts[3], parts[4], thr)
        return fmt(sd_(v), d) if sd else fmt(v.mean(), d)
    if k == "attci":                       # attci MODEL ATTACK EPS lo|hi
        v = att_vals(parts[1], parts[2], parts[3]); lo, hi = ci95(v); return fmt(max(lo, 0) if parts[4] == "lo" else min(hi, 100), d)
    if k == "diff":                        # diff MODEL_A MODEL_B ATTACK EPS  -> mean(A-B) in pp, absolute value
        a, b = att_vals(parts[1], parts[3], parts[4]), att_vals(parts[2], parts[3], parts[4]); return fmt(abs((a - b).mean()), d)
    if k == "cdiff":                       # clean accuracy difference |A-B| in pp
        a = CLEAN[CLEAN.model == parts[1]].acc.values * 100; b = CLEAN[CLEAN.model == parts[2]].acc.values * 100; return fmt(abs(a.mean() - b.mean()), d)
    if k == "time":                        # time MODEL
        return fmt(TIME[TIME.model == parts[1]].train_s.mean(), d)
    if k == "overhead":                    # overhead MODEL
        tt = TIME.pivot(index="seed", columns="model", values="train_s"); return fmt((tt[parts[1]] / tt["ST-large"]).mean(), d)
    if k == "sim":                         # sim FRAC MODEL ATTACK METRIC
        g = SIM[(np.isclose(SIM.frac, float(parts[1]))) & (SIM.model == parts[2]) & (SIM.attack == parts[3])]
        return fmt(g.groupby("seed")[parts[4]].mean().mean() * 100, d)
    if k == "csv":                         # csv TABLE ROW COL   (string cell from a bundle table; row = first-column value)
        t = T(parts[1]); row = " ".join(parts[2:-1]).strip("_").replace("~", " "); col = parts[-1].replace("~", " ")
        r = t[t.iloc[:, 0] == row]; assert len(r) == 1, (parts, t.iloc[:, 0].tolist()); v = str(r.iloc[0][col])
        return fmt(float(v.replace(",", "")), d) if explicit and re.fullmatch(r"[\d.,]+", v) else v
    if k == "t9":                          # t9 ATTACK EPS COL
        t = T("T9_vs_strongest_competitor"); r = t[(t.Attack == parts[1]) & (np.isclose(t.eps.astype(float), float(parts[2])))]
        return str(r.iloc[0][parts[3].replace("~", " ")])
    if k == "t12":                         # t12 MODEL EPS COL
        r = T12[(T12.Model == parts[1].replace("~", " ")) & (np.isclose(T12["PGD eps"].astype(float), float(parts[2])))]
        return str(r.iloc[0][parts[3].replace("~", " ")])
    raise ValueError(tok)

def tex_escape(s):
    s = str(s).replace("&", r"\&").replace("%", r"\%").replace("_", r"\_").replace("#", r"\#")
    s = s.replace("±", r"$\pm$").replace("≈", r"$\approx$").replace("−", "-")
    return s

def hdr(c):
    c = str(c).strip()
    m = re.fullmatch(r"eps=([\d.]+)", c)
    if m: return r"$\varepsilon{=}%s$" % m.group(1)
    if c == "eps": return r"$\varepsilon$"
    if c == "PGD eps": return r"PGD $\varepsilon$"
    c = tex_escape(c).replace("pkts/s", "flows/s")
    c = c.replace("@0.3", r"@$\varepsilon{=}0.3$").replace("alpha (weight of adversarial loss)", r"$\alpha$ (weight of adversarial loss)")
    return c

def make_table(df, name, caption, label, fontsize="small", resize=True, colfmt=None, notes=None):
    cols = list(df.columns); fmt_ = colfmt or ("l" + "c" * (len(cols) - 1))
    lines = [" & ".join(hdr(c) for c in cols) + r" \\", r"\midrule"]
    for _, r in df.iterrows(): lines.append(" & ".join(tex_escape(x) if pd.notna(x) else "" for x in r) + r" \\")
    tab = "\\begin{tabular}{%s}\n\\toprule\n%s\n\\bottomrule\n\\end{tabular}" % (fmt_, "\n".join(lines))
    if resize: tab = "\\begin{adjustbox}{max width=\\linewidth,center}\n" + tab + "\n\\end{adjustbox}"
    out = "\\begin{table}[!ht]\n\\centering\n\\%s\n\\caption{%s}\n\\label{%s}\n%s\n\\end{table}\n" % (fontsize, caption, label, tab)
    open(f"{OUT}/tables/{name}.tex", "w").write(out)

# ---------------------------------------------------------------------------------------------- tables
CAP_EPS = ("Mean $\\pm$ SD over 10 seeds on the full 82,332-flow test set; $\\varepsilon$ in standardised feature units; "
           "feasibility-constrained threat model (numeric features only, clipped to the training range).")
if "--tables" in sys.argv or True:
    make_table(T("T1_clean_performance"), "T1", "\\textbf{Clean performance on the full test set (82,332 flows).} Mean $\\pm$ SD over 10 seeds (LightGBM: single run). "
               "Precision, recall and F1 are class-weighted averages; attack recall and false-alarm rate refer to the attack class and the normal class, respectively. "
               "The last column is accuracy on the test flows whose exact feature vector does not occur in the training split. The majority-class baseline is 55.06\\%.",
               "tab:clean", colfmt="lccccccc")
    make_table(T("T2_whitebox_fgsm_accuracy"), "T2", "\\textbf{Accuracy (\\%) under white-box FGSM.} " + CAP_EPS, "tab:fgsm")
    make_table(T("T3_whitebox_pgd_accuracy"), "T3", "\\textbf{Accuracy (\\%) under white-box PGD-20 (random start).} " + CAP_EPS, "tab:pgd")
    make_table(T("T4a_transfer_fgsm_accuracy"), "T4a", "\\textbf{Accuracy (\\%) under black-box transfer FGSM.} The attacker trains a substitute network on query labels of the target and transfers the adversarial examples. " + CAP_EPS, "tab:tfgsm")
    make_table(T("T4b_transfer_pgd_accuracy"), "T4b", "\\textbf{Accuracy (\\%) under black-box transfer PGD-20.} " + CAP_EPS, "tab:tpgd")
    make_table(T("T5_evasion_detection_rate_pgd"), "T5", "\\textbf{Evasion setting: detection rate (\\%) of malicious flows under white-box PGD-20.} Only malicious flows are perturbed. " + CAP_EPS, "tab:evasion")
    make_table(T("T5b_legacy_threat_fgsm_accuracy"), "T5b", "\\textbf{Accuracy (\\%) under white-box FGSM in the unconstrained threat model.} All 194 input columns (including the one-hot protocol, service and state indicators) may be perturbed and no range clipping is applied. Mean $\\pm$ SD over 10 seeds, full test set.", "tab:legacy")
    make_table(T("T6_architecture_ablation"), "T6", "\\textbf{Controlled ablation: same architecture, optimiser, batch size and number of epochs, with and without adversarial training.} Accuracy (\\%) on the full test set, mean $\\pm$ SD over 10 seeds; attacks are white-box and feasibility-constrained.", "tab:ablation", colfmt="llccc")
    make_table(T("T7_alpha_ablation"), "T7", "\\textbf{Mixing-ratio ablation} ($\\alpha$ is the weight of the adversarial loss term; 256-128 network, FGSM training). Accuracy (\\%), mean $\\pm$ SD over the first three seeds.", "tab:alpha")
    make_table(T("T8_training_cost"), "T8", "\\textbf{Training cost} of the 256-128 network (15 epochs, 149,507 training flows, Tesla T4 GPU). Mean $\\pm$ SD of wall-clock time over 10 seeds; the last column is the ratio to standard training.", "tab:cost")
    t9 = T("T9_vs_strongest_competitor").copy()
    make_table(t9, "T9", "\\textbf{FGSM-trained model versus the strongest competing defence (PGD-trained), paired by seed.} Accuracy (\\%); positive differences favour FGSM training. $p$-values are uncorrected; with four comparisons the Bonferroni threshold is 0.0125.", "tab:paired")
    make_table(T12, "T12", "\\textbf{Operating-point-matched comparison under white-box PGD-20} (constrained threat, 256-128 network). ``ST (threshold matched)'' is the standard model whose decision threshold is shifted so that its false-alarm rate on clean data equals that of the FGSM-trained model; ROC-AUC is threshold-free. Mean $\\pm$ SD over 10 seeds.", "tab:matched", colfmt="lccccc")
    for frac in ["0.1", "0.3", "0.5"]:
        parts_ = []
        for atk in ["fgsm", "pgd"]:
            t = T(f"T10_simulation_frac{frac}_{atk}").copy(); t.insert(0, "Attack", atk.upper() if atk == "fgsm" else "PGD-20"); parts_.append(t)
        t = pd.concat(parts_, ignore_index=True)
        make_table(t, f"T10_{frac.replace('.', 'p')}", f"\\textbf{{100-flow streams with {int(float(frac)*100)}\\% malicious flows ($\\varepsilon{{=}}0.3$, white-box).}} Mean [95\\% CI over seeds] (2.5--97.5 percentile of single streams); 1,000 random streams per model and seed, 10 seeds.", f"tab:sim{frac.replace('.', 'p')}", colfmt="llccc")
    make_table(T("T10c_example_stream_confusion_matrices"), "T10c", "\\textbf{Exact confusion matrices of one example 100-flow stream} (70 normal, 30 malicious flows; seed 0, stream 0). TP/FN refer to the 30 perturbed malicious flows, FP/TN to the 70 normal flows.", "tab:cm", colfmt="llccccc")
    make_table(T("T11a_single_sample_latency"), "T11a", "\\textbf{Single-flow inference latency} on one CPU thread (median and interquartile range of 21 interleaved repeats of 500 calls each; model forward pass only).", "tab:lat", colfmt="lc")
    make_table(T("T11b_throughput"), "T11b", "\\textbf{Throughput of the 256-128 network (flows per second).} ``End-to-end'' includes standardisation and one-hot encoding of the raw record on one CPU thread.", "tab:thr", colfmt="lcccc")


# ---------------------------------------------------------------------------------------------- simulation figure (flows, not packets)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
LAB = {"ST-large": "ST", "AT-large": "FGSM-AT", "PGD-AT-large": "PGD-AT"}
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
for a, (k, ttl) in zip(ax, [("det_rate", "Detection rate of malicious flows"), ("false_alarm", "False-alarm rate on normal flows"), ("acc", "Overall accuracy")]):
    for atk, off, col in [("fgsm", -0.18, "#aed6f1"), ("pgd", 0.18, "#f5b7b1")]:
        data = [SIM[(np.isclose(SIM.frac, 0.3)) & (SIM.attack == atk) & (SIM.model == m)][k].values * 100 for m in LAB]
        bp = a.boxplot(data, positions=np.arange(len(LAB)) + off, widths=0.3, patch_artist=True, showfliers=False)
        for bx in bp["boxes"]: bx.set_facecolor(col)
    a.set_xticks(range(len(LAB))); a.set_xticklabels(list(LAB.values())); a.set_title(ttl); a.set_ylabel("%"); a.grid(alpha=.3)
ax[0].legend([plt.Rectangle((0, 0), 1, 1, fc="#aed6f1"), plt.Rectangle((0, 0), 1, 1, fc="#f5b7b1")], ["FGSM", "PGD-20"], fontsize=8)
plt.tight_layout(); plt.savefig(f"{OUT}/figures/fig_simulation_boxplots.png", dpi=300); plt.close()

# ---------------------------------------------------------------------------------------------- template
tpl = open(TEMPLATE).read()
tpl = re.sub(r"@\{([^}]*)\}", lambda m: resolve(m.group(1)), tpl)
open(OUTFILE, "w").write(tpl)
print("wrote", OUTFILE)
