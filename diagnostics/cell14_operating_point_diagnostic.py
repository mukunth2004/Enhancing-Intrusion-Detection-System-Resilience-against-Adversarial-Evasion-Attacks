# Notebook cell 14 (run after cells 1-4 and 7 of RobustIDS_Revision.ipynb in the same session).
# Question: is robustness under attack genuine, or only a shifted operating point?
# (a) threshold-free ROC-AUC under attack; (b) standard model with its threshold shifted to the AT model's validation FPR.
from sklearn.metrics import roc_auc_score
def load_large(name, seed):
    blob = torch.load(f"{OUT}/models/seed{seed}.pt", map_location="cpu")
    m = MLP(D, *ARCHS["large"]); m.load_state_dict(blob[name]); return m.to(dev).eval()

@torch.no_grad()
def p_attack(model, X, bs=16384):
    return torch.cat([F.softmax(model(X[i:i + bs]), 1)[:, 1] for i in range(0, len(X), bs)]).cpu().numpy()

def pgd_all(model, X, y, eps, bs=8192):
    th = THREATS["constrained"]
    return torch.cat([pgd(model, X[i:i + bs], y[i:i + bs], eps, PGD_STEPS_EVAL, th) for i in range(0, len(X), bs)])

DIAG_EPS = [0, 0.3] if QUICK else [0, 0.3, 0.5]
rows = []
for seed in SEEDS:
    set_seed(seed + 4242)
    st, at, pa = load_large("ST-large", seed), load_large("AT-large", seed), load_large("PGD-AT-large", seed)
    fpr_val_at = (p_attack(at, Xva)[yva_np == 0] > 0.5).mean()
    thr_st = np.quantile(p_attack(st, Xva)[yva_np == 0], 1 - fpr_val_at)
    for eps in DIAG_EPS:
        Xa_st = Xte if eps == 0 else pgd_all(st, Xte, yte, eps)
        for label, mdl, Xa, thr in [("ST-large", st, Xa_st, 0.5), ("ST-large (threshold matched to AT FPR)", st, Xa_st, thr_st),
                                    ("AT-large", at, Xte if eps == 0 else pgd_all(at, Xte, yte, eps), 0.5),
                                    ("PGD-AT-large", pa, Xte if eps == 0 else pgd_all(pa, Xte, yte, eps), 0.5)]:
            s = p_attack(mdl, Xa); pred = s > thr
            tpr = pred[yte_np == 1].mean(); tnr = 1 - pred[yte_np == 0].mean()
            rows.append(dict(seed=seed, model=label, eps=eps, auc=roc_auc_score(yte_np, s), bal_acc=(tpr + tnr) / 2, tpr=tpr, tnr=tnr))
DIAG = pd.DataFrame(rows)
out = []
for (m, e), g in DIAG.groupby(["model", "eps"], sort=False):
    out.append({"Model": m, "PGD eps": e, "ROC-AUC": pm(g.auc, 3, 1), "Balanced acc (%)": pm(g.bal_acc), "Attack recall (%)": pm(g.tpr), "Normal-flow accuracy (%)": pm(g.tnr)})
TD = save_table(pd.DataFrame(out).set_index(["Model", "PGD eps"]), "T12_operating_point_diagnostic")
