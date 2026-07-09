import json
import numpy as np
from scipy import stats

rows = [json.loads(l) for l in open('runs/diverse_cf/metrics_diverse_cf.jsonl')]

ORDER  = ['adult','compas','german','bank']
LABELS = {'adult':'Adult','compas':'COMPAS','german':'German Credit','bank':'Bank Marketing'}

print("=== W=5 results with 95% CI (n=10 seeds) ===")
for ds in ORDER:
    sub = [r for r in rows if r['dataset']==ds and r['cf_weight']==5.0]
    rb  = np.array([r['retention_baseline'] for r in sub]) * 100
    rt  = np.array([r['retention_treatment'] for r in sub]) * 100
    ab  = np.array([r['acc_baseline'] for r in sub]) * 100
    at  = np.array([r['acc_treatment'] for r in sub]) * 100
    dr  = rt - rb
    ci  = lambda x: 1.96*x.std()/np.sqrt(len(x))
    t,p = stats.ttest_rel(rt, rb)
    lbl = LABELS[ds]
    print(f"{lbl}|{rb.mean():.1f}|{ci(rb):.1f}|{rt.mean():.1f}|{ci(rt):.1f}|{dr.mean():+.1f}|{ab.mean():.1f}|{at.mean():.1f}|p={p:.4f}|n={len(sub)}")

print()
print("=== LaTeX rows ===")
for ds in ORDER:
    sub = [r for r in rows if r['dataset']==ds and r['cf_weight']==5.0]
    rb  = np.array([r['retention_baseline'] for r in sub]) * 100
    rt  = np.array([r['retention_treatment'] for r in sub]) * 100
    ab  = np.array([r['acc_baseline'] for r in sub]) * 100
    at  = np.array([r['acc_treatment'] for r in sub]) * 100
    dr  = rt - rb
    ci  = lambda x: 1.96*x.std()/np.sqrt(len(x))
    lbl = LABELS[ds]
    print(f"{lbl} & ${rb.mean():.1f}\\scriptstyle{{\\,\\pm{ci(rb):.1f}}}$ & $\\mathbf{{{rt.mean():.1f}}}\\scriptstyle{{\\,\\pm{ci(rt):.1f}}}$ & ${dr.mean():+.1f}$ & ${ab.mean():.1f}$ & ${at.mean():.1f}$ \\\\")
