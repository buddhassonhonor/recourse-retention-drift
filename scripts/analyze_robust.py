"""
Analyze robust experiment results for paper tables.
"""
import json, statistics, collections

rows = []
with open('runs/sci_robust/metrics_robust.jsonl', encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if line:
            rows.append(json.loads(line))

DATASETS = ['adult','compas','german','bank']
DS_LABELS = {'adult':'Adult','compas':'COMPAS','german':'German Credit','bank':'Bank Marketing'}

print("=" * 80)
print("TABLE: Robust-CF Baseline Comparison (W=5, averaged over seeds and drift ratios)")
print("=" * 80)
print()
print("Conditions:")
print("  A = Simple CF  + Unconstrained retrain  (existing Baseline)")
print("  B = Simple CF  + RRWR W=5               (our method)")
print("  C = Robust CF  + Unconstrained retrain  (Upadhyay-proxy baseline)")
print("  D = Robust CF  + RRWR W=5               (combined)")
print()

for ds in DATASETS:
    ds_rows = [r for r in rows if r['dataset'] == ds and r['drift_type'] == 'single']
    for cond, ct, use_gate in [('A','simple',False),('B','simple',True),
                                ('C','robust',False),('D','robust',True)]:
        subset = [r for r in ds_rows if r['cf_type'] == ct]
        if use_gate:
            rets  = [r['ret_gate_w5'] * 100 for r in subset]
            drops = [r['acc_drop_gate'] * 100 for r in subset]
        else:
            rets  = [r['ret_unconstrained'] * 100 for r in subset]
            drops = [0.0 for r in subset]  # unconstrained has no drop vs itself
        rm = statistics.mean(rets);  rs = statistics.stdev(rets)
        print(f"  {DS_LABELS[ds]:16s} Cond {cond}: Retention={rm:.1f}%±{rs:.1f}%  AccDrop={'N/A' if not use_gate else f'{statistics.mean(drops):.1f}pp±{statistics.stdev(drops):.1f}'}")
    print()

print()
print("=" * 80)
print("TABLE: Multi-Feature Drift Ablation (Simple CF + RRWR W=5)")
print("=" * 80)
print()
print("Comparing Single-feature vs Multi-feature drift, RRWR W=5, Simple CF")
print()

for ds in DATASETS:
    for dt in ['single','multi']:
        subset = [r for r in rows if r['dataset']==ds and r['drift_type']==dt and r['cf_type']=='simple']
        rets_gate = [r['ret_gate_w5']*100 for r in subset]
        rets_unc  = [r['ret_unconstrained']*100 for r in subset]
        drops     = [r['acc_drop_gate']*100 for r in subset]
        rm_gate = statistics.mean(rets_gate); rs_gate = statistics.stdev(rets_gate)
        rm_unc  = statistics.mean(rets_unc);  rs_unc  = statistics.stdev(rets_unc)
        dm      = statistics.mean(drops);     ds2     = statistics.stdev(drops)
        label = 'Single-feat' if dt=='single' else 'Multi-feat '
        print(f"  {DS_LABELS[ds]:16s} {label}: Baseline={rm_unc:.1f}%±{rs_unc:.1f}%  RRWR={rm_gate:.1f}%±{rs_gate:.1f}%  Drop={dm:.1f}±{ds2:.1f}pp")
    print()

print()
print("=" * 80)
print("KEY NUMBERS for paper narrative")
print("=" * 80)

# For each dataset, single drift: compare all 4 conditions
for ds in DATASETS:
    ds_rows = [r for r in rows if r['dataset']==ds and r['drift_type']=='single']
    A = statistics.mean([r['ret_unconstrained']*100 for r in ds_rows if r['cf_type']=='simple'])
    B = statistics.mean([r['ret_gate_w5']*100      for r in ds_rows if r['cf_type']=='simple'])
    C = statistics.mean([r['ret_unconstrained']*100 for r in ds_rows if r['cf_type']=='robust'])
    D = statistics.mean([r['ret_gate_w5']*100       for r in ds_rows if r['cf_type']=='robust'])
    print(f"  {ds.upper():10s}  A={A:.1f}%  C={C:.1f}%  B={B:.1f}%  D={D:.1f}%  "
          f"(RRWR improves over Robust-Unc by {B-C:+.1f}pp; D-B={D-B:+.1f}pp)")
