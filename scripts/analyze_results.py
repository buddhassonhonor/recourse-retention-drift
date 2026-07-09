import json, statistics, collections

rows = []
with open('runs/sci_expanded/metrics_expanded.jsonl', encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if line:
            rows.append(json.loads(line))

# W=5 or 10 as recommended balanced configuration
print("=== At W=5 and W=10 (balanced sweet-spot) ===")
for ds in ['adult','compas','german','bank']:
    rec = [r for r in rows if r['dataset']==ds and r['cf_weight'] in [5.0, 10.0]]
    deltas = [(1-r['inval_treatment'])-(1-r['inval_baseline']) for r in rec]
    drops  = [(r['acc_baseline']-r['acc_treatment'])*100 for r in rec]
    print(f"  {ds.upper():8s} W=5/10: delta={statistics.mean(deltas):+.1%}+/-{statistics.stdev(deltas):.1%}  "
          f"acc_drop={statistics.mean(drops):.1f}%+/-{statistics.stdev(drops):.1f}%  n={len(rec)}")

print()
print("=== COMPAS W=10 (best trade-off) ===")
for r in sorted([x for x in rows if x['dataset']=='compas' and x['cf_weight']==10.0],
                key=lambda x: (x['seed'], x['drift_ratio'])):
    delta = (1-r['inval_treatment'])-(1-r['inval_baseline'])
    drop  = (r['acc_baseline']-r['acc_treatment'])*100
    s = r['seed']
    d = r['drift_ratio']
    print(f"  seed={s} drift={d} | retention_delta={delta:+.1%} | acc_drop={drop:.1f}%")

print()
print("=== Bank W=5 (best trade-off) ===")
for r in sorted([x for x in rows if x['dataset']=='bank' and x['cf_weight']==5.0],
                key=lambda x: (x['seed'], x['drift_ratio'])):
    delta = (1-r['inval_treatment'])-(1-r['inval_baseline'])
    drop  = (r['acc_baseline']-r['acc_treatment'])*100
    s = r['seed']
    d = r['drift_ratio']
    print(f"  seed={s} drift={d} | retention_delta={delta:+.1%} | acc_drop={drop:.1f}%")
