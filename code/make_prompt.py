"""Fill harness/prompt_template.md with the baseline table of the agent evaluator -> harness/prompt.md.
usage: python make_prompt.py [MINUTES]   (needs agent_base/refs/*.npz from run_baselines.sh)"""
import os, sys, numpy as np
AR = os.environ.get('AR') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f'{AR}/agent_base')
import evaluate as ev
d = ev.load_data(); Y = d.Y; ds = np.array(d.dataset); dev = ev.make_splits(d.dataset, list(range(10))); conf = ev.make_splits(d.dataset, list(range(10, 20)))
rows = [('best_single', 'best single model'), ('knn20', 'KNN k=20 (knn.py KNN_K)'), ('knn40', 'KNN k=40'), ('knn80', 'KNN k=80'), ('knn160', 'KNN k=160'),
        ('cluster16', 'k-means K=16 (cluster.py CL_K)'), ('cluster30', 'k-means K=30 (Avengers setting)'), ('cluster32', 'k-means K=32 (Avengers setting)'),
        ('cluster64', 'k-means K=64 (router.py)'), ('cluster128', 'k-means K=128'),
        ('logreg0.3', 'per-model logistic reg. C=0.3 (logreg.py LR_C)'), ('logreg1', 'per-model logistic reg. C=1'), ('logreg3', 'per-model logistic reg. C=3'),
        ('dsroute1', 'predicted benchmark -> best models C=1 (dsroute.py DS_C)'), ('dsroute10', 'predicted benchmark -> best models C=10'),
        ('prev_agent', 'previous search\'s best router (prev_agent.py)')]
L = [f"{'router':56s} {'5 splits':>8s} {'10 splits':>9s} {'confirm':>8s} {'sd':>5s} {'Gain@B':>7s} {'Gap@O':>6s} {'hard@1':>7s}  ref name"]
for name, label in rows:
    z = np.load(f'{AR}/agent_base/refs/{name}.npz'); t = z['top']
    m5, _ = ev.paper_metrics(t[:, :5], dev[:5], Y, ds); m10, _ = ev.paper_metrics(t, dev, Y, ds); mc, _ = ev.paper_metrics(z['top_confirm'], conf, Y, ds)
    sd = f"{m10['sd_over_seeds']:5.2f}" if len(t) > 1 else f"{'-':>5s}"
    L.append(f"{label:56s} {m5['AvgAcc']:8.2f} {m10['AvgAcc']:9.2f} {mc['AvgAcc']:8.2f} {sd} {m10['Gain@B']:7.2f} {m10['Gap@O']:6.2f} {m10['hard@1']:7.2f}  {name}")
L.append(f"{'dataset oracle (best model per benchmark)':56s} {m5['dataset_oracle_AvgAcc']:8.2f} {m10['dataset_oracle_AvgAcc']:9.2f} {mc['dataset_oracle_AvgAcc']:8.2f}")
L.append(f"{'oracle (upper bound)':56s} {m5['oracle_AvgAcc']:8.2f} {m10['oracle_AvgAcc']:9.2f} {mc['oracle_AvgAcc']:8.2f}")
L.append('AvgAcc on development splits 0-4, 0-9 and on the confirm splits; Gain@B, Gap@O, hard@1 on splits 0-9.')
minutes = sys.argv[1] if len(sys.argv) > 1 else '100'
s = open(f'{AR}/harness/prompt_template.md').read().replace('__BASELINES__', '\n'.join(L)).replace('__MINUTES__', minutes)
open(f'{AR}/harness/prompt.md', 'w').write(s); print('\n'.join(L))
