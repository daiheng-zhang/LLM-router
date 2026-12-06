"""Fill harness/prompt_template.md with the baseline CV table -> harness/prompt.md.
usage: python make_prompt.py [MINUTES]   (needs runs/baseline_ws/eval_log.jsonl from run_baselines.sh)"""
import json, os, sys
AR = os.environ.get('AR') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rows = {json.loads(l)['tag']: json.loads(l) for l in open(f'{AR}/runs/baseline_ws/eval_log.jsonl')}
pick = [('best_single', 'best single model'), ('random_router', 'random'), ('knn:k40', 'KNN k=40 (router.py)'), ('knn:k80', 'KNN k=80'),
        ('knn:k160', 'KNN k=160'), ('cluster:K32', 'k-means cluster router K=32'), ('cluster:K128', 'k-means cluster router K=128'),
        ('logreg:C0.3', 'per-model logistic regression')]
lines = [f"{'router':32s} {'J':>6s} {'avg_acc':>8s} {'rare@1':>7s} {'rare@3':>7s} {'rare@5':>7s}"]
for t, name in pick:
    c = rows[t]['cv']
    lines.append(f"{name:32s} {c['J']:6.3f} {c['avg_acc']:8.3f} {c['rare_recall@1']:7.3f} {c['rare_recall@3']:7.3f} {c['rare_recall@5']:7.3f}")
lines.append(f"{'oracle (upper bound)':32s} {'':>6s} {rows['knn:k40']['cv']['oracle_avg_acc']:8.3f} {1:7.3f} {1:7.3f} {1:7.3f}")
minutes = sys.argv[1] if len(sys.argv) > 1 else '60'
s = open(f'{AR}/harness/prompt_template.md').read().replace('__BASELINES__', '\n'.join(lines)).replace('__MINUTES__', minutes)
open(f'{AR}/harness/prompt.md', 'w').write(s)
print('\n'.join(lines))
