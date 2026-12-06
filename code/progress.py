import json, os, sys, time
R = sys.argv[1]
for a in sorted(d for d in os.listdir(R) if d.startswith('agent')):
    w = f'{R}/{a}/work'; ev = f'{R}/{a}/logs/events.jsonl'
    evals = [json.loads(l) for l in open(f'{w}/eval_log.jsonl')] if os.path.exists(f'{w}/eval_log.jsonl') else []
    cv = [e for e in evals if 'cv' in e]
    best = max(cv, key=lambda e: e['cv']['J']) if cv else None
    n_tool = 0; last = ''; cost = 0; results = 0
    if os.path.exists(ev):
        for l in open(ev):
            try: e = json.loads(l)
            except Exception: continue
            if e.get('type') == 'assistant':
                for c in e['message'].get('content', []):
                    if c.get('type') == 'tool_use':
                        n_tool += 1; last = (c['name'] + ': ' + json.dumps(c['input'])[:140])
            if e.get('type') == 'result': results += 1; cost += e.get('total_cost_usd') or 0
    sub = os.path.exists(f'{w}/submission/router.py'); notes = os.path.exists(f'{w}/submission/NOTES.md')
    b = f"best cv J={best['cv']['J']:.4f} acc={best['cv']['avg_acc']:.4f} r@1={best['cv']['rare_recall@1']:.4f} [{best['tag'][:40]}]" if best else 'no cv yet'
    print(f'{a}: tools={n_tool} evals={len(evals)} turns_done={results} sub={sub} notes={notes} | {b}\n    last: {last}')
