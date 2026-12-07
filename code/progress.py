"""Progress of an agent run. usage: python progress.py RUN_DIR"""
import json, os, sys, time
R = sys.argv[1]
for a in sorted(d for d in os.listdir(R) if d.startswith('agent')):
    w = f'{R}/{a}/work'; ev = f'{R}/{a}/logs/events.jsonl'
    evals = [json.loads(l) for l in open(f'{w}/eval_log.jsonl')] if os.path.exists(f'{w}/eval_log.jsonl') else []
    pp = [e for e in evals if 'paper' in e]
    if pp:
        dv = [e for e in pp if e.get('mode') != 'confirm'] or pp; b5 = max(dv, key=lambda e: e['paper']['AvgAcc']); p10 = [e for e in dv if e['splits'] >= 10]
        b = f"best AvgAcc {b5['paper']['AvgAcc']:.2f} ({b5['splits']} splits) [{b5['tag'][:30]}]"
        if p10:
            t = max(p10, key=lambda e: e['paper']['AvgAcc']); v = t['vs'].get('cluster32', {})
            b += f" | best@10 {t['paper']['AvgAcc']:.2f} hard@1 {t['paper']['hard@1']:.1f} vs cluster32 {v.get('dAvgAcc') if isinstance(v, dict) else v} [{t['tag'][:30]}]"
        cf = [e for e in pp if e.get('mode') == 'confirm']
        if cf:
            t = cf[-1]; v = t['vs'].get('knn160', {})
            b += f" | confirm x{len(cf)}: last {t['paper']['AvgAcc']:.2f} vs knn160 {v.get('dAvgAcc') if isinstance(v, dict) else v} [{t['tag'][:30]}]"
    else:
        b = 'no eval yet'
    n_tool = 0; last = ''; cost = 0; results = 0; harness = []
    if os.path.exists(ev):
        for l in open(ev):
            try: e = json.loads(l)
            except Exception: continue
            if e.get('type') == 'assistant':
                for c in e['message'].get('content', []):
                    if c.get('type') == 'tool_use':
                        n_tool += 1; last = (c['name'] + ': ' + json.dumps(c['input'])[:140])
            if e.get('type') == 'result': results += 1; cost += e.get('total_cost_usd') or 0
            if e.get('type') == 'harness': harness.append(e.get('event'))
    sub = os.path.exists(f'{w}/submission/router.py'); notes = os.path.exists(f'{w}/submission/NOTES.md')
    done = open(f'{R}/{a}/logs/exit').read().strip() if os.path.exists(f'{R}/{a}/logs/exit') else 'running'
    print(f'{a}: {done} tools={n_tool} evals={len(evals)} turns_done={results} cost=${cost:.0f} sub={sub} notes={notes} harness={harness[-3:]}\n    {b}\n    last: {last}')
