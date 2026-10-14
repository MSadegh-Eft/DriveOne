#!/usr/bin/env python3
"""Find a prompt-disjoint split while preserving the existing log assignments."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

SPLITS = ('train', 'validation', 'test')

def normalize_prompt(value: str) -> str:
    return re.sub(r'\s+', ' ', str(value).strip().casefold())

def build_prompt_split(rows, min_rankable=100, min_prompts=10):
    """Select prompt ownership using only sample counts, before model results."""
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    counts = defaultdict(Counter)
    rankable = defaultdict(Counter)
    spellings = defaultdict(set)
    logs = {}
    for row in rows:
        split = row['standard_split']
        if split not in SPLITS:
            raise ValueError('Unknown split')
        log = str(row['log_id'])
        if log in logs and logs[log] != split:
            raise ValueError('Log overlap across splits')
        logs[log] = split
        prompt = normalize_prompt(row['prompt'])
        counts[prompt][split] += 1
        labels = [c.get('label') for c in row['candidates'] if not c.get('synthetic_ego', False)]
        rankable[prompt][split] += int(0 in labels and any(label in (1, 2) for label in labels))
        spellings[prompt].add(row['prompt'])
    prompts = sorted(counts)
    n = len(prompts)
    if not n:
        raise ValueError('No prompts')
    # Binary x[prompt, split], exactly one owner per normalized string.
    matrix = np.zeros((n + 6, n * 3))
    lower = np.ones(n + 6)
    upper = np.full(n + 6, np.inf)
    for i, prompt in enumerate(prompts):
        matrix[i, i*3:i*3+3] = 1
        upper[i] = 1
        for s, split in enumerate(SPLITS):
            matrix[n+s, i*3+s] = rankable[prompt][split]
            matrix[n+3+s, i*3+s] = int(counts[prompt][split] > 0)
    lower[n:n+3] = min_rankable
    lower[n+3:n+6] = min_prompts
    objective = np.asarray([-counts[p][s] + i * 1e-8 for i,p in enumerate(prompts) for s in SPLITS])
    fit = milp(c=objective, integrality=np.ones(n*3), bounds=Bounds(0, 1),
               constraints=LinearConstraint(matrix, lower, upper), options={'time_limit': 30})
    if fit.x is not None:
        owner = {p: SPLITS[int(np.argmax(fit.x[i*3:i*3+3]))] for i,p in enumerate(prompts)}
    else:
        owner = {p: max(SPLITS, key=lambda s: (counts[p][s], -SPLITS.index(s))) for p in prompts}
    summary = {
        split: {'groups': sum(counts[p][split] for p in prompts if owner[p] == split),
                'rankable_groups': sum(rankable[p][split] for p in prompts if owner[p] == split),
                'prompt_count': sum(counts[p][split] > 0 for p in prompts if owner[p] == split)}
        for split in SPLITS
    }
    normalized_sets = {s: {p for p in prompts if owner[p] == s and counts[p][s]} for s in SPLITS}
    overlap = {f'{a}_{b}': len(normalized_sets[a] & normalized_sets[b]) for i,a in enumerate(SPLITS) for b in SPLITS[i+1:]}
    near = []
    for i,a in enumerate(prompts):
        for b in prompts[i+1:]:
            similarity = SequenceMatcher(None, a, b).ratio()
            if similarity >= 0.9:
                near.append({'prompts': [a,b], 'similarity': similarity, 'cross_split': owner[a] != owner[b]})
    valid = all(v['rankable_groups'] >= min_rankable and v['prompt_count'] >= min_prompts for v in summary.values()) and not any(overlap.values())
    return {'version': 'refav-prompt-holdout-v2', 'normalization': 'casefold plus whitespace collapse',
            'assignment_rule': 'binary feasibility with existing log split; maximize retained groups; counts only, no scores',
            'solver_status': int(fit.status), 'solver_message': str(fit.message),
            'min_rankable_groups': min_rankable, 'min_prompts': min_prompts,
            'prompt_owners': owner, 'summary': summary, 'prompt_overlap': overlap,
            'normalized_duplicate_spellings': [sorted(v) for v in spellings.values() if len(v)>1],
            'near_duplicate_prompt_groups': near, 'near_duplicate_threshold': 0.9,
            'valid': valid, 'decision': 'PROMPT_HOLDOUT_READY' if valid else 'PROMPT_HOLDOUT_INSUFFICIENT',
            'scope': 'exact normalized string holdout, not semantic template-family holdout'}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--groups', nargs='+', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--min-rankable-groups', type=int, default=100)
    parser.add_argument('--min-prompts', type=int, default=10)
    args = parser.parse_args()
    rows=[]
    for path in args.groups:
        with path.open() as f:
            for line in f:
                group=json.loads(line)
                # Keep only the fields needed by the split solver.
                rows.append({k:group[k] for k in ('log_id','prompt','standard_split')} | {'candidates': [{'label': c.get('label'), 'synthetic_ego': c.get('synthetic_ego',False)} for c in group['candidates']]})
    result=build_prompt_split(rows,args.min_rankable_groups,args.min_prompts)
    result['source']=[{'path':str(p.resolve()), 'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in args.groups]
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps({k:result[k] for k in ('summary','decision','solver_status','near_duplicate_prompt_groups')},indent=2))
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
