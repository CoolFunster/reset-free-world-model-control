import json
from collections import defaultdict
import numpy as np
A = '/mnt/c/home/mpriam/.codex/worktrees/morefree-fetch-pick/algo-asap/results/morefree-remaining-benchmarks/door-candidate-belief-nodeep-300k-seed0'
r = np.load(A + '/replay.npz'); B, O, src = r['before'], r['after'], r['source']
closed = np.median(O[:3000, 4:7], 0)
dh = np.linalg.norm(O[:, 4:7] - B[:, 4:7], axis=1)
mv = np.flatnonzero(dh > 0.001)
print('door-moving moves:', len(mv), '| by source (0 prefill,1 go?,2 explore):', np.bincount(src[mv], minlength=3) if len(mv) else [])
if len(mv):
    blocks = np.split(mv, np.flatnonzero(np.diff(mv) > 50) + 1)
    for b in blocks[:12]:
        i, j = b[0], b[-1]
        hd = np.linalg.norm(O[b, :3] - O[b, 4:7], axis=1)
        print(f'  moves {i}-{j} ({len(b)} moving), handle {O[i - 1 if i else 0, 4:7].round(3)} -> {O[j, 4:7].round(3)}, '
              f'hand-handle min {hd.min():.3f}, hand at {O[b[0], :3].round(3)}, sources {np.bincount(src[b], minlength=3)}')
openness = np.linalg.norm(O[:, 4:7] - closed, axis=1)
for c in range(0, len(O), 3000):
    print(f'  {c:6d}-{c + 3000:6d}: door open (handle from closed) median {np.median(openness[c:c + 3000]):.3f} max {openness[c:c + 3000].max():.3f}')
x = [json.loads(l) for l in open(A + '/attempts.jsonl')]
print('example attempt:', {k: (v if not isinstance(v, list) or len(v) < 8 else f'list{len(v)}') for k, v in x[-1].items()})
rows = defaultdict(list)
for a in x:
    rows[a['model_version']].append(a)
for v in sorted(rows)[-3:]:
    xs = rows[v]
    t = np.array([a['target'] for a in xs]); s = np.array([a['start'] for a in xs])
    tobs = O[t] if t.ndim == 1 else t
    hh = np.linalg.norm(tobs[:, :3] - tobs[:, 4:7], axis=1); op = np.linalg.norm(tobs[:, 4:7] - closed, axis=1)
    sobs = O[s] if s.ndim == 1 else s
    print(f'model {v}: {len(xs)} trips, {sum(a["arrived"] for a in xs)} arrived; target hand median {np.median(tobs[:, :3], 0).round(2)}; '
          f'target hand-handle p50 {np.median(hh):.2f} min {hh.min():.2f}; target door open p50 {np.median(op):.3f} max {op.max():.3f}; '
          f'start->target hand p50 {np.median(np.linalg.norm(tobs[:, :3] - sobs[:, :3], axis=1)):.2f}; '
          f'prob p50 {np.median([a["probability"] for a in xs]):.2f}; candidates p50 {np.median([a["candidates"] for a in xs])}; '
          f'go moves p50 {np.median([a["go_moves"] for a in xs])}')
