import numpy as np
r = np.load('/mnt/c/home/mpriam/.codex/worktrees/morefree-fetch-pick/algo-asap/results/morefree-remaining-benchmarks/door-candidate-belief-nodeep-300k-seed0/replay.npz')
B, O, src = r['before'], r['after'], r['source']
h = O[:, 4:7]; hand = O[:, :3]
step = np.linalg.norm(O[:, 4:7] - B[:, 4:7], axis=1)
for a, b in ((67683, 69260),):
    seg = np.arange(a, b)
    ch = seg[step[seg] > 1e-5]
    print('moves with any handle change:', len(ch), 'first/last', ch[:3], ch[-3:])
    print('sum of per-move handle change:', step[seg].sum().round(4), '| per-move p50/max', np.median(step[ch]).round(5), step[ch].max().round(5))
    print('sources of those moves:', np.bincount(src[ch], minlength=3))
    d = np.linalg.norm(hand[ch] - h[ch], axis=1)
    print('hand-handle distance during them p10/50/90:', np.percentile(d, [10, 50, 90]).round(3))
    for i in ch[::max(1, len(ch) // 8)]:
        print(i, 'handle', h[i].round(3), 'hand', hand[i].round(3), 'src', src[i])
