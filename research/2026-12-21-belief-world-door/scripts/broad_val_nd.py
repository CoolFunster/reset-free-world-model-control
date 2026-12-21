"""Is the belief run's world model improving? Every saved model of the no-deep run scored on ONE fixed, broad test set
from the environment that this run never trained on: windows (H history + 40 real moves) from the stopped fresh-both
Door run's 156k replay (a different policy, with real door play). 40-step belief rollouts, NLL by step (lower better).
Groups: door moving (handle moves >= 1 cm within the 40 moves), door open and still, door closed and still."""
import json, sys
from pathlib import Path
JM = Path('/home/mpriam/.codex/worktrees/morefree-fetch-pick/algo-asap/morefree_research/jax_morefree')
sys.path.insert(0, str(JM / 'src')); sys.path.insert(0, str(JM / 'reports/2026-12-14-tabletop-candidate'))
import numpy as np, jax, jax.numpy as jnp
import run
from morefree_jax.candidate_replay import CandidateReplay
from morefree_jax.portable_learner import LearnerShape
from morefree_jax.belief_world import rollout_loss
R = Path('/mnt/c/home/mpriam/.codex/worktrees/morefree-fetch-pick/algo-asap/results/morefree-remaining-benchmarks')
OLD, NEW = R / 'door-candidate-fresh-both-300k-seed0', R / 'door-candidate-belief-nodeep-300k-seed0'
K = 40
cfg = json.loads((NEW / 'registered_config.json').read_text())
ocfg = json.loads((OLD / 'registered_config.json').read_text())
st = run.load_state(OLD, 'states/0156000_boundary'); size = st['run']['size']
D, Ac = 7, 4
shape = LearnerShape(D, Ac, cfg['learner']['history'], cfg['learner']['horizon']); H = shape.history; sp = ocfg['splits']
rp = CandidateReplay(ocfg['run']['moves'], D, Ac, ocfg['seed'], sp['window'], sp['block'], sp['test_every'])
d = st['replay']; start = 0; resets = [x for x in d['resets'] if x < size]
for stop in [*resets, size]:
    rp.append(np.concatenate((d['before'][start:stop], d['after'][stop - 1:stop])), d['action'][start:stop], reset=start > 0); start = stop
O = d['after']
closed = np.median(O[:3000, 4:7], 0)
# valid window starts: no reset inside [i, i+H+K]
ok = np.ones(size - H - K - 1, bool)
for r in resets:
    ok[max(0, r - H - K - 1):r + 1] = False
starts = np.flatnonzero(ok)
handle = O[:, 4:7]
fut = np.array([np.linalg.norm(handle[i + H:i + H + K + 1] - handle[i + H], axis=1).max() for i in starts])
openw = np.linalg.norm(handle[starts + H] - closed, axis=1) > 0.05
rng = np.random.default_rng(0)
groups = {'door moving >= 1 cm': starts[fut >= 0.01], 'door open, still': starts[(fut < 0.001) & openw],
          'door closed, still': starts[(fut < 0.001) & ~openw]}
sets = {k: rng.choice(v, min(len(v), 1024), replace=False) for k, v in groups.items()}
print(f'test set from the stopped run ({size} moves): ' + ', '.join(f'{k} {len(v)} (of {len(groups[k])})' for k, v in sets.items()), flush=True)
win = {k: tuple(np.asarray(x, np.float32) for x in rp.windows(v, H + K)) for k, v in sets.items()}
f = jax.jit(lambda p, n, o, a, k: rollout_loss(cfg_model, p, n, o, a, k)[1][0])
agent_rp = CandidateReplay(cfg['run']['moves'], D, Ac, cfg['seed'], cfg['splits']['window'], cfg['splits']['block'], cfg['splits']['test_every'])
cfg_model = run.Agent(cfg, shape, agent_rp).world_fit.model
names = sorted(p.name for p in (NEW / 'states').iterdir() if p.name.endswith('_boundary'))
pick = [n for n in names if int(n[:7]) in (6000, 12000, 21000, 30000, 33000, 36000, 39000, 42000, 45000, 48000)]
print('model | ' + ' | '.join(f'{k}: step 1 / 10 / 40' for k in sets))
for n in pick:
    s = run.load_state(NEW, 'states/' + n)
    p = s['agent']['states']['world'][0]; norm = (jnp.asarray(s['agent']['center']), jnp.asarray(s['agent']['scale']))
    out = []
    for k, (o, a) in win.items():
        ps = sum(np.asarray(f(p, norm, jnp.asarray(o[i:i + 128]), jnp.asarray(a[i:i + 128]), jax.random.PRNGKey(5))) * len(o[i:i + 128])
                 for i in range(0, len(o), 128)) / len(o)
        out.append(f'{ps[0]:.1f} / {ps[9]:.1f} / {ps[39]:.1f}')
    print(f'{n[:7].lstrip("0")} | ' + ' | '.join(out), flush=True)
