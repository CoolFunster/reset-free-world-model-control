"""Is the world model improving? Every saved model scored on ONE fixed held-out set: validation-split windows from the
latest saved state's replay (H history + 40 real moves), 40-step belief rollouts, NLL by step (lower is better).
Split by whether the window's door is closed or open (handle > 5 cm from its prefill position)."""
import json, sys
from pathlib import Path
JM = Path('/home/mpriam/.codex/worktrees/morefree-fetch-pick/algo-asap/morefree_research/jax_morefree')
sys.path.insert(0, str(JM / 'src')); sys.path.insert(0, str(JM / 'reports/2026-12-14-tabletop-candidate'))
import numpy as np, jax, jax.numpy as jnp
import run
from morefree_jax.candidate_replay import CandidateReplay
from morefree_jax.portable_learner import LearnerShape
from morefree_jax.belief_world import rollout_loss
A = Path('/mnt/c/home/mpriam/.codex/worktrees/morefree-fetch-pick/algo-asap/results/morefree-remaining-benchmarks/door-candidate-belief-nodeep-300k-seed0')
cfg = json.loads((A / 'registered_config.json').read_text())
names = sorted(p.name for p in (A / 'states').iterdir() if p.name.endswith('_boundary'))
st = run.load_state(A, 'states/' + names[-1]); size = st['run']['size']
D, Ac = 7, 4
shape = LearnerShape(D, Ac, cfg['learner']['history'], cfg['learner']['horizon']); H = shape.history; sp = cfg['splits']
rp = CandidateReplay(cfg['run']['moves'], D, Ac, cfg['seed'], sp['window'], sp['block'], sp['test_every'])
d = st['replay']; start = 0; resets = [x for x in d['resets'] if x < size]
for stop in [*resets, size]:
    rp.append(np.concatenate((d['before'][start:stop], d['after'][stop - 1:stop])), d['action'][start:stop], reset=start > 0); start = stop
agent = run.Agent(cfg, shape, rp)
wf = agent.world_fit
wf.settings["fit"]["validation_windows"] = 768
v_obs, v_act = wf._validation(rp)
v_obs, v_act = np.asarray(v_obs, np.float32), np.asarray(v_act, np.float32)
closed = np.median(d['after'][:3000, 4:7], 0)
opened = np.linalg.norm(v_obs[:, :, 4:7] - closed, axis=-1).max(1) > 0.05
print(f'fixed set: {len(v_obs)} windows from the {names[-1]} replay ({opened.sum()} with the door open)')
f = jax.jit(lambda p, n, o, a, k: rollout_loss(wf.model, p, n, o, a, k)[1])
pick = [n for n in names if int(n[:7]) in (6000, 12000, 21000, 30000, 33000, 36000, 39000, 42000, 45000)]
print('model | all windows: step 1 / 10 / 20 / 40 | door closed: step 40 | door open: step 40')
for n in pick:
    s = run.load_state(A, 'states/' + n)
    p = s['agent']['states']['world'][0]; norm = (jnp.asarray(s['agent']['center']), jnp.asarray(s['agent']['scale']))
    per_step, per_win = [], []
    for i in range(0, len(v_obs), 128):
        ps, pw = f(p, norm, jnp.asarray(v_obs[i:i + 128]), jnp.asarray(v_act[i:i + 128]), jax.random.PRNGKey(5))
        per_step.append(np.asarray(ps) * len(pw)); per_win.append(np.asarray(pw))
    # per-step NLL by group needs per-window-per-step; recompute step-40 by group from a k=40 slice
    ps = np.sum(per_step, 0) / len(v_obs)
    g = []
    for mask in (~opened, opened):
        if mask.sum() == 0:
            g.append(float('nan')); continue
        o, a = v_obs[mask], v_act[mask]
        acc = 0.
        for i in range(0, len(o), 128):
            acc += float(np.asarray(f(p, norm, jnp.asarray(o[i:i + 128]), jnp.asarray(a[i:i + 128]), jax.random.PRNGKey(5))[0])[-1]) * len(o[i:i + 128])
        g.append(acc / len(o))
    print(f'{n[:7].lstrip("0")}: {ps[0]:.1f} / {ps[9]:.1f} / {ps[19]:.1f} / {ps[39]:.1f} | {g[0]:.1f} | {g[1]:.1f}', flush=True)
