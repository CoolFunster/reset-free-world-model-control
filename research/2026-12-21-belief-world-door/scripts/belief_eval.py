"""Open-loop accuracy: belief models vs the run's flow, on the same windows of the latest boundary state's replay.
From a real H+1 history, feed the real next 40 actions (no observation feedback) and compare predictions with reality.
Belief: weighted mean of the belief. Flow: 32 sampled futures per window (the run's own sampler); mean of samples and
one sample. Baseline: start observation held. Windows: (a) validation split; (b) object really moved >= 1 cm within
the 40 moves (any split, mostly trained on), (c) validation windows where the object moved < 1 mm (drift).
Coverage: share of true object/hand coordinates inside the central 90% of the prediction (belief: mixture CDF;
flow: 32-sample 5th-95th percentiles). argv: env label=params.pkl ..."""
import pickle, sys
import numpy as np
env = sys.argv[1]; arms = [a.split('=', 1) for a in sys.argv[2:]]
src = open('/mnt/c/Users/mpria/AppData/Local/Temp/claude/s/454652670382/scratchpad/door_monitor.py').read()
if env == 'tabletop':
    src = src.replace("door-candidate-fresh-both-300k-seed0", "tabletop-candidate-progress-kl-ppo-boost-fresh-both-150k-seed0").replace('D, Ac = 7, 4', 'D, Ac = 6, 3')
exec(src.split('old_c = max')[0])
import jax, jax.numpy as jnp
from jax.scipy.stats import norm as N
sys.path.insert(0, '/mnt/c/Users/mpria/AppData/Local/Temp/claude/s/454652670382/scratchpad')
from belief_wm import BeliefModel, CachedBeliefModel, any_rollout as rollout
from morefree_jax.portable_learner import advance
HAND, OBJ, THR = (slice(0, 3), slice(4, 7), 0.01) if env == 'door' else (slice(0, 2), slice(2, 4), 0.01)
center, scale = np.asarray(st['agent']['center']), np.asarray(st['agent']['scale'])
nm = (jnp.asarray(center), jnp.asarray(scale)); K = 40; S = 32; KS = (1, 5, 10, 20, 40)
Bf, Of, Af = d['before'][:size], d['after'][:size], d['action'][:size]
lab = None
rng = np.random.default_rng(2)


def windows_at(first):
    obs, act = rp.windows(first, H + K) if hasattr(rp, 'windows') else None
    return obs, act


# (a) validation windows
import os
NV = int(os.environ.get('NWIN', 4096))
vo, va = rp.sample('validation', H + K, (NV,), np.random.default_rng(2))
# (b) object-moving windows, any split: start index i (window i..i+H+K), object moves >= THR within the K future moves
ok = np.ones(size - H - K, bool)
for r in resets:
    ok[max(0, r - H - K):r] = False
fut_move = np.array([np.linalg.norm(Of[i + H:i + H + K, OBJ] - Bf[i + H, OBJ], axis=1).max() if ok[i] else 0 for i in range(0, size - H - K)])
mv = np.flatnonzero(fut_move >= THR); mv = rng.choice(mv, min(len(mv), NV // 2), replace=False)
mo, ma = rp.windows(mv, H + K)
# (c) validation windows where the object stays still
still = np.linalg.norm(vo[:, H + 1:, OBJ] - vo[:, H:H + 1, OBJ], axis=2).max(1) < 1e-3
sets = {'validation': (vo, va), f'object moved >= {THR * 100:.0f} cm (any split)': (mo, ma),
        'validation, object still (drift)': (vo[still], va[still])}
print(f'{env} state {names[-1]}: windows validation {len(vo)}, object-moving {len(mo)} (of {len(np.flatnonzero(fut_move >= THR))}), still {still.sum()}', flush=True)


def flow_roll(obs, act):
    @jax.jit
    def go(o, a, key):
        w0 = (jnp.repeat(o, S, 0), jnp.repeat(a[:, :H], S, 0)); fut = jnp.repeat(a[:, H:], S, 0)
        z = jax.random.normal(key, (K, w0[0].shape[0], D))
        def step(w, inp):
            at, zt = inp
            nxt = agent.world.next_observation(flow, nm, w, at, zt)
            return advance(w, nxt, at), nxt
        _, out = jax.lax.scan(step, w0, (fut.swapaxes(0, 1), z))
        return out.swapaxes(0, 1).reshape(o.shape[0], S, K, D)
    return np.concatenate([np.asarray(go(jnp.asarray(obs[i:i + 128, :H + 1]), jnp.asarray(act[i:i + 128]), jax.random.PRNGKey(i)))
                           for i in range(0, len(obs), 128)])


def belief_roll(model, params, obs, act):
    @jax.jit
    def go(o, a):
        lw, m, s = rollout(model, params, (o - nm[0]) / nm[1], a[:, :H], a[:, H:])
        return lw.swapaxes(0, 1), m.swapaxes(0, 1), s.swapaxes(0, 1)
    parts = [go(jnp.asarray(obs[i:i + 512, :H + 1]), jnp.asarray(act[i:i + 512])) for i in range(0, len(obs), 512)]
    return [np.concatenate([np.asarray(p[j]) for p in parts]) for j in range(3)]


def err(pred, truth, sl):
    return np.linalg.norm(pred[..., sl] - truth[..., sl], axis=-1)


def report(name, pred, truth, cover=None, nll=None):
    row = []
    for k in KS:
        e_h, e_o = err(pred[:, k - 1], truth[:, k - 1], HAND), err(pred[:, k - 1], truth[:, k - 1], OBJ)
        c = '' if cover is None else f' cov90 {cover[:, k - 1].mean():.0%}'
        n = '' if nll is None else f' nll {np.median(nll[:, k - 1]):.1f}'
        row.append(f'{k}: {np.median(e_h):.3f}/{np.median(e_o):.4f}{c}{n}')
    print(f'    {name:28s} | ' + ' | '.join(row), flush=True)


models = []
for label, path in arms:
    blob = pickle.load(open(path, 'rb'))
    arm_ = blob.get('arm')
    mdl = (CachedBeliefModel(H, D, Ac, bf16=True) if arm_ in ('fast_curious', 'fast_llm') else
           CachedBeliefModel(H, D, Ac) if arm_ == 'cached' else BeliefModel(H, D, Ac))
    models.append((label, mdl, jax.device_put(blob['params'])))
print('per horizon (moves): median hand error / median object error in metres [cov90 = share of true object coordinates in the central 90%; nll = median belief NLL]')
for sname, (obs, act) in sets.items():
    if len(obs) == 0:
        continue
    truth = obs[:, H + 1:]
    print(f'  {sname} ({len(obs)} windows)')
    report('hold still', np.repeat(obs[:, H:H + 1], K, 1), truth)
    fs = flow_roll(obs, act)                                            # (n, S, K, D)
    lo, hi = np.percentile(fs, 5, axis=1), np.percentile(fs, 95, axis=1)
    cov = ((truth[..., OBJ] >= lo[..., OBJ]) & (truth[..., OBJ] <= hi[..., OBJ])).mean(-1)
    report('flow, mean of 32 samples', fs.mean(1), truth, cov)
    report('flow, one sample', fs[:, 0], truth)
    for label, model, params in models:
        lw, m, s = belief_roll(model, params, obs, act)                 # (n, K, C), (n, K, C, D)
        w = np.exp(lw)
        mean = center + scale * (w[..., None] * m).sum(2)
        y = (truth - center) / scale
        cdf = (w[..., None] * N.cdf((y[:, :, None] - m) * np.exp(-s))).sum(2)
        cov = ((cdf[..., OBJ] > .05) & (cdf[..., OBJ] < .95)).mean(-1)
        comp = (-.5 * ((y[:, :, None] - m) * np.exp(-s)) ** 2 - s - .5 * np.log(2 * np.pi)).sum(-1)
        nll = -np.log(np.maximum((w * np.exp(np.clip(comp, -80, 80))).sum(-1), 1e-300))
        report(f'belief: {label}', mean, truth, cov, nll)
