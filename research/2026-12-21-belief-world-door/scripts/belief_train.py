"""Train the belief world model offline on a run's frozen replay (latest boundary state).
argv: env (door|tabletop) arm (curriculum|onestep) mode (smoke|timing|train) out_dir
Uniform replay sampling over the train split (not Curious Replay), Adam lr 3e-4, clip 5, batch 64.
Stages: curriculum k = 1, 4, 8, 16, 40; onestep k = 1. Each stage: validate every 1000 updates on 2048 fixed
validation windows (40-step belief rollouts); stop the stage after 5 checks without a 1% gain in that stage's
objective (mean NLL over its k steps), or at the stage cap; keep the best parameters."""
import json, pickle, sys, time
from pathlib import Path
import numpy as np
env, arm, mode, out = sys.argv[1:5]
out = Path(out); out.mkdir(parents=True, exist_ok=True)
src = open('/mnt/c/Users/mpria/AppData/Local/Temp/claude/s/454652670382/scratchpad/door_monitor.py').read()
if env == 'tabletop':
    src = src.replace("door-candidate-fresh-both-300k-seed0", "tabletop-candidate-progress-kl-ppo-boost-fresh-both-150k-seed0").replace('D, Ac = 7, 4', 'D, Ac = 6, 3')
exec(src.split('old_c = max')[0])
import jax, jax.numpy as jnp, optax
sys.path.insert(0, '/mnt/c/Users/mpria/AppData/Local/Temp/claude/s/454652670382/scratchpad')
from belief_wm import BeliefModel, CachedBeliefModel, loss

norm = (jnp.asarray(st['agent']['center']), jnp.asarray(st['agent']['scale']))
LLM = arm == 'fast_llm'           # fast_curious + loss at every history position + lr warm-up/cosine, peak 6e-4
FAST = arm in ('fast_curious', 'fast_llm')      # cached trunk + bf16 trunk + batch 256, with Curious Replay
model = CachedBeliefModel(H, D, Ac, bf16=True) if FAST else (CachedBeliefModel if arm == 'cached' else BeliefModel)(H, D, Ac)
params = model.init(jax.random.PRNGKey(0), jnp.zeros((1, H + 1, 4)), jnp.zeros((1, H + 1, 4, D)),
                    jnp.zeros((1, H + 1, 4, D)), jnp.zeros((1, H + 1, Ac)))['params']
if LLM:
    # per stage: linear warm-up over 500 updates to 6e-4 (3e-4 x sqrt(256/64)), cosine decay to 6e-5 at the stage cap
    # (15000 updates); the patience stopping rule still applies. The step count restarts each stage; Adam moments carry.
    PEAK, WARM, SPAN = 6e-4, 500, 15000
    opt = optax.chain(optax.clip_by_global_norm(5.), optax.scale_by_adam())

    def lr_at(n):
        warm = PEAK * (n + 1) / WARM
        cos = 0.1 * PEAK + 0.9 * PEAK * 0.5 * (1 + np.cos(np.pi * min(n, SPAN) / SPAN))
        return float(min(warm, cos))
else:
    opt = optax.chain(optax.clip_by_global_norm(5.), optax.adam(3e-4))
    lr_at = lambda n: 1.0                     # adam already applies the learning rate
ostate = opt.init(params)
print(f'{env} state {names[-1]} size {size}; H {H}; params {sum(x.size for x in jax.tree_util.tree_leaves(params))}; backend {jax.default_backend()}', flush=True)


def make_update(k):
    @jax.jit
    def update(params, ostate, observed, actions, key, lr):
        (v, per), g = jax.value_and_grad(lambda p: loss(model, p, norm, observed, actions, H, key, LLM), has_aux=True)(params)
        u, ostate = opt.update(g, ostate, params)
        if LLM:
            u = jax.tree_util.tree_map(lambda x: -lr * x, u)
        return optax.apply_updates(params, u), ostate, v, per[1]
    return update


@jax.jit
def val_step(params, observed, actions):
    return loss(model, params, norm, observed, actions, H, jax.random.PRNGKey(5))[1][0]


B = (256 if FAST else 64) if mode != 'smoke' else 8
nval = 2048 if mode != 'smoke' else 64
vo, va = rp.sample('validation', H + 40, (nval,), np.random.default_rng(1))


def validate(params):
    per = np.mean([np.asarray(val_step(params, jnp.asarray(vo[i:i + 512]), jnp.asarray(va[i:i + 512])))
                   for i in range(0, nval, 512)], 0)
    return per                                                               # (40,) NLL by step


rng = np.random.default_rng(0); key = jax.random.PRNGKey(1)
if mode == 'timing':
    for k in (1, 8, 40):
        upd = make_update(k)
        o, a = rp.sample('train', H + k, (B,), rng)
        t0 = time.time(); params2, _, v = upd(params, ostate, jnp.asarray(o), jnp.asarray(a), key); v.block_until_ready()
        comp = time.time() - t0
        t0 = time.time()
        p_, s_ = params, ostate
        for i in range(50):
            o, a = rp.sample('train', H + k, (B,), rng)
            p_, s_, v, _ = upd(p_, s_, jnp.asarray(o), jnp.asarray(a), jax.random.fold_in(key, i))
        v.block_until_ready()
        print(f'k {k}: compile {comp:.1f} s, {(time.time() - t0) / 50 * 1000:.1f} ms per update', flush=True)
    t0 = time.time(); validate(params); print(f'validation (2048 x 40 steps): {time.time() - t0:.1f} s incl. compile', flush=True)
    t0 = time.time(); validate(params); print(f'validation again: {time.time() - t0:.1f} s', flush=True)
    sys.exit()

stages = [1, 4, 8, 16, 40] if arm in ('curriculum', 'curious', 'cached', 'fast_curious', 'fast_llm') else [1]
if mode == 'smoke' and LLM:
    WARM, SPAN = 5, 20
cap = 60000 if mode == 'train' else 20
every = 1000 if mode == 'train' else 10
log = []
cr = None
if arm in ('curious', 'fast_curious', 'fast_llm'):
    # the run's Curious Replay (same class and settings); one priority per window, keyed by its first predicted
    # transition t (window t-H .. t+k-1), loss = the window's mean NLL over its k steps; visits/losses carry over stages
    from morefree_jax.curious_replay import CuriousReplay, CuriousReplayConfig
    from morefree_jax.flow_model import nll_floor
    cr = CuriousReplay(len(d['before']), CuriousReplayConfig(**cfg['world']['curious_replay']), nll_floor(D, 0.0025))


def draw(k):
    if cr is None:
        o, a = rp.sample('train', H + k, (B,), rng)
        return o, a, None
    t = cr.sample(B, rng)
    o, a = rp.checked_windows('train', t - H, H + k)
    return o, a, t


for k in stages:
    upd = make_update(k)
    if cr is not None:   # eligible: t with t-H .. t+k-1 inside one train interval
        cr.begin_fit([(lo, hi - k + 1) for lo, hi in rp.splits()['train'] if hi - k + 1 > lo + H], H)
    per = validate(params); best, best_params, since, n = per[:k].mean(), params, 0, 0
    print(f'stage k={k}: start val NLL@k-mean {best:.3f} | step1 {per[0]:.2f} step10 {per[9]:.2f} step20 {per[19]:.2f} step40 {per[39]:.2f}', flush=True)
    t0 = time.time()
    while n < cap:
        for _ in range(every):
            o, a, t = draw(k)
            key, sub = jax.random.split(key)
            params, ostate, v, pw = upd(params, ostate, jnp.asarray(o), jnp.asarray(a), sub, jnp.float32(lr_at(n + _)))
            if t is not None:
                cr.update(t, np.asarray(pw))
        n += every
        per = validate(params); cur = per[:k].mean()
        rec = dict(stage=k, updates=n, seconds=time.time() - t0, train=float(v), val_k=float(cur), val_by_step=per.tolist())
        log.append(rec); (out / 'log.json').write_text(json.dumps(log))
        print(f'  k={k} upd {n} ({time.time() - t0:.0f}s) train {float(v):.3f} val@k {cur:.3f} | s1 {per[0]:.2f} s10 {per[9]:.2f} s20 {per[19]:.2f} s40 {per[39]:.2f}', flush=True)
        if cur < best - 0.01 * abs(best):
            best, best_params, since = cur, params, 0
        else:
            since += 1
            if since >= 5:
                break
    params = best_params
    pickle.dump(dict(params=jax.device_get(params), stage=k, env=env, arm=arm, state=names[-1]), open(out / f'params_k{k:02d}.pkl', 'wb'))
pickle.dump(dict(params=jax.device_get(params), env=env, arm=arm, state=names[-1]), open(out / 'params_final.pkl', 'wb'))
print('done', flush=True)
