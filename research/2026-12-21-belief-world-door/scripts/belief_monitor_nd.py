"""Door run monitor (CPU): at the latest saved boundary state,
(1) what the explorer did in its newest real moves (kinds of move),
(2) what the curiosity reward pays for each kind (rarity z, boost, progress term, total, as the reward computes it),
(3) where the world model improved: one-move NLL of those newest explorer moves (not yet trained on) under the current
model vs the model from up to 5 refits earlier, by kind of move, and whether the reward's predicted error drop ranks
the actual NLL drop. Kinds are for diagnosis only (not used by the agent)."""
import json, sys
from pathlib import Path
JM = Path('/home/mpriam/.codex/worktrees/morefree-fetch-pick/algo-asap/morefree_research/jax_morefree')
sys.path.insert(0, str(JM / 'src')); sys.path.insert(0, str(JM / 'reports/2026-12-14-tabletop-candidate'))
import numpy as np, jax, jax.numpy as jnp
import run
from morefree_jax.candidate_replay import CandidateReplay
from morefree_jax.portable_learner import LearnerShape
from morefree_jax.experience_score_rollout import centered_mixture_log_density as cmld
from scipy.stats import spearmanr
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
agent = run.Agent(cfg, shape, rp); s = st['agent']['states']; agent.states = s; agent.build(st['agent']['center'], st['agent']['scale'])
RW = agent.reward; I = RW.inputs(s['reward']); flow = s['world'][0]
c = size
old_c = max(int(n[:7]) for n in names if int(n[:7]) <= max(c - 15000, int(names[0][:7])))
old = run.load_state(A, f'states/{old_c:07d}_boundary')


@jax.jit
def parts(obs, prev, cmd):
    fs, ss, bd = I['feature_stats'], I['score_stats'], I['bounds']
    x = (RW.raw_features(obs, jnp.concatenate((prev, cmd[:, None]), 1)) - fs[0]) / fs[1]
    rarity = -cmld(I['density'], x); pred = RW.error.apply({'params': I['params']}, x) + I['loss_center']
    raw = jnp.clip(jnp.stack((rarity, pred), -1), bd[0], bd[1]); z = (raw - ss[0]) / ss[1]
    boost = 1. + jnp.maximum(z[..., 1], 0.); rb = z[..., 0] * boost
    ofs = I['old_feature_stats']; oldp = RW.error.apply({'params': I['old_params']}, (x * fs[1] + fs[0] - ofs[0]) / ofs[1]) + I['old_center']
    sig = jnp.where(I['has_history'] > 0, oldp - pred, pred) / I['progress_scale']
    sig = jnp.clip(sig, I['progress_bounds'][0], I['progress_bounds'][1]) - I['progress_mean']
    total = I['weights'][0] * rb + I['weights'][1] * sig
    return jnp.stack((z[..., 0], boost, rb, sig, total, pred, oldp), -1)


nllf = jax.jit(agent.world.one_move_nll)


def nll(state, obs, act):
    nm = (jnp.asarray(state['agent']['center']), jnp.asarray(state['agent']['scale']))
    f = state['agent']['states']['world'][0]
    return np.concatenate([np.asarray(nllf(f, nm, jnp.asarray(obs[i:i + 2048]), jnp.asarray(act[i:i + 2048]), jax.random.PRNGKey(7)))
                           for i in range(0, len(obs), 2048)])


B, O, Aa, src = d['before'], d['after'], d['action'], d['source']
lo = max(H, size - 3000)
# newest explorer moves in the replay: the last segment collected before this state's refit is already trained on, so
# take moves the CURRENT state has seen least: those after the previous boundary (trained once, by this refit)
idx = np.flatnonzero((src == 2) & (np.arange(size) >= lo))
idx = idx[[not any(i - H < r <= i for r in resets) for i in idx]]
if len(idx) == 0:
    print(f'state {names[-1]}: no explorer moves yet in {lo}-{size}'); sys.exit()
w = idx[:, None] + np.arange(-H, 1)
ob, pv, cm = B[w].astype(np.float32), Aa[w[:, :-1]].astype(np.float32), Aa[idx].astype(np.float32)
o2, a2 = np.concatenate((B[w], O[idx][:, None]), 1).astype(np.float32), Aa[w].astype(np.float32)
P = np.asarray(parts(jnp.asarray(ob), jnp.asarray(pv), jnp.asarray(cm)))
n_new, n_old = nll(st, o2, a2), nll(old, o2, a2)
drop = np.clip(n_old, -60, 60) - np.clip(n_new, -60, 60)
hand, grip, handle = O[idx, :3], O[idx, 3], O[idx, 4:7]
dhandle = np.linalg.norm(O[idx, 4:7] - B[idx, 4:7], axis=1)
near = np.linalg.norm(hand - handle, axis=1) < 0.05
moving_door = dhandle > 0.001
toggle = np.abs(O[idx, 3] - B[idx, 3]) > 0.5
zclamp = (np.abs(hand[:, 2] - 0.05) < 0.003) | (np.abs(hand[:, 2] - 0.2) < 0.003)
kinds = (('moving the door (handle moved > 1 mm)', moving_door), ('hand near handle (< 5 cm), door still', near & ~moving_door),
         ('gripper toggle', toggle & ~moving_door & ~near), ('hand at z clamp', zclamp & ~moving_door & ~near & ~toggle),
         ('other free motion', ~moving_door & ~near & ~toggle & ~zclamp))
w_ = np.asarray(I['weights'])
print(f'state {names[-1]} (size {size}); older model {old_c}; reward weights rarity {w_[0]:.2f} progress {w_[1]:.2f}; '
      f'explorer moves analysed {len(idx)} (moves {lo}-{size}), handle range so far {np.ptp(B[:size, 4:7], 0).round(3).tolist()} m')
print('kind | share | curiosity: rarity z, boost, progress term, TOTAL | model: NLL now (older), median drop')
for nm, m in kinds:
    if m.sum() == 0:
        print(f'  {nm}: 0%'); continue
    q = P[m]
    print(f'  {nm}: {m.mean():.0%} | z {q[:, 0].mean():+.2f}, x{q[:, 1].mean():.2f}, prog {q[:, 3].mean():+.2f}, TOTAL {q[:, 4].mean():+.3f} '
          f'| NLL {np.median(n_new[m]):.2f} ({np.median(n_old[m]):.2f}), drop {np.median(drop[m]):+.2f}')
top = np.argsort(-P[:, 4])[:len(idx) // 10]
print('top-10% curiosity moves by kind:', {nm.split(' (')[0]: f'{m[top].mean():.0%}' for nm, m in kinds})
if len(idx) > 50:
    print(f'progress check: rank corr (reward predicted error drop vs actual NLL drop) {spearmanr(P[:, 6] - P[:, 5], drop)[0]:+.2f}; '
          f'share of moves the model got better on {np.mean(drop > 0):.0%}')
dist = np.linalg.norm(hand - handle, axis=1)
tot = P[:, 4]; top = tot >= np.percentile(tot, 90)
pct = lambda x: ' '.join(f'{v:.3f}' for v in np.percentile(x, [10, 50, 90]))
print('hand x/y/z p10 p50 p90, all explorer moves:', '|', pct(hand[:, 0]), '|', pct(hand[:, 1]), '|', pct(hand[:, 2]))
print('hand x/y/z, top-10% reward moves:', '|', pct(hand[top, 0]), '|', pct(hand[top, 1]), '|', pct(hand[top, 2]))
print('handle position (median):', np.median(handle, 0).round(3))
print('hand-handle distance p10 p50 p90: all', pct(dist), '| top-10%', pct(dist[top]))
print('closest approach in these moves:', dist.min().round(3))
allh = O[:size, :3]; allhd = np.linalg.norm(allh - O[:size, 4:7], axis=1)
print('closest hand-handle distance ever in replay:', allhd.min().round(3), 'moves within 10 cm:', int((allhd < .1).sum()), 'of', size)
spd = np.linalg.norm(O[idx, :3] - B[idx, :3], axis=1)
print('hand speed per move p50: all', np.median(spd).round(4), 'top', np.median(spd[top]).round(4))
