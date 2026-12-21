"""Belief-state world model (pilot, offline). A belief is a mixture of K diagonal Gaussians over the observation, in
normalized units (obs - center) / scale: log weights lw (K,), means m (K, D), log sds s (K, D). A real observation is the
confident belief: all K components at the observation, sd = floor (the flow's dequantization sd), equal weights.
The trunk (same axial transformer as the run's flow: one token per observation number and per action number) reads
the last H+1 beliefs and actions and outputs the next belief: means = (weighted mean of the current belief) + deltas.
Imagined steps feed the belief back (no sampling). Components are sorted by weight before being fed back.
Training: from H+1 real observations, roll k beliefs along the real actions and score each real next observation
(plus dequantization noise) under its belief (mixture NLL), averaged over the k steps."""
import jax
import jax.numpy as jnp
from flax import linen as nn

from morefree_jax.sawyer_forecast_transformer import AxialBlock

REMAT = True    # rematerialize each rollout step in the backward pass (less memory, more compute)
EARLY_FROM = 8  # loss at every position: score history positions 8..H-1 (9 to 16 steps of history) only


class BeliefModel(nn.Module):
    history: int
    observation_size: int
    action_size: int
    components: int = 4
    width: int = 80
    heads: int = 4
    blocks: int = 3
    floor: float = 0.0025
    bf16: bool = False      # trunk activations in bfloat16 (its weights are cast by `cast`); embeddings, head, belief
                            # arithmetic and loss stay float32

    def setup(self):
        D, A = self.observation_size, self.action_size
        self.embed = [nn.Dense(self.width) for _ in range(D + A)]
        self.positions = self.param("positions", nn.initializers.normal(.02), (self.history + 1, self.width))
        self.types = self.param("types", nn.initializers.normal(.02), (D + A, self.width))
        self.trunk = [AxialBlock(self.width, self.heads) for _ in range(self.blocks)]
        self.norm = nn.LayerNorm()
        self.h1 = nn.Dense(256)
        self.out = nn.Dense(self.components * (1 + 2 * D), kernel_init=nn.initializers.normal(.002))

    def __call__(self, lw, m, s, actions):
        """lw (B, H+1, K), m and s (B, H+1, K, D), actions (B, H+1, A): H past actions and the next one.
        Returns the next belief (lw (B, K), m (B, K, D), s (B, K, D))."""
        D, K = self.observation_size, self.components
        w = jax.nn.softmax(lw, -1)
        parts = [jnp.concatenate((m[..., i], s[..., i] - jnp.log(self.floor), w), -1) for i in range(D)]
        parts += [actions[..., i:i + 1] for i in range(self.action_size)]
        tokens = jnp.stack([e(p) for e, p in zip(self.embed, parts)], axis=2)
        tokens = tokens + self.positions[None, :, None, :] + self.types[None, None, :, :]
        if self.bf16:
            tokens = tokens.astype(jnp.bfloat16)
        for block in self.trunk:
            tokens = block(tokens)
        f = self.norm(tokens[:, -1].astype(jnp.float32)).reshape(len(tokens), -1)
        r = self.out(nn.gelu(self.h1(f))).reshape(len(f), K, 1 + 2 * D)
        ref = (w[:, -1, :, None] * m[:, -1]).sum(1)                          # (B, D) weighted mean now
        mean = ref[:, None] + r[..., 1:1 + D]
        sd = self.floor + jax.nn.softplus(r[..., 1 + D:] - 2.5)
        return jax.nn.log_softmax(r[..., 0], -1), mean, jnp.log(sd)


def confident(x, K, floor):
    """x (..., D) normalized observation -> belief (lw (..., K), m (..., K, D), s (..., K, D))."""
    m = jnp.repeat(x[..., None, :], K, -2)
    return jnp.full(x.shape[:-1] + (K,), -jnp.log(K)), m, jnp.full(m.shape, jnp.log(floor))


def sort_belief(lw, m, s):
    order = jnp.argsort(-lw, -1)
    return (jnp.take_along_axis(lw, order, -1), jnp.take_along_axis(m, order[..., None], -2),
            jnp.take_along_axis(s, order[..., None], -2))


def log_prob(lw, m, s, y):
    """Mixture log density of y (B, D) under belief (B, K), (B, K, D)."""
    z = (y[:, None] - m) * jnp.exp(-s)
    comp = (-.5 * z ** 2 - s - .5 * jnp.log(2 * jnp.pi)).sum(-1)
    return jax.scipy.special.logsumexp(lw + comp, -1)


def cast(model, params):
    """Mixed precision: float32 master weights; the trunk's weights are cast to bfloat16 for the forward pass."""
    if not model.bf16:
        return params
    return {k: (jax.tree_util.tree_map(lambda x: x.astype(jnp.bfloat16), v) if k.startswith('trunk') else v)
            for k, v in params.items()}


def rollout(model, params, obs0, past, future):
    """obs0 (B, H+1, D) normalized real history; past (B, H, A) its actions; future (B, k, A) the next k actions.
    Returns the k predicted beliefs, each (k, B, ...)."""
    K, floor = model.components, model.floor
    params = cast(model, params)
    window = confident(obs0, K, floor)

    def step(carry, a):
        (lw, m, s), acts = carry
        cmd = jnp.concatenate((acts, a[:, None]), 1)
        nxt = sort_belief(*model.apply({"params": params}, lw, m, s, cmd))
        carry = (tuple(jnp.concatenate((x[:, 1:], y[:, None]), 1) for x, y in zip((lw, m, s), nxt)),
                 jnp.concatenate((acts[:, 1:], a[:, None]), 1))
        return carry, nxt

    _, out = jax.lax.scan(jax.checkpoint(step) if REMAT else step, (window, past), future.swapaxes(0, 1))
    return out


def rope(x, t):
    """Rotary position on x (..., T, heads, dh) at absolute times t (T,): attention scores depend on time differences."""
    half = x.shape[-1] // 2
    freq = 1.0 / (10000. ** (jnp.arange(half, dtype=jnp.float32) / half))
    ang = t.astype(jnp.float32)[:, None] * freq[None]
    cos, sin = jnp.cos(ang)[:, None, :].astype(x.dtype), jnp.sin(ang)[:, None, :].astype(x.dtype)
    x1, x2 = x[..., :half], x[..., half:]
    return jnp.concatenate((x1 * cos - x2 * sin, x1 * sin + x2 * cos), -1)


class CachedBlock(nn.Module):
    """AxialBlock's layout (within-step attention, causal attention across time per token, feed-forward), with rotary
    instead of slot positions, so a step's keys/values never change once computed and can be cached."""
    width: int
    heads: int

    def setup(self):
        self.ln1, self.ln2, self.ln3 = nn.LayerNorm(), nn.LayerNorm(), nn.LayerNorm()
        self.inner = nn.MultiHeadDotProductAttention(self.heads)
        self.qkv = nn.Dense(3 * self.width)
        self.o = nn.Dense(self.width)
        self.f1, self.f2 = nn.Dense(2 * self.width), nn.Dense(self.width)

    def _mix(self, x):
        B, T, G, W = x.shape
        return x + self.inner(self.ln1(x).reshape(B * T, G, W)).reshape(x.shape)

    def _qkv(self, x, t):
        B, T, G, W = x.shape
        h = self.heads
        q, k, v = jnp.split(self.qkv(self.ln2(x)), 3, -1)
        q, k, v = (y.reshape(B, T, G, h, W // h).transpose(0, 2, 1, 3, 4) for y in (q, k, v))   # (B, G, T, h, dh)
        return rope(q, t), rope(k, t), v

    def _attend(self, x, q, k, v, mask):
        B, T, G, W = x.shape
        a = jnp.einsum('bgqhd,bgkhd->bghqk', q, k) / jnp.sqrt(q.shape[-1]).astype(q.dtype)
        if mask is not None:
            a = jnp.where(mask, a, jnp.finfo(a.dtype).min)
        a = jax.nn.softmax(a.astype(jnp.float32), -1).astype(v.dtype)
        out = jnp.einsum('bghqk,bgkhd->bgqhd', a, v).transpose(0, 2, 1, 3, 4).reshape(B, T, G, W)
        x = x + self.o(out)
        return x + self.f2(nn.gelu(self.f1(self.ln3(x))))

    def full(self, x, t, window=None):
        """x (B, T, G, W) at times t (T,): causal over time (optionally only the last `window` steps).
        Returns x and this block's (k, v) for every step."""
        x = self._mix(x)
        q, k, v = self._qkv(x, t)
        T = x.shape[1]
        mask = jnp.tril(jnp.ones((T, T), bool))
        if window is not None:
            mask = mask & ~jnp.tril(jnp.ones((T, T), bool), -window)
        return self._attend(x, q, k, v, mask), (k, v)

    def step(self, x, cache, t):
        """x (B, 1, G, W): one new step at time t; cache (k, v) of the previous C steps (B, G, C, h, dh).
        Attends to the cache and itself; returns x and the cache shifted to the last C steps."""
        x = self._mix(x)
        q, k, v = self._qkv(x, jnp.reshape(t, (1,)))
        K, V = jnp.concatenate((cache[0], k), 2), jnp.concatenate((cache[1], v), 2)
        return self._attend(x, q, K, V, None), (K[:, :, 1:], V[:, :, 1:])


class CachedBeliefModel(nn.Module):
    """BeliefModel with a cached causal trunk: the real history (H+1 steps) is computed once; each rollout step then
    computes only the new step and attends to the last H cached steps (a sliding window of H+1, as before)."""
    history: int
    observation_size: int
    action_size: int
    components: int = 4
    width: int = 80
    heads: int = 4
    blocks: int = 3
    floor: float = 0.0025
    bf16: bool = False

    def setup(self):
        D, A = self.observation_size, self.action_size
        self.embed = [nn.Dense(self.width) for _ in range(D + A)]
        self.types = self.param("types", nn.initializers.normal(.02), (D + A, self.width))
        self.trunk = [CachedBlock(self.width, self.heads) for _ in range(self.blocks)]
        self.norm = nn.LayerNorm()
        self.h1 = nn.Dense(256)
        self.out = nn.Dense(self.components * (1 + 2 * D), kernel_init=nn.initializers.normal(.002))

    def _tokens(self, lw, m, s, actions):
        D = self.observation_size
        w = jax.nn.softmax(lw, -1)
        parts = [jnp.concatenate((m[..., i], s[..., i] - jnp.log(self.floor), w), -1) for i in range(D)]
        parts += [actions[..., i:i + 1] for i in range(self.action_size)]
        x = jnp.stack([e(p) for e, p in zip(self.embed, parts)], axis=2) + self.types[None, None]
        return x.astype(jnp.bfloat16) if self.bf16 else x

    def _head(self, x, lw, m):
        D, K = self.observation_size, self.components
        f = self.norm(x[:, -1].astype(jnp.float32)).reshape(len(x), -1)
        r = self.out(nn.gelu(self.h1(f))).reshape(len(f), K, 1 + 2 * D)
        ref = (jax.nn.softmax(lw, -1)[..., None] * m).sum(1)
        sd = self.floor + jax.nn.softplus(r[..., 1 + D:] - 2.5)
        return jax.nn.log_softmax(r[..., 0], -1), ref[:, None] + r[..., 1:1 + D], jnp.log(sd)

    def prefix(self, lw, m, s, actions, all_positions=False):
        """The real window (B, H+1, ...) with H past actions and the next one. Returns the next belief and caches.
        all_positions: also return the one-step prediction made at every earlier position (causal, so position i
        sees steps 0..i), each (B, H, ...), predicting steps 1..H."""
        x = self._tokens(lw, m, s, actions)
        t = jnp.arange(x.shape[1])
        caches = []
        for block in self.trunk:
            x, (k, v) = block.full(x, t)
            caches.append((k[:, :, 1:], v[:, :, 1:]))
        nxt = self._head(x, lw[:, -1], m[:, -1])
        if not all_positions:
            return nxt, caches
        B, T = x.shape[:2]
        flat = lambda y: y[:, :-1].reshape((B * (T - 1),) + y.shape[2:])
        early = self._head(flat(x)[:, None], flat(lw), flat(m))          # _head reads the last step of (B', 1, G, W)
        early = tuple(y.reshape((B, T - 1) + y.shape[1:]) for y in early)
        return nxt, caches, early

    def step(self, lw, m, s, action, caches, t):
        """One new step: belief (B, K), (B, K, D) and its action (B, A) at time t."""
        x = self._tokens(lw[:, None], m[:, None], s[:, None], action[:, None])
        new = []
        for block, c in zip(self.trunk, caches):
            x, c = block.step(x, c, t)
            new.append(c)
        return self._head(x, lw, m), new

    def __call__(self, lw, m, s, actions):
        return self.prefix(lw, m, s, actions)[0]


def rollout_cached(model, params, obs0, past, future, all_positions=False):
    """As `rollout`, with the cached trunk: same inputs and outputs. all_positions: also return the one-step
    predictions at the history positions (each (B, H, ...), predicting obs0[:, 1:])."""
    params = cast(model, params)
    lw, m, s = confident(obs0, model.components, model.floor)
    cmd = jnp.concatenate((past, future[:, :1]), 1)
    res = model.apply({"params": params}, lw, m, s, cmd, all_positions, method=CachedBeliefModel.prefix)
    first, caches = res[0], res[1]
    if all_positions:
        early = res[2]
        return _scan_rest(model, params, first, caches, future, obs0.shape[1] - 1), early
    return _scan_rest(model, params, first, caches, future, obs0.shape[1] - 1)


def _scan_rest(model, params, first, caches, future, H):
    first = sort_belief(*first)

    def step(carry, inp):
        belief, caches = carry
        a, t = inp
        nxt, caches = model.apply({"params": params}, *belief, a, caches, t, method=CachedBeliefModel.step)
        nxt = sort_belief(*nxt)
        return (nxt, caches), nxt

    k = future.shape[1]
    if k == 1:
        return tuple(x[None] for x in first)
    _, rest = jax.lax.scan(jax.checkpoint(step) if REMAT else step, (first, caches),
                           (future[:, 1:].swapaxes(0, 1), H + 1 + jnp.arange(k - 1)))
    return tuple(jnp.concatenate((f[None], r), 0) for f, r in zip(first, rest))


def any_rollout(model, params, obs0, past, future):
    return (rollout_cached if isinstance(model, CachedBeliefModel) else rollout)(model, params, obs0, past, future)


def loss(model, params, norm, observed, actions, H, key, all_positions=False):
    """observed (B, H+1+k, D) raw; actions (B, H+k, A). Mean over k steps and batch of the mixture NLL of the real
    next observations (+ dequantization noise, as the flow's one-move NLL), plus per-step NLL (k,) and per-window (B,).
    all_positions (cached trunk only): add the mean one-step NLL of the H teacher-forced history positions (weight 1);
    the returned per-step / per-window values stay the rollout's only."""
    center, scale = norm
    x = (observed - center) / scale
    k1, k2 = jax.random.split(key)
    if all_positions:
        (lw, m, s), early = rollout_cached(model, params, x[:, :H + 1], actions[:, :H], actions[:, H:], True)
    else:
        lw, m, s = any_rollout(model, params, x[:, :H + 1], actions[:, :H], actions[:, H:])
    y = x[:, H + 1:].swapaxes(0, 1)
    y = y + model.floor * jax.random.normal(k1, y.shape)
    nll = -jax.vmap(log_prob)(lw, m, s, y)                                    # (k, B)
    total = nll.mean()
    if all_positions:
        ye = x[:, 1:H + 1].swapaxes(0, 1)
        ye = ye + model.floor * jax.random.normal(k2, ye.shape)
        early_nll = -jax.vmap(log_prob)(*(e.swapaxes(0, 1) for e in early), ye)   # (H, B)
        total = total + early_nll[EARLY_FROM:].mean()      # only positions with >= EARLY_FROM+1 steps of history
    return total, (nll.mean(1), nll.mean(0))
