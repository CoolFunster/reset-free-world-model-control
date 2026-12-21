# Where the code is

The code for this study lives in `arunmid/algo-asap`, branch `claude/tabletop-candidate`
(report commit 81df9a70; the live run's code is commit b79074be):

- `morefree_research/jax_morefree/src/morefree_jax/belief_world.py`: the belief-state world model
- `morefree_research/jax_morefree/src/morefree_jax/candidate_parts.py`: the agent's imagined rollouts
- `morefree_research/jax_morefree/reports/2026-12-14-tabletop-candidate/run.py`: the runner
- `morefree_research/jax_morefree/tests/test_belief_world.py`
- `configs/experiments/ablations/morefree_door_candidate_belief_nodeep_300k_seed0_20261221.json`: the live run's config

The same report and logs are in that branch under `morefree_research/jax_morefree/reports/2026-12-21-belief-world-door/`.
Paths inside the scripts are absolute paths on the machine that ran them.
