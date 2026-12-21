Raw text logs copied from the run archives (snapshot taken 2026-12-21 ~08:55 UTC; the no-deep run was live at about 75k moves).
Per archive: events.jsonl (every event: refits with timing, belief_stage_check validation NLL, collection cycles, evaluations),
attempts.jsonl (every Go trip: start/target replay index, candidates, probability, arrived), registered_config.json,
fit_<cutoff>.json (each refit's info: timing per part, world-model kind/updates/validation NLL, reward stats),
evaluation_*.json, states/<state>.json (saved-state summaries). Replays, saved states and model weights are not included (GBs).
The no-deep archive was continued from door-candidate-belief-300k-seed0 at its 30k state: its events.jsonl before
session_001 and fit_33000 history are copied from that archive (fit_33000.json here is the new warm refit if it was rewritten).
offline_eval/: the offline belief-WM evaluation logs (belief_eval_*.log).
