"""Run every model on the TRAINING events (tier A/A+, start before 2025). Hold-out events (2025-26) are never touched.

Resumable: a (event, task, model) already in 08_spread_model/pinn/metrics.jsonl is skipped. Events whose ERA5-Land hourly
forcing has not been downloaded yet are skipped and retried on the next pass; the runner sleeps 20 min between passes
and stops when everything is done (or after 72 h).
"""
import os, sys, json, time, subprocess
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

R = os.path.join(os.environ.get("WILDFIRE_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "08_spread_model")
HERE = os.path.dirname(os.path.abspath(__file__))
JOBS = [("recon", "pinn_rothermel", ["m3_pinn.py", "--task", "recon"]),                     # final design (scope freeze, s.13)
        ("recon", "dataonly", ["m3_pinn.py", "--task", "recon", "--no-physics"]),
        ("recon", "mtt_rothermel_SB", ["m4_mtt_baseline.py", "--task", "recon", "--physics", "rothermel"]),
        ("forecast", "mtt_rothermel_SB", ["m4_mtt_baseline.py", "--task", "forecast", "--physics", "rothermel"]),
        ("forecast", "dataonly", ["m3_pinn.py", "--task", "forecast", "--no-physics"])]
_only = os.environ.get("SPREAD_JOBS")                       # e.g. "recon:pinn_rothermel,forecast:mtt_rothermel_SB"
if _only: JOBS = [j for j in JOBS if f"{j[0]}:{j[1]}" in _only.split(",")]


def done():
    from spread_common import RUN_DIR
    f = os.path.join(RUN_DIR, "metrics.jsonl")
    if not os.path.exists(f): return set()
    m = pd.read_json(f, lines=True)
    return set(zip(m.event_id, m.task, m.model))


def forcing_ok(eid):
    sys.path.insert(0, HERE)
    from spread_common import Event
    try:
        Event(eid); return True
    except Exception as e:                 # missing or unreadable forcing: skip this pass, retry later
        print(f"  {eid}: forcing not ready ({type(e).__name__}: {str(e)[:120]})", flush=True)
        return False


ev = pd.read_csv(os.path.join(R, "events/events_spread.csv"))
train = ev[(ev.tier != "B") & (~ev.holdout)].sort_values(["tier", "n_det"], ascending=[True, False])   # A+ first
print(f"training events: {len(train)} (hold-out events excluded: {int(ev.holdout.sum())})", flush=True)
t_start = time.time(); failed = set()   # a job that fails once is reported, not retried (no silent drops: listed at the end)
while True:
    d = done(); pending = 0; ran = 0
    for e in train.itertuples():
        todo = [j for j in JOBS if (e.event_id, j[0], j[1]) not in d and (e.event_id, j[0], j[1]) not in failed]
        if not todo: continue
        pending += 1
        if not forcing_ok(e.event_id):
            continue
        for task, model, cmd in todo:
            t = time.time()
            r = subprocess.run([sys.executable, *cmd[:1], str(e.event_id), *cmd[1:]], cwd=HERE, capture_output=True, text=True)
            if r.returncode != 0: failed.add((e.event_id, task, model))
            status = "ok" if r.returncode == 0 else "FAILED: " + (r.stderr.strip().splitlines() or ["?"])[-1][:200]
            print(f"{e.event_id} {e.tier} {e.zone} {task:8s} {model:17s} {time.time() - t:5.0f} s {status}", flush=True)
            ran += 1
    if pending == 0:
        print("ALL TRAINING EVENTS DONE; failed jobs:", sorted(failed), flush=True); break
    if time.time() - t_start > 72 * 3600:
        print(f"STOP after 72 h; {pending} events still pending", flush=True); break
    if ran == 0:
        time.sleep(1200)
