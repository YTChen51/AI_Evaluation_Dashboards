"""
Spread Dashboard_llm_evaluation.py jobs over several llama.cpp-style OpenAI-compatible servers.

llama.cpp shares one KV cache (context) across a server's slots, so the limit is tokens in flight, not requests:
a dashboard's group of jobs starts on a server only when its prompt size plus an output reserve fits in that
server's free token budget. Each dashboard's jobs run back to back on its home server, so the server's prompt
cache is reused after the first job. Existing outputs are skipped by the evaluation script, so the runner can be
restarted safely.

Usage:
    python run_parallel_local.py jobs.json
jobs.json:
    {"servers": [{"base_url": "http://host:port/v1", "key_file": "/path/key", "model": "<served id>",
                  "budget": 500000, "workers": 3}],
     "home": {"dashboard_1_Foodsystem": 0, ...},          # server index per dashboard
     "conditions": [{"label": "...", "runs": [1], "args": [...], "server": "home" | "other"}],
     "common_args": ["--strict-ids", "--max-tokens", "32768"], "output_reserve": 20000}
"""
import json
import os
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
# prompt tokens per dashboard as counted by llama.cpp for Qwen4-35B-A3B (image tokens included)
PROMPT_TOKENS = {"dashboard_1_Foodsystem": 173970, "dashboard_2_Fortification": 327161,
                 "dashboard_3_FAO_consumption": 115289, "dashboard_4_state_malnutrition": 189518,
                 "dashboard_5_hungermap": 370419, "dashboard_6_landscape": 102213,
                 "dashboard_7_target_tracking": 211161}


def main():
    spec = json.load(open(sys.argv[1]))
    servers = spec["servers"]
    reserve = spec.get("output_reserve", 20000)
    log_dir = spec.get("log_dir", os.path.join(HERE, "..", "results", "2_model_evaluations", "_run_logs"))
    os.makedirs(log_dir, exist_ok=True)

    # one group per (dashboard, target server): jobs run in order on that server
    groups = {}
    for d, home in spec["home"].items():
        for c in spec["conditions"]:
            si = home if c.get("server", "home") == "home" else (home + 1) % len(servers)
            groups.setdefault((d, si), []).extend((c, run) for run in c["runs"])
    pending = {si: sorted([(PROMPT_TOKENS[d] + reserve, d, jobs) for (d, s), jobs in groups.items() if s == si],
                          key=lambda g: -g[0]) for si in range(len(servers))}
    free = {si: s["budget"] for si, s in enumerate(servers)}
    cv = threading.Condition()
    results = []

    def run_job(si, c, run, d):
        srv = servers[si]
        env = dict(os.environ, LOCAL_API_KEY=open(srv["key_file"]).read().strip())
        cmd = [sys.executable, os.path.join(HERE, "Dashboard_llm_evaluation.py"), "--profile", "local",
               "--model", srv["model"], "--base-url", srv["base_url"], "--label", c["label"],
               "--start-run", str(run), "--runs", "1", "--dashboards", d] + spec.get("common_args", []) + c["args"]
        log = os.path.join(log_dir, f"{c['label']}_run{run}_{d}.log")
        t0 = time.time()
        with open(log, "w") as fh:
            rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env)
        lines = open(log).read().strip().splitlines()
        ok = any("mean " in l for l in lines) or any("exists, skipping" in l for l in lines)
        with cv:
            results.append(ok)
            print(f"[{time.strftime('%H:%M:%S')}] server {si} {c['label']} run {run} {d}: "
                  f"{'OK' if ok else 'FAILED'} rc={rc} {time.time() - t0:.0f}s | {(lines or [''])[-1][:150]}", flush=True)

    def worker(si):
        while True:
            with cv:
                while True:
                    if not pending[si]:
                        return
                    fit = [g for g in pending[si] if g[0] <= free[si]]
                    if fit:
                        need, d, jobs = fit[0]
                        pending[si].remove(fit[0])
                        free[si] -= need
                        break
                    cv.wait()
            try:
                for c, run in jobs:
                    run_job(si, c, run, d)
            finally:
                with cv:
                    free[si] += need
                    cv.notify_all()

    threads = [threading.Thread(target=worker, args=(si,)) for si, s in enumerate(servers) for _ in range(s["workers"])]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print(f"finished {len(results)} jobs, {results.count(False)} failed")


if __name__ == "__main__":
    main()
