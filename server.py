"""
Backend for the Bot Ensemble dashboard.
Folder must contain: server.py, index.html, voting_ensemble_bots.py and the 8 bot files.

    pip install fastapi uvicorn   (plus the bots' own requirements)
    python server.py              ->  open http://127.0.0.1:8000
"""
import contextlib
import json
import os
import re
import threading
import uuid
from typing import List

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

import voting_ensemble_bots as ens

HERE = os.path.dirname(os.path.abspath(__file__))
BOTS = {"lstm", "pairs", "momentum", "volmom", "flow", "rf", "xgb", "transformer"}
TICKER = re.compile(r"^[A-Z0-9.\-]{1,10}$")
JOBS: dict = {}
LOCK = threading.Lock()          # bots redirect stdout, so run one job at a time

app = FastAPI(title="Bot Ensemble")


class RunRequest(BaseModel):
    targets: List[str] = ["AAPL"]      # stocks the user wants predicted (1 to 10)
    context: List[str] = ["MSFT", "GOOGL", "SPY"]
    start: str = "2015-01-01"
    synthetic: bool = False
    skip: List[str] = []
    consensus: float = 0.25


class LogWriter:
    def __init__(self, job):
        self.job = job

    def write(self, s):
        if s.strip():
            self.job["log"].append(s.rstrip())
        return len(s)

    def flush(self):
        pass


def uniq(xs):
    return list(dict.fromkeys(xs))


def work(jid: str, r: RunRequest):
    job = JOBS[jid]
    with LOCK:
        job["status"] = "running"
        for i, t in enumerate(r.targets, 1):
            job["log"].append(f"--- {t} ({i}/{len(r.targets)}) ---")
            # context = the user's extras + the other chosen stocks + a market proxy
            ctx = [c for c in uniq(r.context + [x for x in r.targets if x != t]) if c != t]
            if not ctx:
                ctx = ["QQQ" if t == "SPY" else "SPY"]
            out = os.path.join(HERE, "runs", jid, t)
            argv = ["--target", t, "--start", r.start, "--consensus", str(r.consensus),
                    "--out-dir", out, "--context", *ctx]
            if r.synthetic:
                argv.append("--synthetic")
            if r.skip:
                argv += ["--skip", *r.skip]
            try:
                with contextlib.redirect_stdout(LogWriter(job)):
                    ens.main(argv)
                path = os.path.join(out, "ensemble_latest.json")
                if not os.path.exists(path):
                    raise RuntimeError("No bot produced a vote. Check the log and installed packages.")
                with open(path) as f:
                    job["results"][t] = json.load(f)
            except Exception as e:
                job["results"][t] = {"error": f"{type(e).__name__}: {e}"}
        job["status"] = "done"


@app.post("/api/run")
def run(r: RunRequest):
    r.targets = uniq([t.strip().upper() for t in r.targets if t.strip()])
    r.context = uniq([c.strip().upper() for c in r.context if c.strip()])
    if not r.targets or len(r.targets) > 10:
        raise HTTPException(400, "Choose between 1 and 10 stocks")
    if not all(TICKER.match(t) for t in r.targets + r.context):
        raise HTTPException(400, "Invalid ticker symbol")
    if not set(r.skip) <= BOTS or len(r.skip) >= len(BOTS):
        raise HTTPException(400, "Invalid bot selection")
    jid = uuid.uuid4().hex[:10]
    JOBS[jid] = {"status": "queued", "log": [], "results": {}}
    threading.Thread(target=work, args=(jid, r), daemon=True).start()
    return {"job_id": jid}


@app.get("/api/job/{jid}")
def job(jid: str):
    if jid not in JOBS:
        raise HTTPException(404, "Unknown job")
    return JOBS[jid]


@app.get("/")
def index():
    return FileResponse(os.path.join(HERE, "index.html"))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
