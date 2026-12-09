# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rajesh Kavasseri
"""One-shot AMD Developer Cloud run: launch -> upload -> run -> fetch -> delete.

  python3 tools/amd_run.py go [--minutes 150] [--jobs "gpu matched-low matched-moderate"]
  python3 tools/amd_run.py status | delete | fetch

One MI300X (gpu-mi300x1-192gb-devcloud, atl1, ROCm 7.2 image) at a time. A
detached local watchdog deletes the machine at the deadline even if this
process dies. Only an allowlist of source folders is uploaded (no .env,
results, paper or docs); AMD_PAT is read from the environment or .env and
never printed. AMD_SSH_KEY_ID (the account's id for the public half of
~/.ssh/tcsar_amd) is read the same way. Results land in results/amd/<name>/.
"""
import argparse
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parent))
from amd_preflight import BASE, token  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "results/amd/session.json"
KEY = Path.home() / ".ssh/tcsar_amd"
SIZE, REGION, IMAGE = "gpu-mi300x1-192gb-devcloud", "atl1", 222743415  # public ROCm 7.2 image
MAX_PRICE = 1.99
UPLOAD = ("tccore", "tcfft", "tceig", "src", "tools")


def ssh_key_id():
    """The account's SSH key id, from the environment or this checkout's .env."""
    v = os.environ.get("AMD_SSH_KEY_ID", "")
    env = ROOT / ".env"
    if not v and env.exists():
        for line in env.read_text().splitlines():
            if line.startswith("AMD_SSH_KEY_ID="):
                v = line.split("=", 1)[1].strip().strip("'\"")
    if not v.isdigit():
        raise RuntimeError("AMD_SSH_KEY_ID is missing: set it in the environment or .env")
    return int(v)


def api(method, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, method=method, headers={
        "Authorization": "Bearer " + token(ROOT), "Accept": "application/json", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            c = r.read()
            return json.loads(c) if c else {}
    except urllib.error.HTTPError as e:
        try:
            detail = json.loads(e.read()).get("message", "")
        except (ValueError, AttributeError):
            detail = ""
        raise RuntimeError(f"AMD API HTTP {e.code}: {detail}") from None


def log(*a):
    print(datetime.now(timezone.utc).strftime("%H:%M:%SZ"), *a, flush=True)


def save(s):
    STATE.parent.mkdir(parents=True, exist_ok=True)
    t = STATE.with_suffix(".tmp")
    t.write_text(json.dumps(s, indent=2) + "\n")
    t.replace(STATE)


def load():
    return json.loads(STATE.read_text())


def status():
    s = load()
    try:
        d = api("GET", f"droplets/{s['id']}")["droplet"]
    except RuntimeError as e:
        if "HTTP 404" in str(e):
            s.setdefault("deleted_verified_utc", datetime.now(timezone.utc).isoformat())
            save(s)
            return {"id": s["id"], "status": "deleted"}
        raise
    ips = [x["ip_address"] for x in d.get("networks", {}).get("v4", []) if x.get("type") == "public"]
    return {"id": d["id"], "name": d["name"], "status": d["status"], "ip": ips[0] if ips else None,
            "seconds_remaining": max(0, round(s["deadline_epoch"] - time.time()))}


def delete():
    s = load()
    cur = status()
    if cur["status"] == "deleted":
        return cur
    if cur["name"] != s["name"]:
        raise RuntimeError("instance name differs from the saved launch; not deleting")
    api("DELETE", f"droplets/{s['id']}")
    return {"id": s["id"], "deletion_requested": True}


def watchdog():
    while True:
        try:
            s = load()
            cur = status()
            if cur["status"] == "deleted":
                log("watchdog: deleted", json.dumps(cur))
                return
            if time.time() >= s["deadline_epoch"]:
                log("watchdog: deadline reached", json.dumps(delete()))
        except Exception as e:
            log("watchdog:", type(e).__name__, e)
        time.sleep(20)


def ssh_args(ip, mux=True):
    return ["-i", str(KEY), "-o", f"UserKnownHostsFile={ROOT / 'results/amd/known_hosts'}",
            "-o", "StrictHostKeyChecking=accept-new", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
            "-o", "ServerAliveInterval=30"] + (
            # One multiplexed connection: the image rate-limits new SSH connections.
            ["-o", "ControlMaster=auto", "-o", "ControlPath=/tmp/tcsar-amd-%C", "-o", "ControlPersist=900"]
            if mux else ["-o", "ControlMaster=no", "-o", "ControlPath=none"])


def ssh(ip, cmd, check=True, capture=False, stdin=None):
    for attempt in range(6):  # rc 255 = connection error: back off and retry
        if stdin is not None:
            stdin.seek(0)
        r = subprocess.run(["ssh", *ssh_args(ip), f"root@{ip}", cmd], text=stdin is None,
                           capture_output=capture, stdin=stdin)
        if r.returncode != 255:
            break
        log(f"ssh connection error, retry {attempt + 1}")
        time.sleep(20 * (attempt + 1))
    if check and r.returncode:
        raise RuntimeError(f"remote command failed rc={r.returncode}: {cmd[:80]}")
    return r


def package():
    """Exactly the committed code (git archive of HEAD), so results map to a commit.
    Refuses if the uploaded folders have uncommitted changes."""
    dirty = "\n".join(l for l in subprocess.run(["git", "status", "--porcelain", "--", *UPLOAD], cwd=ROOT, text=True,
                                                capture_output=True, check=True).stdout.splitlines()
                      if not l.endswith(".md"))  # docs do not change what runs
    if dirty:
        raise RuntimeError("uncommitted changes in uploaded folders; commit first:\n" + dirty)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, capture_output=True,
                            check=True).stdout.strip()
    out = ROOT / "results/amd/tcsar-source.tar.gz"
    subprocess.run(["git", "archive", "--format=tar.gz", "-o", str(out), "HEAD", *UPLOAD], cwd=ROOT, check=True)
    log("source: git archive of", commit)
    return out, commit


def launch(minutes):
    if STATE.exists() and status()["status"] != "deleted":
        raise RuntimeError("an instance is already recorded; run 'status' or 'delete' first")
    if api("GET", "droplets?per_page=200")["droplets"]:
        raise RuntimeError("existing instances on the account; inspect before creating another")
    size = next(s for s in api("GET", "sizes?per_page=200")["sizes"] if s["slug"] == SIZE)
    if not size["available"] or REGION not in size["regions"] or float(size["price_hourly"]) > MAX_PRICE:
        raise RuntimeError("approved machine/region/price not currently advertised")
    name = "tcsar-" + datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    started = time.time()
    d = api("POST", "droplets", {"name": name, "region": REGION, "size": SIZE, "image": IMAGE,
                                 "ssh_keys": [ssh_key_id()], "backups": False, "ipv6": False,
                                 "monitoring": False, "tags": ["tcsar"]})["droplet"]
    save({"id": d["id"], "name": name, "started_epoch": started, "deadline_epoch": started + 60 * minutes,
          "price_hourly": size["price_hourly"], "minutes": minutes})
    with (ROOT / "results/amd/watchdog.log").open("a") as f:
        subprocess.Popen([sys.executable, "-u", __file__, "watchdog"], cwd=ROOT, stdout=f,
                         stderr=subprocess.STDOUT, start_new_session=True)
    log(f"launched {name} id={d['id']} ${size['price_hourly']}/h, deadline {minutes} min (watchdog running)")
    return name


def wait_ssh():
    # SSH answers before the image is ready ("Please wait while we get your droplet
    # ready..."), and commands are not run then: wait until one really runs.
    for _ in range(90):
        cur = status()
        if cur["status"] == "active" and cur["ip"]:
            # Fresh connection per probe: a multiplexed master opened during the
            # "please wait" phase stays stuck in it.
            # (ssh uses the first value of an option, so build the args without mux.)
            r = subprocess.run(["ssh", *ssh_args(cur["ip"], mux=False), f"root@{cur['ip']}",
                                "echo TCSAR_READY_$((6*7)); test -x /opt/rocm/bin/hipcc && echo TCSAR_ROCM"],
                               capture_output=True, text=True)
            if "TCSAR_READY_42" in r.stdout and "TCSAR_ROCM" in r.stdout:
                subprocess.run(["ssh", *ssh_args(cur["ip"]), "-O", "exit", f"root@{cur['ip']}"],
                               capture_output=True)  # drop any stale master
                # Open the shared connection detached, output discarded: a master
                # started implicitly by a captured command keeps its pipes open.
                subprocess.run(["ssh", *ssh_args(cur["ip"]), "-MNf", f"root@{cur['ip']}"],
                               stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return cur["ip"]
            if r.stdout.strip():
                log("not ready:", r.stdout.strip().splitlines()[-1][:100])
        time.sleep(20)
    raise RuntimeError("machine did not become ready")


# The image's shell prints text even for non-interactive commands, which breaks
# scp/sftp and raw stdout streams: upload through stdin (checksum verified) and
# download as base64 between markers.
def upload(ip, path, remote):
    import hashlib
    with open(path, "rb") as f:
        ssh(ip, f"cat > {remote}", capture=True, stdin=f)
    want = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    got = ssh(ip, f"sha256sum {remote}", capture=True).stdout
    if want not in got:
        raise RuntimeError("upload checksum mismatch")


def fetch(ip=None):
    import base64
    ip = ip or status()["ip"]
    s = load()
    dest = ROOT / "results/amd" / s["name"]
    dest.mkdir(parents=True, exist_ok=True)
    r = ssh(ip, "cd /root/tcsar && echo __TCSAR_BEGIN__ && tar czf - --exclude=stack.bin --exclude='refC_*.npy' "
                "results/amd | base64 -w0 && echo && echo __TCSAR_END__", check=False, capture=True)
    out = r.stdout
    if "__TCSAR_BEGIN__" not in out or "__TCSAR_END__" not in out:
        raise RuntimeError(f"fetch failed rc={r.returncode}: {r.stderr[-300:]}")
    blob = out.split("__TCSAR_BEGIN__", 1)[1].split("__TCSAR_END__", 1)[0].strip()
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(blob)), mode="r:gz") as tar:
        tar.extractall(dest, filter="data")
    log(f"fetched -> {dest}")
    return dest


def go(minutes, jobs, data=None):
    launch(minutes)
    run(jobs, data)


def run(jobs, data=None, keep=False):
    try:
        ip = wait_ssh()
        log("reachable", ip)
        # First boot may still be writing files when SSH first answers.
        ssh(ip, "cloud-init status --wait >/dev/null 2>&1 || true", check=False)
        src, commit = package()
        upload(ip, src, "/root/tcsar-source.tar.gz")
        # Snapshot repo on the machine; the env files then show "<commit> 0 uncommitted".
        ssh(ip, "mkdir -p /root/tcsar && cd /root/tcsar && tar xzf /root/tcsar-source.tar.gz && "
                f"echo {commit} > SOURCE_COMMIT && git init -q && git add -A >/dev/null && "
                f"git -c user.name=run -c user.email=run@local commit -qm 'tcsar {commit}'")
        if data:  # a data file only (e.g. the real SLC stack); never credentials
            ssh(ip, "mkdir -p /root/tcsar/data")
            upload(ip, data, "/root/tcsar/data/stack.bin")
            log("uploaded data", data)
        # One job at a time: refuse if one is running; clear earlier results (keeps .venv).
        busy = ssh(ip, "pgrep -f '[a]md_remote.sh' || true", capture=True).stdout
        if any(x.strip().isdigit() for x in busy.splitlines()):
            raise RuntimeError("a remote job is already running; not starting another")
        # setsid -f: fully detached, so this ssh returns at once.
        ssh(ip, "cd /root/tcsar && rm -rf results/amd && mkdir -p results/amd && "
                f"setsid -f bash tools/amd_remote.sh '{jobs}' > /root/remote.out 2>&1 < /dev/null")
        log("running:", jobs)
        last = ""
        while True:
            time.sleep(60)
            r = ssh(ip, "test -f /root/tcsar/results/amd/DONE && echo DONE; grep '^== ' /root/tcsar/results/amd/remote.log | tail -1",
                    check=False, capture=True)
            if r.returncode == 255:
                continue
            line = r.stdout.strip().splitlines()
            if line and line[-1] != last:
                last = line[-1]
                log(last)
            if "DONE" in r.stdout:
                break
            if status().get("seconds_remaining", 1) < 300:
                log("near deadline; fetching partial results")
                break
        fetch(ip)
    finally:
        if keep:  # leave it up for another 'run'; the watchdog still enforces the deadline
            log("keeping the machine;", json.dumps(status()))
            return
        log("delete:", json.dumps(delete()))
        for _ in range(30):
            if status()["status"] == "deleted":
                log("deletion verified")
                break
            time.sleep(10)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("go", "up", "run", "status", "delete", "fetch", "watchdog"))
    ap.add_argument("--minutes", type=int, default=150)
    ap.add_argument("--jobs", default="gpu matched-low matched-moderate")
    ap.add_argument("--keep", action="store_true", help="run: do not delete the machine afterwards")
    ap.add_argument("--data", help="raw complex64 stack [64][512][1024] for the 'real' job")
    a = ap.parse_args()
    if a.action == "go":
        go(a.minutes, a.jobs, a.data)
    elif a.action == "up":  # launch and wait; the watchdog still enforces the deadline
        launch(a.minutes)
        log("reachable", wait_ssh())
    elif a.action == "run":  # upload + run + fetch + delete on the recorded machine
        run(a.jobs, a.data, a.keep)
    elif a.action == "watchdog":
        watchdog()
    elif a.action == "fetch":
        fetch()
    else:
        print(json.dumps(status() if a.action == "status" else delete()), flush=True)
