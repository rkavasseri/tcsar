# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rajesh Kavasseri
"""Fetch a real stack for tceig/bench/bench_real.cu: download N OPERA CSLC-S1
bursts (8 in parallel), crop VV to a fixed window, save one .npy per date, and
delete each full file. Earthdata auth via ~/.netrc. Then concatenate the crops
(sorted by date) into a raw complex64 [date][row][col] file.
  python3 fetch_cslc_stack.py <work_dir>"""
import concurrent.futures as cf, json, os, subprocess, sys
import asf_search as asf, h5py, numpy as np

BURST, N = "T071_151230_IW2", 64
R0, R1, C0, C1 = 1474, 1986, 3218, 4242          # 512 x 1024, Long Beach / Wilmington
HERE = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else ".")
DL, OUT, COOK = os.path.join(HERE, "dl"), os.path.join(HERE, "crop"), os.path.join(HERE, "cookies")

r = asf.search(dataset=asf.DATASET.OPERA_S1, processingLevel="CSLC", operaBurstID=BURST,
               start="2024-01-01", end="2025-12-31", maxResults=400)
by_date = {}
for p in r:
    pr = p.properties
    if "_VV_" not in pr["fileID"]:
        continue
    d = pr["startTime"][:10]
    if d not in by_date or pr["fileID"] > by_date[d]["fileID"]:   # newest production
        by_date[d] = {"fileID": pr["fileID"], "url": pr["url"]}
dates = sorted(by_date)[-N:]
print(len(by_date), "dates available; using", len(dates), dates[0], "->", dates[-1], flush=True)
json.dump({d: by_date[d] for d in dates}, open(os.path.join(HERE, "stack_manifest.json"), "w"), indent=1)

def one(d):
    out = os.path.join(OUT, d + ".npy")
    if os.path.exists(out):
        return d, "cached"
    h5 = os.path.join(DL, d + ".h5")
    for attempt in range(3):
        rc = subprocess.run(["curl", "-s", "-n", "-L", "-c", COOK, "-b", COOK, "--max-time", "1200",
                             "-o", h5, by_date[d]["url"]]).returncode
        try:
            with h5py.File(h5, "r") as f:
                vv = f["data/VV"][R0:R1, C0:C1]
                xy = (float(f["data/x_coordinates"][C0]), float(f["data/y_coordinates"][R0]))
            np.save(out, vv.astype(np.complex64))
            os.remove(h5)
            return d, f"ok xy={xy}"
        except Exception as e:
            err = f"rc={rc} {type(e).__name__}"
    if os.path.exists(h5):
        os.remove(h5)
    return d, "FAILED " + err

os.makedirs(DL, exist_ok=True)
os.makedirs(OUT, exist_ok=True)
with cf.ThreadPoolExecutor(8) as ex:
    for d, st in ex.map(one, dates):
        print(d, st, flush=True)
