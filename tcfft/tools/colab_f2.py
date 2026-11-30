# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rajesh Kavasseri
"""F2 run on a Colab GPU: build + device test (all precisions the GPU supports)
and the cuFFT throughput benchmark. Expects /content/tcfft-src.zip containing
tcsar/tccore and tcsar/tcfft (git archive of the repo)."""
import re
import subprocess
import zipfile

zipfile.ZipFile("/content/tcfft-src.zip").extractall("/content/tcfft-src")
r = "/content/tcfft-src/tcsar"
cc = subprocess.run(["nvidia-smi", "--query-gpu=name,compute_cap,driver_version", "--format=csv,noheader"],
                    capture_output=True, text=True).stdout.strip()
print("gpu:", cc)
major = int(cc.split(",")[1].strip().split(".")[0])
inc = [f"-I{r}/tcfft/include", f"-I{r}/tccore/include", f"-I{r}/tcfft/tests"]
flags = ["nvcc", "-std=c++17", "-O3", "-arch=native", "-Xptxas=-v"] + (["-DTCFFT_TEST_BF16"] if major >= 8 else [])


def build(src, out, extra=()):
    p = subprocess.run(flags + inc + [src, "-o", out, *extra], capture_output=True, text=True)
    regs = [int(x) for x in re.findall(r"Used (\d+) registers", p.stderr)]
    spills = [l.strip() for l in p.stderr.splitlines() if "spill" in l and not re.search(r"0 bytes spill stores, 0 bytes spill loads", l)]
    print(f"build {out}: rc={p.returncode} kernels={len(regs)} max_regs={max(regs) if regs else '-'} spill_lines={len(spills)}")
    for l in spills[:8]:
        print("  ", l)
    if p.returncode:
        print(p.stderr[-6000:])
        raise SystemExit(1)


build(f"{r}/tcfft/tests/device_test.cu", "/content/device_test")
t = subprocess.run(["/content/device_test"], capture_output=True, text=True)
open("/content/device_test.txt", "w").write(t.stdout)
print(t.stdout)
print("device_test rc", t.returncode)
build(f"{r}/tcfft/bench/bench_cufft.cu", "/content/bench", ["-lcufft"])
b = subprocess.run(["/content/bench"], capture_output=True, text=True)
open("/content/bench.jsonl", "w").write(b.stdout)
print(b.stdout, b.stderr[-2000:])
print("bench rc", b.returncode)
# Compile-only check of the BF16/sm_90 paths when the GPU is older.
if major < 8:
    for arch in ("sm_80", "sm_90"):
        p = subprocess.run(["nvcc", "-std=c++17", "-O3", f"-arch={arch}", "-DTCFFT_TEST_BF16", *inc, "-c",
                            f"{r}/tcfft/tests/device_test.cu", "-o", f"/content/dt_{arch}.o"], capture_output=True, text=True)
        print(f"compile-only {arch} (incl. BF16x3/BF16): rc={p.returncode}", p.stderr[-3000:] if p.returncode else "")
