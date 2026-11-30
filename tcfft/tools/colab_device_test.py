# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rajesh Kavasseri
"""Build and run the tcfft device test on a Colab GPU runtime.

From the tensar repo root:
    (cd .. && zip -qr /tmp/tcfft-src.zip tensar/tccore tensar/tcfft)   # or tccore/ tcfft/ from the new repo
    colab --auth=oauth2 new -s tcfft --gpu T4
    colab --auth=oauth2 upload -s tcfft /tmp/tcfft-src.zip /content/tcfft-src.zip
    colab --auth=oauth2 exec -s tcfft -f tcfft/tools/colab_device_test.py
    colab --auth=oauth2 stop -s tcfft
"""
import glob
import os
import subprocess
import zipfile

zipfile.ZipFile("/content/tcfft-src.zip").extractall("/content/tcfft-src")
root = os.path.dirname(glob.glob("/content/tcfft-src/**/tcfft/CMakeLists.txt", recursive=True)[0])
core = os.path.join(os.path.dirname(root), "tccore", "include")
subprocess.run(["nvidia-smi", "--query-gpu=name,compute_cap,driver_version", "--format=csv"], check=False)
subprocess.run(["nvcc", "--version"], check=False)
exe = "/content/tcfft_device_test"
subprocess.run(
    ["nvcc", "-std=c++17", "-O3", "-arch=native", "-lineinfo", "-Xptxas=-v",
     f"-I{root}/include", f"-I{core}", f"-I{root}/tests", f"{root}/tests/device_test.cu", "-o", exe],
    check=True,
)
result = subprocess.run([exe], check=False)
print("exit status", result.returncode)
