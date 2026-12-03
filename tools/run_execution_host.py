#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Reproducible host integration sweep; never a GPU/memory-bandwidth claim."""
import argparse
import hashlib
import json
import pathlib
import platform
import subprocess
import time


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--executable',type=pathlib.Path,default=pathlib.Path('build/src/execution/sar_execution_host'))
    p.add_argument('--output',type=pathlib.Path,default=pathlib.Path('reports/execution-host'))
    a=p.parse_args()
    if a.output.exists():p.error('output exists; preserve it and choose a fresh directory')
    a.output.mkdir(parents=True)
    executable=a.executable.resolve()
    commands=[]
    def run(args,name):
        command=[str(executable),*map(str,args)];start=time.perf_counter()
        r=subprocess.run(command,text=True,capture_output=True)
        (a.output/(name+'.log')).write_text(r.stdout+r.stderr)
        commands.append({'arguments':list(map(str,args)),'returncode':r.returncode,'process_seconds':time.perf_counter()-start})
        if r.returncode:raise RuntimeError(f'{name} failed; see preserved log')
    run(['--generate',a.output/'input'],'generate')
    records=[]
    # 65 is the complete synthetic aperture; seven also exercises a final
    # partial batch. Two FFT sizes exercise different overlap-save boundaries.
    for fft in [256,1024]:
        for batch in [65,16,7,1]:
            name=f'fft{fft}_batch{batch}';folder=a.output/name
            run(['--input',a.output/'input','--output',folder,'--batch',batch,'--fft',fft,'--reference'],name)
            r=json.loads((folder/'metrics.json').read_text());r['case']=name;r['image_sha256']=sha(folder/'image.c64');records.append(r)
    root=pathlib.Path(__file__).resolve().parents[1]
    source_files=[root/'CMakeLists.txt',root/'tools/run_execution_host.py']
    source_files+=sorted((root/'src/execution').rglob('*.h'))+sorted((root/'src/execution').rglob('*.cpp'))
    for directory in ['tccore/include','tcfft/include','src/k3_fastconv/include','src/backprojection/include']:
        source_files+=sorted((root/directory).rglob('*.h'))
    base=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()
    result={'scope':'Synthetic raw-echo-to-complex-image integration; host emulation, not accelerator performance',
            'platform':platform.platform(),'python':platform.python_version(),'base_commit':base,'executable_sha256':sha(executable),
            'source_sha256':{str(f.relative_to(root)):sha(f) for f in source_files},
            'input_sha256':{f.name:sha(f) for f in sorted((a.output/'input').iterdir())},
            'records':records,'commands':commands,'all_reference_contracts_passed':True}
    (a.output/'summary.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print('All eight end-to-end host cases pass the independent reference contract.')
    for r in records:
        print(r['case'],'managed bytes',r['managed_buffer_bytes'],'complex L2',r['reference']['relative_l2'])


if __name__=='__main__':main()
