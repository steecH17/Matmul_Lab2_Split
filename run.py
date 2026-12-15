import argparse
import contextlib
import csv
import hashlib
import io
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('mode', choices=['cpu', 'gpu'])
parser.add_argument('--physical', type=int, default=None)
parser.add_argument('--smoke', action='store_true')
parser.add_argument('--sizes', type=int, nargs='+')
parser.add_argument('--resume', action='store_true')
a = parser.parse_args()
root = Path(__file__).resolve().parent
folder = root / (a.mode + ('_smoke' if a.smoke else '_results'))
folder.mkdir(exist_ok=True)
os.chdir(folder)

sizes = [64,128,256,512,1024,2048,4096,8192]
scaling_sizes = [128,512,2048]
if a.smoke:
    sizes, scaling_sizes = [37,64], [64]
if a.sizes:
    if len(set(a.sizes)) != len(a.sizes) or not set(a.sizes) <= set(sizes):
        parser.error('--sizes must be distinct sizes from the selected experiment')
    sizes = a.sizes


def run(cmd):
    return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT).strip()

def optional(cmd):
    try:
        return run(cmd)
    except (OSError, subprocess.CalledProcessError):
        return 'unavailable'

allowed = sorted(os.sched_getaffinity(0))
pairs = set()
for i in allowed:
    top = Path(f'/sys/devices/system/cpu/cpu{i}/topology')
    pairs.add(((top/'physical_package_id').read_text().strip(), (top/'core_id').read_text().strip()))
visible = len(pairs)
physical = a.physical if a.physical is not None else visible
if physical < 1 or physical > visible:
    raise SystemExit('Requested physical cores not visible; inspect lscpu.')
if a.mode == 'cpu' and physical < 4 and not a.smoke:
    raise SystemExit('At least 4 physical cores required.')


for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[key] = str(min(4,physical) if a.mode=='cpu' else 1)
import numpy as np

cpu = next((line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')), platform.processor())
flags = ['-std=c++17','-O3','-march=native','-fopenmp','-ffp-contract=fast','-fopt-info-vec-optimized=vectorization.txt']
commands = [['g++',*flags,str(root/'cpu.cpp'),'-o','matmul']]
gpu, nvcc, session = 'not used', 'not used', None
if a.mode == 'gpu':
    arch = run(['nvidia-smi','--query-gpu=compute_cap','--format=csv,noheader']).splitlines()[0].strip().replace('.','')
    if not arch.isdigit():
        raise RuntimeError('Cannot identify CUDA architecture')
    gpu = run(['nvidia-smi','--query-gpu=name,uuid,driver_version,memory.total','--format=csv,noheader'])
    nvcc = run(['nvcc','--version'])
    session = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    commands = [['g++',*flags,'-DWITH_CUDA','-c',str(root/'cpu.cpp'),'-o','cpu.o'],
                ['nvcc','-std=c++17','-O3',f'-arch=sm_{arch}','--fmad=true','-Xptxas=-v','-c',str(root/'gpu.cu'),'-o','gpu.o'],
                ['nvcc','cpu.o','gpu.o','-Xcompiler=-fopenmp','-o','matmul']]
env = os.environ.copy()
for key in list(env):
    if key.startswith('OMP_') or key=='GOMP_CPU_AFFINITY':
        env.pop(key)
env.update(OMP_DYNAMIC='FALSE', OMP_WAIT_POLICY='PASSIVE', OMP_NUM_THREADS='4' if a.mode=='cpu' else '1')
if a.mode=='cpu':
    env.update(OMP_PLACES='cores',OMP_PROC_BIND='close')
config = io.StringIO()
with contextlib.redirect_stdout(config):
    np.show_config()
meta = dict(mode=a.mode, smoke=a.smoke, cpu=cpu, gpu=gpu, physical=physical,
            visible_physical=visible, logical=len(allowed), gcc=run(['g++','--version']).splitlines()[0], nvcc=nvcc,
            openmp=run(['bash','-c','echo | g++ -fopenmp -dM -E -x c++ - | grep _OPENMP']),
            libgomp=run(['g++','-print-file-name=libgomp.so']), libstdcpp=run(['g++','-print-file-name=libstdc++.so']),
            library_packages=optional(['dpkg-query','-W','libgomp1','libstdc++6']), glibc=platform.libc_ver(),
            python=sys.version.split()[0], numpy=np.__version__, numpy_config=config.getvalue(),
            commands=[' '.join(cmd) for cmd in commands], omp_env={k:v for k,v in env.items() if k.startswith('OMP_')},
            cpu_quota=Path('/sys/fs/cgroup/cpu.max').read_text().strip() if Path('/sys/fs/cgroup/cpu.max').exists() else 'unknown',
            lscpu=run(['lscpu']), os=platform.platform(), date=run(['date','-Is']), gpu_session=session,
            source_hashes={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in ['cpu.cpp','gpu.cu','run.py']},
            reference='NumPy float32 matmul, PCG64 seed 2026 + N, uniform [0,1); signed inputs for smoke N=37',
            relative_floor=1e-6, atol=2e-4, rtol=5e-4,
            measurement_policy='3 warmups and 11 repeats for N<=1024; 1 warmup and 3 repeats for N>=2048; smoke 1/3')
metadata=Path('environment.json')
raw=Path('samples.csv')
if raw.exists() and not a.resume:
    raise SystemExit(f'{raw.resolve()} already exists. Use --resume or rename the old result folder.')
if a.resume and metadata.exists():
    old=json.loads(metadata.read_text())
    keys=['mode','smoke','cpu','gpu','physical','visible_physical','logical','gcc','nvcc','numpy','commands','omp_env','gpu_session','source_hashes']
    for key in keys:
        if old.get(key)!=meta.get(key):
            raise SystemExit(f'Cannot resume: {key} changed. Keep results separate.')
    meta['date']=old['date']
elif raw.exists():
    raise SystemExit('Missing metadata; do not merge measurements.')
Path('vectorization.txt').unlink(missing_ok=True)
with open('compile.log','w') as log:
    for cmd in commands:
        print(' '.join(cmd),flush=True)
        log.write(' '.join(cmd)+'\n')
        result=subprocess.run(cmd,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        log.write(result.stdout)
        if result.stdout: print(result.stdout,flush=True)
        result.check_returncode()
metadata.write_text(json.dumps(meta,ensure_ascii=False,indent=2))
fields=['M','K','N','version','threads','warmup','repeats','time_ms','max_abs','max_rel','failures','samples_ms']
rows=[]
if raw.exists():
    with raw.open() as f:
        rows=list(csv.DictReader(f))
completed={(int(r['N']),r['version'],int(r['threads'])) for r in rows}
if len(completed)!=len(rows):
    raise RuntimeError('Duplicate measurements')


def write_tables():
    with open('measurements.csv','w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields+['gflops','gb_s','speedup'])
        writer.writeheader()
        baseline={int(r['N']):float(r['time_ms']) for r in rows if r['version']=='Naive'}
        for r in rows:
            if r['version']=='OMP' and int(r['threads']) not in [1,2,4]: continue
            n,t=int(r['N']),float(r['time_ms'])
            writer.writerow(dict(r,gflops=2*n**3/(t*1e6),gb_s=12*n**2/(t*1e6),
                                 speedup=baseline[n]/t if n in baseline else ''))
    if a.mode=='cpu':
        with open('scaling.csv','w',newline='') as f:
            writer=csv.writer(f)
            writer.writerow(['M','K','N','threads','time_ms','speedup'])
            for n in scaling_sizes:
                group=sorted((r for r in rows if int(r['N'])==n and r['version']=='OMP'),key=lambda r:int(r['threads']))
                if group and int(group[0]['threads'])==1:
                    base=float(group[0]['time_ms'])
                    for r in group:
                        writer.writerow([n,n,n,r['threads'],r['time_ms'],base/float(r['time_ms'])])

for n in sizes:
    versions = [('Naive',1),('OMP',1),('OMP',2),('OMP',4),('OMP+SIMD',4)] if a.mode=='cpu' else [('CUDA naive',1),('CUDA shared',1),('CUDA register',1),('Naive',1)]
    if a.mode=='cpu' and n in scaling_sizes:
        versions += [('OMP',p) for p in range(1,physical+1) if p not in [1,2,4]]
    todo=[(v,p) for v,p in versions if (n,v,p) not in completed]
    if not todo:
        print(f'Skip {n}: complete',flush=True)
        continue
    warmup,repeats=(1,3) if a.smoke or n>=2048 else (3,11)
    print(f'\nN={n}, reference; warmup={warmup}, repeats={repeats}',flush=True)
    rng=np.random.default_rng(2026+n)
    A=rng.random((n,n),dtype=np.float32)
    B=rng.random((n,n),dtype=np.float32)
    if a.smoke and n==37:
        A=A*2-1; B=B*2-1
    C=A@B
    assert A.dtype==B.dtype==C.dtype==np.float32
    try:
        with open('input.bin','wb') as f:
            for mat in [A,B,C]:
                mat.tofile(f)
        del A,B,C
        for version,threads in todo:
            print(f'  {version}, threads={threads}',flush=True)
            result=subprocess.run(['./matmul',str(n),version,str(threads),str(warmup),str(repeats),'input.bin'],env=env,text=True,stdout=subprocess.PIPE)
            if result.returncode:
                raise RuntimeError(f'Benchmark failed: {result.stdout}')
            t,ab,rel,fail,samples=result.stdout.strip().split(',')
            row=dict(zip(fields,[n,n,n,version,threads,warmup,repeats,t,ab,rel,fail,samples]))
            exists=raw.exists()
            with raw.open('a',newline='') as f:
                w=csv.DictWriter(f,fieldnames=fields)
                if not exists: w.writeheader()
                w.writerow(row)
            rows.append(row)
            completed.add((n,version,threads))
            write_tables()
            print(f'    {float(t):.4f} ms; abs={ab}; rel={rel}',flush=True)
    finally:
        Path('input.bin').unlink(missing_ok=True)
write_tables()
print(f'Completed: {folder}',flush=True)
