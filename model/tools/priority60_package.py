"""Bundle only code, parameters and frozen inputs for the 60-minute focal experiment.

Run from model/ with Python 3.11. All paths are relative to the copy of this script.
"""
import argparse
import ast
import hashlib
import io
from pathlib import Path
from tempfile import NamedTemporaryFile
import zipfile

ROOT=Path(__file__).resolve().parents[1]
CODE=ROOT/'tools'
OLD=ROOT/'results/mechanism'
STAGES=('main','control','negative','enzyme','reference')
NAME='Microglia_priority60_model.zip'
REQ="""numpy==1.25.2
scipy==1.15.3
pandas==2.0.3
matplotlib==3.9.4
"""

GUIDE=r"""# Reproducing the 60-minute priority comparison

Extract to a fresh directory. Run the commands from the extracted model directory.
The reference calculation ran on 64-bit Windows using CPython 3.11.4, NumPy 1.25.2
and SciPy 1.15.3. Scoring used pandas 2.0.3. The commands below use Zig 0.13.0 as
the C99 compiler. Set CC to the executable path alone.
Keep assertions enabled. Different math libraries and compilers may affect very
small numerical comparisons or change a trajectory near a threshold.

## Windows PowerShell

    py -3.11 -m venv .venv
    $py = (Resolve-Path .venv/Scripts/python.exe).Path
    & $py -m pip install -r requirements_priority60.txt
    & $py -m pip install --target .compiler ziglang==0.13.0
    $env:CC = (Resolve-Path .compiler/ziglang/zig.exe).Path
    $env:MORPHO_KERNEL = Join-Path (Get-Location) 'hierarchy.dll'
    $env:OPENBLAS_NUM_THREADS = '1'
    $env:MKL_NUM_THREADS = '1'
    $env:OMP_NUM_THREADS = '1'
    $env:NUMEXPR_NUM_THREADS = '1'
    & $py -B tools/priority60_package.py --check
    & $env:CC cc -O3 -std=c99 -shared -fPIC tools/hierarchy_expression.c -lm -o $env:MORPHO_KERNEL
    & $py -B tools/priority60_fields.py --extra --workers 2
    & $py -B tools/priority60.py @STAGES@ --workers 3
    & $py -B tools/priority60_score.py --force
    & $py -B tools/priority60_tracking.py
    & $py -B tools/priority60_balance.py
    & $py -B tools/priority60_compare.py

Check each exit code before continuing. Decrease worker counts on memory-limited
machines. A short initial check is available after field generation by running
the simulator with main --first --workers 1. This completes one full 60-minute
condition across the five distances and is reused by the complete run. The
BDF reference runs take substantially longer. Clearing this folder's results
is unnecessary when starting from a fresh extraction. Always start in a new
extraction after changing inputs, source code or numerical settings, because
resumed runs reuse existing files.

The hierarchy translation unit includes arm_signals.c and sensitivity_kernels.c.
The clearance and independent audit kernels compile automatically on first use.
The clearance code caches the compiled library locally under a hash of its C
source. Use a writable temporary directory and a filesystem with hard link support.
The Windows compiler setup above can be replaced on Linux by setting CC to the
absolute path of a C99 compiler supporting shared objects, setting MORPHO_KERNEL
to an absolute .so path, then compiling with the same flags and running the Python
steps in order. Omit the additional cc argument when invoking GCC or Clang directly.
Linux builds have not been tested in this release.

## Inputs and checks

The initial geometry, random streams and expression draws are reconstructed from
preparation identifiers 245 through 252. The model reads its calibrated parameters
from the included JSON files. No external initial-state file is needed.
priority60_fields.py solves the full 3,600 s field and validates conservation. A
comparison to an earlier local 30-minute field cache runs only if that cache exists.

The results/mechanism directory holds *inputs*. The NPZ files are lossless
subsets of archived 30-minute runs. The original array names and NPY bytes are
preserved. They cover the @PREFIXES@ first-half trajectory comparisons at the
previously simulated distances plus the 40 µm trajectories used for the observer
sensitivity calculation. The latter reads the corresponding distance CSV files
and comparison.csv. Reuse is limited to numerical comparison and reobservation.
The one-hour simulations evolve from time zero independently. The 50 and 55 µm
groups have no prior trajectory check. The model stops if any compared coordinate
differs by more than 1e-8 µm. The observer script separately checks the no-error
condition against the frozen measurement tables.

The @JOBS@ simulation jobs generate @RUNS@ preparation-level runs. The score script
checks completeness and writes tables under results/priority60, including
preparations.csv, cells.csv, summary.csv, speed.csv, contrasts.csv and course.csv.
The tracking script writes separate files under results/priority60/tracking.
The last two commands write calcium_balance.csv, paired.csv and solver.csv.
If placed adjacent to the preprint source folder, the comparison script also
updates its corresponding priority60_*.csv files. Run in an empty parent folder
to keep these outputs separate.
The generated fields, trajectories, summaries, compiled libraries, manuscript and
older screening campaigns are outside this archive. Use the separate preprint
figure archive for the publication tables and plot scripts.

SHA256SUMS.txt covers every bundled file except itself. The --check command
verifies the extracted files. The package builder accepts --out PATH to recreate
this archive from a complete source tree or from the extracted model folder.
"""

def sources():
    """Use the local import graph. Include C sources and file-loaded parameters."""
    paths=set()
    for folder in ('p2x_markov','migration','group_migration'):
        paths.update(p for p in (ROOT/folder).rglob('*') if p.suffix in {'.py','.json'})
    paths.update(CODE.glob('*.c'))
    todo=list(CODE.glob('priority60*.py'))+list(paths)
    scanned=set()
    available=set(CODE.glob('*.py'))
    while todo:
        path=todo.pop()
        if path in scanned or path.suffix!='.py':
            continue
        paths.add(path)
        scanned.add(path)
        for node in ast.walk(ast.parse(path.read_bytes())):
            if isinstance(node,ast.Import):
                modules=[n.name for n in node.names]
            elif isinstance(node,ast.ImportFrom) and node.module:
                modules=[node.module]
            else:
                continue
            for module in modules:
                dep=CODE/(module.split('.')[0]+'.py')
                if dep not in scanned and dep in available:
                    todo.append(dep)
    return sorted(paths)

def required():
    from priority60 import jobs, GROUPS
    import priority60_tracking as tr
    from collections import defaultdict
    refs=defaultdict(set)
    csv={OLD/'comparison.csv'}
    todo=[job for stage in STAGES for job in jobs(stage)]
    names=[(key,mode,d) for key,mode,d,radii in todo]
    assert len(names)==len(set(names))
    n=0
    for key,mode,d,radii in todo:
        if mode!='on' or not d:
            continue
        folder='matched' if key in ('slow11','spare10') else 'distance'
        for g in GROUPS:
            for radius in sorted(set(radii)&{25,40,60}):
                refs[OLD/folder/f'{key}_{g}.npz'].add(f't{d}_{radius}')
                n+=1
    for key in sorted(set().union(*tr.PROFILES.values())):
        for g in tr.GROUPS:
            archive=OLD/'distance'/f'{key}_{g}.npz'
            refs[archive].update(f't{d}_40' for d in tr.DOSES)
            csv.add(archive.with_suffix('.csv'))
    runs=sum(len(radii)*len(GROUPS) for key,mode,d,radii in todo)
    guide=GUIDE.replace('@JOBS@',str(len(todo))).replace('@RUNS@',str(runs))
    guide=guide.replace('@PREFIXES@',str(n)).replace('@STAGES@',' '.join(STAGES))
    return refs,sorted(csv),guide

def subset(path,arrays):
    """Copy the exact .npy members that the two analyses open, without unpickling."""
    import numpy as np
    buf=io.BytesIO()
    data=path.read_bytes()
    names=sorted(arrays|{'name','group','settings'})
    with zipfile.ZipFile(io.BytesIO(data)) as src,zipfile.ZipFile(buf,'w') as dest:
        for name in names:
            key=name+'.npy'
            raw=src.read(key)
            a=np.load(io.BytesIO(raw),allow_pickle=False)
            if name in arrays:
                assert a.shape==(361,8,6,2) and np.isfinite(a).all(),(path,name)
            elif name=='group':
                assert int(a)==int(path.stem.rsplit('_',1)[-1])
            elif name=='name':
                assert str(a)==path.stem.rsplit('_',1)[0]
            dest.writestr(zipfile.ZipInfo(key),raw,compress_type=zipfile.ZIP_DEFLATED,compresslevel=3)
    return buf.getvalue()

def check(root):
    listed=(root/'SHA256SUMS.txt').read_text('utf8').splitlines()
    for line in listed:
        expected,name=line.split('  ',1)
        path=(root/name).resolve()
        if not path.is_relative_to(root) or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            raise ValueError(name)
    print('Verified',len(listed),'source and input files.')

def build(dest):
    dest=dest.resolve()
    if dest.suffix.lower()!='.zip':
        raise ValueError('Please use a .zip output filename')
    refs,tables,guide=required()
    files=sources()+tables
    print(len(files)-len(tables),'source files,',len(refs),'frozen input archives,',len(tables),'CSV files.',flush=True)
    digests={}
    dest.parent.mkdir(exist_ok=True,parents=True)
    with NamedTemporaryFile(dir=dest.parent,delete=False,suffix='.partial') as f:
        tmp=Path(f.name)
    try:
        with zipfile.ZipFile(tmp,'w') as z:
            def add(name,data):
                assert name not in digests
                digests[name]=hashlib.sha256(data).hexdigest()
                kind=zipfile.ZIP_STORED if name.endswith('.npz') else zipfile.ZIP_DEFLATED
                z.writestr(zipfile.ZipInfo('model/'+name),data,compress_type=kind)
            add('REPRODUCE_PRIORITY60.md',guide.encode('utf8'))
            add('requirements_priority60.txt',REQ.encode('utf8'))
            for p in sorted(files):
                add(p.relative_to(ROOT).as_posix(),p.read_bytes())
            for p,keys in sorted(refs.items()):
                add(p.relative_to(ROOT).as_posix(),subset(p,keys))
            add('SHA256SUMS.txt',''.join(f'{h}  {k}\n' for k,h in digests.items()).encode('utf8'))
        with zipfile.ZipFile(tmp) as z:
            assert len(z.namelist())==len(digests)
            for k,h in digests.items():
                assert hashlib.sha256(z.read('model/'+k)).hexdigest()==h,k
        assert tmp.stat().st_size<150_000_000,'Source archive exceeds the size target'
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)
    print('Verified',len(digests),'entries and',dest.stat().st_size,'bytes in',dest)

if __name__=='__main__':
    target=ROOT.parent/'manuscript/bioRxiv_60min'
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--out',type=Path,default=(target if target.is_dir() else ROOT.parent)/NAME)
    a.add_argument('--check',action='store_true',help='Verify an extracted model archive')
    args=a.parse_args()
    if args.check:
        check(ROOT)
    else:
        build(args.out)
