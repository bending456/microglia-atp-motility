"""Build or check the leader-control model release with CPython 3.11.

From the project manuscript directory run python -B package_controls_model.py.
From an extracted model/ directory, run python -B tools/package_controls_model.py
to repack the listed files. Generated results are excluded. Use --check to
verify an existing archive, or tools/priority60_package.py --check to check
extracted inputs and code. This script never modifies the earlier release.
"""
from __future__ import annotations

import argparse
import ast
from hashlib import sha256
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED, ZIP_STORED

HERE = Path(__file__).resolve().parent
REPACK = HERE.name == 'tools' and (HERE.parent/'SHA256SUMS.txt').is_file()
MODEL = HERE.parent if REPACK else HERE.parents[1]/'model'
SOURCE = HERE.parent/'bioRxiv_60min/Microglia_priority60_model.zip'
PRIOR_HASH = '598976f2664cfd01e5a52612bce686ca6492660024bb7da2938701d8d334f1d8'
OUT = (MODEL.parent if REPACK else HERE)/'Microglia_leader_controls_model.zip'
MANIFEST = 'SHA256SUMS.txt'
ENTRY = 'REPRODUCE_LEADER_CONTROLS.md'
MD = """# Running the leader-priority controls

Extract the entire archive under a new empty parent directory and open PowerShell
in its model directory. Use a short local path and allow several GB for generated
trajectories, builds and temporary files. Keep Python assertions enabled and stop
if any command returns a nonzero exit code. Use a fresh extraction after changing
any code or inputs. Compiled libraries, Python packages and full output arrays
are generated locally.

## 1. Reproduce the original one-hour comparison

Follow [the original Windows setup and run instructions](REPRODUCE_PRIORITY60.md).
Use 64-bit CPython 3.11, the pinned dependencies and the C99 build described there.
The original check command now verifies **all** files in this extended release.
Run in this extracted folder, away from any editable paper or earlier simulation
tree. One of the historical scripts can update a sibling paper directory if it exists.
After compiling hierarchy.dll, the following optional check exercises a short
subset of the protocol at 10 mM, with preparation 245 starting 60 µm away.

~~~powershell
& $py -B tools/leader_smoke.py
~~~

It builds the one-hour field if absent, replays the original 30 min prefix, tests
one locked off setting and runs four equal-path conditions for the full hour.
The check saves no new trajectories. It is a regression test for the reference
numerical environment. On another platform, investigate divergences in the
underlying coordinates and event thresholds before interpreting the comparison.

Complete the original simulation and scoring commands. The full historical
run creates 2,112 preparation trajectories. The original main, control and
other trajectories are needed for the dose and endpoint summaries. The
slower stiff-solver replays are part of that complete archive comparison.

## 2. Separate speed and first arrival

~~~powershell
& $py -B tools/leader_dose.py
& $py -B tools/leader_endpoints.py
& $py -B tools/leader_probability.py
~~~

These write dose_by_preparation.csv, dose_contrasts.csv, endpoints.csv and
probability_check.csv under results/leader_review. The first reads the original
on/off tracks, using a common exploratory 9 min window at 1 and 10 mM. The
second reads the one-hour preparations.csv, comparing separate first arrivals
and first simultaneous contact at 10 mM and 60 µm. The third checks the
generator and ligand tables in inputs/ directly and needs no trajectories.

## 3. Fit with and without priority

~~~powershell
& $py -B tools/leader_refit.py --workers 2
& $py -B tools/leader_refit_check.py --prior
& $py -B tools/leader_refit_range.py --workers 2
~~~

See [selection protocol](results/leader_refit/protocol.md),
[additional settings and seeds](results/leader_refit/sensitivity_protocol.md)
and [files and definitions](results/leader_refit/README.md). The refit runs
1,980 training preparations, then 360 locked one-hour tests and 64 additional
one-hour sensitivity tests. Training uses three published speed means at
40 µm. The 27-setting comparison reads the bundled historical screen.csv.
This file is used only for verification. The script regenerates locked.json
from the archived design and simulation, before any test scoring.

## 4. Equalise movement across leader rules

~~~powershell
& $py -B tools/leader_budget.py --verify
& $py -B tools/leader_budget.py --run --workers 2
& $py -B tools/leader_budget_score.py
& $py -B tools/leader_budget_sensitivity.py --workers 2
& $py -B tools/leader_budget_sensitivity_score.py
~~~

See [assignment protocol](results/leader_budget/protocol.md),
[paired sensitivity analysis](results/leader_budget/sensitivity.md) and
[output definitions](results/leader_budget/README.md). Verification compares
12 unrestricted replays to the original main tracks. The four-arm test
generates 480 one-hour trajectories. Each corresponding cell has the same
total six-tip path at 5 s resolution within a motor. The paired sensitivity
adds 144 trajectories, removes the jitter advantage and stops matching each
pair after its first contact. The signal assignment can recur under different
constraints, so these runs are paired interventions on the same simulated
preparations. They do not supply additional experimental replicates.

## Scope and integrity

The [historical guide](REPRODUCE_PRIORITY60.md) describes the original subset.
This extension preserves all 291 original payloads byte for byte. It adds the
control code and protocols, frozen screen used in the cross-check, receptor
tables, follow-up analysis and verification scripts. The older package builder
only rebuilds the original subset. To rebuild this extended release in a
fresh extraction, run the following from model/ after checking the inputs.

~~~powershell
& $py -B tools/priority60_package.py --check
& $py -B tools/package_controls_model.py --out ../repacked_controls.zip
& $py -B tools/package_controls_model.py --check --out ../repacked_controls.zip
~~~

SHA256SUMS.txt lists the source and input hashes for every file except itself.
The repacker reads only that list, so post-extraction numerical results,
compiled binaries, caches and virtual environments stay outside the ZIP.
The separate manuscript archive contains plot-ready tables, figure code,
equation source and typesetting. The earlier full 75-setting search, original
tissue runs, 100 mM challenge, earlier local sensitivity campaign and raw
experimental movies are outside this reproduction workflow. The archived
30 min inputs cover trajectory checks and observer sensitivity only.
"""

SMOKE = '''"""Small one-hour regression test from model/. Requires the compiled kernel."""
from unittest.mock import patch
import numpy as np
import priority60 as p
import priority60_fields as field
import leader_refit as fit
import leader_budget as budget

def check():
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    field.prepare((10000,100))
    x=budget.run_controls('pause11',(245,),(60,),match=False)
    with np.load(p.BASE.parent/'mechanism/distance/pause11_245.npz') as z:
        np.testing.assert_allclose(x['tips'][0,0,:361],z['t10000_60'],atol=1.e-8,rtol=0.)
    print("Original pausing trajectory agrees with archived first half.")
    trial=fit.point('pause','off',.67,.38,'test')
    with patch.object(fit,'TEST',(245,)), patch.object(p,'RADII',(60,)):
        block,labels=fit.batch([trial],10000)
    with p.compiled() as audit, patch.object(fit,'audit',return_value=audit):
        r=fit.measure(block,0,*labels[0])
        np.testing.assert_allclose([r['v2024_arrival'],r['rmst60'],r['hit60']],
            [0.9470543534677583,44.13541666666666,6],rtol=0.,atol=1.e-8)
        print("Locked no-priority pausing endpoint, speed and geometry agree.")
        matched=budget.run_controls('pause11',(245,),(60,),match=True)
        t=matched['tips'][:,0]
        expected=np.array([38.33333333333333,36.02083333333333,57.03125,60.])
        for trace in t:
            checks=audit(p.f.positions(60)-p.f.focal.CENTER,trace)
            assert not any(v for k,v in checks.items() if k.endswith(('_frames','_intervals')))
        near=np.linalg.norm(t,axis=-1).min(-1)
        contact=near<=2.
        times=np.where(contact.any(1),contact.argmax(1)/12.,60.)
        np.testing.assert_allclose(times.mean(1),expected,rtol=0.,atol=1.e-8)
        totals=np.linalg.norm(np.diff(t,axis=1),axis=-1).sum(-1)
        err=np.ptp(totals,axis=0).max()
        assert err<1.e-8
        print("Equal-path checks passed. Largest per-cell step mismatch (µm)",err)

if __name__=='__main__':
    check()
'''


def digest(data):
    return sha256(data).hexdigest()


def decode_manifest(raw):
    paths = {}
    for line in raw.decode('utf8').splitlines():
        h, name = line.split('  ',1)
        path = PurePosixPath(name)
        if ('..' in path.parts or path.is_absolute() or name != path.as_posix()
                or ':' in name or '\\' in name or name in paths or name == MANIFEST):
            raise ValueError(name)
        paths[name] = h
    return paths


def verify(path):
    with ZipFile(path) as archive:
        expected = decode_manifest(archive.read('model/'+MANIFEST))
        if sorted(archive.namelist()) != sorted('model/'+p for p in [*expected,MANIFEST]):
            raise ValueError("Unexpected, missing or duplicate release entries")
        for name,h in expected.items():
            if digest(archive.read('model/'+name)) != h:
                raise ValueError(name)
    print(f"Verified archive containing {len(expected)} hashed entries plus manifest.")
    return expected


def analyses():
    review=HERE.parent/'review_60min'
    dose=(review/'dose_check.py').read_text('utf-8-sig')
    end=(review/'endpoints.py').read_text('utf-8-sig')
    prob=(review/'probability_check.py').read_text('utf-8-sig')
    context="""MODEL=Path(__file__).resolve().parents[1]
OUT=MODEL/'results/leader_review'
OUT.mkdir(parents=True,exist_ok=True)
"""
    def replace(text,old,new):
        if text.count(old)!=1:
            raise ValueError(f'Unexpected script format at {old}')
        return text.replace(old,new,1)
    dose=replace(dose,"HERE=Path(__file__).resolve().parent\nZ=HERE.parents[1]/'model/results/priority60/tracks'",
                 context+"HERE=OUT\nZ=MODEL/'results/priority60/tracks'")
    # The remaining exploratory printout in the local script reads an unrelated path-matching campaign.
    end=replace(end,"ROOT=Path(__file__).resolve().parent\ndata=ROOT.parent/'bioRxiv_60min/source_data'",
                context+"ROOT=OUT\ndata=MODEL/'results/priority60'")
    end=replace(end,'priority60_preparations.csv','preparations.csv')
    end=end[:end.index("print('matched vs. fitted and equal-path checks")].rstrip()+'\n'
    prob=replace(prob,"root=Path(__file__).resolve().parent\ndata=root.parent/'bioRxiv_60min'",
                 context+"root=OUT\ndata=MODEL/'inputs'")
    for key,script in [('dose',dose),('endpoints',end),('probability',prob),('smoke',SMOKE)]:
        ast.parse(script)
        yield f'tools/leader_{key}.py',script.encode('utf8')
    for key in ('parameters/receptor_generators.csv','source_data/audit_receptor_matrices.csv'):
        yield 'inputs/'+key,(HERE/key).read_bytes()


def additions(old):
    # The source archive already covers the simulator. Follow the control imports
    # to include any extra project-local modules not in that pinned dependency tree.
    needed = set()
    todo = sorted((MODEL/'tools').glob('leader_*.py'))
    while todo:
        src=todo.pop()
        if src in needed:
            continue
        key=src.relative_to(MODEL).as_posix()
        if key in old:
            if digest(src.read_bytes()) != old[key]:
                raise ValueError(f'Baseline code has changed: {key}')
            continue
        needed.add(src)
        for node in ast.walk(ast.parse(src.read_bytes())):
            if isinstance(node, ast.Import):
                imports=[n.name for n in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports=[node.module]
            else:
                continue
            for module in imports:
                local=src.parent/(module.split('.')[0]+'.py')
                if local.is_file():
                    todo.append(local)
    required = {'leader_refit.py','leader_refit_check.py','leader_refit_range.py',
                'leader_budget.py','leader_budget_score.py','leader_budget_sensitivity.py',
                'leader_budget_sensitivity_score.py'}
    if not required.issubset(p.name for p in needed):
        raise FileNotFoundError("Required control scripts are missing")
    for src in sorted(needed):
        yield src.relative_to(MODEL).as_posix(),src.read_bytes()
    yield from analyses()
    screen = 'results/mechanism/screen.csv'
    yield screen,(MODEL/screen).read_bytes()
    for folder,extra in [('leader_refit','sensitivity_protocol.md'),('leader_budget','sensitivity.md')]:
        for file in ('protocol.md','README.md',extra):
            key=f'results/{folder}/{file}'
            data=(MODEL/key).read_bytes()
            # Link to the complete historical guide retained inside the archive.
            data=data.replace(b'(../priority60/README.md)',b'(../../REPRODUCE_PRIORITY60.md)')
            yield key,data
    yield ENTRY, MD.encode('utf8')
    yield 'tools/package_controls_model.py',Path(__file__).read_bytes()


def release():
    if REPACK:
        expected=decode_manifest((MODEL/MANIFEST).read_bytes())
        for name,h in expected.items():
            raw=(MODEL/name).read_bytes()
            if digest(raw)!=h:
                raise ValueError(f'Modified input: {name}')
            yield name,raw
        return
    if digest(SOURCE.read_bytes())!=PRIOR_HASH:
        raise ValueError('Expected the reviewed one-hour source archive')
    prior=verify(SOURCE)
    if len(prior)!=291:
        raise ValueError('Unexpected baseline content')
    yield from additions(prior)
    with ZipFile(SOURCE) as archive:
        for name in prior:
            yield name,archive.read('model/'+name)


def build(out):
    out=out.resolve()
    if out.suffix.lower()!='.zip' or out.name.lower()=='microglia_priority60_model.zip':
        raise ValueError("Choose a new .zip filename")
    with NamedTemporaryFile(dir=out.parent,delete=False,suffix='.partial') as handle:
        tmp=Path(handle.name)
    try:
        checks={}
        with ZipFile(tmp,'w') as z:
            def add(name,data):
                kind=ZIP_STORED if name.endswith('.npz') else ZIP_DEFLATED
                z.writestr(ZipInfo('model/'+name),data,compress_type=kind)
            for name,data in release():
                if name in checks or name==MANIFEST:
                    raise ValueError(f'Duplicate input: {name}')
                add(name,data)
                checks[name]=digest(data)
            add(MANIFEST,''.join(f'{h}  {k}\n' for k,h in checks.items()).encode('utf8'))
        if verify(tmp)!=checks:
            raise ValueError('Manifest mismatch')
        print(out.name,tmp.stat().st_size,'bytes, SHA-256',digest(tmp.read_bytes()))
        tmp.replace(out)
    finally:
        tmp.unlink(missing_ok=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    if args.check:
        verify(args.out)
    else:
        build(args.out)

