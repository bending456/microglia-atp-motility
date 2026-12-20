# Reproducing the 60-minute priority comparison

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
    & $py -B tools/priority60.py main control negative enzyme reference --workers 3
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
preserved. They cover the 496 first-half trajectory comparisons at the
previously simulated distances plus the 40 µm trajectories used for the observer
sensitivity calculation. The latter reads the corresponding distance CSV files
and comparison.csv. Reuse is limited to numerical comparison and reobservation.
The one-hour simulations evolve from time zero independently. The 50 and 55 µm
groups have no prior trajectory check. The model stops if any compared coordinate
differs by more than 1e-8 µm. The observer script separately checks the no-error
condition against the frozen measurement tables.

The 75 simulation jobs generate 2112 preparation-level runs. The score script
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
