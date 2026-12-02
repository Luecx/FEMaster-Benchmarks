#!/usr/bin/env python3
"""Export Matrix Market operators from copies of FEMaster benchmark decks.

Run with a current FEMaster executable. Original benchmark decks are untouched.
Only procedures supporting REQUESTSTIFFNESS are instrumented. No symmetrization
or constraint changes are made. Completed operators are compressed with zstd.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

NATIVE_SUPPORTED = {"LINEARSTATIC", "NONLINEARSTATIC", "LINEARBUCKLING"}
PROCEDURES = {"STATIC", "BUCKLE"}
PREFIX = "femf_export_"
GENERATED = {"model.res", "model.log", "model.frd", "model.vtu",
             "model.pvd", "model.vtkhdf"}


def instrument(source: Path, destination: Path) -> list[dict]:
    """Insert a request after each supported header's data, before the next card."""
    steps = []
    pending = None
    current = None
    in_step = False
    count = 0

    def request(out):
        nonlocal pending
        if pending:
            out.write("\n*REQUESTSTIFFNESS, FILE=" + pending + "\n")
            pending = None

    with source.open("r", encoding="latin-1", newline="") as src, \
         destination.open("w", encoding="latin-1", newline="") as out:
        if src.readline().startswith("version https://git-lfs.github.com/spec/v1"):
            raise ValueError("Git LFS pointer instead of input deck; run git lfs pull")
        src.seek(0)
        for line in src:
            stripped = line.lstrip()
            if stripped.startswith("*") and not stripped.startswith("**"):
                request(out)
                name = "".join(stripped.split(",", 1)[0].strip()[1:].upper().split())
                kind = None
                if name == "LOADCASE":
                    count += 1
                    current = None
                    in_step = False
                    m = re.search(r"(?:,)\s*TYPE\s*=\s*([^,\s]+)", stripped, re.I)
                    if m and m.group(1).upper() in NATIVE_SUPPORTED:
                        kind = m.group(1).upper()
                elif name == "STEP":
                    count += 1
                    current = None
                    in_step = True
                elif name in {"ENDSTEP", "ENDLOADCASE"}:
                    current = None
                    in_step = False
                elif in_step and name in PROCEDURES:
                    kind = name
                if kind:
                    current = f"{PREFIX}{count:04d}"
                    pending = current
                    steps.append({"step": count, "procedure": kind, "prefix": current})
                elif name == "REQUESTSTIFFNESS" and current:
                    # An existing request would overwrite the generated filename.
                    continue
            out.write(line)
        request(out)
    return steps


def dimensions(path: Path) -> dict:
    with path.open(encoding="ascii") as f:
        header = f.readline().strip()
        if not header.lower().startswith("%%matrixmarket matrix coordinate real "):
            raise ValueError(f"Unexpected Matrix Market header: {header}")
        for line in f:
            if line.strip() and not line.startswith("%"):
                rows, cols, nnz = map(int, line.split())
                return {"rows": rows, "cols": cols, "stored_entries": nnz,
                        "matrix_market": header}
    raise ValueError(f"No dimensions in {path}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("solver", type=Path)
    p.add_argument("--root", type=Path, required=True, help="FEMaster-Benchmarks checkout")
    p.add_argument("--out", type=Path, required=True, help="Separate output directory")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--scratch", type=Path, default=Path(tempfile.gettempdir()),
                   help="Temporary working filesystem (default: system temp directory)")
    p.add_argument("--retry-failed", action="store_true",
                   help="Archive incomplete/failed outputs and retry them; preserve PASS cases")
    p.add_argument("--case", action="append", help="Export only this case; repeatable")
    args = p.parse_args()
    solver, root, output = (x.expanduser().resolve() for x in
                            (args.solver, args.root, args.out))
    if not solver.is_file() or not os.access(solver, os.X_OK):
        p.error(f"Executable not found: {solver}")
    if not root.is_dir():
        p.error(f"Benchmark root not found: {root}")
    if output == root or root in output.parents:
        p.error("Place --out outside the source benchmark checkout")
    if args.threads < 1:
        p.error("--threads must be positive")
    if not shutil.which("zstd"):
        p.error("zstd is required")

    cases = sorted(x for x in root.iterdir()
                   if x.is_dir() and not x.name.startswith(("_", "."))
                   and (x / "model.inp").is_file())
    if args.case:
        unknown = set(args.case) - {x.name for x in cases}
        if unknown:
            p.error(f"Unknown cases: {sorted(unknown)}")
        cases = [x for x in cases if x.name in args.case]
    if not cases:
        p.error("No benchmark cases found")

    output.mkdir(parents=True, exist_ok=True)
    scratch = args.scratch.expanduser().resolve()
    scratch.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[var] = str(args.threads)
    failed = 0
    for case in cases:
        dest = output / case.name
        if dest.exists():
            try:
                status = json.loads((dest / "manifest.json").read_text()).get("status")
            except (OSError, ValueError):
                status = None
            if not args.retry_failed or status == "PASS":
                print(f"SKIP {case.name}: existing output ({status})", flush=True)
                continue
            archive = output / "_failed"
            archive.mkdir(exist_ok=True)
            # Unique archive directory, preserving old logs and any partial files.
            backup = Path(tempfile.mkdtemp(prefix=case.name + "-", dir=archive))
            dest.rename(backup / case.name)
            print(f"RETRY {case.name}: archived previous output in {backup}", flush=True)
        dest.mkdir()
        record = {"case": case.name, "solver": str(solver), "steps": [],
                  "operators": [], "status": "FAILED"}
        print(f"========== {case.name} ==========", flush=True)
        try:
            # One copy at a time; even large original Git LFS decks stay untouched.
            with tempfile.TemporaryDirectory(prefix="femf-export-", dir=scratch) as temp:
                work = Path(temp) / case.name
                shutil.copytree(case, work, ignore=shutil.ignore_patterns(
                    *GENERATED, PREFIX + "*", ".git"))
                model = work / "model.inp"
                modified = work / "model_export.inp"
                record["steps"] = instrument(model, modified)
                if not record["steps"]:
                    record["status"] = "UNSUPPORTED_OR_NO_PROCEDURE_IN_MODEL"
                    print("SKIP: no supported procedure in model.inp", flush=True)
                else:
                    # Keep the canonical deck filename (also for relative includes).
                    modified.replace(model)
                    shutil.copy2(model, dest / "model_export.inp")
                    with (dest / "model.log").open("w") as log:
                        run = subprocess.run(
                            [str(solver), model.name, "--ncpus", str(args.threads)],
                            cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT)
                    record["returncode"] = run.returncode
                    if run.returncode != 0:
                        raise RuntimeError(f"FEMaster returned {run.returncode}; see model.log")
                    missing = []
                    for step in record["steps"]:
                        prefix = step["prefix"].lower()
                        matrices = sorted(x for x in work.iterdir()
                                          if x.is_file()
                                          and x.name.lower().startswith(prefix + "_")
                                          and x.suffix.lower() == ".mtx")
                        kinds = set()
                        for matrix in matrices:
                            kind = matrix.stem.split("_")[-1].upper()
                            if kind not in {"K", "KT", "A", "B"}:
                                continue
                            kinds.add(kind)
                            meta = dimensions(matrix)
                            target = dest / (matrix.name + ".zst")
                            subprocess.run(["zstd", "-q", "-T1", "-3",
                                            str(matrix), "-o", str(target)], check=True)
                            record["operators"].append(
                                {"step": step["step"], "kind": kind,
                                 "file": target.name, **meta})
                            print(f"  {target.name}: {meta['rows']} x {meta['cols']}, "
                                  f"{meta['stored_entries']} entries", flush=True)
                        if "A" not in kinds or not kinds.intersection({"K", "KT"}):
                            missing.append(step["step"])
                    if missing:
                        raise RuntimeError(f"Missing K/Kt or A export for steps {missing}")
                    record["status"] = "PASS"
        except Exception as exc:
            failed += 1
            record["error"] = str(exc)
            print(f"FAIL: {exc}", flush=True)
        finally:
            (dest / "manifest.json").write_text(json.dumps(record, indent=2) + "\n")
            print(record["status"], flush=True)
    print(f"Export root: {output}; failed cases: {failed}", flush=True)
    return int(failed != 0)


if __name__ == "__main__":
    raise SystemExit(main())
