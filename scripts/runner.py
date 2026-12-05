#!/usr/bin/env python3
"""
Run GRANDMA configurations over datasets - locally or as a SLURM array - and compare the results.

  python scripts/runner.py run    EXPERIMENT [-j N] [--only PATTERN] [--force] [--dry-run]
  python scripts/runner.py sbatch EXPERIMENT [--dry-run] [--partition P --account A --qos Q ...]
  python scripts/runner.py report RUNS       [--pair CONFIG_A CONFIG_B] [--weights MU INNER SISTER]

EXPERIMENT  an experiment file (TOML or JSON, see scripts/examples/), or none, with the datasets
            and configurations given on the command line:
              python scripts/runner.py run --name quick --data "data/example/*" \\
                  --config serial="-m serial" --config split="-m split" -j 4
RUNS        the experiment's folder (runs/<name>), its experiment file, or the output folder of a
            generator batch (grandma --generate with task "e" or "g+e").

Every job is one GRANDMA run:  grandma -s <species tree> -g <gene trees> -o <out> <config args>,
with <out> = runs/<name>/<dataset>/<config> (or the `out` template). Beside GRANDMA's outputs the job leaves runner.json
(command, exit code, wall time, peak memory). A job that finished is skipped the next time, unless
its configuration changed or --force is given; a job that failed or never finished is run again
from scratch. `run` ends with the report; `report` can be run at any time (e.g. while SLURM jobs
are still running) and writes every row to results/<name>.csv.

The report has, per run: status, run time, peak memory, warnings, GRANDMA's universe score and the
number of reticulations of the final MUL-tree; when the
dataset has a true tree (true_mul_tree.tre by default), the distance of the inferred MUL-tree to it
from multree's measures - mu (normalized mu-distance; needs phylonetwork), inner
(reticulation-leaf Jaccard) and sister (reticulation-sister Jaccard) - and their weighted mean.

Status: ok; crash (non-zero exit or a fatal error in the log); timeout (--timeout); killed (by a
signal: Ctrl-C, scancel, a SLURM time limit); queued / running (on SLURM or in another runner);
incomplete (no end report, or its process or SLURM job is gone); stale (finished with another
configuration); pending (not run yet).

Relative paths (on the command line and in experiment files) are relative to the folder you run
from; the default runs/ and results/ folders are the repository's.
"""
from __future__ import annotations

import argparse
import fnmatch
import glob
import json
import math
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from itertools import product
from pathlib import Path
from typing import Optional

REPO = Path(__file__).resolve().parent.parent
DEFAULT_RUNS = REPO / "runs"
DEFAULT_RESULTS = REPO / "results"
DEFAULT_FILES = {"species_tree": "species_tree.tre", "gene_trees": "gene_trees.tre", "truth": "true_mul_tree.tre"}
NAME_OK = re.compile(r"^[A-Za-z0-9._+=,@-]+$")
GENERATOR_PREFIX = "out3_"
# modes that end without a final MUL-tree (no distance expected)
NO_TREE_MODES = ("norun", "label-sp", "count-mts", "build-mts", "check-nums", "repair",
                 "labeltree", "numtrees", "buildmultrees", "checknums")


# ================================================================================================
# Experiment definition
# ================================================================================================

def load_file(path: Path) -> dict:
    """An experiment file: TOML (.toml) or JSON (anything else)."""
    text = path.read_text()
    if path.suffix.lower() == ".toml":
        try:
            import tomllib
        except ModuleNotFoundError:                       # Python 3.10
            try:
                import tomli as tomllib
            except ModuleNotFoundError:
                sys.exit("TOML experiment files need Python 3.11+ or `pip install tomli` (or use JSON).")
        return tomllib.loads(text)
    return json.loads(text)


def parse_seconds(value) -> Optional[float]:
    """90, '90s', '30m', '12h', '2d' -> seconds; None/0/'' -> None."""
    if value in (None, "", 0):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    m = re.fullmatch(r"\s*([\d.]+)\s*([smhd]?)\s*", str(value))
    if not m:
        sys.exit(f"Cannot read the duration {value!r} (use e.g. 3600, '90m', '12h', '2d').")
    return float(m.group(1)) * {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400}[m.group(2)]


def expand(p: str) -> str:
    return os.path.expandvars(os.path.expanduser(str(p)))


def fill(text: str, ds: dict) -> str:
    """The placeholders an argument or a dataset file may use."""
    return (text.replace("{dataset}", ds["dir"]).replace("{name}", ds["name"])
                .replace("{basename}", Path(ds["dir"]).name))


def dataset_groups(spec) -> list:
    """`datasets` as a list of groups {paths, species_tree, gene_trees, truth, name}."""
    if spec is None:
        return []
    if isinstance(spec, (str, dict)):
        spec = [spec]
    groups = []
    for g in spec:
        g = {"paths": [g]} if isinstance(g, str) else dict(g)
        if isinstance(g.get("paths"), str):
            g["paths"] = [g["paths"]]
        groups.append(g)
    return groups


def glob_name(pattern: str, match: str) -> str:
    """Dataset name: the path components a wildcard matched, e.g. 'net3/replicate_2'."""
    pp, mp = Path(pattern).parts, Path(match).parts
    if len(pp) == len(mp) and "**" not in pattern:
        parts = [m for p, m in zip(pp, mp) if glob.has_magic(p)]
        if parts:
            return "/".join(parts)
    fixed = []
    for p in pp:
        if glob.has_magic(p):
            break
        fixed.append(p)
    try:
        return Path(match).relative_to(Path(*fixed)).as_posix() if fixed else Path(match).name
    except ValueError:
        return Path(match).name


def resolve_datasets(groups: list) -> list:
    """Every dataset: {name, dir, species_tree, gene_trees, truth (or None)}."""
    out, seen = [], {}
    for g in groups:
        names = {k: g.get(k, v) for k, v in DEFAULT_FILES.items()}
        candidates = []
        if g.get("paths"):
            for pattern in g["paths"]:
                pat = expand(pattern)
                if glob.has_magic(pat):
                    hits = sorted(h for h in glob.glob(pat) if Path(h).is_dir())
                    if not hits:
                        print(f"warning: no folder matches {pattern!r}", file=sys.stderr)
                    candidates += [(h, glob_name(pat, h), True) for h in hits]
                else:
                    candidates.append((pat, g.get("name") or Path(pat).name, False))
        else:                                             # files given directly
            st = Path(expand(names["species_tree"]))
            candidates.append((str(st.parent), g.get("name") or st.parent.name, False))
        for d, name, from_glob in candidates:
            ds = {"name": name, "dir": str(Path(d).resolve())}
            files = {}
            for key in DEFAULT_FILES:
                f = Path(expand(fill(str(names[key]), ds)))
                files[key] = f if f.is_absolute() else Path(ds["dir"]) / f
            missing = [k for k in ("species_tree", "gene_trees") if not files[k].is_file()]
            if missing:
                msg = f"{d}: no {' / '.join(str(files[k].name) for k in missing)}"
                if from_glob:
                    print(f"warning: skipped {msg}", file=sys.stderr)
                    continue
                sys.exit(f"Dataset {msg}")
            if name in seen:
                seen[name] += 1
                name = f"{name}-{seen[name]}"
            seen.setdefault(name, 1)
            out.append({"name": name, "dir": ds["dir"], "species_tree": str(files["species_tree"].resolve()),
                        "gene_trees": str(files["gene_trees"].resolve()),
                        "truth": str(files["truth"].resolve()) if files["truth"].is_file() else None})
    return out


def flag_part(flag: str, value) -> tuple:
    """(args, name piece) of one grid axis value: true = the flag alone, false/None = left out."""
    key = flag.lstrip("-")
    if value is True:
        return [flag], key
    if value is False or value is None:
        return [], ""
    return [flag] + shlex.split(str(value)), f"{key}-{str(value).replace(' ', '-')}"


def resolve_configs(exp: dict) -> dict:
    """name -> argument string: `configs`, crossed with every combination of the `grid` axes."""
    configs = dict(exp.get("configs") or {})
    axes = exp.get("grid") or {}
    if axes:
        flags = list(axes)
        values = [v if isinstance(v, list) else [v] for v in axes.values()]
        combos = {}
        for combo in product(*values):
            args, pieces = [], []
            for f, v in zip(flags, combo):
                a, piece = flag_part(f, v)
                args += a
                if piece:
                    pieces.append(piece)
            combos["_".join(pieces) or "default"] = shlex.join(args)
        configs = ({f"{c}_{g}": f"{a} {ga}".strip() for c, a in configs.items() for g, ga in combos.items()}
                   if configs else combos)
    if not configs:
        configs = {"default": ""}
    for name in configs:
        if not NAME_OK.match(name):
            sys.exit(f"Configuration name {name!r}: use letters, digits and . _ + = , @ - only.")
    return configs


def tool_command(cmd: str) -> list:
    """`grandma` = this repository's GRANDMA, run by this Python; anything else is run as given."""
    return [sys.executable, "-m", "grandma"] if cmd.strip() == "grandma" else shlex.split(expand(cmd))


def build_experiment(exp: dict, runs_root: Optional[str]) -> dict:
    """The manifest: the experiment as resolved, and one entry per (dataset, configuration, tool)."""
    name = exp.get("name")
    if not name or not NAME_OK.match(name):
        sys.exit("The experiment needs a name (letters, digits, . _ - ...): `name = ...` or --name.")
    root = Path(expand(runs_root or exp.get("runs_dir") or DEFAULT_RUNS)).resolve() / name
    datasets = resolve_datasets(dataset_groups(exp.get("datasets")))
    if not datasets:
        sys.exit("No dataset found.")
    configs = resolve_configs(exp)
    tools = exp.get("tools") or {"grandma": "grandma"}
    common = exp.get("common", "")
    out_tpl = exp.get("out")
    procs = int(exp.get("procs", 1))
    timeout = parse_seconds(exp.get("timeout"))
    jobs = []
    for ds in datasets:
        for cname, cargs in configs.items():
            for tname, tcmd in tools.items():
                label = f"{tname}.{cname}" if len(tools) > 1 else cname
                args = [fill(a, ds) for a in shlex.split(f"{cargs} {common}")]
                if out_tpl:                                  # e.g. "{dataset}/../results/{config}"
                    o = Path(expand(fill(out_tpl, ds).replace("{config}", cname).replace("{tool}", tname)
                                    .replace("{run}", label)))
                    out = (o if o.is_absolute() else root / o).resolve()
                else:
                    out = root / ds["name"] / label
                for f in (ds["species_tree"], ds["gene_trees"]):
                    if out == Path(f).parent or out in Path(f).parents:
                        sys.exit(f"The output folder {out} would hold the input {f}: change `out`.")
                jobs.append({
                    "id": f"{ds['name']}/{label}", "dataset": ds["name"], "config": cname, "tool": tname,
                    "species_tree": ds["species_tree"], "gene_trees": ds["gene_trees"], "truth": ds["truth"],
                    "out": str(out), "tool_cmd": tcmd, "args": args,
                    "procs": procs, "timeout": timeout,
                })
    outs = [j["out"] for j in jobs]
    if len(set(outs)) != len(outs):
        sys.exit("Several jobs would share an output folder: `out` needs {name} (or {dataset}) and {run}.")
    report = exp.get("report") or {}
    return {"name": name, "root": str(root), "written": datetime.now().isoformat(timespec="seconds"),
            "weights": report.get("weights", [1, 1, 1]), "slurm": exp.get("slurm") or {},
            "experiment": exp, "jobs": jobs}


def write_manifest(man: dict) -> Path:
    root = Path(man["root"])
    root.mkdir(parents=True, exist_ok=True)
    path = root / "manifest.json"
    path.write_text(json.dumps(man, indent=1))
    return path


def experiment_from_args(args) -> dict:
    exp = load_file(Path(args.experiment)) if args.experiment else {}
    if args.name:
        exp["name"] = args.name
    if args.data:
        exp["datasets"] = [{"paths": args.data, **({"truth": args.truth} if args.truth else {})}]
    if args.config:
        configs = {}
        for c in args.config:
            if "=" not in c:
                sys.exit(f"--config {c!r}: use NAME=ARGS, e.g. --config split=\"-m split\"")
            k, v = c.split("=", 1)
            configs[k.strip()] = v
        exp["configs"] = configs
    if args.common is not None:
        exp["common"] = args.common
    if args.procs is not None:
        exp["procs"] = args.procs
    if args.timeout is not None:
        exp["timeout"] = args.timeout
    if args.out is not None:
        exp["out"] = args.out
    if not exp.get("datasets"):
        sys.exit("Give an experiment file, or --data (and --config) on the command line.")
    return exp


# ================================================================================================
# Running one job
# ================================================================================================

_LIVE: set = set()                    # running GRANDMA processes (killed on Ctrl-C)
_LIVE_LOCK = threading.Lock()


def job_spec(job: dict) -> dict:
    """What defines a job's result: a finished job with another spec is stale."""
    return {k: job[k] for k in ("species_tree", "gene_trees", "tool_cmd", "args")}


def job_command(job: dict, procs: int) -> list:
    cmd = tool_command(job["tool_cmd"]) + ["-s", job["species_tree"], "-g", job["gene_trees"],
                                           "-o", job["out"]] + list(job["args"])
    if not any(a in ("-p", "--procs") or a.startswith("--procs=") for a in job["args"]):
        cmd += ["-p", str(procs)]
    return cmd


def can_clear(job: dict, man_root: str) -> bool:
    """A job's previous output may be removed when it is inside the experiment's folder, or was
    made by this runner (holds runner.json) - never the experiment folder itself or above it."""
    out, root = Path(job["out"]).resolve(), Path(man_root).resolve()
    if not out.exists():
        return True
    if out == root or out in root.parents:
        return False
    return root in out.parents or (out / "runner.json").exists()


def clear_out(job: dict, man_root: str):
    """Removes a job's previous output (see can_clear)."""
    if not can_clear(job, man_root):
        raise RuntimeError(f"refusing to remove {job['out']}: not made by this runner (remove it yourself)")
    out = Path(job["out"])
    if out.exists():
        shutil.rmtree(out)


def run_job(job: dict, man_root: str, procs: Optional[int] = None) -> dict:
    """Runs one job from scratch and returns its runner.json record."""
    clear_out(job, man_root)
    out = Path(job["out"])
    out.mkdir(parents=True)
    procs = procs or job["procs"]
    cmd = job_command(job, procs)
    rec = {"status": "running", "spec": job_spec(job), "command": cmd, "procs": procs,
           "host": socket.gethostname(), "start": datetime.now().isoformat(timespec="seconds"),
           "pid": os.getpid(), "slurm_job": os.environ.get("SLURM_JOB_ID"),
           "slurm_array": os.environ.get("SLURM_ARRAY_JOB_ID"), "slurm_task": os.environ.get("SLURM_ARRAY_TASK_ID")}
    (out / "runner.json").write_text(json.dumps(rec, indent=1))

    env = dict(os.environ)
    if job["tool_cmd"].strip() == "grandma":                # this repository's code, installed or not
        env["PYTHONPATH"] = os.pathsep.join(p for p in (str(REPO), env.get("PYTHONPATH", "")) if p)
    posix = os.name == "posix"
    t0 = time.monotonic()
    killed = {"why": None}
    with open(out / "runner.out", "w") as fh:
        try:
            proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, start_new_session=posix)
        except OSError as e:                                  # e.g. the tool's command does not exist
            rec.update(status="crash", error=f"could not start: {e}"[:160], returncode=None, wall_s=0.0,
                       max_rss_mb=None, end=datetime.now().isoformat(timespec="seconds"))
            (out / "runner.json").write_text(json.dumps(rec, indent=1))
            return rec
        with _LIVE_LOCK:
            _LIVE.add(proc)

        def kill(why):
            killed["why"] = why
            try:
                os.killpg(proc.pid, signal.SIGKILL) if posix else proc.kill()
            except (ProcessLookupError, PermissionError):
                pass

        timer = threading.Timer(job["timeout"], kill, ("timeout",)) if job["timeout"] else None
        if timer:
            timer.daemon = True
            timer.start()
        rss_mb = None
        try:
            if posix:
                _, status, usage = os.wait4(proc.pid, 0)          # this child's own peak memory
                rc = os.waitstatus_to_exitcode(status)
                proc.returncode = rc
                rss_mb = usage.ru_maxrss / (1024 * 1024 if sys.platform == "darwin" else 1024)
            else:
                rc = proc.wait()
                rss_mb = _win_peak_rss_mb(proc)
        except KeyboardInterrupt:                             # Ctrl-C, or SIGTERM in a SLURM task
            kill("killed")
            rc = proc.wait()
        finally:
            if timer:
                timer.cancel()
            with _LIVE_LOCK:
                _LIVE.discard(proc)
            if posix:                                         # leftover workers of the run
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass

    rec.update(end=datetime.now().isoformat(timespec="seconds"), wall_s=round(time.monotonic() - t0, 3),
               returncode=rc, max_rss_mb=None if rss_mb is None else round(rss_mb, 1))
    rec["status"] = killed["why"] or ("ok" if rc == 0 else "killed" if rc < 0 else "crash")
    if rc is not None and rc < 0:
        rec["error"] = f"signal {-rc}"
    if rec["status"] == "ok":
        st = log_status(out)
        if st["status"] == "crash":
            rec["status"] = "crash"
    (out / "runner.json").write_text(json.dumps(rec, indent=1))
    return rec


# ================================================================================================
# Reading a job's state
# ================================================================================================

def main_log(run_dir: Path) -> Optional[Path]:
    """GRANDMA's main log: grandma.log, else the first top-level .log that is not a benchmark file."""
    if (run_dir / "grandma.log").exists():
        return run_dir / "grandma.log"
    logs = sorted(p for p in run_dir.glob("*.log") if "benchmark" not in p.name)
    return logs[0] if logs else None


def grandma_helper(name: str):
    """A function of this repository's grandma.generator (the generator's own conventions)."""
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from grandma import generator
    return getattr(generator, name)


def log_status(run_dir: Path) -> dict:
    """What GRANDMA's own log says: status, its run time, warnings, error, universe score."""
    res = {"status": None, "time_s": None, "warnings": None, "error": "", "universe_score": None}
    log = main_log(run_dir)
    if log is None:
        return res
    text = log.read_text(errors="replace")
    times = re.findall(r"Total execution time:\s+([\d.]+) seconds", text)
    warns = re.findall(r"finished with (\d+) WARNINGS", text)
    score = re.findall(r"Total Universe Score:\s*(-?[\d.]+)", text)
    res.update(time_s=float(times[-1]) if times else None, warnings=int(warns[-1]) if warns else 0,
               universe_score=float(score[-1]) if score else None)
    if "FATAL EXCEPTION" in text or "Traceback (most recent call last)" in text:
        errs = re.findall(r"\b(\w+(?:Error|Exception)\b[^\n]*)", text)
        res.update(status="crash", error=(errs[-1].strip() if errs else "fatal exception")[:160])
    elif "--norun SET" in text:
        res.update(status="ok", error="norun")
    elif grandma_helper("run_finished")(run_dir):           # not just a task's end report
        res["status"] = "ok"
    else:
        res.update(status="incomplete", error="the run did not reach its end")
    return res


def last_lines(path: Path, n: int = 3) -> str:
    try:
        lines = [l.strip() for l in path.read_text(errors="replace").splitlines() if l.strip()]
    except OSError:
        return ""
    return " | ".join(lines[-n:])[:160]


_SLURM_LIVE = {}


def live_slurm_arrays() -> Optional[set]:
    """Array job ids of this user's queued or running SLURM jobs; None without squeue."""
    if "ids" not in _SLURM_LIVE:
        ids = None
        if shutil.which("squeue"):
            res = subprocess.run(["squeue", "-h", "-u", os.environ.get("USER", ""), "-o", "%F"],
                                 capture_output=True, text=True)
            if res.returncode == 0:
                ids = {l.strip() for l in res.stdout.split()}
        _SLURM_LIVE["ids"] = ids
    return _SLURM_LIVE["ids"]


def _win_peak_rss_mb(proc: subprocess.Popen) -> Optional[float]:
    """Child process peak working set in MB on Windows via GetProcessMemoryInfo (stdlib ctypes)."""
    if os.name != "nt":
        return None
    try:
        import ctypes
        import ctypes.wintypes as wt

        class _PMC(ctypes.Structure):
            _fields_ = [
                ("cb", wt.DWORD), ("PageFaultCount", wt.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        handle = getattr(proc, "_handle", None)
        if not handle:
            return None
        pmc = _PMC()
        pmc.cb = ctypes.sizeof(_PMC)
        if ctypes.windll.psapi.GetProcessMemoryInfo(int(handle), ctypes.byref(pmc), pmc.cb):
            return pmc.PeakWorkingSetSize / (1024 * 1024)
    except Exception:
        pass
    return None


def _win_pid_alive(pid: int) -> bool:
    """Whether `pid` is still running on Windows via OpenProcess + GetExitCodeProcess."""
    try:
        import ctypes
        import ctypes.wintypes as wt
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        h = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not h:
            # ERROR_ACCESS_DENIED (5) means the process exists but belongs to another privilege level.
            return ctypes.get_last_error() == 5
        try:
            code = wt.DWORD()
            if k32.GetExitCodeProcess(h, ctypes.byref(code)):
                return code.value == STILL_ACTIVE
            return True
        finally:
            k32.CloseHandle(h)
    except Exception:
        return True


def still_alive(rec: dict) -> bool:
    """Whether a 'running' or 'queued' record still has a process or a SLURM job behind it
    (True when that cannot be told)."""
    array = rec.get("slurm_array")
    if rec.get("status") == "queued" and rec.get("map"):    # submitted by `sbatch`: find its array id
        array = None
        try:
            for line in Path(rec["submissions"]).read_text().splitlines():
                parts = line.split("\t")
                if len(parts) >= 4 and parts[3] == rec["map"]:
                    array = parts[1]
        except OSError:
            pass
        if array is None:                                     # the submission never went through
            return False
    if array:
        live = live_slurm_arrays()
        return True if live is None else str(array) in live
    if rec.get("pid") and rec.get("host") == socket.gethostname():
        if os.name == "posix":
            try:
                os.kill(int(rec["pid"]), 0)
            except ProcessLookupError:
                return False
            except PermissionError:
                return True
        elif os.name == "nt":
            return _win_pid_alive(int(rec["pid"]))
    return True


def job_state(job: dict, gen_fail: Optional[int] = None) -> dict:
    """Status of a job's output folder: pending / running / ok / crash / timeout / interrupted /
    incomplete / stale (finished, but with another configuration)."""
    out = Path(job["out"])
    state = {"status": "pending", "error": "", "time_s": None, "wall_s": None, "max_rss_mb": None,
             "warnings": None, "universe_score": None}
    if not out.exists():
        if gen_fail is not None:
            state.update(status="crash", error=f"exit code {gen_fail} before any output")
        return state
    rec = None
    if (out / "runner.json").exists():
        try:
            rec = json.loads((out / "runner.json").read_text())
        except (OSError, ValueError):
            rec = None
    lg = log_status(out)
    state.update({k: lg[k] for k in ("time_s", "warnings", "universe_score", "error")})
    if rec is not None:
        state.update(wall_s=rec.get("wall_s"), max_rss_mb=rec.get("max_rss_mb"))
        status = rec.get("status", "running")
        if status == "ok" and lg["status"] == "crash":
            status = "crash"
        if status in ("running", "queued") and not still_alive(rec):
            status, state["error"] = "incomplete", f"{status}, but its process or SLURM job is gone"
        if rec.get("error") and not state["error"]:
            state["error"] = rec["error"]
        if status in ("crash", "killed") and not state["error"]:
            state["error"] = f"exit code {rec.get('returncode')}: {last_lines(out / 'runner.out')}"
        if status == "ok" and "spec" in rec and job.get("args") is not None and rec["spec"] != job_spec(job):
            status = "stale"
        state["status"] = status
        return state
    # no runner.json: a run made by the generator, or by hand
    if lg["status"] is None:
        if gen_fail is not None:
            state.update(status="crash", error=f"exit code {gen_fail} (no log)")
        elif (out / "final_multree.tre").exists():
            state.update(status="ok", error="no log")
        else:
            state.update(status="incomplete", error="no log, no final tree")
        return state
    state["status"] = "crash" if gen_fail is not None and lg["status"] == "ok" else lg["status"]
    if gen_fail is not None and not state["error"]:
        state["error"] = f"exit code {gen_fail}"
    return state


# ================================================================================================
# run / task / sbatch
# ================================================================================================

def select(jobs: list, only: Optional[list]) -> list:
    if not only:
        return jobs
    return [j for j in jobs if any(fnmatch.fnmatch(j["id"], p) or fnmatch.fnmatch(j["config"], p) for p in only)]


def to_run(man: dict, only, force: bool) -> list:
    """The selected jobs that need running: not finished, failed, stale - or all with --force."""
    todo = []
    for j in select(man["jobs"], only):
        st = job_state(j)["status"]
        if (force or st not in ("ok", "running", "queued")) and not can_clear(j, man["root"]):
            print(f"  {j['id']}: {st}, but {j['out']} was not made by this runner - skipped (remove it to rerun)")
        elif force or st not in ("ok", "running", "queued"):
            todo.append(j)
        elif st != "ok":
            print(f"  {j['id']}: {st} elsewhere - skipped (--force to run it again anyway)")
    return todo


def cmd_run(args):
    man = build_experiment(experiment_from_args(args), args.runs_dir)
    path = write_manifest(man)
    todo = to_run(man, args.only, args.force)
    n_sel = len(select(man["jobs"], args.only))
    print(f"Experiment {man['name']}: {len(man['jobs'])} jobs ({n_sel} selected, {len(todo)} to run) in {man['root']}")
    if args.dry_run:
        for j in todo:
            print("  " + shlex.join(job_command(j, j["procs"])))
        return
    if todo:
        width = max(len(j["id"]) for j in todo)
        done = 0
        pool = ThreadPoolExecutor(max_workers=max(1, args.jobs))
        futures = {pool.submit(run_job, j, man["root"]): j for j in todo}
        try:
            for fut in as_completed(futures):
                j = futures[fut]
                done += 1
                try:
                    rec = fut.result()
                    msg = f"{rec['status']:<8} {rec['wall_s']:>9.1f} s"
                except Exception as e:                    # the runner's own failure, not GRANDMA's
                    msg = f"runner error: {e}"
                print(f"[{done:>{len(str(len(todo)))}}/{len(todo)}] {j['id']:<{width}}  {msg}", flush=True)
        except KeyboardInterrupt:
            print("\nInterrupted: stopping the running jobs...", file=sys.stderr)
            for f in futures:
                f.cancel()
            with _LIVE_LOCK:
                for p in list(_LIVE):
                    try:
                        os.killpg(p.pid, signal.SIGKILL) if os.name == "posix" else p.kill()
                    except (ProcessLookupError, PermissionError):
                        pass
            pool.shutdown(wait=True, cancel_futures=True)
            sys.exit(130)
        pool.shutdown()
    if not args.no_report:
        report(path, weights=None, csv=args.csv, pairs=args.pair, only=args.only)


def cmd_task(args):
    """One SLURM array task: the job on line SLURM_ARRAY_TASK_ID of --map (or that index)."""
    man = json.loads(Path(args.manifest).read_text())
    if args.map:
        ids = [l.strip() for l in Path(args.map).read_text().splitlines() if l.strip()]
        job_id = ids[args.index]
        job = next(j for j in man["jobs"] if j["id"] == job_id)
    else:
        job = man["jobs"][args.index]
    procs = int(os.environ.get("SLURM_CPUS_PER_TASK", 0)) or None

    def on_term(signum, frame):                               # time limit / scancel: record it
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, on_term)
    print(f"=== {job['id']}  ({datetime.now():%Y-%m-%d %H:%M:%S}, {socket.gethostname()})", flush=True)
    print("    " + shlex.join(job_command(job, procs or job["procs"])), flush=True)
    rec = run_job(job, man["root"], procs)
    print(f"=== {rec['status']} in {rec['wall_s']:.1f} s (exit code {rec['returncode']}, "
          f"peak memory {rec['max_rss_mb']} MB)", flush=True)
    sys.exit(0 if rec["status"] == "ok" else 1)


def sbatch_script(man: dict, manifest: Path, mapfile: Path, n: int, s: dict) -> str:
    q = shlex.quote
    logs = Path(man["root"]) / "slurm" / "logs"
    lines = ["#!/bin/bash",
             f"#SBATCH --job-name={s.get('job_name', 'grandma-' + man['name'])}",
             f"#SBATCH --array=0-{n - 1}" + (f"%{s['max_parallel']}" if s.get("max_parallel") else ""),
             f"#SBATCH --cpus-per-task={s['cpus']}",
             f"#SBATCH --output={logs}/%x-%A_%a.out"]
    for key, flag in (("mem", "mem"), ("time", "time"), ("partition", "partition"), ("account", "account"),
                      ("qos", "qos"), ("gres", "gres")):
        if s.get(key):
            lines.append(f"#SBATCH --{flag}={s[key]}")
    lines += [f"#SBATCH {x}" for x in s.get("extra", [])]
    lines += ["",
              f"# Written by scripts/runner.py for experiment {man['name']}: array task k runs the job on",
              f"# line k of {mapfile.name}. Resubmit with `runner.py sbatch` (only unfinished jobs are listed).",
              "set -eo pipefail",
              'export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"']
    if s.get("conda_env"):
        lines += ['source "$(conda info --base)/etc/profile.d/conda.sh"', f"conda activate {q(s['conda_env'])}"]
    lines += list(s.get("setup", []))
    scratch = s.get("scratch", "/localscratch")
    lines += ["",
              "# temporary files (GRANDMA's spilled work batches) on node-local scratch, removed at the end",
              f"SCRATCH_ROOT={q(scratch or '')}",
              'if [ -n "$SCRATCH_ROOT" ] && [ -d "$SCRATCH_ROOT" ]; then',
              '    export TMPDIR="$(mktemp -d -p "$SCRATCH_ROOT" grandma.XXXXXX)"',
              "else",
              '    export TMPDIR="$(mktemp -d)"',
              "fi",
              "trap 'rm -rf \"${TMPDIR:?}\"' EXIT",
              "",
              f"{q(s['python'])} {q(str(Path(__file__).resolve()))} task {q(str(manifest))} "
              f'"$SLURM_ARRAY_TASK_ID" --map {q(str(mapfile))}', ""]
    return "\n".join(lines)


def cmd_sbatch(args):
    exp = experiment_from_args(args)
    man = build_experiment(exp, args.runs_dir)
    s = dict(man["slurm"])
    for key in ("partition", "account", "qos", "time", "mem", "gres", "conda_env", "scratch", "job_name"):
        if getattr(args, key) is not None:
            s[key] = getattr(args, key)
    if args.cpus is not None:
        s["cpus"] = args.cpus
    if args.max_parallel is not None:
        s["max_parallel"] = args.max_parallel
    if args.setup:
        s["setup"] = list(s.get("setup", [])) + args.setup
    s.setdefault("cpus", max(j["procs"] for j in man["jobs"]))
    s.setdefault("python", "python" if (s.get("conda_env") or s.get("setup")) else sys.executable)
    s.setdefault("max_array", 1000)
    man["slurm"] = s
    manifest = write_manifest(man)
    todo = to_run(man, args.only, args.force)
    print(f"Experiment {man['name']}: {len(man['jobs'])} jobs, {len(todo)} to submit, in {man['root']}")
    if not todo:
        print("Nothing to submit.")
        return
    sdir = Path(man["root"]) / "slurm"
    (sdir / "logs").mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    chunk = int(s["max_array"])
    scripts, mapfile_of = [], {}
    for k in range(0, len(todo), chunk):
        part = todo[k:k + chunk]
        tag = f"{stamp}" + (f"-{k // chunk + 1}" if len(todo) > chunk else "")
        mapfile = sdir / f"jobs-{tag}.txt"
        mapfile.write_text("\n".join(j["id"] for j in part) + "\n")
        script = sdir / f"{man['name']}-{tag}.sbatch"
        script.write_text(sbatch_script(man, manifest, mapfile, len(part), s))
        script.chmod(0o755)
        scripts.append(script)
        mapfile_of[script] = mapfile
    by_id = {j["id"]: j for j in man["jobs"]}
    sublog = sdir / "submissions.log"
    for script in scripts:
        if args.dry_run or shutil.which("sbatch") is None:
            why = "--dry-run" if args.dry_run else "no sbatch on this machine"
            print(f"  written ({why}): {script}\n  submit with:  sbatch {script}")
            continue
        mapfile = mapfile_of[script]
        ids = mapfile.read_text().split()
        # marked as queued BEFORE submitting (a task may start at once), so that a resubmission
        # skips them; the array id is looked up in submissions.log by the map file's name
        for k, jid in enumerate(ids):
            clear_out(by_id[jid], man["root"])
            Path(by_id[jid]["out"]).mkdir(parents=True)
            (Path(by_id[jid]["out"]) / "runner.json").write_text(json.dumps(
                {"status": "queued", "spec": job_spec(by_id[jid]), "submissions": str(sublog),
                 "map": mapfile.name, "slurm_task": k}, indent=1))
        res = subprocess.run(["sbatch", str(script)], capture_output=True, text=True)
        m = re.search(r"(\d+)", res.stdout)
        if res.returncode != 0 or not m:
            for jid in ids:                                   # take the markers back
                clear_out(by_id[jid], man["root"])
            sys.exit(f"sbatch failed for {script}:\n{res.stdout.strip()}\n{res.stderr.strip()}")
        print(f"  {res.stdout.strip()}  ({script.name})")
        with open(sublog, "a") as fh:
            fh.write(f"{datetime.now().isoformat(timespec='seconds')}\t{m.group(1)}\t{script.name}\t{mapfile.name}\n")
    print(f"Progress and results:  python {sys.argv[0]} report {man['root']}")


# ================================================================================================
# report
# ================================================================================================

def generator_failures(root: Path) -> dict:
    """(dataset, folder name) -> exit code, from a generator batch's own log(s)."""
    exec_dir_name = grandma_helper("exec_dir_name")       # the generator's own folder names
    out = {}
    pat = re.compile(r"Failed to run on (\S+) with args '([^']*)'\. Error code: (-?\d+)")
    for log in root.glob("*.log"):
        for m in pat.finditer(log.read_text(errors="replace")):
            out[(m.group(1), exec_dir_name(m.group(2), GENERATOR_PREFIX))] = int(m.group(3))
    return out


def discover(root: Path) -> dict:
    """A manifest for a folder without one: a generator batch (<root>/<dataset>/out3_*), or any
    <root>/<dataset>/<run> tree of GRANDMA outputs."""
    jobs = []
    for ds_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        runs = sorted(r for r in ds_dir.iterdir() if r.is_dir() and
                      (r.name.startswith(GENERATOR_PREFIX) or main_log(r) or (r / "final_multree.tre").exists()))
        truth = ds_dir / DEFAULT_FILES["truth"]
        for r in runs:
            cfg = r.name[len(GENERATOR_PREFIX):] if r.name.startswith(GENERATOR_PREFIX) else r.name
            jobs.append({"id": f"{ds_dir.name}/{cfg}", "dataset": ds_dir.name, "config": cfg, "tool": "",
                         "out": str(r), "truth": str(truth) if truth.exists() else None, "args": None})
    gen_fail = generator_failures(root)
    known = {(j["dataset"], Path(j["out"]).name) for j in jobs}
    for (ds, name), _ in gen_fail.items():                  # failed before writing anything
        if (ds, name) not in known and (root / ds).is_dir():
            cfg = name[len(GENERATOR_PREFIX):]
            truth = root / ds / DEFAULT_FILES["truth"]
            jobs.append({"id": f"{ds}/{cfg}", "dataset": ds, "config": cfg, "tool": "", "out": str(root / ds / name),
                         "truth": str(truth) if truth.exists() else None, "args": None})
    return {"name": root.name, "root": str(root), "weights": [1, 1, 1], "jobs": jobs, "gen_fail": gen_fail}


def load_runs(target: Path) -> dict:
    if target.is_file() and target.suffix.lower() in (".toml", ".json") and target.name != "manifest.json":
        exp = load_file(target)
        target = Path(expand(exp.get("runs_dir") or DEFAULT_RUNS)).resolve() / exp["name"]
    if target.is_file():
        target = target.parent
    if (target / "manifest.json").exists():
        man = json.loads((target / "manifest.json").read_text())
        man["gen_fail"] = {}
        return man
    if not target.is_dir():
        sys.exit(f"No experiment at {target}")
    return discover(target)


class Measures:
    """multree's measures (as in multree.compare_reticulations.pairwise_compare)."""

    def __init__(self, weights):
        from multree.reticulate_tree import ReticulateTree
        from multree import compare_reticulations
        self.RT, self.cmp, self.weights = ReticulateTree, compare_reticulations, weights
        self._cache = {}
        self.mu_missing = False                      # phylonetwork not installed (said once, in the report)

    @staticmethod
    def pure_newick(path: Path) -> str:
        """The tree with species labels only: copy tags ('|1.1', '*') and internal names dropped."""
        from ete3 import Tree
        t = Tree(Path(path).read_text().strip(), format=1)
        for leaf in t.iter_leaves():
            leaf.name = leaf.name.split("|", 1)[0].replace("*", "")
        return t.write(format=9)

    @staticmethod
    def canon(newick: str) -> str:
        from ete3 import Tree

        def rec(n):
            return n.name if n.is_leaf() else "(" + ",".join(sorted(rec(c) for c in n.children)) + ")"
        return rec(Tree(newick, format=9))

    def tree(self, path: str):
        if path not in self._cache:
            nw = self.pure_newick(Path(path))
            self._cache[path] = (nw, self.RT(nw, is_multree=True))
        return self._cache[path]

    def rets(self, path: str):
        try:
            return self.tree(path)[1].get_reticulation_count()
        except Exception:
            return math.nan

    def distance(self, path_a: str, path_b: str) -> dict:
        """mu, inner, sister and their weighted mean (NaN where not computable)."""
        res = {"mu": math.nan, "inner": math.nan, "sister": math.nan, "distance": math.nan, "note": ""}
        try:
            (_, a), (_, b) = self.tree(path_a), self.tree(path_b)
            la, lb = a.get_reticulation_leaves(), b.get_reticulation_leaves()
            match = self.cmp.run_hungarian_on_groups(la.values(), lb.values())
            res["inner"] = float(self.cmp.match_and_compare(la, lb, precomputed_match=match)["dist"])
            res["sister"] = float(self.cmp.match_and_compare(la, lb, a.get_reticulation_sisters(),
                                                             b.get_reticulation_sisters(), match)["dist"])
        except Exception as e:                       # one bad pair must not stop the table
            res["note"] = f"comparison failed: {type(e).__name__}: {e}"[:160]
            return res
        try:
            res["mu"] = float(a.get_mu_distance(b, normalize=True))
        except ImportError:
            self.mu_missing = True
        except ValueError as e:                      # outside the class the mu-distance is defined on
            res["note"] = f"mu not computable ({str(e).split('.')[0][:80]}): left out"
        parts = [(w, res[k]) for w, k in zip(self.weights, ("mu", "inner", "sister")) if not math.isnan(res[k])]
        if parts and sum(w for w, _ in parts) > 0:
            res["distance"] = sum(w * d for w, d in parts) / sum(w for w, _ in parts)
        return res


def report(target: Path, weights=None, csv=None, pairs=None, only=None) -> None:
    import pandas as pd

    man = load_runs(Path(target))
    weights = list(weights or man.get("weights") or [1, 1, 1])
    jobs = select(man["jobs"], only)
    gen_fail = man.get("gen_fail") or {}
    try:
        meas = Measures(weights)
    except ImportError as e:
        meas = None
        print(f"(no tree measures: {e})")

    rows = []
    for j in jobs:
        st = job_state(j, gen_fail.get((j["dataset"], Path(j["out"]).name)))
        row = {"dataset": j["dataset"], "tool": j.get("tool", ""), "config": j["config"], **st,
               "rets": math.nan, "true_rets": math.nan, "mu": math.nan, "inner": math.nan,
               "sister": math.nan, "distance": math.nan, "note": "", "out": j["out"]}
        final = Path(j["out"]) / "final_multree.tre"
        if st["status"] == "ok" and final.exists() and meas:
            row["rets"] = meas.rets(str(final))
            if j.get("truth"):
                row["true_rets"] = meas.rets(j["truth"])
                row.update(meas.distance(j["truth"], str(final)))
        elif st["status"] == "ok" and not final.exists():
            spec = " ".join(j.get("args") or []) + " " + j["config"]
            if not any(m in spec for m in NO_TREE_MODES):
                row["note"] = "no final tree"
        rows.append(row)
    if not rows:
        sys.exit("No runs to report.")

    df = pd.DataFrame(rows)
    df["note"] = df["note"].fillna("")
    for col in ("time_s", "wall_s", "max_rss_mb", "warnings", "universe_score", "rets", "true_rets",
                "mu", "inner", "sister", "distance"):         # all-None columns would stay 'object'
        df[col] = pd.to_numeric(df[col], errors="coerce")
    multi_tool = df["tool"].nunique() > 1
    df["run"] = (df["tool"] + "." + df["config"]) if multi_tool else df["config"]
    out_csv = Path(csv) if csv else DEFAULT_RESULTS / f"{man['name']}.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.drop(columns=["run"]).to_csv(out_csv, index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 70)
    order = list(dict.fromkeys(df["run"]))
    datasets = list(dict.fromkeys(df["dataset"]))
    has_truth = df["distance"].notna().any()

    g = df.groupby("run", sort=False)
    count = lambda s, v: (s == v).sum()
    summary = pd.DataFrame({
        "runs": g.size(),
        "ok": g["status"].apply(count, v="ok"),
        "crash": g["status"].apply(count, v="crash"),
        "timeout": g["status"].apply(count, v="timeout"),
        "other": g["status"].apply(lambda s: (~s.isin(["ok", "crash", "timeout"])).sum()),
        "time mean (s)": g["time_s"].mean().round(2),
        "time max (s)": g["time_s"].max().round(2),
        "peak MB": g["max_rss_mb"].max().round(0),
        "warn.": g["warnings"].sum(min_count=1),
        "rets": g["rets"].mean().round(2),
    })
    if has_truth:
        summary["mu"] = g["mu"].mean().round(3)
        summary["inner"] = g["inner"].mean().round(3)
        summary["sister"] = g["sister"].mean().round(3)
        summary[f"distance (w={'/'.join(f'{w:g}' for w in weights)})"] = g["distance"].mean().round(3)
        summary["exact (d=0)"] = g["distance"].apply(lambda s: f"{(s == 0).sum()}/{s.notna().sum()}" if s.notna().any() else "")
    summary = summary.loc[order].dropna(axis=1, how="all")
    print(f"\n=== {man['name']}: {len(datasets)} datasets x {len(order)} configurations "
          f"(times from GRANDMA's logs; means over the datasets) ===")
    print(summary.to_string())

    if len(datasets) <= 40:
        def pivot(col, title, digits):
            piv = df.pivot_table(index="run", columns="dataset", values=col, aggfunc="first")
            if piv.empty:
                return
            piv = piv.reindex(index=[r for r in order if r in piv.index], columns=[d for d in datasets if d in piv.columns])
            print(f"\n=== {title} ===")
            print(piv.round(digits).to_string(na_rep="-"))
        if has_truth:
            pivot("distance", "Distance to the true tree (0 = identical by these measures)", 3)
        pivot("time_s", "Run time (s)", 2)
    else:
        print(f"\n({len(datasets)} datasets: per-dataset tables are in the CSV)")

    for a, b in pairs or []:
        compare_pair(df, a, b, meas)

    if meas and meas.mu_missing:
        print("\n(mu is left out of the distances: it needs phylonetwork - pip install phylonetwork==2.2.2, "
              "Python < 3.12)")
    counts = df["status"].value_counts().to_dict()
    bad = df[(df["status"] != "ok") | (df["note"] != "")]
    if not bad.empty:
        print("\n=== Not ok, or with a note ===")
        print(bad[["dataset", "run", "status", "error", "note"]].to_string(index=False))
    print(f"\nStatus: {', '.join(f'{k} {v}' for k, v in sorted(counts.items()))}.   All rows: {out_csv}")


def compare_pair(df, a: str, b: str, meas) -> None:
    """Config A against config B on each dataset: same final tree? distance between them, time ratio."""
    import pandas as pd
    rows = []
    for ds in dict.fromkeys(df["dataset"]):
        ra = df[(df["dataset"] == ds) & (df["run"] == a)]
        rb = df[(df["dataset"] == ds) & (df["run"] == b)]
        if ra.empty or rb.empty:
            continue
        ra, rb = ra.iloc[0], rb.iloc[0]
        row = {"dataset": ds, f"{a}": ra["status"], f"{b}": rb["status"], "same tree": "", "distance": math.nan,
               "time ratio (B/A)": math.nan}
        fa, fb = Path(ra["out"]) / "final_multree.tre", Path(rb["out"]) / "final_multree.tre"
        if meas and fa.exists() and fb.exists():
            row["same tree"] = "yes" if meas.canon(meas.pure_newick(fa)) == meas.canon(meas.pure_newick(fb)) else "no"
            row["distance"] = meas.distance(str(fa), str(fb))["distance"]
        if ra["time_s"] and rb["time_s"]:
            row["time ratio (B/A)"] = rb["time_s"] / ra["time_s"]
        rows.append(row)
    if not rows:
        print(f"\n(no dataset has both {a} and {b}; configurations are: {', '.join(dict.fromkeys(df['run']))})")
        return
    t = pd.DataFrame(rows)
    same = (t["same tree"] == "yes").sum()
    print(f"\n=== {a} (A) vs {b} (B): same final MUL-tree on {same}/{len(t)} datasets ===")
    print(t.round(3).to_string(index=False, na_rep="-"))


def cmd_report(args):
    report(Path(args.runs), weights=args.weights, csv=args.csv, pairs=args.pair, only=args.only)


# ================================================================================================
# command line
# ================================================================================================

def main(argv=None):
    ap = argparse.ArgumentParser(prog="runner.py", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def experiment_args(p):
        p.add_argument("experiment", nargs="?", help="experiment file (TOML or JSON)")
        p.add_argument("--name", help="experiment name (runs/<name>, results/<name>.csv)")
        p.add_argument("--data", action="append", metavar="FOLDER",
                       help="dataset folder(s), wildcards allowed (repeatable); replaces the file's datasets")
        p.add_argument("--truth", help="true tree file name inside each --data folder (default true_mul_tree.tre)")
        p.add_argument("--config", action="append", metavar="NAME=ARGS",
                       help='a configuration, e.g. split="-m split" (repeatable); replaces the file\'s configs')
        p.add_argument("--common", help="arguments added to every configuration")
        p.add_argument("--procs", type=int, help="GRANDMA -p per job (default 1, or the file's)")
        p.add_argument("--timeout", help="per job, e.g. 3600, 90m, 12h")
        p.add_argument("--runs-dir", help=f"where experiments go (default {DEFAULT_RUNS})")
        p.add_argument("--out", help="output folder per job, a template: {name}, {dataset}, {basename}, {config}, "
                                     "{tool}, {run}; relative = inside runs/<name> (default {name}/{run})")
        p.add_argument("--only", action="append", metavar="PATTERN",
                       help="only jobs whose id (dataset/config) or config matches (wildcards; repeatable)")
        p.add_argument("--force", action="store_true", help="rerun finished jobs too")

    p = sub.add_parser("run", help="run the jobs here", description="Run the jobs on this machine, then report.")
    experiment_args(p)
    p.add_argument("-j", "--jobs", type=int, default=1, help="jobs at a time (default 1; each uses --procs)")
    p.add_argument("--dry-run", action="store_true", help="print the commands only")
    p.add_argument("--no-report", action="store_true", help="skip the report at the end")
    p.add_argument("--pair", nargs=2, action="append", metavar=("A", "B"), help="compare two configurations in the report")
    p.add_argument("--csv", help="where the report writes all rows (default results/<name>.csv)")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("sbatch", help="run the jobs as a SLURM array",
                       description="Write a SLURM array script for the jobs not yet done, and submit it "
                                   "(options override the file's [slurm] table).")
    experiment_args(p)
    for key, hlp in (("partition", "partition"), ("account", "account"), ("qos", "QOS"),
                     ("time", "time limit per job, e.g. 1-00:00:00"), ("mem", "memory per job, e.g. 32G"),
                     ("gres", "generic resources"), ("conda_env", "conda environment to activate"),
                     ("scratch", "node-local scratch root for TMPDIR (default /localscratch, if present)"),
                     ("job_name", "SLURM job name (default grandma-<name>)")):
        p.add_argument(f"--{key.replace('_', '-')}", dest=key, help=hlp)
    p.add_argument("--cpus", type=int, help="CPUs per job = GRANDMA -p (default: the jobs' procs)")
    p.add_argument("--max-parallel", type=int, help="at most this many array tasks at once (%%N)")
    p.add_argument("--setup", action="append", metavar="LINE", help="shell line run before the job (repeatable)")
    p.add_argument("--dry-run", action="store_true", help="write the script, do not submit")
    p.set_defaults(func=cmd_sbatch)

    p = sub.add_parser("report", help="status and comparison table",
                       description="Status, run time, memory, reticulations and distance to the true tree.")
    p.add_argument("runs", help="runs/<name>, the experiment file, or a generator output folder")
    p.add_argument("--weights", type=float, nargs=3, metavar=("MU", "INNER", "SISTER"),
                   help="weights of the three measures in the combined distance (default 1 1 1)")
    p.add_argument("--pair", nargs=2, action="append", metavar=("A", "B"), help="compare two configurations")
    p.add_argument("--only", action="append", metavar="PATTERN", help="only these jobs (as for run)")
    p.add_argument("--csv", help="where to write all rows (default results/<name>.csv)")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("task", help=argparse.SUPPRESS)     # one array task (used by the sbatch script)
    p.add_argument("manifest")
    p.add_argument("index", type=int)
    p.add_argument("--map")
    p.set_defaults(func=cmd_task)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
