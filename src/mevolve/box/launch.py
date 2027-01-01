"""Launch a program in the agent box under Slurm (#91).

A run config (JSON) names the image, the payload, the run directory, the dollar cap, the key
file, the program, its Slurm size and (for tiered data) the tier file. The launcher checks the
payload against its manifest and the tier file, then writes an sbatch script that:

1. starts the host-side proxy (``proxy.py``) on a unix socket in node-local temp, holding the key;
2. copies the payload to node-local temp and re-checks the copy against what was checked at
   submission (``recheck``), so an edit after submission cannot reach the box;
3. runs ``apptainer exec --containall --no-mount home,tmp,bind-paths --net --network none`` with
   only that copy (read-only), this code (read-only), the socket directory and the output
   directory bound in;
4. inside, ``inbox.sh`` starts the relay, runs the self-test, and only then the program.

A run may continue an earlier box run (``continue_from``: that run's results folder). The launcher
accepts it only if the earlier run's box saw the same mice (the same tiers, or the same untiered
payload), copies its top-level ``.json`` files into ``host/continue_from``, scans
them like a payload, and records their digests; the job re-checks a node-local copy and binds it
read-only at ``/box/prev``. Passing that folder to the program (e.g. ``--continue_from_dir``) is
the run config's job.

The run directory has two parts: ``out/`` is bound into the box (read-write); ``host/`` is not, and
holds what the box must not be able to change: the ledger (and so the dollar cap), the proxy log,
``launch.json`` and the sbatch script. The key never enters the script, the box or the Slurm log.

    python -m mevolve.box.launch run.json            # write RUN/host/box.sbatch and submit it
    python -m mevolve.box.launch run.json --dry-run  # write it and print it, submit nothing
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

try:
    from . import selftest
except ImportError:                     # run as a script in the job
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import selftest

CODE = Path(__file__).resolve().parent
PREV = "/box/prev"                      # an earlier run's results, read-only, for a run that continues it
PREV_SUFFIXES = (".json",)              # what is carried over: no folders, links, tables or logs
BOX_ENV = {
    "ANTHROPIC_BASE_URL": "http://127.0.0.1:8765",
    "ANTHROPIC_API_KEY": "box-no-key",
    "BOX_HOME": "/box/out/home",        # inbox.sh exports it as HOME: apptainer ignores --env HOME
    "CLAUDE_CONFIG_DIR": "/box/out/home/.claude",
    "TMPDIR": "/tmp",                   # a fresh node-local dir; the image's own /tmp is read-only
    "MPLCONFIGDIR": "/box/out/home/.matplotlib",
    "PYTHONNOUSERSITE": "1",
    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",   # Claude Code: no telemetry or update checks
    "DISABLE_AUTOUPDATER": "1",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _symlinks(root: Path) -> list[str]:
    """The links in a payload tree, the root included. A link passes a digest check on the host but
    shows the box whatever it points to later, so a payload holds real files only."""
    found = [str(root)] if root.is_symlink() else []
    for d, dirs, files in os.walk(root):
        found += [str(Path(d, n).relative_to(root)) for n in dirs + files if Path(d, n).is_symlink()]
    return found


def verify_payload(payload: Path) -> dict:
    """Refuse a payload whose files differ from ``manifest.json``, that holds unlisted files, or that
    holds symlinks."""
    payload = Path(payload)
    if links := _symlinks(payload):
        raise ValueError(f"payload holds symlinks: {links}")
    if problems := selftest.check_control_files(payload):
        raise ValueError(f"payload control files: {problems}")
    manifest = json.loads((payload / "manifest.json").read_text())
    listed = manifest["files"]
    present = {str(p.relative_to(payload)) for p in payload.rglob("*") if p.is_file()} - {"manifest.json"}
    if extra := sorted(present - set(listed)):
        raise ValueError(f"payload files not in the manifest: {extra}")
    for name, digest in listed.items():
        if not (payload / name).is_file():
            raise ValueError(f"payload file missing: {name}")
        if _sha256(payload / name) != digest:
            raise ValueError(f"payload file differs from its manifest digest: {name}")
    return manifest


def _ids(tier) -> set[str]:
    """A tier's subject IDs, whether stored as a list or as named cohorts of lists."""
    if isinstance(tier, dict):
        return {str(s) for cohort in tier.values() for s in cohort}
    return {str(s) for s in tier}


def check_config(cfg: dict) -> None:
    """A run must name its tier file (or say its data have no tiers), and a positive, finite cap."""
    if "tiers" not in cfg and not cfg.get("untiered"):
        raise ValueError("the run config names no tiers; add 'tiers', or 'untiered': true")
    cap = cfg.get("cap_usd")
    if isinstance(cap, bool) or not isinstance(cap, (int, float)) or not math.isfinite(cap) or cap <= 0:
        raise ValueError(f"cap_usd must be a positive, finite number of dollars, not {cap!r}")


def check_partition(spec: dict, freeze: dict) -> dict[str, str]:
    """The tier file belongs to this data freeze, and its tiers split each freeze pool exactly.
    Returns the freeze's session-to-mouse map, read from a sessions table checked against the
    freeze manifest's own digest."""
    import pandas as pd
    fdir = Path(freeze["dir"])
    digest = _sha256(fdir / "manifest.json")
    if not digest == freeze["manifest_sha256"] == spec.get("freeze_manifest_sha256"):
        raise ValueError("the tier file, the run config and the data freeze name different freeze manifests")
    listed = json.loads((fdir / "manifest.json").read_text()).get("files", {}).get("sessions.parquet")
    if listed != _sha256(fdir / "sessions.parquet"):
        raise ValueError("the freeze's sessions.parquet differs from the digest in its manifest")
    sessions = pd.read_parquet(fdir / "sessions.parquet", columns=["subject_id", "session_id", "pool"])
    if set(sessions.pool) != set(freeze["pools"]):
        raise ValueError(f"the run config splits freeze pools {sorted(freeze['pools'])}, but the freeze "
                         f"has pools {sorted(set(sessions.pool))}")
    for pool, tier_names in freeze["pools"].items():
        mice = {str(s) for s in sessions.loc[sessions.pool == pool, "subject_id"]}
        tiers = [_ids(spec[t]) for t in tier_names]
        union = set().union(*tiers)
        if union != mice or sum(map(len, tiers)) != len(union):
            raise ValueError(f"tiers {tier_names} do not split freeze pool '{pool}' exactly")
    return dict(zip(sessions.session_id.astype(str), sessions.subject_id.astype(str)))


def _id_tiers(spec: dict) -> dict[str, set[str]]:
    """The tier file's tiers: every key that holds a list of IDs, or named cohorts of such lists.
    Other keys (``_meta``, ``sizes``, ``snapshot``, the freeze digest) are not tiers."""
    def id_list(v) -> bool:
        return isinstance(v, list) and all(isinstance(x, (str, int)) and not isinstance(x, bool) for x in v)
    return {k: _ids(v) for k, v in spec.items()
            if id_list(v) or (isinstance(v, dict) and v and all(map(id_list, v.values())))}


def check_tiers(payload: Path, tiers: dict) -> None:
    """Refuse a payload whose allowed mice are not exactly the allowed tier of the tier file, or
    whose forbidden list is not exactly the mice of every other tier. Independent of the payload's
    producer, and of the run config's own list of forbidden tiers. With ``tiers["freeze"]``, also
    check that the tiers split every pool of the data freeze exactly, and that the forbidden list
    holds every freeze mouse that is not allowed."""
    path = Path(tiers["file"])
    if _sha256(path) != tiers["sha256"]:
        raise ValueError(f"tier file differs from the run config's sha256: {path}")
    spec = json.loads(path.read_text())
    all_tiers = _id_tiers(spec)
    if tiers["allowed"] not in all_tiers:
        raise ValueError(f"the tier file has no tier '{tiers['allowed']}'")
    others = sorted(set(all_tiers) - {tiers["allowed"]})
    if "forbidden" in tiers and sorted(tiers["forbidden"]) != others:
        raise ValueError(f"tiers.forbidden must name every other tier of the tier file: {others}")
    owner = check_partition(spec, tiers["freeze"]) if "freeze" in tiers else None
    lists = json.loads((Path(payload) / "box_lists.json").read_text())
    allowed = {str(s) for s in lists["allowed"]["subject_id"]}
    if both := allowed & {str(s) for s in lists["forbidden_subject_ids"]}:
        raise ValueError(f"{len(both)} mice are both allowed and forbidden in box_lists.json")
    if both := all_tiers[tiers["allowed"]] & set().union(*(all_tiers[t] for t in others)):
        raise ValueError(f"{len(both)} mice are in both the allowed tier and a forbidden tier")
    if allowed != _ids(spec[tiers["allowed"]]):
        raise ValueError(f"payload's allowed mice are not the '{tiers['allowed']}' tier")
    if sessions := lists["allowed"].get("session_id"):
        if owner is None:
            raise ValueError("allowed session IDs need tiers.freeze, to check which mice they belong to")
        if foreign := [s for s in map(str, sessions) if owner.get(s) not in allowed]:
            raise ValueError(f"{len(foreign)} allowed session IDs are not sessions of allowed mice, "
                             f"e.g. {foreign[:3]}")
    expected = set().union(*(all_tiers[t] for t in others))
    if owner is not None:
        expected |= set(owner.values()) - allowed       # every freeze mouse that is not allowed
    listed = {str(s) for s in lists["forbidden_subject_ids"]}
    if missing := expected - listed:
        raise ValueError(f"forbidden list misses {len(missing)} mice of tiers {others}")
    if extra := listed - expected:
        raise ValueError(f"forbidden list holds {len(extra)} IDs not in the forbidden tiers")


def claim(run_dir) -> None:
    """Claim ``run_dir`` for one launch, atomically: two launches on one run_dir would share a
    ledger file but count spend apart, and so pass the cap together."""
    host = Path(run_dir) / "host"
    host.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(host / "claim.json", os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        raise ValueError(f"{run_dir} was already used by an earlier launch: use a new run_dir") from None
    with os.fdopen(fd, "w") as f:
        json.dump({"claimed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "pid": os.getpid()}, f)


def check_fresh_out(run_dir) -> None:
    """Refuse a run whose ``out/`` already holds files: it is bound read-write into the box, and an
    earlier run's tables or scores (perhaps on another tier) would bypass the payload checks."""
    out = Path(run_dir) / "out"
    if out.is_dir() and any(out.iterdir()):
        raise ValueError(f"{out} is not empty: use a new run_dir")


def continue_files(cfg: dict) -> dict[str, str]:
    """The files a continuing run carries over, by name, with their digests. ``continue_from`` must
    be a folder inside an earlier box run's ``out/`` whose box saw the same mice as this run, and
    the files must hold no held-out mouse IDs."""
    src = Path(cfg["continue_from"]).resolve()
    if not src.is_dir():
        raise ValueError(f"continue_from is not a folder: {src}")
    earlier = next((a.parent for a in src.parents if a.name == "out"
                    and (a.parent / "host" / "launch.json").is_file()), None)
    if earlier is None:
        raise ValueError(f"continue_from is not inside an earlier box run's out/: {src}")
    prior = json.loads((earlier / "host" / "launch.json").read_text())
    if "tiers" in cfg or "tiers" in prior["config"]:
        same = prior["config"].get("tiers") == cfg.get("tiers")
    else:
        same = prior["payload_manifest_sha256"] == _sha256(Path(cfg["payload"]) / "manifest.json")
    if not same:
        raise ValueError(f"continue_from comes from a run whose box saw other mice: {earlier}")
    files = {p.name: _sha256(p) for p in sorted(src.iterdir())
             if p.is_file() and not p.is_symlink() and p.suffix in PREV_SUFFIXES}
    if not files:
        raise ValueError(f"continue_from holds no .json files: {src}")
    with tempfile.TemporaryDirectory() as tmp:
        for name in files:
            shutil.copyfile(src / name, Path(tmp) / name)
        _scan_prev(Path(tmp), Path(cfg["payload"]) / "box_lists.json")
    return files


def _scan_prev(prev: Path, lists: Path) -> None:
    """Refuse carried-over files that name a held-out mouse."""
    allowed, forbidden = selftest.load_lists(lists)
    if problems := selftest.check_payload(prev, allowed, forbidden):
        raise ValueError(f"continue_from scan: {problems[:5]}{' ...' if len(problems) > 5 else ''}")


def stage_continue(cfg: dict, files: dict[str, str]) -> None:
    """Copy the carried-over files into ``host/continue_from``, as checked at submission."""
    src, dst = Path(cfg["continue_from"]).resolve(), Path(cfg["run_dir"]) / "host" / "continue_from"
    dst.mkdir()
    for name, digest in files.items():
        shutil.copyfile(src / name, dst / name)
        if _sha256(dst / name) != digest:
            raise ValueError(f"continue_from file changed while it was copied: {name}")


def record(cfg: dict) -> dict:
    """What the launcher checked at submission, written to ``host/launch.json``. The job re-checks
    its copies of the payload and the image against it (``recheck``) before the box starts."""
    payload = Path(cfg["payload"])
    git = subprocess.run(["git", "-C", str(CODE), "rev-parse", "HEAD"], capture_output=True,
                         text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", str(CODE), "status", "--porcelain", "--", "."],
                                capture_output=True, text=True).stdout.strip())
    if not Path(cfg["image"]).is_file():
        raise ValueError(f"image not found: {cfg['image']}")
    return {"config": cfg, "mevolve_git_sha": git, "box_code_dirty": dirty,
            "image_sha256": _sha256(Path(cfg["image"])),
            "payload_manifest_sha256": _sha256(payload / "manifest.json")}


def recheck(rec: dict, payload: Path, image: Path | None = None, prev: Path | None = None) -> None:
    """Refuse a payload copy, an image copy or a carried-over copy (``prev``) that differs from what
    was checked at submission."""
    check_fresh_out(rec["config"]["run_dir"])
    if image is not None and _sha256(Path(image)) != rec["image_sha256"]:
        raise ValueError("the image changed after submission")
    if _sha256(Path(payload) / "manifest.json") != rec["payload_manifest_sha256"]:
        raise ValueError("payload manifest changed after submission")
    verify_payload(payload)
    if "tiers" in rec["config"]:
        check_tiers(payload, rec["config"]["tiers"])
    lists = Path(payload) / "box_lists.json"
    allowed, forbidden = selftest.load_lists(lists)
    if problems := selftest.check_payload(payload, allowed, forbidden, selftest.load_id_free(lists)):
        raise ValueError(f"payload scan: {problems[:5]}{' ...' if len(problems) > 5 else ''}")
    if "continue_files" in rec:
        if prev is None:
            raise ValueError("this run continues an earlier one: the job must check its copy (--prev)")
        present = {p.name for p in Path(prev).iterdir()}
        if present != set(rec["continue_files"]) or any(
                _sha256(Path(prev) / n) != d for n, d in rec["continue_files"].items()):
            raise ValueError("the carried-over files changed after submission")
        _scan_prev(Path(prev), lists)


def seal(payload: Path) -> None:
    """Take the forbidden list out of the checked copy, so the box never holds held-out IDs."""
    (Path(payload) / "box_lists.json").unlink()


def watch_cap(stop: Path) -> str:
    """Bash that stops the box once the proxy marks the run stopped (the cap is spent, or the API
    keeps refusing for its usage limit). AutoDiscovery would otherwise retry its refused requests
    until the Slurm time limit, holding the node."""
    return f"""while kill -0 $BOX 2>/dev/null; do
  if [ -e {shlex.quote(str(stop))} ]; then
    echo "[box] the proxy stopped the run (dollar cap reached, or the API's usage limit): stopping the program" >&2
    kill -TERM $BOX 2>/dev/null || true
    for _ in $(seq 20); do kill -0 $BOX 2>/dev/null || break; sleep 1; done
    kill -KILL $BOX 2>/dev/null || true
    break
  fi
  sleep 5
done"""


def sbatch_script(cfg: dict) -> str:
    """The sbatch script for one box run. ``cfg`` is the run config (see the module doc)."""
    out = Path(cfg["run_dir"]) / "out"
    host = Path(cfg["run_dir"]) / "host"
    py = cfg.get("host_python", sys.executable)
    s = cfg["slurm"]
    absent = cfg.get("absent") or ["/allen", str(Path.home()),
                                   str(Path(cfg["key_file"]).expanduser().parent)]
    env = {**BOX_ENV, **cfg.get("env", {}), "BOX_ABSENT": " ".join(absent)}
    env_flag = ",".join(f"{k}={v}" for k, v in env.items())
    program = " ".join(shlex.quote(str(a)) for a in cfg["program"])
    q = shlex.quote
    cont = bool(cfg.get("continue_from"))
    prev_copy = (f'mkdir "$STAGE/prev"\ncp --no-preserve=mode,ownership {q(str(host / "continue_from"))}/* '
                 f'"$STAGE/prev"/\nchmod -R u+rwX,go-rwx "$STAGE/prev"\n') if cont else ""
    prev_check = ' --prev "$STAGE/prev"' if cont else ""
    prev_bind = f'  --bind "$STAGE/prev":{PREV}:ro \\\n' if cont else ""
    return f"""#!/bin/bash
#SBATCH --job-name=box-{cfg['name']}
#SBATCH --partition={s['partition']}
#SBATCH --ntasks=1
#SBATCH --cpus-per-task={s['cpus']}
#SBATCH --mem={s['mem']}
#SBATCH --time={s['time']}
# Agent box run (MEvolve #91). Never turn on shell tracing here: the proxy reads the key file.
set -euo pipefail
SOCK=$(mktemp -d "${{TMPDIR:-/tmp}}/box-sock.XXXXXX")
STAGE=$(mktemp -d "${{TMPDIR:-/tmp}}/box-stage.XXXXXX")
trap 'rm -rf "$SOCK" "$STAGE"' EXIT
# The box gets a node-local copy of the payload (links dereferenced), re-checked against what was checked at submission.
# /allen grants access by ACL with mode 000; a copy keeps the mode, not the ACL, so reset it.
cp -rL --no-preserve=mode,ownership {q(str(cfg['payload']))} "$STAGE/payload"
chmod -R u+rwX,go-rwx "$STAGE/payload"
# The image too: the box runs a node-local copy whose digest is the one recorded at submission.
cp --no-preserve=mode,ownership {q(str(cfg['image']))} "$STAGE/image.sif"
{prev_copy}{q(py)} {q(str(CODE / 'launch.py'))} --recheck {q(str(host / 'launch.json'))} --payload "$STAGE/payload" \\
  --image "$STAGE/image.sif"{prev_check}
{q(py)} {q(str(CODE / 'proxy.py'))} --socket "$SOCK/api.sock" --key-file {q(str(cfg['key_file']))} \\
  --ledger {q(str(host / 'ledger.jsonl'))} --cap-usd {float(cfg['cap_usd'])} \\
  --stop-file {q(str(host / 'cap_reached'))} > {q(str(host / 'proxy.log'))} 2>&1 &
PROXY=$!
trap 'kill $PROXY 2>/dev/null || true; wait $PROXY 2>/dev/null || true; rm -rf "$SOCK" "$STAGE"' EXIT
mkdir "$STAGE/tmp"
# Apptainer reads binds, mounts and container variables from APPTAINER_* / SINGULARITY_* (and their
# ENV forms) even under --containall: clear every one, except where it keeps its own cache.
for v in $(compgen -e); do case "$v" in APPTAINER_CACHEDIR|APPTAINER_TMPDIR|SINGULARITY_CACHEDIR) ;; APPTAINER*|SINGULARITY*) unset "$v" ;; esac; done
for _ in $(seq 50); do [ -S "$SOCK/api.sock" ] && break; sleep 0.2; done
apptainer exec --containall --no-mount home,tmp,bind-paths --net --network none \\
  --bind "$SOCK":/box/sock \\
  --bind {q(str(CODE))}:/box/code:ro \\
  --bind "$STAGE/payload":/box/data:ro \\
{prev_bind}  --bind {q(str(out))}:/box/out \\
  --bind "$STAGE/tmp":/tmp \\
  --env {q(env_flag)} \\
  "$STAGE/image.sif" \\
  /bin/bash /box/code/inbox.sh {program} &
BOX=$!
{watch_cap(host / 'cap_reached')}
wait $BOX
"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config", type=Path, nargs="?")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--recheck", type=Path, help="inside the job: a launch.json to re-check against")
    ap.add_argument("--payload", type=Path, help="with --recheck: the payload copy to check")
    ap.add_argument("--image", type=Path, help="with --recheck: the image copy to check")
    ap.add_argument("--prev", type=Path, help="with --recheck: the copy of the carried-over files")
    a = ap.parse_args(argv)
    if a.recheck:
        recheck(json.loads(a.recheck.read_text()), a.payload, a.image, a.prev)
        seal(a.payload)
        print(f"[launch] payload copy re-checked and scanned: {a.payload}", flush=True)
        return 0
    cfg = json.loads(a.config.read_text())
    check_config(cfg)
    cfg["payload"] = str(Path(cfg["payload"]).resolve())   # a symlinked root names its target once
    # the job's shell never expands a quoted "~": name the key file and the image by full path
    for k in ("key_file", "image"):
        cfg[k] = str(Path(cfg[k]).expanduser().resolve())
    if not Path(cfg["key_file"]).is_file():
        raise ValueError(f"key file not found: {cfg['key_file']}")
    if (Path(cfg["run_dir"]) / "host" / "claim.json").exists():
        raise ValueError(f"{cfg['run_dir']} was already claimed by a launch: use a new run_dir")
    check_fresh_out(cfg["run_dir"])
    manifest = verify_payload(Path(cfg["payload"]))
    if "tiers" in cfg:
        check_tiers(Path(cfg["payload"]), cfg["tiers"])
    extra = {"payload_files": len(manifest["files"])}
    if cfg.get("continue_from"):
        cfg["continue_from"] = str(Path(cfg["continue_from"]).resolve())
        extra["continue_files"] = continue_files(cfg)
    rec = json.dumps({**record(cfg), **extra}, indent=1)
    if a.dry_run:                         # print only: a preview writes nothing a job could read
        print(rec)
        print(sbatch_script(cfg))
        return 0
    claim(cfg["run_dir"])
    host = Path(cfg["run_dir"]) / "host"
    for d in (host, Path(cfg["run_dir"]) / "out"):
        d.mkdir(parents=True, exist_ok=True)
    if cfg.get("continue_from"):
        stage_continue(cfg, json.loads(rec)["continue_files"])
    (host / "launch.json").write_text(rec)
    script = host / "box.sbatch"
    script.write_text(sbatch_script(cfg))
    log = Path(cfg.get("log_dir", "~/logfile")).expanduser() / f"box-{cfg['name']}-%j.log"
    log.parent.mkdir(parents=True, exist_ok=True)      # Slurm cannot open a log in a missing folder
    res = subprocess.run(["sbatch", "--parsable", f"--output={log}", f"--error={log}", str(script)],
                         capture_output=True, text=True)
    print(res.stdout.strip() or res.stderr.strip())
    return res.returncode


if __name__ == "__main__":
    sys.exit(main())
