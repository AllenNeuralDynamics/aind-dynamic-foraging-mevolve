"""Launch a program in the agent box under Slurm (#91).

A run config (JSON) names the image, the payload, the run directory, the dollar cap, the key
file, the program, its Slurm size and (for tiered data) the tier file. The launcher checks the
payload against its manifest and the tier file, then writes an sbatch script that:

1. starts the host-side proxy (``proxy.py``) on a unix socket in node-local temp, holding the key;
2. runs ``apptainer exec --containall --no-mount home,tmp,bind-paths --net --network none`` with
   only the payload (read-only), this code (read-only), the socket directory and the output
   directory bound in;
3. inside, ``inbox.sh`` starts the relay, runs the self-test, and only then the program.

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
import shlex
import subprocess
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent
BOX_ENV = {
    "ANTHROPIC_BASE_URL": "http://127.0.0.1:8765",
    "ANTHROPIC_API_KEY": "box-no-key",
    "BOX_HOME": "/box/out/home",        # inbox.sh exports it as HOME: apptainer ignores --env HOME
    "CLAUDE_CONFIG_DIR": "/box/out/home/.claude",
    "TMPDIR": "/tmp",                   # bound to OUT/tmp; the image's own /tmp is read-only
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


def verify_payload(payload: Path) -> dict:
    """Refuse a payload whose files differ from ``manifest.json``, or that holds unlisted files."""
    payload = Path(payload)
    manifest = json.loads((payload / "manifest.json").read_text())
    listed = manifest["files"]
    present = {str(p.relative_to(payload)) for p in payload.rglob("*")
               if p.is_file() and p.name != "manifest.json"}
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
    """A run must name its tier file, or say explicitly that its data have no tiers."""
    if "tiers" not in cfg and not cfg.get("untiered"):
        raise ValueError("the run config names no tiers; add 'tiers', or 'untiered': true")


def check_partition(spec: dict, freeze: dict) -> None:
    """The tier file belongs to this data freeze, and its tiers split each freeze pool exactly."""
    import pandas as pd
    fdir = Path(freeze["dir"])
    digest = _sha256(fdir / "manifest.json")
    if not digest == freeze["manifest_sha256"] == spec.get("freeze_manifest_sha256"):
        raise ValueError("the tier file, the run config and the data freeze name different freeze manifests")
    sessions = pd.read_parquet(fdir / "sessions.parquet", columns=["subject_id", "pool"])
    for pool, tier_names in freeze["pools"].items():
        mice = {str(s) for s in sessions.loc[sessions.pool == pool, "subject_id"]}
        tiers = [_ids(spec[t]) for t in tier_names]
        union = set().union(*tiers)
        if union != mice or sum(map(len, tiers)) != len(union):
            raise ValueError(f"tiers {tier_names} do not split freeze pool '{pool}' exactly")


def check_tiers(payload: Path, tiers: dict) -> None:
    """Refuse a payload whose allowed mice are not exactly the allowed tier of the tier file, or
    whose forbidden list misses a mouse of the other tiers. Independent of the payload's producer.
    With ``tiers["freeze"]``, also check that the tiers split the data freeze's pools exactly."""
    path = Path(tiers["file"])
    if _sha256(path) != tiers["sha256"]:
        raise ValueError(f"tier file differs from the run config's sha256: {path}")
    spec = json.loads(path.read_text())
    if "freeze" in tiers:
        check_partition(spec, tiers["freeze"])
    lists = json.loads((Path(payload) / "box_lists.json").read_text())
    allowed = {str(s) for s in lists["allowed"]["subject_id"]}
    if allowed != _ids(spec[tiers["allowed"]]):
        raise ValueError(f"payload's allowed mice are not the '{tiers['allowed']}' tier")
    missing = set().union(*(_ids(spec[t]) for t in tiers["forbidden"])) - \
        {str(s) for s in lists["forbidden_subject_ids"]}
    if missing:
        raise ValueError(f"forbidden list misses {len(missing)} mice of tiers {tiers['forbidden']}")


def sbatch_script(cfg: dict) -> str:
    """The sbatch script for one box run. ``cfg`` is the run config (see the module doc)."""
    out = Path(cfg["run_dir"]) / "out"
    host = Path(cfg["run_dir"]) / "host"
    s = cfg["slurm"]
    absent = cfg.get("absent") or ["/allen", str(Path.home()),
                                   str(Path(cfg["key_file"]).expanduser().parent)]
    env = {**BOX_ENV, **cfg.get("env", {}), "BOX_ABSENT": " ".join(absent)}
    env_flag = ",".join(f"{k}={v}" for k, v in env.items())
    program = " ".join(shlex.quote(str(a)) for a in cfg["program"])
    q = shlex.quote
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
python3 {q(str(CODE / 'proxy.py'))} --socket "$SOCK/api.sock" --key-file {q(str(cfg['key_file']))} \\
  --ledger {q(str(host / 'ledger.jsonl'))} --cap-usd {float(cfg['cap_usd'])} > {q(str(host / 'proxy.log'))} 2>&1 &
PROXY=$!
trap 'kill $PROXY 2>/dev/null; rm -rf "$SOCK"' EXIT
mkdir -p {q(str(out / 'tmp'))}
for _ in $(seq 50); do [ -S "$SOCK/api.sock" ] && break; sleep 0.2; done
apptainer exec --containall --no-mount home,tmp,bind-paths --net --network none \\
  --bind "$SOCK":/box/sock \\
  --bind {q(str(CODE))}:/box/code:ro \\
  --bind {q(str(cfg['payload']))}:/box/data:ro \\
  --bind {q(str(out))}:/box/out \\
  --bind {q(str(out / 'tmp'))}:/tmp \\
  --env {q(env_flag)} \\
  {q(str(cfg['image']))} \\
  /bin/bash /box/code/inbox.sh {program}
"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config", type=Path)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    cfg = json.loads(a.config.read_text())
    check_config(cfg)
    manifest = verify_payload(Path(cfg["payload"]))
    if "tiers" in cfg:
        check_tiers(Path(cfg["payload"]), cfg["tiers"])
    host = Path(cfg["run_dir"]) / "host"
    for d in (host, Path(cfg["run_dir"]) / "out" / "tmp"):
        d.mkdir(parents=True, exist_ok=True)
    git = subprocess.run(["git", "-C", str(CODE), "rev-parse", "HEAD"], capture_output=True,
                         text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", str(CODE), "status", "--porcelain", "--", "."],
                                capture_output=True, text=True).stdout.strip())
    (host / "launch.json").write_text(json.dumps({
        "config": cfg, "mevolve_git_sha": git, "box_code_dirty": dirty,
        "image_sha256": _sha256(Path(cfg["image"])),
        "payload_manifest_sha256": _sha256(Path(cfg["payload"]) / "manifest.json"),
        "payload_files": len(manifest["files"])}, indent=1))
    script = host / "box.sbatch"
    script.write_text(sbatch_script(cfg))
    if a.dry_run:
        print(script.read_text())
        return 0
    log = Path(cfg.get("log_dir", "~/logfile")).expanduser() / f"box-{cfg['name']}-%j.log"
    res = subprocess.run(["sbatch", "--parsable", f"--output={log}", f"--error={log}", str(script)],
                         capture_output=True, text=True)
    print(res.stdout.strip() or res.stderr.strip())
    return res.returncode


if __name__ == "__main__":
    sys.exit(main())
