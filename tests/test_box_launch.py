"""The agent box launcher (#91): it refuses a payload that differs from its manifest, and writes an
sbatch script that cuts the network, binds only what the run needs, and never holds the key."""
import hashlib
import json

import pytest
from pathlib import Path

from mevolve.box import launch

KEY = "sk-ant-api03-must-never-appear"


def _payload(tmp_path):
    d = tmp_path / "payload"
    d.mkdir()
    (d / "mice.csv").write_text("subject_id\n111\n")
    (d / "box_lists.json").write_text(json.dumps({"allowed": {"subject_id": ["111"]},
                                                  "forbidden_subject_ids": ["999"]}))
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in d.iterdir()}
    (d / "manifest.json").write_text(json.dumps({"files": files}))
    return d


def _config(tmp_path, payload):
    key_file = tmp_path / "key"
    key_file.write_text(KEY)
    (tmp_path / "img.sif").write_bytes(b"not a real image")
    return {"name": "toy", "image": str(tmp_path / "img.sif"), "payload": str(payload),
            "run_dir": str(tmp_path / "run"), "cap_usd": 5, "key_file": str(key_file),
            "program": ["auto-discovery", "--n_experiments", "2", "/box/data/mice.csv"],
            "env": {"AUTODISCOVERY_MODEL": "anthropic/claude-opus-5-5"},
            "absent": ["/allen", "/home/someone"],
            "slurm": {"partition": "aind", "cpus": 4, "mem": "16G", "time": "02:00:00"}}


def test_payload_matching_its_manifest_passes(tmp_path):
    launch.verify_payload(_payload(tmp_path))


def test_changed_payload_file_is_refused(tmp_path):
    d = _payload(tmp_path)
    (d / "mice.csv").write_text("subject_id\n999\n")
    with pytest.raises(ValueError, match="mice.csv"):
        launch.verify_payload(d)


def test_unlisted_payload_file_is_refused(tmp_path):
    d = _payload(tmp_path)
    (d / "extra.csv").write_text("x\n")
    with pytest.raises(ValueError, match="extra.csv"):
        launch.verify_payload(d)


def test_sbatch_cuts_the_network_and_never_holds_the_key(tmp_path):
    script = launch.sbatch_script(_config(tmp_path, _payload(tmp_path)))
    assert KEY not in script
    assert "--containall" in script and "--network none" in script
    assert "--no-mount home,tmp,bind-paths" in script
    assert "set -x" not in script
    assert "ANTHROPIC_API_KEY=box-no-key" in script
    assert "BOX_HOME=/box/out/home" in script and "CLAUDE_CONFIG_DIR=/box/out/home/.claude" in script
    # /tmp is a fresh node-local dir: a reused run dir cannot alias it to host/ or the key dir
    assert '--bind "$STAGE/tmp":/tmp' in script and "out/tmp" not in script
    assert "#SBATCH --partition=aind" in script and "#SBATCH --mem=16G" in script


def test_host_records_are_not_bound_into_the_box(tmp_path):
    script = launch.sbatch_script(_config(tmp_path, _payload(tmp_path)))
    host = tmp_path / "run" / "host"
    assert f"--ledger {host / 'ledger.jsonl'}" in script
    assert f"{tmp_path / 'run' / 'out'}:/box/out" in script
    assert f"{host}:" not in script


def _tiers(tmp_path, discovery=("111",), confirmation=("999",)):
    spec = {"discovery": {"generation": list(discovery)}, "confirmation": list(confirmation),
            "test": ["998"], "excluded": []}
    p = tmp_path / "tiers.json"
    p.write_text(json.dumps(spec))
    return {"file": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            "allowed": "discovery", "forbidden": ["confirmation", "test", "excluded"]}


def test_tier_check_passes_for_the_right_lists(tmp_path):
    d = _payload(tmp_path)
    lists = {"allowed": {"subject_id": ["111"]}, "forbidden_subject_ids": ["999", "998"]}
    (d / "box_lists.json").write_text(json.dumps(lists))
    launch.check_tiers(d, _tiers(tmp_path))


def test_tier_check_refuses_a_wrong_allowed_list(tmp_path):
    d = _payload(tmp_path)   # its forbidden list lacks the test mouse 998
    with pytest.raises(ValueError, match="forbidden list misses"):
        launch.check_tiers(d, _tiers(tmp_path))
    with pytest.raises(ValueError, match="allowed mice"):
        launch.check_tiers(d, _tiers(tmp_path, discovery=("111", "112")))


def test_tier_check_refuses_a_changed_tier_file(tmp_path):
    d = _payload(tmp_path)
    tiers = _tiers(tmp_path)
    Path(tiers["file"]).write_text("{}")
    with pytest.raises(ValueError, match="sha256"):
        launch.check_tiers(d, tiers)


def test_program_arguments_are_quoted(tmp_path):
    cfg = _config(tmp_path, _payload(tmp_path))
    cfg["program"] = ["auto-discovery", "--intent", "mice are the unit; don't pool"]
    script = launch.sbatch_script(cfg)
    assert "'mice are the unit; don'\"'\"'t pool'" in script


# -- review round 1 (study 41 harness session) -------------------------------------------------

def _freeze(tmp_path, train=("111", "999"), heldout=("998",)):
    import pandas as pd
    f = tmp_path / "freeze"
    f.mkdir()
    rows = [{"subject_id": s, "session_id": f"{s}_a", "pool": "train"} for s in train] + \
           [{"subject_id": s, "session_id": f"{s}_a", "pool": "heldout"} for s in heldout]
    pd.DataFrame(rows).to_parquet(f / "sessions.parquet")
    digest = hashlib.sha256((f / "sessions.parquet").read_bytes()).hexdigest()
    (f / "manifest.json").write_text(json.dumps({"files": {"sessions.parquet": digest}}))
    return f


def _tiers_with_freeze(tmp_path, freeze, test=("998",)):
    t = _tiers(tmp_path)
    spec = json.loads(Path(t["file"]).read_text())
    spec["test"] = list(test)
    spec["freeze_manifest_sha256"] = hashlib.sha256((freeze / "manifest.json").read_bytes()).hexdigest()
    Path(t["file"]).write_text(json.dumps(spec))
    t["sha256"] = hashlib.sha256(Path(t["file"]).read_bytes()).hexdigest()
    t["freeze"] = {"dir": str(freeze), "manifest_sha256": spec["freeze_manifest_sha256"],
                   "pools": {"train": ["discovery", "confirmation", "excluded"], "heldout": ["test"]}}
    return t


def _good_lists(d):
    (d / "box_lists.json").write_text(json.dumps(
        {"allowed": {"subject_id": ["111"]}, "forbidden_subject_ids": ["999", "998"]}))


def test_tiers_must_split_the_freeze_pools_exactly(tmp_path):
    d = _payload(tmp_path)
    _good_lists(d)
    freeze = _freeze(tmp_path)
    launch.check_tiers(d, _tiers_with_freeze(tmp_path, freeze))
    # a tier file that moves the test mouse into discovery's place fails the partition
    bad = _tiers_with_freeze(tmp_path, freeze, test=("111",))
    with pytest.raises(ValueError, match="pool"):
        launch.check_tiers(d, bad)


def test_tier_file_must_name_this_freeze(tmp_path):
    d = _payload(tmp_path)
    _good_lists(d)
    t = _tiers_with_freeze(tmp_path, _freeze(tmp_path))
    t["freeze"]["manifest_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="freeze"):
        launch.check_tiers(d, t)


def test_tiers_are_required_unless_untiered(tmp_path):
    cfg = _config(tmp_path, _payload(tmp_path))
    with pytest.raises(ValueError, match="tiers"):
        launch.check_config(cfg)
    launch.check_config({**cfg, "untiered": True})


def test_default_absent_paths_include_home_and_key_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", "/home/someone")
    cfg = _config(tmp_path, _payload(tmp_path))
    cfg.pop("absent")
    script = launch.sbatch_script(cfg)
    assert "BOX_ABSENT=/allen /home/someone " + str(tmp_path) in script


def test_claude_code_quiet_flags_are_set(tmp_path):
    script = launch.sbatch_script(_config(tmp_path, _payload(tmp_path)))
    assert "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1" in script and "DISABLE_AUTOUPDATER=1" in script


# -- Copilot round 1 ----------------------------------------------------------------------------

def test_nested_manifest_is_not_exempt(tmp_path):
    d = _payload(tmp_path)
    (d / "notes").mkdir()
    (d / "notes" / "manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="notes/manifest.json"):
        launch.verify_payload(d)


def test_overlap_between_allowed_and_forbidden_is_refused(tmp_path):
    d = _payload(tmp_path)
    (d / "box_lists.json").write_text(json.dumps(
        {"allowed": {"subject_id": ["111"]}, "forbidden_subject_ids": ["111", "999", "998"]}))
    with pytest.raises(ValueError, match="both allowed and forbidden"):
        launch.check_tiers(d, _tiers(tmp_path))
    spec = {"discovery": {"g": ["111"]}, "confirmation": ["111"], "test": ["998"], "excluded": []}
    t = _tiers(tmp_path)
    Path(t["file"]).write_text(json.dumps(spec))
    t["sha256"] = hashlib.sha256(Path(t["file"]).read_bytes()).hexdigest()
    (d / "box_lists.json").write_text(json.dumps(
        {"allowed": {"subject_id": ["111"]}, "forbidden_subject_ids": ["998"]}))
    with pytest.raises(ValueError, match="both"):
        launch.check_tiers(d, t)


def test_job_checks_and_binds_a_node_local_copy_of_the_payload(tmp_path):
    script = launch.sbatch_script(_config(tmp_path, _payload(tmp_path)))
    host = tmp_path / "run" / "host"
    # the job copies the payload to node-local temp, re-checks the copy against the digests
    # recorded at submission, and binds the copy, never the original
    assert f"--recheck {host / 'launch.json'} --payload \"$STAGE/payload\"" in script
    assert '--bind "$STAGE/payload":/box/data:ro' in script
    assert f"{tmp_path / 'payload'}:/box/data" not in script


def test_recheck_refuses_a_payload_changed_after_submission(tmp_path):
    d = _payload(tmp_path)
    cfg = {**_config(tmp_path, d), "untiered": True}
    record = launch.record(cfg)
    (d / "mice.csv").write_text("subject_id\n999\n")
    with pytest.raises(ValueError):
        launch.recheck(record, d)


# -- Copilot round 2 ----------------------------------------------------------------------------

def test_freeze_sessions_must_match_the_manifest_digest(tmp_path):
    import pandas as pd
    d = _payload(tmp_path)
    _good_lists(d)
    freeze = _freeze(tmp_path)
    t = _tiers_with_freeze(tmp_path, freeze)
    pd.DataFrame([{"subject_id": "111", "session_id": "111_a", "pool": "heldout"}]).to_parquet(
        freeze / "sessions.parquet")
    with pytest.raises(ValueError, match="sessions.parquet"):
        launch.check_tiers(d, t)


def test_allowed_sessions_must_belong_to_allowed_mice(tmp_path):
    d = _payload(tmp_path)
    freeze = _freeze(tmp_path)
    t = _tiers_with_freeze(tmp_path, freeze)
    lists = {"allowed": {"subject_id": ["111"], "session_id": ["111_a"]},
             "forbidden_subject_ids": ["999", "998"]}
    (d / "box_lists.json").write_text(json.dumps(lists))
    launch.check_tiers(d, t)
    lists["allowed"]["session_id"].append("999_a")        # a held-out mouse's session
    (d / "box_lists.json").write_text(json.dumps(lists))
    with pytest.raises(ValueError, match="session"):
        launch.check_tiers(d, t)
    t.pop("freeze")                                        # no mapping to check them against
    lists["allowed"]["session_id"] = ["111_a"]
    (d / "box_lists.json").write_text(json.dumps(lists))
    with pytest.raises(ValueError, match="session"):
        launch.check_tiers(d, t)


def test_the_job_waits_for_the_proxy_before_cleaning_up(tmp_path):
    script = launch.sbatch_script(_config(tmp_path, _payload(tmp_path)))
    # a proxy that already died must not stop the clean-up (set -e inside the EXIT trap)
    assert "kill $PROXY 2>/dev/null || true; wait $PROXY 2>/dev/null || true" in script


# -- Copilot round 5 ----------------------------------------------------------------------------

def test_symlinked_file_in_payload_is_refused(tmp_path):
    # a link passes the digest check on the host, but the box would see whatever it points to later
    d = _payload(tmp_path)
    live = tmp_path / "live.csv"
    live.write_bytes((d / "mice.csv").read_bytes())
    (d / "mice.csv").unlink()
    (d / "mice.csv").symlink_to(live)
    with pytest.raises(ValueError, match="symlink"):
        launch.verify_payload(d)


def test_symlinked_payload_root_is_refused(tmp_path):
    link = tmp_path / "latest"
    link.symlink_to(_payload(tmp_path))
    with pytest.raises(ValueError, match="symlink"):
        launch.verify_payload(link)


def test_launcher_resolves_a_symlinked_payload_root(tmp_path, capsys):
    link = tmp_path / "latest"
    link.symlink_to(_payload(tmp_path))
    cfg = {**_config(tmp_path, link), "untiered": True}
    (tmp_path / "run.json").write_text(json.dumps(cfg))
    assert launch.main([str(tmp_path / "run.json"), "--dry-run"]) == 0
    script = capsys.readouterr().out
    assert str(tmp_path / "payload") in script and str(link) not in script


def test_staging_copy_dereferences_links(tmp_path):
    script = launch.sbatch_script(_config(tmp_path, _payload(tmp_path)))
    assert "cp -rL --no-preserve=mode,ownership" in script


def test_inbox_script_ships_with_the_package():
    import tomllib
    pyproject = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text())
    assert "inbox.sh" in pyproject["tool"]["setuptools"]["package-data"]["mevolve.box"]


# -- Copilot round 7 ----------------------------------------------------------------------------

def test_reused_output_is_refused(tmp_path):
    # an earlier run's out/ (perhaps on a higher tier) would be bound read-write into the new box
    cfg = {**_config(tmp_path, _payload(tmp_path)), "untiered": True}
    (tmp_path / "run.json").write_text(json.dumps(cfg))
    assert launch.main([str(tmp_path / "run.json"), "--dry-run"]) == 0     # a fresh run dir is fine
    assert launch.main([str(tmp_path / "run.json"), "--dry-run"]) == 0     # so is a dry run's empty out/
    (tmp_path / "run" / "out" / "results").mkdir(parents=True)
    (tmp_path / "run" / "out" / "results" / "scores.csv").write_text("subject_id,score\n999,0.9\n")
    with pytest.raises(ValueError, match="not empty"):
        launch.main([str(tmp_path / "run.json"), "--dry-run"])


def test_recheck_refuses_output_written_after_submission(tmp_path):
    d = _payload(tmp_path)
    cfg = {**_config(tmp_path, d), "untiered": True}
    rec = launch.record(cfg)
    (tmp_path / "run" / "out").mkdir(parents=True)
    launch.recheck(rec, d)
    (tmp_path / "run" / "out" / "old.csv").write_text("x\n")
    with pytest.raises(ValueError, match="not empty"):
        launch.recheck(rec, d)


def test_forbidden_list_holds_only_the_forbidden_tiers(tmp_path):
    d = _payload(tmp_path)
    lists = {"allowed": {"subject_id": ["111"]}, "forbidden_subject_ids": ["999", "998", "0.91"]}
    (d / "box_lists.json").write_text(json.dumps(lists))
    with pytest.raises(ValueError, match="not in the forbidden tiers"):
        launch.check_tiers(d, _tiers(tmp_path))


def test_launcher_runs_as_a_script(tmp_path):
    # the job runs launch.py by path, outside the package, even in isolated mode
    import subprocess
    import sys
    res = subprocess.run([sys.executable, "-I", str(Path(launch.__file__)), "--help"],
                         capture_output=True, text=True, cwd=tmp_path)
    assert res.returncode == 0, res.stderr



# -- independent review (2026-12-14) ------------------------------------------------------------

def _repack(d):
    """Rewrite the manifest after a test changes the payload."""
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in d.iterdir()
             if p.name != "manifest.json"}
    (d / "manifest.json").write_text(json.dumps({"files": files}))


def test_the_job_scans_the_payload_on_the_host(tmp_path):
    d = _payload(tmp_path)
    (d / "notes.md").write_text("Mouse 999 was odd.")
    _repack(d)
    rec = launch.record({**_config(tmp_path, d), "untiered": True})
    with pytest.raises(ValueError, match="999"):
        launch.recheck(rec, d)


def test_the_box_never_holds_the_forbidden_list(tmp_path, monkeypatch):
    real = launch.subprocess.run
    monkeypatch.setattr(launch.subprocess, "run",
                        lambda args, **kw: real(["echo", "123"] if args[0] == "sbatch" else args, **kw))
    d = _payload(tmp_path)
    cfg = {**_config(tmp_path, d), "untiered": True}
    (tmp_path / "run.json").write_text(json.dumps(cfg))
    assert launch.main([str(tmp_path / "run.json")]) == 0
    host = tmp_path / "run" / "host"
    assert launch.main(["--recheck", str(host / "launch.json"), "--payload", str(d)]) == 0
    assert not (d / "box_lists.json").exists()            # the staged copy loses the list
    inbox = (Path(launch.CODE) / "inbox.sh").read_text()
    assert "box_lists" not in inbox and "--lists" not in inbox


def test_forbidden_tiers_come_from_the_tier_file(tmp_path):
    d = _payload(tmp_path)
    t = _tiers(tmp_path)
    (d / "box_lists.json").write_text(json.dumps({"allowed": {"subject_id": ["111"]},
                                                  "forbidden_subject_ids": []}))
    with pytest.raises(ValueError, match="every other tier"):
        launch.check_tiers(d, {**t, "forbidden": []})     # a config cannot turn the scan off
    with pytest.raises(ValueError, match="misses"):
        launch.check_tiers(d, {k: v for k, v in t.items() if k != "forbidden"})


def test_non_tier_keys_of_the_tier_file_are_not_tiers(tmp_path):
    d = _payload(tmp_path)
    _good_lists(d)
    t = _tiers(tmp_path)
    spec = json.loads(Path(t["file"]).read_text())
    spec.update({"_meta": {"code": [{"path": "x", "sha256": "0" * 64}], "kind": "freeze"},
                 "sizes": {"confirmation": 1, "test": 1}, "snapshot": "20260603"})
    Path(t["file"]).write_text(json.dumps(spec))
    t["sha256"] = hashlib.sha256(Path(t["file"]).read_bytes()).hexdigest()
    launch.check_tiers(d, t)


def test_every_freeze_pool_must_be_split(tmp_path):
    import pandas as pd
    d = _payload(tmp_path)
    _good_lists(d)
    freeze = _freeze(tmp_path)
    rows = pd.read_parquet(freeze / "sessions.parquet").to_dict("records")
    rows.append({"subject_id": "997", "session_id": "997_a", "pool": "extra"})
    pd.DataFrame(rows).to_parquet(freeze / "sessions.parquet")
    digest = hashlib.sha256((freeze / "sessions.parquet").read_bytes()).hexdigest()
    (freeze / "manifest.json").write_text(json.dumps({"files": {"sessions.parquet": digest}}))
    with pytest.raises(ValueError, match="pool"):
        launch.check_tiers(d, _tiers_with_freeze(tmp_path, freeze))


# -- Copilot round 8 ----------------------------------------------------------------------------

def test_a_run_dir_is_claimed_once(tmp_path, monkeypatch):
    # two launches on one run_dir would share a ledger file but count spend apart
    real = launch.subprocess.run

    def fake(args, **kw):
        if args[0] == "sbatch":
            return real(["echo", "123"], **kw)
        return real(args, **kw)
    monkeypatch.setattr(launch.subprocess, "run", fake)
    cfg = {**_config(tmp_path, _payload(tmp_path)), "untiered": True}
    (tmp_path / "run.json").write_text(json.dumps(cfg))
    assert launch.main([str(tmp_path / "run.json"), "--dry-run"]) == 0    # a dry run claims nothing
    assert launch.main([str(tmp_path / "run.json")]) == 0
    with pytest.raises(ValueError, match="already"):
        launch.main([str(tmp_path / "run.json")])


# -- Copilot round 9 ----------------------------------------------------------------------------

def test_a_dry_run_leaves_a_claimed_run_alone(tmp_path, monkeypatch):
    real = launch.subprocess.run
    monkeypatch.setattr(launch.subprocess, "run",
                        lambda args, **kw: real(["echo", "123"] if args[0] == "sbatch" else args, **kw))
    cfg = {**_config(tmp_path, _payload(tmp_path)), "untiered": True}
    (tmp_path / "run.json").write_text(json.dumps(cfg))
    assert launch.main([str(tmp_path / "run.json")]) == 0
    record = (tmp_path / "run" / "host" / "launch.json").read_text()
    with pytest.raises(ValueError, match="already"):
        launch.main([str(tmp_path / "run.json"), "--dry-run"])
    assert (tmp_path / "run" / "host" / "launch.json").read_text() == record


# -- Copilot round 10 ---------------------------------------------------------------------------

@pytest.mark.parametrize("cap", ["nan", "inf", -1, 0, "10"])
def test_the_run_cap_must_be_a_positive_finite_number(tmp_path, cap):
    cfg = {**_config(tmp_path, _payload(tmp_path)), "untiered": True,
           "cap_usd": float(cap) if cap in ("nan", "inf") else cap}
    with pytest.raises(ValueError, match="cap_usd"):
        launch.check_config(cfg)



# -- Copilot round 11 ---------------------------------------------------------------------------

def test_a_dry_run_writes_nothing(tmp_path, capsys):
    cfg = {**_config(tmp_path, _payload(tmp_path)), "untiered": True}
    (tmp_path / "run.json").write_text(json.dumps(cfg))
    assert launch.main([str(tmp_path / "run.json"), "--dry-run"]) == 0
    assert not (tmp_path / "run").exists()                # no record a queued job could read
    out = capsys.readouterr().out
    assert "apptainer exec" in out and "payload_manifest_sha256" in out


# -- Copilot round 13 ---------------------------------------------------------------------------

def test_the_log_folder_is_created_before_submitting(tmp_path, monkeypatch):
    real = launch.subprocess.run
    monkeypatch.setattr(launch.subprocess, "run",
                        lambda args, **kw: real(["echo", "123"] if args[0] == "sbatch" else args, **kw))
    cfg = {**_config(tmp_path, _payload(tmp_path)), "untiered": True, "log_dir": str(tmp_path / "logs" / "box")}
    (tmp_path / "run.json").write_text(json.dumps(cfg))
    assert launch.main([str(tmp_path / "run.json")]) == 0
    assert (tmp_path / "logs" / "box").is_dir()



# -- Copilot round 18 (summary) -----------------------------------------------------------------

def test_the_key_path_is_expanded_and_must_exist(tmp_path, monkeypatch, capsys):
    # a quoted "~" is never expanded by the job's shell: the proxy could not open the key
    monkeypatch.setenv("HOME", str(tmp_path))
    cfg = {**_config(tmp_path, _payload(tmp_path)), "untiered": True, "key_file": "~/key"}
    (tmp_path / "run.json").write_text(json.dumps(cfg))
    assert launch.main([str(tmp_path / "run.json"), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert f"--key-file {tmp_path / 'key'}" in out and "~/key" not in out
    (tmp_path / "run.json").write_text(json.dumps({**cfg, "key_file": "~/missing"}))
    with pytest.raises(ValueError, match="key"):
        launch.main([str(tmp_path / "run.json"), "--dry-run"])


def test_the_job_runs_a_checked_copy_of_the_image(tmp_path):
    d = _payload(tmp_path)
    cfg = {**_config(tmp_path, d), "untiered": True}
    script = launch.sbatch_script(cfg)
    assert 'cp --no-preserve=mode,ownership ' + str(tmp_path / "img.sif") + ' "$STAGE/image.sif"' in script
    assert '--image "$STAGE/image.sif"' in script
    run = script[script.index("apptainer exec"):]
    assert '"$STAGE/image.sif"' in run and str(tmp_path / "img.sif") not in run
    rec = launch.record(cfg)
    staged = tmp_path / "staged.sif"
    staged.write_bytes((tmp_path / "img.sif").read_bytes())
    launch.recheck(rec, d, image=staged)
    staged.write_bytes(b"another image")
    with pytest.raises(ValueError, match="image"):
        launch.recheck(rec, d, image=staged)


def test_a_missing_image_is_refused(tmp_path):
    cfg = {**_config(tmp_path, _payload(tmp_path)), "untiered": True}
    (tmp_path / "img.sif").unlink()
    with pytest.raises(ValueError, match="image"):
        launch.record(cfg)


# -- Copilot round 21 ---------------------------------------------------------------------------

def test_inherited_apptainer_controls_are_cleared(tmp_path):
    # APPTAINER_BIND / _MOUNT / APPTAINERENV_* (and SINGULARITY_*) act even under --containall
    import subprocess
    script = launch.sbatch_script(_config(tmp_path, _payload(tmp_path)))
    line = next(x for x in script.splitlines() if "compgen -e" in x)
    assert script.index(line) < script.index("apptainer exec")
    out = subprocess.run(["bash", "-c", line + '; echo "${APPTAINER_BIND-cleared} ${SINGULARITYENV_X-cleared} '
                                              '${APPTAINERENV_Y-cleared} ${APPTAINER_CACHEDIR-gone}"'],
                         env={"PATH": "/usr/bin:/bin", "APPTAINER_BIND": "/allen:/leak", "SINGULARITYENV_X": "1",
                              "APPTAINERENV_Y": "2", "APPTAINER_CACHEDIR": "/c"},
                         capture_output=True, text=True).stdout.split()
    assert out == ["cleared", "cleared", "cleared", "/c"]


def test_the_job_stops_the_program_at_the_cap(tmp_path):
    # AutoDiscovery retries a capped request until the time limit; the job ends it instead
    import subprocess
    import time
    script = launch.sbatch_script(_config(tmp_path, _payload(tmp_path)))
    stop = tmp_path / "run" / "host" / "cap_reached"
    assert f"--stop-file {stop}" in script
    watch = launch.watch_cap(stop)
    assert watch in script and script.index("apptainer exec") < script.index(watch)
    stop.parent.mkdir(parents=True)
    threading_start = time.monotonic()
    proc = subprocess.Popen(["bash", "-c", f"sleep 120 & BOX=$!\n{watch}\nwait $BOX || true"])
    time.sleep(1)
    stop.touch()
    proc.wait(timeout=30)
    assert time.monotonic() - threading_start < 30


# -- continuing an earlier run ------------------------------------------------------------------

def _earlier_run(tmp_path, cfg, files=None):
    """A box run launched with ``cfg``, with results left in out/results."""
    run = tmp_path / "earlier"
    (run / "host").mkdir(parents=True)
    (run / "host" / "launch.json").write_text(json.dumps(launch.record(cfg)))
    res = run / "out" / "results"
    (res / "report").mkdir(parents=True)
    files = files or {"mcts_node_1_0.json": '{"id": "node_1_0"}', "llm_usage_events.jsonl": "{}\n",
                      "mcts_nodes.csv": "id\nnode_1_0\n"}
    for name, text in files.items():
        (res / name).write_text(text)
    return res


def _launch(tmp_path, monkeypatch, cfg):
    real = launch.subprocess.run
    monkeypatch.setattr(launch.subprocess, "run",
                        lambda args, **kw: real(["echo", "123"] if args[0] == "sbatch" else args, **kw))
    (tmp_path / "run.json").write_text(json.dumps(cfg))
    return launch.main([str(tmp_path / "run.json")])


def test_a_continued_run_carries_over_only_json_files(tmp_path, monkeypatch):
    cfg = {**_config(tmp_path, _payload(tmp_path)), "untiered": True}
    cfg["continue_from"] = str(_earlier_run(tmp_path, cfg))
    assert _launch(tmp_path, monkeypatch, cfg) == 0
    host = tmp_path / "run" / "host"
    assert sorted(p.name for p in (host / "continue_from").iterdir()) == \
        ["mcts_node_1_0.json"]                                      # no folder, table or log
    assert set(json.loads((host / "launch.json").read_text())["continue_files"]) == {"mcts_node_1_0.json"}
    script = (host / "box.sbatch").read_text()
    assert '--bind "$STAGE/prev":/box/prev:ro' in script and '--prev "$STAGE/prev"' in script
    assert f"{host / 'continue_from'}:/box" not in script             # a checked copy, never the original


def test_a_run_without_continue_from_binds_no_earlier_results(tmp_path):
    script = launch.sbatch_script(_config(tmp_path, _payload(tmp_path)))
    assert "/box/prev" not in script and "--prev" not in script


def test_continuing_a_run_that_saw_other_mice_is_refused(tmp_path, monkeypatch):
    d = _payload(tmp_path)
    earlier = _earlier_run(tmp_path, {**_config(tmp_path, d), "tiers": _tiers(tmp_path)})
    cfg = {**_config(tmp_path, d), "untiered": True, "continue_from": str(earlier)}
    with pytest.raises(ValueError, match="other mice"):
        _launch(tmp_path, monkeypatch, cfg)
    assert not (tmp_path / "run" / "host" / "claim.json").exists()    # refused before claiming


def test_continuing_from_outside_a_box_run_is_refused(tmp_path, monkeypatch):
    folder = tmp_path / "somewhere"
    folder.mkdir()
    (folder / "mcts_node_1_0.json").write_text("{}")
    cfg = {**_config(tmp_path, _payload(tmp_path)), "untiered": True, "continue_from": str(folder)}
    with pytest.raises(ValueError, match="not inside an earlier box run"):
        _launch(tmp_path, monkeypatch, cfg)


def test_carried_over_files_naming_a_held_out_mouse_are_refused(tmp_path, monkeypatch):
    cfg = {**_config(tmp_path, _payload(tmp_path)), "untiered": True}
    cfg["continue_from"] = str(_earlier_run(tmp_path, cfg, {"node_1_0.json": '{"note": "mouse 999"}'}))
    with pytest.raises(ValueError, match="999"):
        _launch(tmp_path, monkeypatch, cfg)


def test_recheck_refuses_carried_over_files_changed_after_submission(tmp_path, monkeypatch):
    d = _payload(tmp_path)
    cfg = {**_config(tmp_path, d), "untiered": True}
    cfg["continue_from"] = str(_earlier_run(tmp_path, cfg))
    assert _launch(tmp_path, monkeypatch, cfg) == 0
    host = tmp_path / "run" / "host"
    rec = json.loads((host / "launch.json").read_text())
    launch.recheck(rec, d, prev=host / "continue_from")                # unchanged: passes
    with pytest.raises(ValueError, match="--prev"):
        launch.recheck(rec, d)                                          # the job must check its copy
    (host / "continue_from" / "mcts_node_1_0.json").write_text('{"id": "other"}')
    with pytest.raises(ValueError, match="changed after submission"):
        launch.recheck(rec, d, prev=host / "continue_from")
