"""The agent box launcher (#91): it refuses a payload that differs from its manifest, and writes an
sbatch script that cuts the network, binds only what the run needs, and never holds the key."""
import hashlib
import json

import pytest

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
    return {"name": "toy", "image": str(tmp_path / "img.sif"), "payload": str(payload),
            "out": str(tmp_path / "out"), "cap_usd": 5, "key_file": str(key_file),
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
    assert f"{tmp_path / 'payload'}:/box/data:ro" in script
    assert "set -x" not in script
    assert "ANTHROPIC_API_KEY=box-no-key" in script
    assert "BOX_HOME=/box/out/home" in script and "CLAUDE_CONFIG_DIR=/box/out/home/.claude" in script
    assert f"{tmp_path / 'out' / 'tmp'}:/tmp" in script
    assert "#SBATCH --partition=aind" in script and "#SBATCH --mem=16G" in script


def test_program_arguments_are_quoted(tmp_path):
    cfg = _config(tmp_path, _payload(tmp_path))
    cfg["program"] = ["auto-discovery", "--intent", "mice are the unit; don't pool"]
    script = launch.sbatch_script(cfg)
    assert "'mice are the unit; don'\"'\"'t pool'" in script
