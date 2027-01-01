"""The agent box's start-up self-test (#91): the box refuses to start the program unless the data
it holds are only the allowed mice, the key is absent, and nothing outside is visible."""
import json

import pandas as pd
import pytest

from mevolve.box import selftest

ALLOWED = {"subject_id": ["111", "112"], "session_id": ["111_a", "112_a"]}
FORBIDDEN = ["999", "998"]


def _payload(tmp_path, files):
    for name, content in files.items():
        p = tmp_path / name
        if isinstance(content, pd.DataFrame):
            if name.endswith(".parquet"):
                content.to_parquet(p)
            else:
                content.to_csv(p, index=False)
        else:
            p.write_text(content)
    return tmp_path


def test_clean_payload_passes(tmp_path):
    d = _payload(tmp_path, {
        "mice.parquet": pd.DataFrame({"subject_id": ["111", "112"], "sex": ["F", "M"]}),
        "sessions.csv": pd.DataFrame({"subject_id": ["111"], "session_id": ["111_a"]}),
        "README.md": "Columns: subject_id, sex.",
    })
    assert selftest.check_payload(d, ALLOWED, FORBIDDEN) == []


def test_table_with_a_foreign_mouse_fails(tmp_path):
    d = _payload(tmp_path, {"mice.parquet": pd.DataFrame({"subject_id": ["111", "999"]})})
    problems = selftest.check_payload(d, ALLOWED, FORBIDDEN)
    assert problems and "999" in problems[0]


def test_ids_compare_as_text(tmp_path):
    # A subject id read back as an integer must still match the allowed list.
    d = _payload(tmp_path, {"mice.parquet": pd.DataFrame({"subject_id": [111, 112]})})
    assert selftest.check_payload(d, ALLOWED, FORBIDDEN) == []


def test_table_with_a_foreign_session_fails(tmp_path):
    d = _payload(tmp_path, {"s.csv": pd.DataFrame({"subject_id": ["111"], "session_id": ["111_zz"]})})
    assert selftest.check_payload(d, ALLOWED, FORBIDDEN)


def test_text_naming_a_forbidden_mouse_fails(tmp_path):
    d = _payload(tmp_path, {"notes.md": "Mouse 998 was odd."})
    assert selftest.check_payload(d, ALLOWED, FORBIDDEN)


def test_forbidden_id_inside_a_longer_number_is_not_a_match(tmp_path):
    d = _payload(tmp_path, {"notes.md": "Session 19990 had 9981 trials."})
    assert selftest.check_payload(d, ALLOWED, FORBIDDEN) == []


def test_unknown_file_kind_fails(tmp_path):
    d = _payload(tmp_path, {"blob.bin": "x"})
    assert selftest.check_payload(d, ALLOWED, FORBIDDEN)


def test_real_looking_key_in_env_fails(monkeypatch):
    monkeypatch.setattr(selftest.os, "environ", {"ANTHROPIC_API_KEY": "sk-ant-api03-abc"})
    assert selftest.check_env()
    # the box's own dummy key and a commit SHA are fine
    monkeypatch.setattr(selftest.os, "environ", {"ANTHROPIC_API_KEY": "box-no-key",
                                                 "GIT_SHA": "0123456789abcdef0123456789abcdef01234567"})
    assert selftest.check_env() == []


def test_paths_that_must_be_absent(tmp_path):
    assert selftest.check_absent([str(tmp_path / "nope")]) == []
    assert selftest.check_absent([str(tmp_path)])


def test_allowed_file_round_trip(tmp_path):
    p = tmp_path / "allowed.json"
    p.write_text(json.dumps({"allowed": ALLOWED, "forbidden_subject_ids": FORBIDDEN}))
    allowed, forbidden = selftest.load_lists(p)
    assert allowed["subject_id"] == {"111", "112"} and forbidden == {"999", "998"}


# -- review round 1 (study 41 harness session) -------------------------------------------------

def test_table_without_id_columns_is_refused_unless_marked(tmp_path):
    d = _payload(tmp_path, {"t.parquet": pd.DataFrame({"mouse": ["111"], "x": [1]})})
    assert selftest.check_payload(d, ALLOWED, FORBIDDEN)
    assert selftest.check_payload(d, ALLOWED, FORBIDDEN, id_free=["t.parquet"]) == []


def test_forbidden_id_in_another_string_column_fails(tmp_path):
    d = _payload(tmp_path, {"t.parquet": pd.DataFrame({"subject_id": ["111"], "partner": ["999"]})})
    assert selftest.check_payload(d, ALLOWED, FORBIDDEN)


def test_code_files_are_scanned(tmp_path):
    d = _payload(tmp_path, {"seed.py": "MICE = ['998']\n"})
    assert selftest.check_payload(d, ALLOWED, FORBIDDEN)
    (tmp_path / "ok").mkdir()
    (tmp_path / "ok" / "seed.py").write_text("def f(x):\n    return x\n")
    assert selftest.check_payload(tmp_path / "ok", ALLOWED, FORBIDDEN) == []


@pytest.mark.parametrize("name,value", [("SOME_VAR", "x-sk-ant-oat01-abc"),
                                        ("WANDB_API_KEY", "0123456789abcdef0123456789abcdef01234567"),
                                        ("GITHUB_TOKEN", "ghp_abc"), ("DB_PASSWORD", "x")])
def test_any_secret_in_env_fails(monkeypatch, name, value):
    monkeypatch.setattr(selftest.os, "environ", {"ANTHROPIC_API_KEY": "box-no-key", name: value})
    assert selftest.check_env()


def test_nested_control_files_are_scanned(tmp_path):
    (tmp_path / "notes").mkdir()
    d = _payload(tmp_path, {"notes/manifest.json": '{"mice": ["999"]}'})
    assert selftest.check_payload(d, ALLOWED, FORBIDDEN)


def test_id_column_without_an_allowed_list_fails(tmp_path):
    d = _payload(tmp_path, {"s.csv": pd.DataFrame({"subject_id": ["111"], "session_id": ["999_x"]})})
    assert selftest.check_payload(d, {"subject_id": ["111", "112"]}, FORBIDDEN)


# -- Copilot round 6 ----------------------------------------------------------------------------

def test_rows_without_any_id_are_refused(tmp_path):
    # the column exists, but this row's measurement cannot be checked against the allowed mice
    d = _payload(tmp_path, {"s.csv": "subject_id,score\n111,0.5\n,0.9\n"})
    problems = selftest.check_payload(d, ALLOWED, FORBIDDEN)
    assert problems and "no subject_id or session_id" in problems[0]


def test_a_row_with_one_of_the_two_ids_passes(tmp_path):
    d = _payload(tmp_path, {"s.parquet": pd.DataFrame({"subject_id": ["111", None],
                                                       "session_id": ["111_a", "112_a"]})})
    assert selftest.check_payload(d, ALLOWED, FORBIDDEN) == []


# -- Copilot round 7 ----------------------------------------------------------------------------

LISTS = {"allowed": {"subject_id": ["111", "112"], "session_id": ["111_a", "112_a"]},
         "forbidden_subject_ids": ["999", "998"]}


def _control(tmp_path, lists=None, manifest=None):
    d = _payload(tmp_path, {"mice.parquet": pd.DataFrame({"subject_id": ["111"]})})
    (d / "box_lists.json").write_text(json.dumps(lists or LISTS))
    (d / "manifest.json").write_text(json.dumps(manifest or {"files": {"mice.parquet": "a" * 64},
                                                             "tier": "discovery"}))
    return d


def test_valid_control_files_pass(tmp_path):
    assert selftest.check_payload(_control(tmp_path), ALLOWED, FORBIDDEN) == []


@pytest.mark.parametrize("lists,manifest", [
    ({**LISTS, "heldout_scores": {"999": 0.91}}, None),                       # extra field
    ({**LISTS, "allowed": {**LISTS["allowed"], "score": ["0.91"]}}, None),    # extra ID column
    ({**LISTS, "forbidden_subject_ids": ["999 scored 0.91"]}, None),          # free text as an ID
    ({**LISTS, "id_free_tables": [{"999": 0.91}]}, None),                     # not a file name
    (None, {"files": {"mice.parquet": "a" * 64}, "tier": "discovery", "notes": "999: 0.91"}),
    (None, {"files": {"mice.parquet": "999 scored 0.91"}, "tier": "discovery"}),
    (None, {"files": {"mice.parquet": "a" * 64}, "tier": "999 scored 0.91"}),
])
def test_control_files_carry_only_their_fields(tmp_path, lists, manifest):
    problems = selftest.check_payload(_control(tmp_path, lists, manifest), ALLOWED, FORBIDDEN)
    assert problems and all("control" in p for p in problems)


def test_file_name_naming_a_forbidden_mouse_fails(tmp_path):
    d = _payload(tmp_path, {"999_notes.md": "nothing here"})
    assert selftest.check_payload(d, ALLOWED, FORBIDDEN)


# -- independent review (2026-12-14) ------------------------------------------------------------

@pytest.mark.parametrize("table", [
    pd.DataFrame({"subject_id": ["111"], "999": [1.0]}),                         # a column name
    pd.DataFrame({"subject_id": ["111"], "nearest_mouse": [999]}),               # an integer
    pd.DataFrame({"subject_id": ["111"], "nearest_mouse": [999.0]}),             # a whole float
    pd.DataFrame({"subject_id": ["111"], "x": [1.0]}, index=pd.Index(["999"], name="pair")),  # index
])
def test_held_out_ids_anywhere_in_a_table_fail(tmp_path, table):
    table.to_parquet(tmp_path / "t.parquet")
    assert selftest.check_payload(tmp_path, ALLOWED, FORBIDDEN)


def test_numbers_that_only_contain_the_digits_pass(tmp_path):
    d = _payload(tmp_path, {"t.parquet": pd.DataFrame({"subject_id": ["111"] * 3,
                                                       "x": [0.999, 999.5, 19990.0], "n": [9990, 1, 2]})})
    assert selftest.check_payload(d, ALLOWED, FORBIDDEN) == []


@pytest.mark.parametrize("name,data", [
    ("notes.json", b'{"m": "\\u0039\\u0039\\u0039"}'),       # JSON escapes
    ("notes.md", "Mouse 999".encode("utf-16")),               # not UTF-8
    ("notes.md", b"9\x009\x009"),                             # NUL characters
    ("notes.md", "Mouse ９９９".encode()),        # full-width digits
    ("notes.md", "Mouse 99​9".encode()),                 # a zero-width space
    ("notes.json", b'{"m": 999'),                             # broken JSON
])
def test_text_is_read_as_a_reader_would(tmp_path, name, data):
    (tmp_path / name).write_bytes(data)
    assert selftest.check_payload(tmp_path, ALLOWED, FORBIDDEN)


# -- Copilot round 8 ----------------------------------------------------------------------------

def test_digests_are_not_scanned_for_ids(tmp_path):
    # a SHA-256 can hold a held-out ID by chance; it is checked as a digest, not scanned
    digest = "ab999cd" + "e" * 57
    d = _control(tmp_path, manifest={"files": {"mice.parquet": digest}, "tier": "discovery"})
    assert selftest.check_payload(d, ALLOWED, FORBIDDEN) == []


# -- Copilot round 9 ----------------------------------------------------------------------------

def test_directory_names_are_scanned(tmp_path):
    (tmp_path / "999_score_0.91").mkdir()
    assert selftest.check_payload(tmp_path, ALLOWED, FORBIDDEN)


@pytest.mark.parametrize("where", ["file", "field"])
def test_parquet_metadata_is_scanned(tmp_path, where):
    import pyarrow as pa
    import pyarrow.parquet as pq
    table = pa.table({"subject_id": ["111"], "x": [1.0]})
    if where == "file":
        table = table.replace_schema_metadata({b"heldout_scores": b"999: 0.91"})
    else:
        field = table.schema.field("x").with_metadata({b"note": b"999: 0.91"})
        table = table.cast(pa.schema([table.schema.field("subject_id"), field]))
    pq.write_table(table, tmp_path / "t.parquet")
    assert selftest.check_payload(tmp_path, ALLOWED, FORBIDDEN)


def test_csv_measurements_stay_numbers(tmp_path):
    d = _payload(tmp_path, {"s.csv": "subject_id,score,n\n111,0.999,999.5\n112,0.5,1\n"})
    assert selftest.check_payload(d, ALLOWED, FORBIDDEN) == []
    (tmp_path / "s.csv").write_text("subject_id,nearest\n111,999\n")
    assert selftest.check_payload(d, ALLOWED, FORBIDDEN)       # a whole number is still caught


# -- Copilot round 10 ---------------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["struct", "list"])
def test_nested_field_metadata_is_scanned(tmp_path, kind):
    import pyarrow as pa
    import pyarrow.parquet as pq
    child = pa.field("a" if kind == "struct" else "item", pa.float64(), metadata={b"note": b"999: 0.91"})
    t = pa.struct([child]) if kind == "struct" else pa.list_(child)
    value = [{"a": 1.0}] if kind == "struct" else [[1.0]]
    table = pa.table({"subject_id": pa.array(["111"]), "x": pa.array(value, type=t)})
    pq.write_table(table, tmp_path / "t.parquet")
    assert selftest.check_payload(tmp_path, ALLOWED, FORBIDDEN)


# -- Copilot round 11 ---------------------------------------------------------------------------

def test_nested_field_names_are_scanned(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    t = pa.struct([pa.field("999_score_0.91", pa.float64())])
    table = pa.table({"subject_id": pa.array(["111"]), "x": pa.array([None], type=t)})
    pq.write_table(table, tmp_path / "t.parquet")
    assert selftest.check_payload(tmp_path, ALLOWED, FORBIDDEN)


def test_duplicate_keys_in_control_files_fail(tmp_path):
    d = _control(tmp_path)
    (d / "manifest.json").write_text('{"files": {"mice.parquet": "' + "a" * 64 + '"}, '
                                     '"tier": "999 scored 0.91", "tier": "discovery"}')
    problems = selftest.check_payload(d, ALLOWED, FORBIDDEN)
    assert problems and "control" in problems[0]


@pytest.mark.parametrize("col", ["subject_id", "group"])
def test_unused_categories_are_scanned(tmp_path, col):
    # filtering a categorical column keeps every category, used or not
    values = pd.Categorical(["111"], categories=["111", "999"])
    df = pd.DataFrame({"subject_id": values if col == "subject_id" else ["111"],
                       **({"group": values} if col == "group" else {})})
    df.to_parquet(tmp_path / "t.parquet")
    assert selftest.check_payload(tmp_path, ALLOWED, FORBIDDEN)


# -- Copilot round 20 ---------------------------------------------------------------------------

@pytest.mark.parametrize("hidden", [999, "999"])
def test_a_long_list_cell_is_scanned_in_full(tmp_path, hidden):
    # numpy prints a long array with "..." in the middle: the scan must not read the display
    import pyarrow as pa
    import pyarrow.parquet as pq
    kind = pa.int64() if isinstance(hidden, int) else pa.string()
    cell = [1 if kind == pa.int64() else "x"] * 2000
    cell[1000] = hidden
    pq.write_table(pa.table({"subject_id": ["111"], "near": pa.array([cell], type=pa.list_(kind))}),
                   tmp_path / "t.parquet")
    assert selftest.check_payload(tmp_path, ALLOWED, FORBIDDEN)


def test_nested_measurements_are_numbers_and_keys_are_text(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    ok = pa.table({"subject_id": ["111"], "s": pa.array([{"a": 0.999, "b": 999.5}])})
    pq.write_table(ok, tmp_path / "t.parquet")
    assert selftest.check_payload(tmp_path, ALLOWED, FORBIDDEN) == []
    bad = pa.table({"subject_id": ["111"],
                    "m": pa.array([[("999", 1.0)]], type=pa.map_(pa.string(), pa.float64()))})
    pq.write_table(bad, tmp_path / "t.parquet")
    assert selftest.check_payload(tmp_path, ALLOWED, FORBIDDEN)


# -- Copilot round 21 ---------------------------------------------------------------------------

_MOUNTS = ["/", "/box/code", "/box/data", "/box/out", "/box/sock", "/dev", "/dev/mqueue", "/dev/null",
           "/dev/pts", "/dev/shm", "/etc/group", "/etc/passwd", "/etc/resolv.conf", "/proc", "/sys", "/tmp"]


def _mountinfo(points):
    return "".join(f"{i} 1 0:{i} / {p} rw - fs src rw\n" for i, p in enumerate(points))


def test_the_box_mounts_only_what_it_should():
    assert selftest.check_mounts(_mountinfo(_MOUNTS)) == []
    problems = selftest.check_mounts(_mountinfo(_MOUNTS + ["/leak"]))
    assert problems and "/leak" in problems[0]
    assert selftest.check_mounts(_mountinfo(_MOUNTS + ["/box/data/extra"]))   # nothing under the payload
    assert selftest.check_mounts(_mountinfo(_MOUNTS + ["/box/prev"])) == []   # a continued run's results
    assert selftest.check_mounts(_mountinfo(_MOUNTS + ["/box/prev/extra"]))
