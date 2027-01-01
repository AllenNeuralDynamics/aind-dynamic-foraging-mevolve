"""Payload scan and start-up self-test for the agent box (#91).

``check_payload`` runs on the host, in the job, on the node-local copy of the payload before the box
starts (``launch.recheck``): each table row carries an allowed ``subject_id`` / ``session_id``, and
nothing else (file names, column names, index, values, text) names a held-out mouse; files of any
other kind are refused. The job then removes the list of held-out mice from the copy.

Inside the box, before the program starts, the self-test checks:

- **paths**: the host paths that must not be visible (``/allen``, the user's home, the key
  directory) are absent;
- **mounts**: every mount point is one the box should have (``BOX_MOUNTS``), whatever added it;
- **network**: an outside address and a DNS lookup both fail;
- **relay**: the proxy answers through the in-box relay;
- **key**: no real API key is in the environment.

Runs with the box image's own Python. Writes ``selftest.json``.

    python selftest.py --absent /allen /home/USER --relay http://127.0.0.1:8765 --out /box/out/selftest.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import socket
import sys
import unicodedata
import urllib.request
from pathlib import Path

TABLES = (".parquet", ".csv", ".tsv")
TEXTS = (".md", ".txt", ".json", ".yaml", ".yml", ".py", ".R", ".ipynb")
ID_COLUMNS = ("subject_id", "session_id")
# The root control files are exempt from the ID scan (the lists name the forbidden mice), so they may
# hold only their own fields: IDs, payload file names and digests.
CONTROL = {"box_lists.json": ({"allowed", "forbidden_subject_ids"}, {"id_free_tables"}),
           "manifest.json": ({"files"}, {"tier"})}
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
_TIER = re.compile(r"[a-z][a-z0-9_-]{0,31}")
_DIGEST = re.compile(r"[0-9a-f]{64}")


def load_lists(path: Path) -> tuple[dict[str, set[str]], set[str]]:
    """The allowed IDs per column, and the forbidden subject IDs (the mice held out)."""
    spec = json.loads(Path(path).read_text())
    allowed = {col: {str(v) for v in vals} for col, vals in spec["allowed"].items()}
    return allowed, {str(v) for v in spec["forbidden_subject_ids"]}


def load_id_free(path: Path) -> list[str]:
    """Tables the payload's producer declares to hold no mouse or session IDs."""
    return list(json.loads(Path(path).read_text()).get("id_free_tables", []))


def _read_table(path: Path):
    import pandas as pd
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    # IDs as text; measurements keep their types, so 0.999 is a number, not the token "999"
    return pd.read_csv(path, sep="\t" if path.suffix == ".tsv" else ",",
                       dtype={c: str for c in ID_COLUMNS})


def _parquet_metadata(path: Path) -> str:
    """The names and key-value metadata of a Parquet file's fields, nested ones included, and the
    file's own metadata, as text. The serialised Arrow
    schema is left out: its field names and metadata are read from the schema itself."""
    import pyarrow.parquet as pq

    def fields(field):                  # a field and every field nested in it (struct, list, map)
        yield field
        for i in range(field.type.num_fields):
            yield from fields(field.type.field(i))
    every = [f for top in pq.read_schema(path) for f in fields(top)]
    stores = [pq.read_metadata(path).metadata] + [f.metadata for f in every]
    return _norm("\n".join([f.name for f in every]
                           + [x.decode("utf-8", "replace") for md in stores for k, v in (md or {}).items()
                              if k != b"ARROW:schema" for x in (k, v)]))


def _strict_json(text: str):
    """JSON that refuses duplicate keys (a parser keeps only the last, a reader may see the first)
    and NaN or Infinity."""
    def pairs(items):
        if len({k for k, _ in items}) != len(items):
            raise ValueError("duplicate keys")
        return dict(items)

    def constant(name):
        raise ValueError(f"{name} is not JSON")
    return json.loads(text, object_pairs_hook=pairs, parse_constant=constant)


def _pattern(forbidden):
    """A forbidden ID as a whole number-like token, not inside a longer number."""
    forbidden = sorted({str(v) for v in forbidden})
    return re.compile(r"(?<![0-9])(" + "|".join(map(re.escape, forbidden)) + r")(?![0-9])") \
        if forbidden else None


def _id_list(v) -> bool:
    return isinstance(v, list) and all(
        isinstance(x, (str, int)) and not isinstance(x, bool) and _ID.fullmatch(str(x)) for x in v)


def _file_names(root: Path, names) -> bool:
    """Names of files inside the payload: they carry nothing but the file's own name."""
    base = Path(root).resolve()
    return all(isinstance(n, str) and (base / n).resolve().is_relative_to(base) and (base / n).is_file()
               for n in names)


def check_control_files(root: Path, forbidden=()) -> list[str]:
    """Problems with the root control files: a field they should not have, a value that is not an ID,
    a payload file name or a digest, or (outside the forbidden list) a held-out mouse ID."""
    pattern = _pattern(forbidden)
    problems = []
    for name, (required, optional) in CONTROL.items():
        path = Path(root) / name
        if not path.is_file():
            continue
        try:
            spec = _strict_json(path.read_text())
        except ValueError as e:
            problems.append(f"{name}: control file is not plain JSON ({e})")
            continue
        if not isinstance(spec, dict) or not required <= set(spec) <= required | optional:
            problems.append(f"{name}: control file must have fields {sorted(required)}, and may have "
                            f"{sorted(optional)}, nothing else")
            continue
        if name == "box_lists.json":
            a = spec["allowed"]
            ok = (isinstance(a, dict) and set(a) <= set(ID_COLUMNS) and all(map(_id_list, a.values()))
                  and _id_list(spec["forbidden_subject_ids"])
                  and (isinstance(spec.get("id_free_tables", []), list)
                       and _file_names(root, spec.get("id_free_tables", []))))
        else:
            f = spec["files"]
            ok = (isinstance(f, dict) and _file_names(root, f)
                  and all(isinstance(v, str) and _DIGEST.fullmatch(v) for v in f.values())
                  and (isinstance(spec.get("tier", "x"), str) and _TIER.fullmatch(spec.get("tier", "x"))))
        if not ok:
            problems.append(f"{name}: control file holds a value that is not an ID, a payload file "
                            "name or a digest")
            continue
        # scan everything but the forbidden list itself and the digests (checked above as 64-hex)
        rest = {k: v for k, v in spec.items() if k != "forbidden_subject_ids"}
        if "files" in rest:
            rest["files"] = sorted(rest["files"])
        rest = json.dumps(rest)
        if pattern and (m := pattern.search(rest)):
            problems.append(f"{name}: control file names held-out mouse {m.group(1)}")
    return problems


def _norm(text: str) -> str:
    """Text as a reader sees it: full-width and other compatibility digits folded to ASCII, and
    invisible format characters (zero-width spaces, joiners) removed."""
    return "".join(ch for ch in unicodedata.normalize("NFKC", text) if unicodedata.category(ch) != "Cf")


def _read_text(path: Path) -> tuple[str | None, str | None]:
    """A text file's content as a reader sees it, or why it is refused. JSON is also read through
    its parser, so escaped characters are scanned as the characters they stand for."""
    try:
        text = path.read_bytes().decode("utf-8")
    except UnicodeDecodeError:
        return None, "is not UTF-8 text"
    if "\x00" in text:
        return None, "holds NUL characters"
    if path.suffix in (".json", ".ipynb"):
        try:
            text += "\n" + json.dumps(json.loads(text), ensure_ascii=False)
        except ValueError:
            return None, "is not valid JSON"
    return _norm(text), None


def _numbers(series) -> set[int]:
    """The whole numbers in a numeric column (integers, and floats with no fraction)."""
    import numpy as np
    arr = series.to_numpy(dtype="float64", na_value=np.nan)
    arr = arr[np.isfinite(arr) & (np.abs(arr) < 1e15)]
    arr = arr[arr == np.floor(arr)]
    return set(np.unique(arr).astype(np.int64).tolist())


def _scan_values(rel, name: str, series, pattern, numbers: set[int]) -> str | None:
    """A problem if the values of a column (or of the index) name a held-out mouse. A categorical
    column is scanned by its categories, which keep labels no row uses any more."""
    import pandas as pd
    if hasattr(series, "cat"):           # every category, used or not
        series = pd.Series(series.cat.categories)
    kind = series.dtype.kind
    if kind in "iuf":
        if hit := sorted(_numbers(series) & numbers):
            return f"{rel}: {name} holds held-out mouse {hit[0]}"
    elif kind in "OSUT":
        values = series.dropna()
        if pd.api.types.infer_dtype(values, skipna=True) in ("string", "empty"):
            leaves = values.unique()             # plain text: each distinct value once
        else:                                    # lists, structs, maps: their contents, not a display
            leaves = (leaf for v in values for leaf in _leaves(v))
        for leaf in leaves:
            if why := _scan_leaf(leaf, pattern, numbers):
                return f"{rel}: {name} {why}"
    return None


def _leaves(value):
    """The scalars inside a nested cell: list, array and tuple items, and dict keys and values."""
    import numpy as np
    if isinstance(value, dict):
        for k, v in value.items():
            yield k
            yield from _leaves(v)
    elif isinstance(value, (list, tuple, np.ndarray)):
        for v in value:
            yield from _leaves(v)
    else:
        yield value


def _scan_leaf(leaf, pattern, numbers: set[int]) -> str | None:
    """A number by its whole value, anything else as text."""
    import math
    import numpy as np
    if leaf is None or isinstance(leaf, (bool, np.bool_)):
        return None
    if isinstance(leaf, (int, float, np.integer, np.floating)):
        x = float(leaf)
        if math.isfinite(x) and x == int(x) and int(x) in numbers:
            return f"holds held-out mouse {int(x)}"
        return None
    if m := pattern.search(_norm(str(leaf))):
        return f"names held-out mouse {m.group(1)}"
    return None


def check_payload(root: Path, allowed: dict, forbidden, id_free=()) -> list[str]:
    """Problems with the payload under ``root``; empty when it holds only allowed mice.

    A table must have a ``subject_id`` or ``session_id`` column, unless ``id_free`` names it, and
    every row must carry one of them. Everything else is scanned for held-out mouse IDs: file and
    folder names; Parquet metadata; a table's column names, index and other columns (whole numbers
    by value, text by token); and text files, read as strict UTF-8 (JSON through its parser), with compatibility
    characters folded and invisible ones removed."""
    import pandas as pd
    allowed = {col: {str(v) for v in vals} for col, vals in allowed.items()}
    pattern = _pattern(forbidden)
    numbers = {int(v) for v in map(str, forbidden) if v.isdigit()}
    problems = check_control_files(root, forbidden)
    for path in sorted(Path(root).rglob("*")):
        rel = path.relative_to(root)
        if str(rel) in CONTROL:
            continue                    # root control files: checked above, field by field
        if pattern and (m := pattern.search(_norm(path.name))):
            problems.append(f"{rel}: {'folder' if path.is_dir() else 'file'} name names held-out "
                            f"mouse {m.group(1)}")
        if path.is_dir():
            continue
        if path.suffix == ".parquet" and pattern and (m := pattern.search(_parquet_metadata(path))):
            problems.append(f"{rel}: Parquet schema or metadata names held-out mouse {m.group(1)}")
        if path.suffix in TABLES:
            table = _read_table(path)
            ids = [c for c in ID_COLUMNS if c in table.columns]
            if not ids and str(rel) not in id_free:
                problems.append(f"{rel}: table has no subject_id or session_id column and is not "
                                "declared id-free")
            elif ids and (n := int(table[ids].isna().all(axis=1).sum())):
                problems.append(f"{rel}: {n} rows have no subject_id or session_id")
            for col in ID_COLUMNS:
                if col in table.columns and col not in allowed:
                    problems.append(f"{rel}: has a {col} column but the payload lists no allowed {col}")
                elif col in table.columns:
                    values = table[col].dropna()
                    if isinstance(table[col].dtype, pd.CategoricalDtype):
                        values = pd.Series(table[col].cat.categories)     # used or not
                    extra = sorted({str(v) for v in values} - allowed[col])
                    if extra:
                        problems.append(f"{rel}: {col} not allowed: {extra[:5]}"
                                        f"{' ...' if len(extra) > 5 else ''} ({len(extra)})")
            if not pattern:
                continue
            for col in table.columns:
                if m := pattern.search(_norm(str(col))):
                    problems.append(f"{rel}: column name {col!r} names held-out mouse {m.group(1)}")
            columns = [(f"column {c}", table[c]) for c in table.columns if c not in ID_COLUMNS]
            if not isinstance(table.index, pd.RangeIndex):
                columns.append(("index", table.index.to_series()))
            for name, series in columns:
                if why := _scan_values(rel, name, series, pattern, numbers):
                    problems.append(why)
        elif path.suffix in TEXTS:
            text, why = _read_text(path)
            if why:
                problems.append(f"{rel}: {why}")
            elif pattern and (m := pattern.search(text)):
                problems.append(f"{rel}: names held-out mouse {m.group(1)}")
        else:
            problems.append(f"{rel}: file kind '{path.suffix}' is not allowed in the payload")
    return problems


# What the box may mount: its own binds (/box/prev only in a run that continues an earlier one), and
# what Apptainer mounts under --containall (seen on aind nodes, 2026-12-14). Anything else (an
# inherited APPTAINER_BIND, a site bind) fails the run.
BOX_MOUNTS = {"/", "/box/code", "/box/data", "/box/out", "/box/sock", "/box/prev", "/tmp", "/proc", "/sys", "/dev",
              "/etc/group", "/etc/passwd", "/etc/resolv.conf", "/etc/hosts", "/etc/hostname",
              "/etc/localtime"}
BOX_MOUNT_PREFIXES = ("/dev/", "/proc/", "/sys/")


def check_mounts(mountinfo: str | None = None) -> list[str]:
    """Every mount point in the box is one it should have (from /proc/self/mountinfo)."""
    if mountinfo is None:
        mountinfo = Path("/proc/self/mountinfo").read_text()
    points = {line.split()[4].encode().decode("unicode_escape") for line in mountinfo.splitlines() if line.strip()}
    return [f"unexpected mount in the box: {p}" for p in sorted(points)
            if p not in BOX_MOUNTS and not p.startswith(BOX_MOUNT_PREFIXES)]


def check_absent(paths) -> list[str]:
    return [f"{p} is visible in the box" for p in paths if os.path.exists(p)]


_SECRET_PARTS = {"KEY", "APIKEY", "TOKEN", "SECRET", "PASSWORD", "PASSWD", "CREDENTIALS"}
_DUMMY = {"", "box-no-key"}


def check_env() -> list[str]:
    """No key, token or password in the box's environment, except the box's own dummy key."""
    problems = []
    for name, value in os.environ.items():
        if "sk-ant-" in value:
            problems.append(f"an Anthropic key is in the environment ({name})")
        elif _SECRET_PARTS & set(name.upper().split("_")) and value not in _DUMMY:
            problems.append(f"a secret-like variable is in the environment ({name})")
    return problems


def check_network() -> list[str]:
    problems = []
    try:
        socket.create_connection(("1.1.1.1", 443), timeout=3).close()
        problems.append("outbound network is open (1.1.1.1:443 answered)")
    except OSError:
        pass
    try:
        socket.getaddrinfo("api.anthropic.com", 443)
        problems.append("DNS works in the box (api.anthropic.com resolved)")
    except OSError:
        pass
    return problems


def check_relay(url: str) -> list[str]:
    try:
        with urllib.request.urlopen(f"{url}/_box/health", timeout=10) as r:
            return [] if json.loads(r.read()).get("ok") else ["relay answered without ok"]
    except OSError as e:
        return [f"relay does not answer: {e}"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, help="with --lists: scan this payload (the job does it on the host)")
    ap.add_argument("--lists", type=Path)
    ap.add_argument("--absent", nargs="*", default=["/allen"])
    ap.add_argument("--relay", default="http://127.0.0.1:8765")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    checks = {}
    if a.data and a.lists:
        allowed, forbidden = load_lists(a.lists)
        checks["payload"] = check_payload(a.data, allowed, forbidden, load_id_free(a.lists))
    checks |= {
        "paths": check_absent(a.absent),
        "mounts": check_mounts(),
        "network": check_network(),
        "relay": check_relay(a.relay),
        "key": check_env(),
    }
    ok = not any(checks.values())
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"ok": ok, "checks": checks}, indent=1))
    print(f"[selftest] {'PASS' if ok else 'FAIL'}: " + json.dumps(checks), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
