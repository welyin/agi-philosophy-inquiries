"""Freeze the original evidence before moving, then record byte-reversible path edits."""
import argparse
import base64
from difflib import SequenceMatcher
import hashlib
import json
from pathlib import Path, PurePosixPath
import re


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
STAGES = ("archive_2897_", "archive_2915_")
ROUNDS = range(2897, 3670)
VERSION = 1
# Frozen before any relocation, with sorted UTF-8 project-relative names.
INVENTORY_SHA256 = "b46e0c1e626ae5ac5266583ec4da546910bef84f9e340f00f77b22d1a203e155"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def check_inventory(files):
    raw = json.dumps(files, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    if digest(raw) != INVENTORY_SHA256:
        raise ValueError("The original inventory differs from the pre-relocation fingerprint")


def logical_round(number):
    return f"{STAGES[number >= 2915]}/{number}"


def checked_path(root, name):
    parts = PurePosixPath(name).parts
    if (not parts or name != "/".join(parts) or name.startswith("/")
            or "\\" in name or ":" in name or ".." in parts):
        raise ValueError(f"Invalid logical path: {name!r}")
    path = root.joinpath(*parts)
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Path escaped archive: {name!r}")
    return path


def read_json(path):
    return json.loads(path.read_bytes())


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    data = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    with tmp.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(data + "\n")
    tmp.replace(path)


def snapshot(directory):
    files = {}
    refs = {}
    count = 0
    for number in ROUNDS:
        name = logical_round(number) + "/acceptance.json"
        record = read_json(checked_path(PROJECT, name))
        if record["round"] != number:
            raise ValueError(f"Number mismatch: {name}")
        for logical, original in record["sha256"].items():
            if refs.setdefault(logical, original) != original:
                raise ValueError(f"Conflicting signed versions: {name}: {logical}")
            count += 1
    for archive in STAGES:
        root = PROJECT / archive
        nums = {int(p.name) for p in root.iterdir() if p.is_dir() and p.name.isdecimal()}
        expected = {n for n in ROUNDS if logical_round(n).startswith(archive + "/")}
        if nums != expected:
            raise ValueError(f"Unexpected old range in {archive}: {sorted(nums ^ expected)}")
        for path in root.rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
                files[path.relative_to(PROJECT).as_posix()] = None
    own_count = len(files)
    for key in refs:
        files.setdefault(key, None)
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise ValueError(f"Snapshot destination must be empty: {directory}")
    blobs = directory / "blobs"
    blobs.mkdir()
    for logical in sorted(files):
        data = checked_path(PROJECT, logical).read_bytes()
        h = digest(data)
        if logical in refs and h != refs[logical]:
            raise ValueError(f"Original receipt hash mismatch: {logical}")
        target = blobs / h
        if not target.exists():
            target.write_bytes(data)
        files[logical] = h
    check_inventory(files)
    snap = {"version": VERSION, "files": dict(sorted(files.items())),
            "rounds": len(ROUNDS), "archive_files": own_count, "references": count}
    write_json(directory / "snapshot.json", snap)
    return {k: v for k, v in snap.items() if k != "files"} | {"stored_paths": len(files)}


def phase_map():
    data = read_json(HERE / "phases.json")
    if not isinstance(data, list):
        raise ValueError("phases.json must be a list of first/last/title/summary records")
    mapping = {}
    nxt = ROUNDS.start
    for p in data:
        first, last = p["first"], p["last"]
        if (not isinstance(first,int) or not isinstance(last,int) or first != nxt
                or last < first or not p["title"] or not p["summary"]):
            raise ValueError(f"Invalid or discontinuous phase: {p}")
        stage = f"archive_{first}_{last}"
        for n in range(first, last+1):
            mapping[n] = stage
        nxt = last+1
    if nxt != ROUNDS.stop:
        raise ValueError(f"Expected final round {ROUNDS.stop-1}, got {nxt-1}")
    return mapping


def destination(logical, phases):
    parts = logical.split("/")
    if parts[0] not in STAGES:
        return logical
    old, head = parts[:2]
    if head.isdecimal():
        number = int(head)
    elif m := re.fullmatch(r"research_note_([0-9]+)\.md", head):
        number = int(m.group(1))
    elif parts[1:] == ["_shared", "acceptance_3240_before_connected_correlations.json"]:
        number = 3240
    elif parts[1:] in (["README.md"], ["_shared","verify_rounds.py"], ["_shared","verify_step_two.py"]):
        return (HERE.relative_to(PROJECT) / "originals" / old / parts[-1]).as_posix()
    else:
        raise ValueError(f"Unmapped historical path: {logical}")
    return "/".join([phases[number], *parts[1:]])


def reverse_edits(current, original):
    # Align whole lines, then align path-like tokens in each changed run.
    # Offsets and sizes are bytes in the current file, including its exact line endings.
    now, old = current.splitlines(keepends=True), original.splitlines(keepends=True)
    offsets = [0]
    for line in now:
        offsets.append(offsets[-1]+len(line))
    ops = []
    token_re = re.compile(rb"[A-Za-z0-9_]+|[ \r\n\t]+|[^A-Za-z0-9_ \r\n\t]")
    def emit(start, a, b):
        ta, tb = token_re.findall(a), token_re.findall(b)
        oa = [0]
        for token in ta:
            oa.append(oa[-1]+len(token))
        for tag, i, j, u, v in SequenceMatcher(None,ta,tb,autojunk=max(len(ta),len(tb))>5000).get_opcodes():
            if tag != "equal":
                ops.append([start+oa[i],oa[j]-oa[i],base64.b64encode(b"".join(tb[u:v])).decode("ascii")])
    for tag, i, j, u, v in SequenceMatcher(None,now,old,autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        if j-i == v-u:
            for ix in range(j-i):
                emit(offsets[i+ix],now[i+ix],old[u+ix])
        else:
            emit(offsets[i],b"".join(now[i:j]),b"".join(old[u:v]))
    return ops


def reconstruct(data, ops):
    chunks, end = [], 0
    for start, size, previous in ops:
        if not 0 <= end <= start <= start+size <= len(data):
            raise ValueError("Invalid or overlapping reverse edit")
        chunks.extend((data[end:start],base64.b64decode(previous,validate=True)))
        end = start+size
    return b"".join(chunks)+data[end:]


def immutable(name):
    path = PurePosixPath(name)
    return (path.name.startswith("acceptance") and path.suffix == ".json"
            or "result" in path.stem.lower() and path.suffix == ".json"
            or path.parts[0] in STAGES and (path.name == "README.md" and len(path.parts)==2
                                            or path.name in ("verify_rounds.py","verify_step_two.py")
                                            and len(path.parts)==3 and path.parts[1]=="_shared"))


def finalize(directory):
    snap = read_json(directory / "snapshot.json")
    if snap["version"] != VERSION or snap["rounds"] != len(ROUNDS):
        raise ValueError("Wrong snapshot")
    check_inventory(snap["files"])
    phases = phase_map()
    entries, edits, seen = {}, {}, set()
    for key, before in snap["files"].items():
        physical = destination(key, phases)
        path = checked_path(PROJECT, physical)
        if path.resolve() in seen:
            raise ValueError(f"Two old paths resolve to the same destination: {physical}")
        seen.add(path.resolve())
        frozen = (directory / "blobs" / before).read_bytes()
        if digest(frozen) != before:
            raise ValueError(f"Corrupt snapshot blob for {key}")
        new = path.read_bytes()
        after = digest(new)
        entries[key] = [physical,before]
        if after != before:
            if immutable(key):
                raise ValueError(f"Frozen result, original verifier/index or receipt was changed: {key}")
            patch = reverse_edits(new,frozen)
            if reconstruct(new,patch) != frozen:
                raise ValueError(f"Reverse check failed: {key}")
            edits[key] = {"after": after, "reverse": patch}
    # Recheck every historical reference against the preserved, original receipt.
    count = 0
    for number in ROUNDS:
        rkey = logical_round(number) + "/acceptance.json"
        item = read_json(checked_path(PROJECT,entries[rkey][0]))
        for key, h in item["sha256"].items():
            if entries[key][1] != h:
                raise ValueError(f"Snapshot disagrees with certificate {number}: {key}")
            count += 1
    if count != snap["references"]:
        raise ValueError("Receipt reference count changed")
    manifest = {k:v for k,v in snap.items() if k != "files"}
    manifest.update(files=entries, edits=edits)
    write_json(HERE / "manifest.json", manifest)
    return {"archived_files":snap["archive_files"],"paths":len(entries),"edits":len(edits),"references":count}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--snapshot", action="store_true")
    action.add_argument("--finalize", action="store_true")
    parser.add_argument("--snapshot-dir", type=Path, required=True,
                        help="external temporary directory retaining content-addressed original bytes")
    opts = parser.parse_args()
    external = opts.snapshot_dir.resolve()
    repo = PROJECT.parent
    if external.is_relative_to(repo) or repo.is_relative_to(external):
        parser.error("Choose a dedicated temporary directory outside the repository")
    print(json.dumps((snapshot if opts.snapshot else finalize)(external)))

