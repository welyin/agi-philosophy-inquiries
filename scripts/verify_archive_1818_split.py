"""Locate archived rounds and verify original evidence against unmodified acceptance receipts."""
import argparse
import base64
import hashlib
import json
from functools import lru_cache
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "research_cognition_physics"
CATALOG = BASE / "_migration/split_1818_2776"
OLD = "research_cognition_physics/archive_1818_"


@lru_cache(maxsize=None)
def catalog(name):
    return json.loads((CATALOG / name).read_bytes())


def stage(number):
    for item in catalog("phases.json")["phases"]:
        if item["start"] <= number <= item["end"]:
            return f'archive_{item["start"]}_{item["end"]}'
    raise ValueError(f"Round outside the archive: {number}")


def physical_path(name):
    logical = Path(name)
    if logical.is_absolute():
        logical = logical.relative_to(ROOT)
    name = logical.as_posix()
    if ".." in PurePosixPath(name).parts or ":" in name:
        raise ValueError(f"Invalid project-relative path: {name}")
    if not name.startswith(OLD + "/"):
        return ROOT / logical
    short = name[len(OLD)+1:]
    mapped = catalog("paths.json")["special"].get(short)
    if mapped:
        return BASE / mapped
    head = short.split("/", 1)[0]
    number = head.removeprefix("research_note_").removesuffix(".md")
    if not number.isdecimal():
        raise ValueError(f"Unknown archival path: {name}")
    return BASE / stage(int(number)) / short


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def original_bytes(name):
    path = physical_path(name)
    raw = path.read_bytes()
    key = Path(name)
    if key.is_absolute():
        key = key.relative_to(ROOT)
    change = catalog("manifest.json")["edits"].get(key.as_posix())
    if change:
        if sha(raw) != change["after"]:
            raise ValueError(f"Changed archived evidence: {path}")
        parts = []
        last = 0
        for offset, size, previous in change["reverse"]:
            if not last <= offset <= offset + size <= len(raw):
                raise ValueError(f"Invalid path-edit interval: {path}")
            parts.extend((raw[last:offset], base64.b64decode(previous, validate=True)))
            last = offset + size
        parts.append(raw[last:])
        raw = b"".join(parts)
        if sha(raw) != change["before"]:
            raise ValueError(f"Cannot recover original: {path}")
    return raw


def verify():
    manifest = catalog("manifest.json")
    rounds = [n for phase in catalog("phases.json")["phases"]
              for n in range(phase["start"], phase["end"]+1)]
    if rounds != list(range(1818, 2777)) or (ROOT / OLD).exists():
        raise ValueError("Unexpected stage coverage or old directory")
    digests = {}
    def original_hash(name):
        if name not in digests:
            digests[name] = sha(original_bytes(name))
        return digests[name]
    destinations = set()
    for short, expected in manifest["old_files"].items():
        name = OLD + "/" + short
        dest = physical_path(name)
        if dest in destinations or original_hash(name) != expected:
            raise ValueError(f"Inventory mismatch: {name}")
        destinations.add(dest)
    for name, change in manifest["edits"].items():
        if original_hash(name) != change["before"]:
            raise ValueError(name)
    bound, accepted, notes = 0, [], []
    for n in rounds:
        d = physical_path(f"{OLD}/{n}")
        if not d.is_dir():
            raise ValueError(f"No directory for round {n}")
        if (d.parent / f"research_note_{n}.md").is_file():
            notes.append(n)
        receipt = d / "acceptance.json"
        if not receipt.is_file():
            continue
        item = json.loads(receipt.read_bytes())
        if item["round"] != n or not {"check.py", "independent_check.py"} <= item["checks"].keys():
            raise ValueError(f"Invalid historical receipt: {receipt}")
        for name, expected in item["sha256"].items():
            if original_hash(name) != expected:
                raise ValueError(f"Round {n}, hash mismatch: {name}")
            bound += 1
        accepted.append(n)
    if accepted != rounds or notes != rounds:
        raise ValueError("Missing accepted round or numbered report after relocation")
    return {"stages": len(catalog("phases.json")["phases"]), "rounds": len(rounds),
            "reports": len(notes), "historical_receipts": len(accepted),
            "bound_file_references": bound, "original_files": len(destinations),
            "verified_original_hashes": len(digests)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print(json.dumps(verify(), ensure_ascii=False, indent=2))
