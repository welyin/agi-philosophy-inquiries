"""Verify the byte-frozen 2897–3669 certificates against the physically split archives."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import unquote, urlsplit

from prepare_manifest import (HERE, PROJECT, ROUNDS, STAGES, VERSION, check_inventory,
                              checked_path, destination, digest, immutable, logical_round,
                              phase_map, read_json, reconstruct)


SCRIPTS = ("check.py", "independent_check.py")
EVIDENCE = (*SCRIPTS, "inputs.json", "results.json", "proof.md",
            "independent_review.md", "independent_results.json")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def local_links(index):
    # Stage READMEs use repository Markdown links, including explicit anchors.
    raw = index.read_text(encoding="utf-8-sig")
    result = set()
    pattern = r"\]\(\s*(?:<([^>]+)>|([^\s)]+))(?:\s+[\"'][^\n]*?[\"'])?\)"
    for match in re.finditer(pattern, raw):
        target = match[1] or match[2]
        url = urlsplit(target)
        if url.scheme or url.netloc or not url.path:
            continue
        path = (index.parent / unquote(url.path)).resolve()
        require(path.is_relative_to(PROJECT.parent.resolve()), f"Navigation escapes repository: {target}")
        require(path.exists(), f"Dead link in {index}: {target}")
        result.add(path)
    return result


def verify(stage=None, replay=False, baseline=False):
    phases = phase_map()
    stage_names = set(phases.values())
    if stage is not None:
        require(stage in stage_names, f"Unknown phase {stage!r}")
    selection = {n for n in ROUNDS if stage is None or phases[n] == stage}
    if baseline:
        selection.update(range(2897,2915))
    manifest = read_json(HERE/"manifest.json")
    files = manifest["files"]
    edits = manifest["edits"]
    require(manifest["version"] == VERSION and manifest["rounds"] == len(ROUNDS), "Manifest version/range")
    require(set(edits) <= files.keys(), "Unknown edit entries")
    check_inventory({key:value[1] for key,value in files.items()})
    require(manifest["archive_files"] == 7101 and manifest["references"] == 10223,
            "Frozen inventory counts do not match")
    physical = {}
    for key,(new,before) in files.items():
        require(new == destination(key,phases), f"Incorrect route: {key} -> {new}")
        require(re.fullmatch(r"[a-f0-9]{64}",before) is not None, f"Invalid original hash: {key}")
        require(not (key in edits and immutable(key)), f"Unexpected edit of sealed file: {key}")
        target = checked_path(PROJECT,new).resolve()
        require(target not in physical, f"Aliased archive destination: {key} / {physical.get(target)}")
        physical[target] = key

    @lru_cache(maxsize=None)
    def original_hash(key):
        require(key in files, f"Missing frozen evidence: {key}")
        new,before = files[key]
        raw = checked_path(PROJECT,new).read_bytes()
        if key in edits:
            edit = edits[key]
            require(digest(raw) == edit["after"], f"Current hash mismatch: {new}")
            raw = reconstruct(raw,edit["reverse"])
        got = digest(raw)
        require(got == before, f"Frozen hash mismatch: {key}")
        return got

    if stage is None:
        for key in files:
            original_hash(key)
    else:
        for key,(new,_) in files.items():
            if new.split("/",1)[0] in {phases[n] for n in selection}:
                original_hash(key)

    phase_reports = {}
    for phase in sorted({phases[n] for n in selection}):
        path = PROJECT/phase
        expected = {n for n in ROUNDS if phases[n] == phase}
        numbers = {int(x.name) for x in path.iterdir() if x.is_dir() and x.name.isdecimal()}
        require(numbers == expected, f"Physical phase {phase} differs by {sorted(numbers ^ expected)}")
        notes = {x.name for x in path.glob("research_note_*.md")}
        expected_notes = {f"research_note_{n}.md" for n in expected}
        require(notes == expected_notes, f"Numbered reports differ in {phase}: {notes ^ expected_notes}")
        phase_reports[phase] = local_links(path/"README.md")

    if baseline:
        previous=PROJECT/"archive_2878_2896/_shared/verify_common_model_2896.py"
        subprocess.run([sys.executable,"-B","-X","utf8",str(previous)],check=True,cwd=previous.parent)
    ref_count, script_count = 0, 0
    for n in sorted(selection):
        key = logical_round(n)
        old_stage = key.split("/",1)[0]
        record_key = key+"/acceptance.json"
        original_hash(record_key)
        path = checked_path(PROJECT, files[record_key][0])
        record = read_json(path)
        note = f"research_note_{n}.md"
        require((path.parent.parent/note).resolve() in phase_reports[phases[n]],
                f"Missing navigation link to {note}")
        require(record["round"] == n and record["status"] == "ACCEPTED_CONDITIONAL_SCOPE"
                and record["new_axioms"] == 0 and record["scope"], f"Certificate {n}")
        checks = record["checks"]
        command_sets = list(checks.values())
        require(len(command_sets)==2 and command_sets[0]==command_sets[1], f"Two-runtime commands for {n}")
        commands = command_sets[0]
        require(isinstance(commands,list) and len(commands)==len(set(commands))
                and all(isinstance(cmd,str) and re.fullmatch(r"[A-Za-z0-9_]+\.py --check",cmd) for cmd in commands),
                f"Invalid command list for {n}")
        scripts = [cmd.split()[0] for cmd in commands]
        require(set(SCRIPTS)<=set(scripts), f"Missing main/independent replay in {n}")
        required = {f"{key}/{s}" for s in (*EVIDENCE,*scripts)} | {f"{old_stage}/{note}"}
        require(required <= record["sha256"].keys(), f"Incomplete certificate evidence at {n}")
        for signed,h in record["sha256"].items():
            require(original_hash(signed)==h, f"Certificate {n}: {signed}")
            ref_count+=1
        if replay:
            for script in scripts:
                subprocess.run([sys.executable,"-B","-X","utf8",str(path.parent/script),"--check"],
                               check=True,cwd=path.parent)
                script_count+=1
    if stage is None:
        require(ref_count==manifest["references"], "Missing signed references")
    return {"rounds":len(selection),"phases":len(phase_reports),"receipt_hash_references":ref_count,
            "historical_paths_verified":original_hash.cache_info().currsize,
            "scientific_replays":script_count,"interpreter":sys.executable}


if __name__=="__main__":
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("--stage",help="one physical archive directory name; default checks every phase")
    args.add_argument("--replay",action="store_true",help="also execute both checks in the selected rounds using this interpreter")
    args.add_argument("--with-baseline",action="store_true",help="include rounds 2897–2914 and the original paper-36 baseline")
    options=args.parse_args()
    print(json.dumps(verify(options.stage,options.replay,options.with_baseline),ensure_ascii=False))

