"""Recompute the second-step witness set and its signed dependencies."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


ARCHIVE = Path(__file__).resolve().parent.parent
PROJECT = ARCHIVE.parent
FIRST, LAST = 2897, 2914
SCRIPTS = ("check.py", "independent_check.py")
EVIDENCE = ("inputs.json", "proof.md", "results.json", "independent_results.json",
            "independent_review.md", *SCRIPTS)


def execute(script, args=()):
    proc = subprocess.run([sys.executable, "-B", str(script), *args],
                          cwd=script.parent, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if proc.returncode:
        raise RuntimeError(f"{script}\n{proc.stdout.decode('utf-8', errors='replace')}")


def check_round(n, scientific):
    directory = ARCHIVE / str(n)
    certificate = json.loads((directory / "acceptance.json").read_bytes())
    assert certificate["round"] == n and certificate["status"] == "ACCEPTED_CONDITIONAL_SCOPE", n
    assert certificate["new_axioms"] == 0 and certificate["scope"], n
    signed_files = certificate["sha256"]
    for name in EVIDENCE:
        assert (directory / name).relative_to(PROJECT).as_posix() in signed_files, (n, name)
    note = ARCHIVE / f"research_note_{n}.md"
    assert note.relative_to(PROJECT).as_posix() in signed_files, n
    assert len(certificate["checks"]) == 2
    assert all(set(cmds) == {s + " --check" for s in SCRIPTS}
               for cmds in certificate["checks"].values())
    for key, signed in signed_files.items():
        path = PROJECT / key
        assert hashlib.sha256(path.read_bytes()).hexdigest() == signed, (n, key)
    if scientific:
        for script in SCRIPTS:
            execute(directory / script, ["--check"])
    return len(signed_files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hashes-only", action="store_true",
                        help="verify evidence and its navigation without executing model calculations")
    opts = parser.parse_args()
    ledger = (PROJECT / "ROADMAP.md").read_text(encoding="utf8")
    stage = (ARCHIVE / "README.md").read_text(encoding="utf8")
    assert 'id="step-two-ledger"' in ledger and 'id="step-two-freedoms"' in ledger
    if not opts.hashes_only:
        baseline = PROJECT / "archive_2878_2896/_shared/verify_common_model_2896.py"
        execute(baseline)
    signed = 0
    for n in range(FIRST, LAST + 1):
        assert f"research_note_{n}.md" in stage, n
        signed += check_round(n, not opts.hashes_only)
    print(f"{LAST-FIRST+1} numbered rounds, {signed} signed evidence references verified")
    if not opts.hashes_only:
        print(f"baseline and {2*(LAST-FIRST+1)} scientific scripts passed in {sys.executable}")


if __name__ == "__main__":
    main()
