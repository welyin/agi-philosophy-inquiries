"""Verify the numbered reports, signed dependencies and computations in this stage."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

STAGE = Path(__file__).resolve().parents[1]
PROJECT = STAGE.parent
SCRIPTS = ("check.py", "independent_check.py")
EVIDENCE = (*SCRIPTS, "inputs.json", "results.json", "proof.md",
            "independent_review.md", "independent_results.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-baseline", action="store_true",
                        help="also run the preceding stage and its paper-36 checks")
    args = parser.parse_args()
    readme = (STAGE / "README.md").read_text(encoding="utf8")
    folders = sorted((p for p in STAGE.iterdir() if p.is_dir() and p.name.isdecimal()),
                     key=lambda p: int(p.name))
    if not folders:
        raise ValueError("No numbered research directories")
    for folder in folders:
        number = int(folder.name)
        note = STAGE / f"research_note_{number}.md"
        certificate = json.loads((folder / "acceptance.json").read_bytes())
        assert certificate["round"] == number and certificate["scope"] and note.name in readme
        assert certificate["status"] == "ACCEPTED_CONDITIONAL_SCOPE" and certificate["new_axioms"] == 0
        assert len(certificate["checks"]) == 2
        required = {(folder / name).relative_to(PROJECT).as_posix() for name in EVIDENCE}
        required.add(note.relative_to(PROJECT).as_posix())
        signed = certificate["sha256"]
        assert required <= signed.keys(), (number, required - signed.keys())
        for name, digest in signed.items():
            path = (PROJECT / name).resolve()
            assert path.is_relative_to(PROJECT.resolve())
            assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, (number, name)
        commands = [script + " --check" for script in SCRIPTS]
        assert all(saved == commands for saved in certificate["checks"].values())
        for script in SCRIPTS:
            subprocess.run([sys.executable, "-B", "-X", "utf8", str(folder / script), "--check"],
                           check=True, cwd=folder)
    if args.with_baseline:
        baseline = PROJECT / "archive_2897_/_shared/verify_step_two.py"
        subprocess.run([sys.executable, "-B", "-X", "utf8", str(baseline)], check=True)
    print(f"Verified {len(folders)} rounds and {2 * len(folders)} scripts under {sys.executable}")


if __name__ == "__main__":
    main()
