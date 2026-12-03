"""Exact heat and momentum coincidence weights for the resolved resonant pulse."""
import argparse
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent


def coincidence(singlet, excited, conversion, singlet_reflection):
    down = (1 - singlet) * (1 - excited) * conversion / 8
    up = singlet * excited * conversion
    same_s = singlet - up
    same_o = 1 - singlet - down
    output = {
        "minus": [down * singlet_reflection, down * (1 - singlet_reflection)],
        "zero": [same_s * singlet_reflection, same_o + same_s * (1 - singlet_reflection)],
        "plus": [F(0), up],
    }
    final_s = singlet + down - up
    reflected = sum(row[0] for row in output.values())
    assert reflected == singlet_reflection * final_s
    assert sum(sum(row) for row in output.values()) == 1
    assert up - down == (singlet_reflection * singlet - reflected) / singlet_reflection
    return output


def calculate():
    scattering = json.loads((HERE.parent / "2059/results.json").read_bytes())
    calibrated = scattering["conditional_rows"][-1]["channels"]
    reflection = F(8, 9)
    assert abs(calibrated["singlet"][2] - float(reflection)) < 1e-10
    assert calibrated["octet"][2] == 0
    excited = F(2, 7)
    steady = (1 - excited) / (1 + 7 * excited)
    examples = {}
    for name, singlet, conversion in [
        ("steady_resonant_full", steady, F(1)),
        ("loaded_singlet_partial", F(1), F(1, 2)),
        ("loaded_octet_partial", F(0), F(1, 2)),
    ]:
        table = coincidence(singlet, excited, conversion, reflection)
        examples[name] = {key: [str(v) for v in row] for key, row in table.items()}
    table = coincidence(steady, excited, F(1), reflection)
    r = sum(row[0] for row in table.values())
    assert table["minus"][0] == F(80, 1323)
    assert table["minus"][0] / r == excited
    return {"rows_heat_into_matter_in_gap_units": [-1, 0, 1],
            "columns": ["recoil", "no recoil"], "tables": examples,
            "scrambled_heat_tag_same_marginals": str(sum(table["minus"]) * r),
            "stationary_resolved_negative_heat_and_recoil": str(table["minus"][0])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(calculate(), indent=2) + "\n").encode()
    path = HERE / "heat_recoil_results.json"
    if args.check:
        assert json.loads(path.read_bytes()) == json.loads(data)
    else:
        path.write_bytes(data)
    print(hashlib.sha256(data).hexdigest()[:12])
