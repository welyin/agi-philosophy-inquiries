"""Independent light-front accounting of a local pulse, cargo and two finite bodies."""
import argparse
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def run():
    fixture = json.loads((HERE.parent / "2777" / "inputs.json").read_text(encoding="utf8"))
    length = math.dist(*fixture["relation_docks"])
    c = 4.0
    results = []
    for direction, energy in ((1, 3), (1, 7), (-1, 5)):
        plus = energy * (1 + direction)
        minus = energy * (1 - direction)
        # Each tuple is (E+cp,E-cp). All three initial bodies have fixed identities.
        source = (80 - plus, 80 - minus)
        moving = (40 + plus, 10 + minus)
        target = (60 + moving[0], 60 + moving[1])
        assert source[0] + target[0] == 180 and source[1] + target[1] == 150
        assert min(source) > 0
        rest = math.sqrt(math.prod(moving))
        velocity = c * (moving[0] - moving[1]) / sum(moving)
        travel = length / velocity
        # Find proper interval by the product of null-coordinate displacements.
        proper = math.sqrt((travel + length / c) * (travel - length / c))
        phase = 2 * proper
        energy_recovered = (math.prod(target) - 60**2 - rest**2) / 120
        assert abs(energy_recovered - sum(moving) / 2) < 1e-11
        # Check in a separately chosen moving chart without changing the pulse or clock.
        k = 1.6
        moving_b = (moving[0] / k, moving[1] * k)
        times_b = ((travel + length / c) / k, (travel - length / c) * k)
        assert abs(times_b[0] / times_b[1] - moving_b[0] / moving_b[1]) < 1e-12
        assert abs(phase - 2 * math.sqrt(math.prod(times_b))) < 1e-12
        results.append([energy_recovered, rest, travel, phase])
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    data = run()
    path = HERE / "independent_results.json"
    if args.write:
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")
    else:
        old = json.loads(path.read_text(encoding="utf8"))
        assert len(old) == len(data)
        assert all(len(a) == len(b) and all(math.isclose(x, y, abs_tol=1e-11) for x, y in zip(a, b))
                   for a, b in zip(old, data))
    print("2781 independent finite-source, recoil and phase checks passed")
