"""Predict the signed volume of released rectangular matter boxes at fourth order."""
from argparse import ArgumentParser
from fractions import Fraction as F
from hashlib import sha256
import json
import math
from pathlib import Path
import runpy


HERE = Path(__file__).resolve().parent


def catalogue():
    stage = HERE.parent
    old = runpy.run_path(str(stage / "../archive_1818_1854/1840" / "check.py"))
    slots = old["catalogue"]()
    source = old["physical_inputs"]()
    cfg = json.loads((stage / "1897" / "inputs.json").read_bytes())
    weights = {word: -weight for word, weight in cfg["shared_protocol_training"].items()}
    weights[cfg["holdout"]] = 1
    cases = {}
    for word, weight in weights.items():
        tags = tuple(map(int, word))
        species, mode, flag = slots[tags]
        count = sum(x != 0 for x in tags)
        prob = F(1, 2) * F(2, 9) ** count * F(5, 18) ** (3 - count)
        actual = sum(math.prod(float(branch[1, t, t].real) for t in tags)
                     for branch in source) / 2
        assert abs(actual - float(prob)) < 1e-13
        if species == "Dirac":
            rows = [(2, 3, tuple(x * x for x in mode))]
            shape = [F(x * x, 3) for x in mode]   # force in sqrt(2) KG energy units
        else:
            assert species == "KG"
            rows = [(2 * mode[i], 1, tuple(int(j == i) for j in range(3)))
                    for i in range(3) if mode[i]]
            shape = list(map(F, mode))
        assert all(sum(k2) == mass ** 2 for _, mass, k2 in rows)
        assert sum(shape) == count
        cases[word] = dict(weight=weight, rows=rows, prob=prob, shape=shape, flag=flag)
    return cases


def force(s, rows, spring):
    side = [1 + x for x in s]
    result = [0., 0., -spring * s[2]]
    for multiplicity, mass, k2 in rows:
        energy = math.sqrt(mass * mass + sum(k2[i] / side[i] ** 2 for i in range(3)))
        for i in range(3):
            result[i] += multiplicity * k2[i] / (energy * side[i] ** 3)
    return result


def propagate(rows, spring, time, steps):
    def derivative(state):
        return state[3:] + force(state[:3], rows, spring)
    dt = time / steps
    current = [0.] * 6
    for _ in range(steps):
        a = derivative(current)
        b = derivative([v + dt * d / 2 for v, d in zip(current, a)])
        c = derivative([v + dt * d / 2 for v, d in zip(current, b)])
        d = derivative([v + dt * u for v, u in zip(current, c)])
        current = [v + dt * (i + 2*j + 2*k + l) / 6
                   for v, i, j, k, l in zip(current, a, b, c, d)]
    x, y, z = current[:3]
    return x + y + z + x*y + y*z + z*x + x*y*z


def round_case(cases, spring, time, coefficient):
    # Valid for all these occupied modes at positive extensions while
    # sqrt(spring)*time <= pi.  P,L,B control field force and derivatives.
    assert math.sqrt(spring) * time < math.pi
    p, lipschitz, second = 6, 24 + spring, 144
    sixth_x = (lipschitz ** 2 * p / 24 + second * p ** 2 / 8) / 30
    sixth_v = 3 * sixth_x + lipschitz * p ** 2 / 8 + p ** 3 / 8
    absolute_weight = sum(abs(v["weight"]) for v in cases.values())
    error = absolute_weight * sixth_v * time ** 6
    centre = coefficient * time ** 4
    estimates = [sum(v["weight"] * propagate(v["rows"], spring, time, steps)
                     for v in cases.values()) for steps in (64, 128)]
    assert all(abs(value - centre) <= error for value in estimates)
    assert abs(estimates[0] - estimates[1]) < 1.e-13
    return {
        "coefficient_u4": round(coefficient, 11),
        "per_word_sixth_order_remainder_factor": round(sixth_v, 8),
        "signed_readout_interval": [float(f"{v:.12g}") for v in (centre-error, centre+error)],
        "separate_word_rk4_crosscheck": float(f"{estimates[-1]:.9g}"),
    }


def run():
    cases = catalogue()
    delta = [sum(v["weight"] * v["shape"][i] for v in cases.values()) for i in range(3)]
    trace2 = sum(v["weight"] * 2 * sum(v["shape"]) ** 2 for v in cases.values())
    norm2 = sum(v["weight"] * 2 * sum(x*x for x in v["shape"]) for v in cases.values())
    coefficient = (6 * trace2 - 11 * norm2) / 48
    assert delta == [F(-11, 3), F(4, 3), F(7, 3)]
    assert (trace2, norm2, coefficient) == (-8, F(-56, 3), F(59, 18))
    raw_trace = sum(v["weight"]*v["prob"]*sum(v["shape"]) for v in cases.values())
    assert raw_trace == F(5, 729)
    scalar_from_x = coefficient / (2 * delta[0] ** 2)
    assert scalar_from_x == F(59, 484)
    time = .02
    spring = 48
    stiff_coefficient = float(coefficient) - spring*math.sqrt(2)*float(delta[2])/24
    free = round_case(cases, 0, time, float(coefficient))
    stiff = round_case(cases, spring, time, stiff_coefficient)
    assert free["signed_readout_interval"][0] > 12*5.e-9
    assert stiff["signed_readout_interval"][1] < -12*5.e-9
    return {
        "relative_free_release_time": time,
        "weights_and_common_source_joint_rates": {w: [v["weight"], str(v["prob"])]
                                                for w,v in sorted(cases.items())},
        "force_contrast_over_sqrt2": list(map(str, delta)),
        "weighted_trace_squares_and_force_norm_squares": [str(trace2), str(norm2)],
        "unstratified_first_volume_trace_over_sqrt2_before_return_filter": str(raw_trace),
        "single_x_acceleration_squared_to_fourth_volume_coefficient": str(scalar_from_x),
        "common_inertia_free_walls": free,
        "same_accelerations_spring_z_48": stiff,
        "per_conditional_readout_and_blank_abs_error_example": 5.e-9,
        "total_measurement_error_example": 6.e-8,
    }


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = json.dumps(run(), ensure_ascii=False, indent=2) + "\n"
    target = HERE / "independent_results.json"
    if args.check:
        if json.loads(target.read_bytes()) != json.loads(data):
            raise SystemExit("Stored results differ")
    else:
        target.write_bytes(data.encode("utf-8"))
    print("1898 released volume", sha256(data.encode("utf-8")).hexdigest()[:12])
