"""Round 2249. Two thermal exits of one four-spin material, on its singlet multiplicity."""
import argparse
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
I = ((1, 0), (0, 1))
Q = ((1, 0), (0, -1))
P = ((-0.5, math.sqrt(3) / 2), (math.sqrt(3) / 2, 0.5))


def matrix(fn):
    return tuple(tuple(fn(i, j) for j in range(2)) for i in range(2))


def add(a, b, scale=1):
    return matrix(lambda i, j: a[i][j] + scale * b[i][j])


def times(a, k):
    return matrix(lambda i, j: a[i][j] * k)


def product(a, b):
    return matrix(lambda i, j: sum(a[i][k] * b[k][j] for k in range(2)))


def adj(a):
    return matrix(lambda i, j: a[j][i].conjugate())


def close(a, b):
    return max(abs(a[i][j] - b[i][j]) for i in range(2) for j in range(2))


def pulse(h, norm, t):
    return add(times(I, math.cos(norm * t)), h, -1j * math.sin(norm * t) / norm)


def branches(t, n=0):
    us = []
    for sign in (1, -1):
        if not n:
            us.append(pulse(add(P, Q, sign), math.sqrt(2 - sign), t))
            continue
        step = product(pulse(Q, 1, sign * t / n), pulse(P, 1, t / n))
        u = I
        for _ in range(n):
            u = product(step, u)
        us.append(u)
    return [times(add(us[0], us[1], s), 0.5) for s in (1, -1)]


def tr(a):
    return sum(a[i][i] for i in range(2))


def expect(a, rho):
    z = tr(product(a, rho))
    assert abs(z.imag) < 1e-10
    return z.real


def operated(a, rho):
    return product(product(a, rho), adj(a))


def output(t, angle, n=0, dephase=False):
    initial = operated(pulse(P, 1, angle), ((1, 0), (0, 0)))
    if dephase:
        initial = times(add(initial, operated(P, initial)), 0.5)
    per_page = []
    for k in branches(t, n):
        effect = product(adj(k), k)
        prob = tr(effect).real / 2
        assert close(effect, times(I, prob)) < 1e-11
        rho = operated(k, initial)
        signed = expect(P, rho)
        per_page.append({"probability": prob, "p_and_P_plus": (prob + signed) / 2,
                         "P_times_indicator": signed})
    p_total = sum(row["P_times_indicator"] for row in per_page)
    return {"heat_page": per_page, "P_mean": p_total, "P_initial": expect(P, initial),
            "Q_initial": expect(Q, initial),
            "energy_transferred_from_first_term_in_J": expect(P, initial) - p_total}


def calc(d):
    def original(key):
        return json.loads((HERE / d[key]).read_text(encoding="utf-8-sig"))
    inventory = original("inventory")
    transactions = original("charged_transactions")
    thermal = original("reservoir_pair")
    assert inventory["work_top"] + 1 == d["work_count"]
    assert inventory["radiation_top"] + 1 == d["receiver_count"]
    for port in ("work", "radiation"):
        num, den = inventory["gibbs_ratio_" + port]
        assert num / den == d["inventory_ratio"]
    alt = d["thermal_alternative"]
    base = d["after_two_transactions"]
    gap = thermal["gap_steps"]
    assert alt["receiver"] in transactions["thermal_pair_low_levels"]
    assert base["receiver"] - alt["receiver"] == alt["rotor"]**2 - base["rotor"]**2 == gap
    levels = inventory["matter_levels"]
    liberated = sum(levels[site + "_parent"] - levels[site + "_daughter"] for site in ("A", "B"))
    assert d["receiver_before"] + liberated == base["receiver"]
    source_total = 2*levels["A_parent"] + d["initial_j"]**2 + d["work_before"] + d["receiver_before"]
    assert source_total == 2*levels["B_daughter"] + base["rotor"]**2 + base["work"] + base["receiver"] == 32
    assert close(add(product(P, Q), product(Q, P)), times(I, -1)) < 1e-12
    t = math.pi * d["read_time_Jtau_over_hbar_pi"]
    angles = [math.pi * a for a in d["source_angles_pi"]]
    analog = [output(t, angle) for angle in angles]
    sealed = [output(t, angle, dephase=True) for angle in angles]
    assert abs(sealed[0]["P_mean"] - sealed[1]["P_mean"]) < 1e-12
    contrast = (analog[0]["P_mean"] - analog[1]["P_mean"]) / 2
    expected = 3 / 8 * (math.sin(2*t) - math.sin(2*math.sqrt(3)*t) / math.sqrt(3))
    assert abs(contrast - expected) < 1e-12
    for u in (0.13, 0.41, 1.1, t, 2.72):
        prob = output(u, angles[0])["heat_page"][1]["probability"]
        assert abs(prob - (1 - math.cos(u) * math.cos(math.sqrt(3)*u))/2) < 1e-12
    digital = {}
    for n in d["digital_steps"]:
        outs = [output(t, a, n) for a in angles]
        digital[str(n)] = {"prob_heat": outs[0]["heat_page"][1]["probability"],
                           "joint_heat_P_plus": [x["heat_page"][1]["p_and_P_plus"] for x in outs],
                           "P_means": [x["P_mean"] for x in outs],
                           "operator_error_upper_bound": math.sqrt(3)*t*t/(2*n)}
    def mass(index, size):
        r = d["inventory_ratio"]
        return (1-r)*r**index/(1-r**size)
    src = (math.prod(n / z for n, z in (d["source_four_spin_fraction"],
                                         d["initial_rotor_zero_fraction"]))
           * mass(d["work_before"], d["work_count"])
           * mass(d["receiver_before"], d["receiver_count"]))
    states = [d["after_two_transactions"], d["thermal_alternative"]]
    energies = [s["rotor"]**2 + s["work"] + s["receiver"] for s in states]
    assert energies == [18,18]
    joint = [o["heat_page"][1]["p_and_P_plus"] for o in analog]
    p_var = (joint[0] - joint[1]) / 2
    width = d["fixed_window_halfwidth"]
    window_current = []
    warehouse_current = []
    for angle in angles:
        lo = output(t - width, angle)
        hi = output(t + width, angle)
        window_current.append((lo["P_mean"] - hi["P_mean"]) / (2 * width))
        delta = hi["heat_page"][1]["probability"] - lo["heat_page"][1]["probability"]
        warehouse_current.append(-3 * delta / (2 * width))
    assert window_current[0] > 1 and window_current[1] < -1
    assert abs(warehouse_current[0] - warehouse_current[1]) < 1e-12
    echo = []
    for k in branches(t):
        restored = product(adj(k), k)
        assert close(restored, times(I, 0.5)) < 1e-12
        echo.append(tr(product(adj(restored), restored)).real / 2)
    digital4 = digital["4"]
    assert digital4["joint_heat_P_plus"][0] != digital4["joint_heat_P_plus"][1]
    # On fresh calibration shots with h=0, a pi/4 plus a reversed pulse is identity;
    # same sign gives certain exchange. X_h preserves the selected total energy.
    return {"source_joint_fraction": src, "joint_fraction_after_heat_exit": src/2,
            "root_joint_heat_and_P_plus": [src*q for q in joint],
            "selected_rotor_work_receiver_energy": energies, "analog_plus_minus": analog,
            "sealed_P_pointer_plus_minus": sealed, "P_signed_contrast_half_difference": contrast,
            "heat_and_P_plus_signed_contrast_half_difference": p_var,
            "finite_window_internal_current_in_J_squared_over_hbar": window_current,
            "finite_window_receiver_current_in_Delta_J_over_hbar": warehouse_current,
            "joint_read_page_and_undo_to_initial_heat_state": echo,
            "resolved_heat_delta_receiver": [0,-3], "analog_mean_receiver_change": -1.5,
            "digital": digital, "route_phase_calibration_transfer_opposite_same": [0,1]}


def normalize(value):
    if isinstance(value, float):
        rounded = round(value, 12)
        return 0.0 if rounded == 0 else rounded
    if isinstance(value, list):
        return [normalize(v) for v in value]
    if isinstance(value, dict):
        return {k: normalize(v) for k, v in value.items()}
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    result = json.dumps(normalize(calc(data)), indent=2, ensure_ascii=False) + "\n"
    path = HERE/"results.json"
    if args.check:
        if path.read_bytes() != result.encode():
            raise SystemExit("results.json differs")
    else:
        path.write_bytes(result.encode())
    print(hashlib.sha256(result.encode()).hexdigest()[:12])


if __name__ == "__main__":
    main()
