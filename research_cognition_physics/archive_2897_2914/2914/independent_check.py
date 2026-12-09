"""Independent double-integral lower bounds and a proper-clock finite scalar readout."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def pulse(x):
    if not -0.5 < x < 0.5:
        return 0., 0.
    den = 1 - 4*x*x
    val = math.exp(1 - 1/den)
    return val, -8*x*val/den**2


def background(a, count):
    # Backward RK4 for r,v,eta; use eta-u to retain the small deviation.
    step = -3.125 / count
    data = []
    state = np.zeros(3)

    def rhs(u, s):
        dr, speed, _ = s
        slope = sum(pulse(u - c)[1]**2 for c in (-3.5, -1.5))
        return np.array([speed, -(1+dr)*a*a*slope/36000,
                         -dr*(2+dr)/(1+dr)**2])

    for i in range(count + 1):
        u = -1 + i*step
        data.append((u, u+state[2], 1+state[0]))
        if i < count:
            k1 = rhs(u, state)
            k2 = rhs(u+step/2, state+step*k1/2)
            k3 = rhs(u+step/2, state+step*k2/2)
            k4 = rhs(u+step, state+step*k3)
            state += step/6*(k1+2*k2+2*k3+k4)
    return np.array(data[::-1]).T


def coefficients(a, energies, field_rate, radius, width, resolution):
    # Independent direct expectation over sign pairs, event pairs and sphere
    # offsets. All weights normalized in the actual prescribed timing variable.
    u, eta, _ = background(a, resolution)
    nodes, weights = np.polynomial.legendre.leggauss(40)
    time_weights = weights*(15/16)*(1 - nodes*nodes)**2
    axial_weights = weights*(3/4)*(1 - nodes*nodes)
    assert abs(sum(time_weights)-1) < 2e-14 and abs(sum(axial_weights)-1) < 2e-14
    factors = []
    for centre in (-3.5, -1.5):
        central_u = centre + width*nodes
        central_eta = np.interp(central_u, u, eta)
        sampled_u = np.interp(central_eta[:, None] + radius*nodes[None, :]/math.sqrt(2),
                              eta, u)
        means = np.array([[pulse(float(x)-centre)[0] for x in row] for row in sampled_u])
        clock = -np.log(-math.sqrt(2)*field_rate*central_u)/field_rate
        factors.append((clock, a*time_weights*(means @ axial_weights)))
    rows = []
    for energy in energies:
        z = [sum(w*np.exp(1j*energy*clock)) for clock, w in factors]
        pp = abs(z[0]+z[1])**2
        pm = abs(z[0]-z[1])**2
        independent = (pp+pm)/2
        # Double-correlation expression does not use collapsed pulse amplitudes.
        tau1, w1 = factors[0]
        tau2, w2 = factors[1]
        double = 2*float(w1 @ np.cos(energy*(tau1[:, None]-tau2[None, :])) @ w2)
        assert abs(double - (pp-independent)) < 3e-16
        rows.append([pp, independent, pm, double])
    return rows


def audit():
    reference = read(ROOT / "archive_2787_2802/2790/results.json")
    dirac = read(ROOT / "archive_2787_2802/2793/results.json")
    du = read(HERE.parent / "2909/inputs.json")
    null_old = read(ROOT / "archive_2787_2802/2802/inputs.json")
    a = du["amplitude"]
    field_to_phys = null_old["old_physical_clock_units_per_field_time"]
    kphys = 2*math.pi / reference["calibrated_beta"]
    kfield = kphys*field_to_phys
    assert math.isclose(kfield, dirac["old_rates"][1])
    energies = [row["gap"]*field_to_phys for row in reference["rows"]]
    g, radius, width = 1e-7, .004, .06
    rows = coefficients(a, energies, kfield, radius, width, 3072)
    coarse = coefficients(a, energies, kfield, radius, width, 1024)
    assert max(abs(x[-1] - y[-1]) for x, y in zip(rows, coarse)) < 1e-10
    point_edge = width + radius/math.sqrt(2)
    fmin = pulse(point_edge)[0]
    dt = math.log((3.5+width)/(1.5-width))/kfield
    # On [−3.57,−1.43], r>=1−.008*a² was certified on the larger old source.
    rmin = 1 - .008*a*a
    # Homogeneous ball mean of 1/r²_separation for a massless equal-time
    # vacuum is 9/(4 R²); a weaker 3/(2π²R²) variance suffices as follows.
    sigma = math.sqrt(3/(2*math.pi**2*radius**2*rmin**2))
    q = 2*math.sqrt(2)*g*(sigma+a)
    odd_tail = q**3/(math.sqrt(6)*(1-q*q))
    probability_error = odd_tail*(2*q + odd_tail)
    bounds = []
    for energy, row in zip(energies, rows):
        lower = 2*a*a*fmin*fmin*math.cos(energy*dt)
        assert energy*dt < math.pi/2 and lower <= row[-1] <= 2*a*a
        bounds.append(lower)
        assert g*g*lower > 2*probability_error
    old_mixed = []
    for row, c in zip(reference["rows"], rows):
        p = row["preparations"][2]
        old_mixed.append({"tested_initial_population": p, "multiplier": 1-2*p,
                          "quadratic_change_divided_by_g2": (1 - 2*p)*c[-1]})
    return {"proper_clock_physical_per_field": field_to_phys, "kappa_field": kfield,
            "gap_in_field_clock": energies, "complete_switch_span_field_clock": dt,
            "max_phase_span": [energy*dt for energy in energies],
            "rows_shared_independent_opposite_and_difference_means_only": rows,
            "guaranteed_difference_coefficient": bounds, "weak_amplitude_majorant": q,
            "one_probability_absolute_Dyson_remainder": probability_error,
            "guaranteed_full_difference_two_pure_preparation_probabilities": [
                g*g*x-2*probability_error for x in bounds],
            "same_old_third_preparations_blind_predictions": old_mixed}


def compatible(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(compatible(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(compatible(x, y) for x, y in zip(a, b))
    return math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    result = audit()
    path = HERE/"independent_results.json"
    if check:
        assert compatible(result, read(path))
        print("2914 independent scalar-probe audit OK")
    else:
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
