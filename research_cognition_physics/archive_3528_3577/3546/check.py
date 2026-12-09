"""Repulsive 1D contacts. Freeze the spin and flight assays before computing forces."""
import argparse
import json
import math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def cavity_coefficient(beta, length, a, c):
    # Compare to the free, point-contact box on the same physical interval.
    n = np.arange(1, math.ceil(length * math.sqrt(65 / beta) / math.pi) + 2)
    free_d = n * math.pi / length
    free_n = (n - 0.5) * math.pi / length
    d = n * math.pi / (length - a)
    lo, hi = np.zeros_like(d), d.copy()
    for _ in range(64):
        mid = (lo + hi) / 2
        below = mid * (length - a) + np.arctan(2 * mid / c) < n * math.pi
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    boltz = lambda k: np.exp(-beta * k**2)
    singlet = np.sum(boltz((lo + hi) / 2) - boltz(free_n))
    triplet = np.sum(boltz(d) - boltz(free_d))
    return float(-2**-1.5 + (singlet + 3 * triplet) / math.sqrt(2))


def polarized_force(beta, n, a, points):
    target = n / (1 - n * a)
    k = np.linspace(0, 20 * (1 + target + beta**-0.5), points)
    x = -beta * k**2 / 2
    def integral(y):
        return (y[0] / 2 + np.sum(y[1:-1]) + y[-1] / 2) * (k[1] - k[0]) / math.pi
    lo, hi = -80.0, beta * (math.pi * target)**2 + 80
    for _ in range(65):
        m = (lo + hi) / 2
        occupations = np.exp(-np.logaddexp(0, -m - x))
        if integral(occupations) < target:
            lo = m
        else:
            hi = m
    return float(integral(np.logaddexp(0, (lo + hi) / 2 + x)) / beta)


def compute():
    cfg = read("inputs.json")
    old = read(cfg["previous_inputs"])
    flight = read(cfg["previous_results"])
    u, p = old["calibration_relative_wave_number"], old["calibration_swap_probability"]
    c = u * math.sqrt(1 / p - 1)
    a = flight["fully_polarized_rod_shifts"][0] / 2
    rows = []
    for beta in cfg["beta"]:
        lam = math.sqrt(2 * math.pi * beta)
        x = c * math.sqrt(beta) / 2
        cross = (math.exp(x*x) * math.erfc(x) - 1) / math.sqrt(2)
        same = -2**-1.5 - a / lam
        mixed = cross - 2 * a / lam
        b2 = same + mixed / 2
        direct = [cavity_coefficient(beta, size * lam, a, c)
                  for size in cfg["relative_cavity_over_lambda"]]
        assert max(abs(b2 - val) for val in direct) < 2e-10
        assert abs(mixed - 2 * same - 2**-0.5 - cross) < 1e-14
        rows.append(dict(beta=beta, b2=b2, point_b2=b2 + 2*a/lam,
                         same_spin=same, unlike_spin=mixed, cavity_b2=direct))
    pressure = []
    for n in cfg["polarized_densities"]:
        force = polarized_force(1, n, a, 4097)
        assert abs(force - polarized_force(1, n, a, 2049)) < 1e-11
        pressure.append(dict(n=n, beta1_pressure=force,
                             point_beta1_pressure=polarized_force(1, n, 0, 4097),
                             zero_T_pressure=math.pi**2 / 3 * (n / (1-n*a))**3))
    count = cfg["fixed_particles"]
    def energy(length):
        return math.pi**2 * count * (count + 1) * (2*count + 1) / (12*(length-(count-1)*a)**2)
    lengths = cfg["box_lengths"]
    forces = [2*energy(length)/(length-(count-1)*a) for length in lengths]
    for length, force in zip(lengths, forces):
        step = 1e-4
        assert abs((energy(length-step) - energy(length+step))/(2*step) - force) < 5e-9
    return dict(c=c, a=a, balanced_second_coefficient=rows, polarized=pressure,
                finite_ground_state=dict(wall_forces=forces,
                    expansion_work_delivered=energy(lengths[0])-energy(lengths[1])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = compute()
    def compare(x, y):
        if isinstance(x, dict):
            assert x.keys() == y.keys()
            for key in x:
                compare(x[key], y[key])
        elif isinstance(x, list):
            assert len(x) == len(y)
            for a, b in zip(x, y):
                compare(a, b)
        else:
            assert math.isclose(x, y, abs_tol=2e-11, rel_tol=2e-11), (x,y)
    if args.check:
        compare(result, read("results.json"))
        print("3546 checks passed")
    else:
        with (HERE / "results.json").open("x", encoding="utf-8", newline="\n") as out:
            out.write(json.dumps(result, indent=2) + "\n")
