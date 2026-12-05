"""Certified energy and magnetic-work bounds from two neutron exchange fits."""
import argparse
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def cluster(m, strong, weak):
    # Each even-spin SU(2) multiplet contains an S_z=0 state.
    n = 2 * m
    states = [k for k in range(1 << n) if k.bit_count() == m]
    position = {k: i for i, k in enumerate(states)}
    scale = math.lcm((strong / 4).denominator, (weak / 4).denominator)
    block = [[0] * len(states) for _ in states]
    for row, state in enumerate(states):
        for j in range(n - 1):
            bond = strong if j % 2 == 0 else weak
            a = int(bond * scale / 4)
            same = (state >> j & 1) == (state >> (j + 1) & 1)
            block[row][row] += a if same else -a
            if not same:
                block[row][position[state ^ (3 << j)]] += 2 * a
    return block, scale


def is_positive_definite(block, scale, threshold):
    # Exact leading minors of (H - threshold I) via fraction-free elimination.
    b = threshold.denominator
    a = threshold.numerator
    h = [[v * b - (scale * a if i == j else 0) for j, v in enumerate(row)]
         for i, row in enumerate(block)]
    previous = 1
    for k in range(len(h)):
        pivot = h[k][k]
        if pivot <= 0:
            return False
        for i in range(k + 1, len(h)):
            for j in range(i, len(h)):
                entry, rem = divmod(pivot * h[i][j] - h[i][k] * h[k][j], previous)
                assert rem == 0
                h[i][j] = h[j][i] = entry
        previous = pivot
    return True


def certified_interval(m, strong, weak):
    block, scale = cluster(m, strong, weak)
    e = np.linalg.eigvalsh(np.array(block, dtype=float) / scale)[0]
    grid = 10**8
    lower = Fraction(math.floor(e * grid), grid)
    upper = lower + Fraction(1, grid)
    assert is_positive_definite(block, scale, lower)
    assert not is_positive_definite(block, scale, upper)
    return lower / (2 * m), upper / (2 * m)


def numbers(xs):
    return [round(float(x), 10) for x in xs]


def compute():
    d = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    m = d["open_cluster_dimers"]
    j, k = map(Fraction, d["exchange_meV"])
    rescaled_weak = k * Fraction(m, m-1)
    lower, block_upper_per_spin = certified_interval(m, j, rescaled_weak)
    upper = certified_interval(m, j, k)[1]
    sat = (j + k) / 8
    work = [sat - upper, sat - lower]
    slope_width = sum(map(Fraction, d["exchange_reported_width_meV"])) / 2
    h = d["magnetization_270mK"]
    measured = h["saturation_exchange_energy"] - h["e0_meV_per_Cu"]
    measured_width = h["saturation_exchange_width"] + h["e0_width"]
    conservative = measured - measured_width - float(work[1] + slope_width)
    assert lower < upper and conservative > 0
    # Second eigenvalue of the decoupled strong dimers is exactly ground + j.
    # Adding the weak exchange lowers any eigenvalue by at most 3(m-1)v/4.
    e1_lower = -3*m*j/4 + j - 3*(m-1)*rescaled_weak/4
    gap = e1_lower - 2*m*block_upper_per_spin
    assert gap > 0
    kt = d["field_temperature_K"] * d["kB_meV_per_K"]
    correction = kt * math.log1p((2**(2*m)-1) * math.exp(-float(gap)/kt)) / (2*m)
    finite_temperature_shortfall = conservative - correction
    assert finite_temperature_shortfall > 0.0020109
    j_kelvin = [float(x) / d["kB_meV_per_K"] for x in (j, k)]
    theta_width = [float(x) / d["kB_meV_per_K"] for x in d["exchange_reported_width_meV"]]
    thermal = d["thermodynamic_fit_K"]
    assert all(abs(a - b) <= c + e for a, b, c, e
               in zip(j_kelvin, thermal, theta_width, d["thermodynamic_fit_width_K"]))
    return {
        "round": 2432, "basis_size": math.comb(2*m, m),
        "certified_energy_meV_per_Cu": numbers([lower, upper]),
        "saturation_energy_meV_per_Cu": float(sat),
        "exchange_work_meV_per_Cu": numbers(work),
        "work_interval_full_reported_neutron_width": numbers([work[0]-slope_width, work[1]+slope_width]),
        "field_work_derived_meV_per_Cu": round(measured, 10),
        "field_work_rectangle_meV_per_Cu": numbers([measured-measured_width, measured+measured_width]),
        "reconstructed_integral_MdB_meV_per_Cu": round(h["full_Zeeman_gap_meV"]/2 - measured, 10),
        "central_work_shortfall_range": numbers([measured-float(work[1]), measured-float(work[0])]),
        "conservative_min_work_shortfall_meV_per_Cu": round(conservative, 10),
        "neutron_scales_K": numbers(j_kelvin), "neutron_widths_K": numbers(theta_width),
        "thermo_minus_neutron_K": numbers([a-b for a,b in zip(thermal,j_kelvin)]),
        "extra_saturation_field_gap_meV": round(h["full_Zeeman_gap_meV"]-float(j+k), 10),
        "zero_field_cluster_second_level_lower_meV": float(e1_lower),
        "zero_field_cluster_gap_lower_meV": float(gap),
        "temperature_work_allowance_upper_270mK_meV_per_Cu": round(correction, 10),
        "finite_temperature_work_upper_in_input_widths_meV_per_Cu": round(float(work[1]+slope_width)+correction, 10),
        "finite_temperature_shortfall_lower_meV_per_Cu": round(finite_temperature_shortfall, 10)
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    payload = (json.dumps(compute(), indent=2, ensure_ascii=False) + "\n").encode()
    out = HERE / "results.json"
    if args.check or out.exists():
        assert out.read_bytes() == payload, "saved results mismatch"
    else:
        out.write_bytes(payload)
    print("2432 main", hashlib.sha256(payload).hexdigest()[:12])


if __name__ == "__main__":
    main()
