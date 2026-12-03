"""Compare the published front velocities; predict an early signed bond flux."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def bessel(order, x):
    term = (x / 2)**order / math.factorial(order)
    terms = [term]
    for k in range(1, 48):
        term *= -(x / 2)**2 / (k * (order + k))
        terms.append(term)
    return math.fsum(terms)


def first_zero(order, left, right):
    assert bessel(order, left) > 0 > bessel(order, right)
    for _ in range(60):
        middle = (left + right) / 2
        if bessel(order, middle) > 0:
            left = middle
        else:
            right = middle
    return (left + right) / 2


def center_and_outward(sites, z, address):
    hop = np.diag(np.full(sites - 1, -0.5), 1)
    eigenvalues, modes = np.linalg.eigh(hop + hop.T)
    center = sites // 2
    state = modes @ (np.exp(-1j * z * eigenvalues) * modes[center + address, :])
    populations = abs(state)**2
    return float(populations[center]), float(sum(populations[center + 1:]))


def rounded(x):
    return round(float(x), 9)


def run():
    inputs = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    fig = inputs["figure_3A_author_manuscript"]
    charge, charge_error = fig["density_front_sites_per_ms"]
    spin, spin_error = fig["spin_correlation_front_sites_per_ms"]
    settings = []
    for coupling, t_hz, j_hz, shots in inputs["supplement_settings_U_over_t_t_over_h_Hz_J_over_h_Hz_images"]:
        charge_pred = 4 * math.pi * t_hz / 1000
        spin_pred = math.pi**2 * j_hz / 1000
        settings.append(dict(U_over_t=coupling, images=shots, charge_sites_per_ms=rounded(charge_pred),
                             spin_sites_per_ms=rounded(spin_pred), ratio=rounded(charge_pred / spin_pred)))
    central = settings[2]
    fit = dict(ratio_from_reported_slopes=rounded(charge / spin),
               delta_sites_per_ms=rounded(charge - spin),
               max_sd_of_difference_given_reported_errors=rounded(charge_error + spin_error),
               velocities_mm_s=[rounded(charge * fig["lattice_spacing_um"]), rounded(spin * fig["lattice_spacing_um"])],
               measured_minus_nominal_sites_per_ms=[rounded(charge - central["charge_sites_per_ms"]),
                                                     rounded(spin - central["spin_sites_per_ms"])])

    za = first_zero(0, 2, 3)
    zb = first_zero(1, 3, 4)
    increase_center = bessel(0, zb)**2
    decrease_neighbor = bessel(1, za)**2
    assert abs(bessel(0, za)) < 1e-14 and abs(bessel(1, zb)) < 1e-14
    p0, left, right = inputs["address_populations_with_selection"]
    bad = 1 - p0 - left - right
    worst_occupancy = p0 * increase_center - (left + right) * decrease_neighbor - bad
    assert worst_occupancy > 0 and bad > 0
    finite = []
    for sites in inputs["proposed_open_model_sites"]:
        aa, ar = center_and_outward(sites, za, 0)
        ba, br = center_and_outward(sites, zb, 0)
        na = center_and_outward(sites, za, 1)[0]
        nb = center_and_outward(sites, zb, 1)[0]
        assert abs((ba - aa) + 2 * (br - ar)) < 1e-10
        finite.append(dict(sites=sites, signed_right_transfer=rounded(br-ar),
                           center_increase=rounded(ba-aa), from_neighbor_center_change=rounded(nb-na),
                           conservative_mixture_center_increase=rounded(p0*(ba-aa)+(left+right)*(nb-na)-bad)))
    assert abs(finite[-1]["center_increase"] - increase_center) < 1e-8
    scale = 4 * math.pi * 250 / 1000
    return dict(figure3A=fit, other_settings_are_theoretical_conversions=settings,
                flat_single_hole_holdout=dict(times_ms=[rounded(za/scale), rounded(zb/scale)],
                   arguments=[rounded(za), rounded(zb)], right_transfer_per_center_hole=rounded(-increase_center/2),
                   center_rise=rounded(increase_center), neighbor_center_drop=rounded(decrease_neighbor),
                   nearest_to_center_max_ratio_if_no_other_defects=rounded(increase_center/decrease_neighbor),
                   mixture_assuming_independently_verified_incoherent_preparations=dict(
                       assigned_center=p0, assigned_neighbors=rounded(left+right), unidentified=rounded(bad),
                       lower_bound_center_empty_rise=rounded(worst_occupancy),
                       lower_bound_true_deficit_with_arbitrary_double_occupancy_pending=True),
                   finite_open_chains=finite))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    result = run()
    data = (json.dumps(result, indent=2) + "\n").encode("utf-8")
    out = HERE / "results.json"
    if parser.parse_args().check:
        assert result == json.loads(out.read_text(encoding="utf-8"))
    else:
        out.write_bytes(data)
    print(hashlib.sha256(data).hexdigest()[:12])
