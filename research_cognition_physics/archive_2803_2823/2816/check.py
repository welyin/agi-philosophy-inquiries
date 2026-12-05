"""Finite chiral transfer through the two contractions of one scalar reference."""
import json
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss


HERE = Path(__file__).resolve().parent
data = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
pc = data["momentum_center"]
delta = data["momentum_radius"]
t0 = data["time_center"]
dt = data["time_half_width"]
contrast = 1 - 2 * data["old_cargo_population"]


def grid(order):
    x, w = leggauss(order)
    r, wr = (x + 1) / 2, w / 2
    wr *= r**2 * (1 - r**2) ** (2 * data["packet_amplitude_power"])
    wr /= wr.sum()
    momentum = np.sqrt(pc**2 + (delta*r[:, None])**2 + 2*pc*delta*r[:, None]*x)
    weights = (wr[:, None] * w[None, :] / 2).ravel()
    return momentum.ravel(), weights, t0 + dt*x, w/2


def transmission(mass, rule):
    k, wk, t, wt = rule
    energy = np.hypot(k, mass)
    amplitude = (np.sin(t[:, None]*energy) * (mass/energy)) @ wk
    return float(wt @ (amplitude**2))


def equal_diagonal_mass(rule):
    low, high = data["blind_mass_bracket"]
    wanted = transmission(1, rule)
    for _ in range(54):
        mid = (low+high)/2
        if 2*transmission(mid, rule)/3 < wanted:
            low = mid
        else:
            high = mid
    return (low+high)/2


def reconstruct(gram):
    # Per-flavour sources plus real and positive imaginary combinations.
    basis = np.eye(3, dtype=complex)
    read = lambda u: (u.conj() @ gram @ u).real
    found = np.diag([read(u) for u in basis]).astype(complex)
    for i, j in ((0, 1), (1, 2), (0, 2)):
        base = (found[i, i].real + found[j, j].real)/2
        real = read((basis[i]+basis[j])/np.sqrt(2))-base
        imag = base-read((basis[i]+1j*basis[j])/np.sqrt(2))
        found[i, j], found[j, i] = real+1j*imag, real-1j*imag
    return found


def main():
    rule = grid(16)
    mass = equal_diagonal_mass(rule)
    assert abs(equal_diagonal_mass(grid(22))-mass) < 1e-11
    blind = np.ones(3)/np.sqrt(3)
    proj = np.eye(3)-np.outer(blind, blind)
    vals = {str(v): [transmission(v*y, rule) for y in (1, 2)] for v in (1., .5)}
    neutral, charged = vals["1.0"]
    full = contrast*neutral*np.eye(3)
    deficient = contrast*transmission(mass, rule)*proj
    for gram in (full, deficient, contrast*charged*np.eye(3)):
        assert np.linalg.norm(reconstruct(gram)-gram) < 1e-12
    test = np.array([1, 1j, .5j])/1.5
    assert np.linalg.norm(reconstruct(np.outer(test, test.conj()))-np.outer(test, test.conj())) < 1e-12
    ticket = data["record_probability_precision"]
    obs_error = 6*ticket
    gram_error = (1+4*np.sqrt(2))*obs_error
    upper_t = t0+dt
    timing_bound = 2*upper_t*delta + (2*dt)*1.5
    guard = [2*transmission(m, rule)/3-neutral for m in data["blind_mass_bracket"]]
    cap = (2*upper_t*data["max_error_scalar_dirac_operator"]
           +4*data["max_donor_or_pickup_vector_error"]
           +data["remaining_absolute_error_per_ticket"])
    def positive_band_lower(m):
        lo = np.hypot(pc-delta, m)
        hi = np.hypot(pc+delta, m)
        endpoint_sine = min(np.sin((t0-dt)*lo), np.sin(upper_t*hi))
        return contrast*(m*endpoint_sine/hi)**2

    certified = min(positive_band_lower(1), positive_band_lower(2))
    assert certified - 2*obs_error > .15
    assert cap < ticket
    assert max(abs(np.diag(full)-np.diag(deficient))) < 1e-12
    assert abs(blind@deficient@blind) < 1e-12 and blind@full@blind > .15
    assert all(abs(d) > 2*timing_bound for d in guard)
    assert min(neutral, charged)*contrast-gram_error > .13
    assert (t0+dt)*np.hypot(pc+delta, data["unresolved_mass_upper"]) < np.pi
    ans = {
        "neutral_and_charged_transfer_by_scalar_amplitude": vals,
        "same_three_neutral_diagonals_mass_fit": mass,
        "rank_two_bracket_endpoint_residuals": guard,
        "old_cargo_contrast": contrast,
        "charged_raw_ticket_excess_at_full_amplitude": contrast*charged,
        "neutral_per_basis_summed_raw_ticket_excess": float(full[0,0]),
        "blind_packet_raw_ticket_excess_full_and_deficient": [float(blind@full@blind), 0.0],
        "raw_ticket_half_amplitude_difference_neutral_charged": [
            contrast*(x-y) for x,y in zip(vals["1.0"], vals["0.5"])],
        "per_ticket_systematic_and_statistical_budget": cap,
        "three_port_blank_subtracted_total_error": obs_error,
        "gram_operator_error_per_charge_sector": gram_error,
        "two_sector_full_rank_lower_raw_units": contrast*min(neutral,charged)-gram_error,
        "analytic_two_sector_lower_after_gram_errors": float(certified-gram_error),
        "analytic_blind_separation_after_both_errors": float(positive_band_lower(1)-2*obs_error),
        "blind_vs_full_separation_after_both_errors": float(blind@full@blind)-2*obs_error
    }
    encoded = json.dumps(ans, ensure_ascii=False, indent=2) + "\n"
    (HERE / "results.json").write_text(encoded, encoding="utf-8")
    print(encoded, end="")


if __name__ == "__main__":
    main()
