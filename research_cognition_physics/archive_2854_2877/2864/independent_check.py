"""Independent antineutrino, spin-singlet, causal delay and rare-effect checks."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ARC = HERE.parent


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_result(round_id):
    source, = ARC.parent.glob(f"archive_*/{round_id}/results.json")
    return load(source)


def spin_response(eta):
    singlet = np.array([0, 1, -1, 0]) / math.sqrt(2)
    code = np.kron(singlet.reshape(4, 1), np.eye(2))
    split = np.array([((k >> 2) & 1, (k >> 1) & 1, k & 1) for k in range(8)])
    exchange = np.eye(8)[[4*i + 2*h + j for i, j, h in split]]
    # Exponentiate the physical two-port oscillation using the Hermitian spectrum.
    channel = np.zeros((2, 2), complex)
    for i in range(8):
        generator = np.array([[0, 2 * split[i, 2]], [2 * split[i, 2], 0]])
        w, v = np.linalg.eigh(generator)
        # Stable zero-order cancellation for a rare transition.
        amp = ((v * np.expm1(-1j * eta * w)) @ v.T)[1, 0]
        row = (exchange @ code)[i]
        channel += amp * np.outer(row, row)
    ideal = -0.5j * math.sin(2 * eta) * np.eye(2)
    assert np.linalg.norm(channel - ideal) <= 2e-14 * np.linalg.norm(ideal)
    return float(np.vdot(channel[:, 0], channel[:, 0]).real)


def antinu_mu_to_e(row, target, p, multiplier):
    _, double13, s12_sq, s23_sq = row["low_ratio_A13_solar_atmospheric"]
    s13 = math.sqrt((1 - math.sqrt(1-double13)) / 2)
    delta = math.radians(row["low"]["delta_deg"])
    unitary = np.eye(3, dtype=complex)
    for i, j, sine, phase in [(1, 2, math.sqrt(s23_sq), 0),
                               (0, 2, s13, -delta), (0, 1, math.sqrt(s12_sq), 0)]:
        rotation = np.eye(3, dtype=complex)
        rotation[i, i] = rotation[j, j] = math.sqrt(1 - sine**2)
        rotation[i, j] = sine * np.exp(1j * phase)
        rotation[j, i] = -np.conjugate(rotation[i, j])
        unitary = unitary @ rotation
    masses = np.array(row["low"]["masses_eV"])
    flight = multiplier * 2 * math.pi * p / target["dm31_eV2"]
    differences = (masses - masses[0]) * (masses + masses[0])
    energies = np.hypot(p, masses)
    free_modes = np.exp(-1j * flight * differences / (energies + energies[0]))
    amplitude = np.vdot(unitary[0], free_modes * unitary[1])
    return float(abs(amplitude)**2)


def check():
    cfg = load(ARC / "../archive_2824_2842/2825/inputs.json")
    base = ARC / "../archive_2824_2842/2825"
    row = load(base / cfg["points"])["same_two_tensor_mixed_type_I_and_II"]["delta_minus70"]
    target = load(base / cfg["original_targets"])["targets"]
    beam = load(base / cfg["instrument"])["central_momentum_eV"]
    trap = load(ARC / "../archive_2843_2853/2851/inputs.json")["flavor_codes"]
    assert [trap["uud"][1], trap["uud"][0], -1] == trap["udd"]
    weak = load(ARC / "2862/inputs.json")
    overlap = weak["integrated_packet_overlap_GeV2"]
    v = read_result(2837)["vev_from_same_weak_scale_GeV"]
    vud = load(ARC / "../archive_2843_2853/2849/inputs.json")["Vud"]
    s = spin_response(vud * overlap/(2 * v**2))
    assert math.isclose(s, read_result(2862)["per_incident_e_flavor"], rel_tol=2e-14)
    lo, hi = read_result(2853)["one_way_all_trials_probability_interval"]
    prep = 3e-11
    late_err = read_result(2863)["post_error"] + 2e-4
    total = prep + hi * late_err
    eta = weak["relative_accepted_operator_error"]
    dp = weak["flavor_probability_error"]
    cap = s * 4 * (1 + eta)**2
    false = 1e-31
    rows = {}
    for key, run in read_result(2825)["runs"].items():
        prob = antinu_mu_to_e(row, target, beam, int(key))
        assert math.isclose(prob, run["fitted_points"]["delta_minus70"]["forward"], rel_tol=2e-12)
        L = run["common_baseline_km"] * 1e3
        delay = 2 * L / 299792458
        decrement = s * (dp + (prob + dp) * (2*eta + eta**2))
        ideal = lo * prob * s / 2
        def lower_bound(capacity):
            return ideal - 2 * (capacity * total + hi * decrement + false)
        rows[key] = {"P_antimu_to_antie": prob, "strength_per_e": s,
                     "ideal_contrast_min": ideal, "coarse_signed_bound": lower_bound(cap),
                     "independent_source_signed_bound": lower_bound(cap*(prob+dp)),
                     "two_light_legs_s": delay, "reserve_after_two_legs_and_extra_s": 0.1-delay-1e-4}
        assert lower_bound(cap*(prob+dp)) > 0 and delay+1e-4 < 0.1
    assert rows["1"]["coarse_signed_bound"] < 0 < rows["17"]["coarse_signed_bound"]
    # Exact rational toy example. h=1 is leakage. Marginals and ordinary source are unchanged.
    # Move eps from (h=0,e=1) to (h=1,e=1), keeping the same incoming flavour distribution.
    mix = np.array([[0.9, 0.1], [0., 0.]])
    changed = mix.copy()
    changed[0, 1] -= 0.01
    changed[1, 1] += 0.01
    distance = np.abs(mix - changed).sum()/2
    assert np.allclose(mix.sum(axis=0), changed.sum(axis=0))
    observed = changed[1,1] - mix[1,1]
    assert math.isclose(observed, distance) and observed > distance*mix[:,1].sum()
    # Use normalized 2D Fourier convention and integrate pupil norm / peak separately.
    # The longitudinal factor is unit matched, and the localized contact has positive weight.
    beam_shape = load(base / cfg["instrument"])
    max_q = beam_shape["central_momentum_eV"] * beam_shape["relative_momentum_radius"] * 1e-9
    q = 5e-9
    x, w = np.polynomial.legendre.leggauss(8)
    ptrans = q * (1 + x) / 2
    measure = math.pi * q * w * ptrans
    pupil = 1 - (ptrans / q)**2
    peak = (np.sum(measure * pupil) / (2*math.pi))**2 / np.sum(measure*pupil**2)
    assert math.isclose(peak, 3*q*q/(16*math.pi), rel_tol=2e-14)
    hc_GeV_m = beam_shape["hbar_c_eVm"] * 1e-9
    variation = math.sin(q * 2e-15 / hc_GeV_m)**2
    narrow_s = spin_response(vud * peak/(2*v**2))
    scale = narrow_s / s
    checks = {"ten_eV_Cauchy_overlap_cap_GeV2": max_q**2/(4*math.pi),
              "parabolic_focus_peak_overlap_GeV2": float(peak),
              "two_fm_fractional_overlap_loss_upper": variation,
              "narrow_strength": narrow_s, "strength_ratio": scale,
              "scaled_full_trial_false_rate": false*scale}
    for key in rows:
        ideal_narrow = rows[key]["ideal_contrast_min"] * scale
        margin_original_b = (rows[key]["independent_source_signed_bound"] + 2*false) * scale - 2*false
        margin_scaled_b = rows[key]["independent_source_signed_bound"] * scale
        assert ideal_narrow < false and margin_original_b < 0 < margin_scaled_b
        checks["window_"+key] = {"ideal_contrast_min": ideal_narrow,
                                 "fixed_background_signed_margin": margin_original_b,
                                 "fully_scaled_signed_margin": margin_scaled_b}
    return {"initial_state_distance_bound": total, "coarse_cap": cap, "rows": rows,
            "correlated_leak_event_per_unit_TV": observed/distance,
            "unconditional_positron_background_comparator": false, "physical_pupil": checks}


def validate(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(validate(v,b[k]) for k,v in a.items())
    return math.isclose(a,b,rel_tol=2e-12,abs_tol=1e-78)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    checking = parser.parse_args().check
    result = check()
    target = HERE / "independent_results.json"
    if checking:
        assert validate(result, load(target))
    else:
        target.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print("2864 verified CP, spin, rare effects and common clock")
