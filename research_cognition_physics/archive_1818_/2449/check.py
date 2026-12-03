"""Three resolved reflections and an independent angular energy port (c=L=E0=1)."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def packed(value):
    return (np.round(np.asarray(value, dtype=float), 10) + 0.0).tolist()


def reflections(origin, slopes, energy, reflectance, absorb):
    normal = 1 / np.sqrt(1 + np.sum(slopes**2, axis=1))
    kick = (2 * reflectance + absorb) * energy * normal
    moments, totals, areas = [], [], []
    for visit in range(3):
        position = origin + visit * slopes
        weight = kick * reflectance**visit
        moments.append(position.T @ (weight[:, None] * position))
        totals.append(weight.sum())
        polygon = position[[0, 1, 3, 2]]
        cross = polygon[:, 0] * np.roll(polygon[:, 1], -1) - polygon[:, 1] * np.roll(polygon[:, 0], -1)
        areas.append(abs(cross.sum()) / 2)
    # The angular port reads the survivor's energy, indexed by emission direction.
    energy_out = energy * reflectance**3
    transverse = normal[:, None] * slopes
    first_leg = transverse.T @ ((energy * reflectance / normal)[:, None] * transverse)
    return np.array(moments), np.array(totals), np.array(areas), energy_out, first_leg, normal


def common_case(inp, sign, probability, absorption):
    labels = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])
    slope = labels[:, 0, None] * np.array([inp["slope_x"], sign * inp["slope_y"]])
    energy = np.full(4, 0.25)
    r = np.full(4, probability)
    image, force, area, terminal, stress, nu = reflections(labels, slope, energy, r, absorption)
    ratio = force[1] / force[0]
    reflectance_variance = force[2] / force[0] - ratio**2
    assert abs(reflectance_variance) < 1e-12
    incoming = terminal / ratio**3
    g = force[0] / (incoming @ nu)
    a, t = g - 2 * ratio, 1 + ratio - g
    corrected = ratio * (image[2] / ratio**2 - 2 * image[1] / ratio + image[0]) / (2 * g)
    angular = (nu[:, None] * slope).T @ ((terminal / (ratio**2 * nu))[:, None] * (nu[:, None] * slope))
    trace_clock = ratio / g * np.sum(energy * g * nu * (1 / nu**2 - 1))
    assert np.allclose(stress, corrected) and np.allclose(angular, corrected)
    assert np.isclose(trace_clock, np.trace(stress)) and np.isclose(a, absorption)
    absorbed = a * (1 + ratio + ratio**2)
    transmitted = t * (1 + ratio + ratio**2)
    assert np.isclose(absorbed + transmitted + terminal.sum(), 1)
    return {"receipt_sign": sign, "flight_times_in_L_per_c": packed(1 / nu),
            "polygon_areas_in_L2": packed(area), "force_impulse_each_visit": packed(force),
            "screen_second_moments": packed(image), "terminal_energy": packed(terminal.sum()),
            "first_leg_stress_from_three_mirrors": packed(corrected),
            "first_leg_stress_from_angular_calorimetry": packed(angular),
            "trace_from_clock_and_impulse": packed(trace_clock),
            "inferred_R_A_T": packed([ratio, a, t]), "energy_absorbed_all_visits": packed(absorbed),
            "energy_transmitted_all_visits": packed(transmitted),
            "unadjusted_perfect_mirror_formula_xy": packed((image[2] - 2 * image[1] + image[0])[0, 1] / 4)}


def compute():
    inp = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
    old = json.loads((HERE / inp["temperature_work_source"]).read_text(encoding="utf8"))
    assert old["round"] == 2446
    w = 3 / (64 * math.log(2))
    assert abs(old["maximum_conditional_transferable_capture_in_gap"] - w) < 1e-9
    r, a, t = (inp["common_" + k] for k in ("reflectance", "absorptance", "transmittance"))
    assert math.isclose(r + a + t, 1)
    ideal = [common_case(inp, sign, 1., 0.) for sign in (1, -1)]
    partial = [common_case(inp, sign, r, a) for sign in (1, -1)]
    assert ideal[0]["polygon_areas_in_L2"] == ideal[1]["polygon_areas_in_L2"] == [4., 5.8, 7.6]
    assert ideal[0]["first_leg_stress_from_three_mirrors"][0][1] == 0.216
    assert partial[1]["first_leg_stress_from_angular_calorimetry"][0][1] == -0.1944
    # Independent stress check away from the regular four-vertex example:
    # unequal ray energies, angles, positions and weighted mean directions.
    origins = np.array([[-2, .1], [-.5, 1.1], [.9, -1.2], [1., 2.]])
    slopes = np.array([[.1, 1.2], [-.8, .4], [.9, -.45], [.4, -.8]])
    energy = np.array([.07, .16, .24, .53])
    reference = np.full(4, .9)
    image, _, _, _, stress, _ = reflections(origins, slopes, energy, reference, .04)
    stress_residual = np.max(np.abs(stress - .9 * (image[2] / .9**2 - 2 * image[1] / .9 + image[0]) / (2 * 1.84)))
    assert stress_residual < 1e-12
    # The measured recoil weighting differs from equal weighting when R varies.
    rr = np.array(inp["heterogeneous_reflectance"])
    gg = 2 * rr + inp["heterogeneous_absorptance"]
    weights = gg / gg.sum()
    mean = weights @ rr
    gains = np.array([weights @ (rr**k) for k in range(3)])
    variance = gains[2] / gains[0] - (gains[1] / gains[0])**2
    assert np.isclose(variance, weights @ (rr - mean)**2) and variance > 0
    port_floor = inp["external_port_minimum_normal_cosine"]
    miss = inp["external_port_missing_energy_fraction"] * (1 - port_floor**2) / (2 * port_floor)
    halo = inp["HALO"]
    first_force = 2 * halo["nominal_reference_power_W"] * math.cos(math.radians(halo["incidence_angle_deg"])) / halo["c_m_s"]
    return {"round": 2449, "ideal": ideal, "partially_reflecting": partial,
            "heterogeneous_weighted_R_mean_and_variance": packed([mean, variance]),
            "unequal_angle_irregular_packet_absolute_residual_below": 1e-12,
            "uncounted_output_xy_bound_in_normalized_units_at_ideal_mirror": packed(miss),
            "conditional_if_full_capture_converts_to_beam": {
                "incoming_energy_in_old_gap": packed(w), "ideal_sign_difference_stress_in_gap_L_per_c": packed(.432 * w)},
            "NIST_HALO_ideal_single_and_14_fold_force_microN_at_1kW": packed([1e6 * first_force, 14e6 * first_force]),
            "NIST_2kW_transfer_absolute_difference_over_expanded_uncertainty": packed(.78 / 1.12)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = compute()
    target = HERE / "results.json"
    data = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.check or target.exists():
        if target.read_bytes() != data.encode("utf8"):
            raise SystemExit("2449 main result mismatch")
    else:
        target.write_bytes(data.encode("utf8"))
    print("2449 main", hashlib.sha256(data.encode("utf8")).hexdigest()[:12])


if __name__ == "__main__":
    main()
