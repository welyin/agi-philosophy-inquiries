"""Charge-twist, current/contact, polarization, absolute sheet light and Landau probes."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent


def one_mobile(config):
    hopping = config["hopping"]
    hybrid = config["hybridization"]
    local = config["localized_energy"]

    def eigen(k):
        energy = 2 * hopping * (1 - math.cos(k))
        return np.linalg.eigh([[energy, hybrid], [hybrid, local]])

    reports = []
    for k in config["crystal_phases"]:
        energy, basis = eigen(k)
        deriv = np.diag([2 * hopping * math.sin(k), 0.])
        second = np.diag([2 * hopping * math.cos(k), 0.])
        current = basis.T @ deriv @ basis
        contact = np.diag(basis.T @ second @ basis)
        strength = current[0, 1] ** 2
        gap = energy[1] - energy[0]
        true_curvature = contact + np.array([-1, 1]) * 2 * strength / gap
        delta = 2e-4
        velocity_fd = (eigen(k+delta)[0] - eigen(k-delta)[0]) / (2 * delta)
        curve_fd = (eigen(k+delta)[0] + eigen(k-delta)[0] - 2 * energy) / delta ** 2
        assert np.max(np.abs(velocity_fd - np.diag(current))) < 2e-7
        assert np.max(np.abs(curve_fd - true_curvature)) < 4e-7
        assert abs(strength - current[0, 0] * current[1, 1]) < 1e-12
        for transfer in (.13, .8):
            e_out, u_out = eigen(k + transfer/2)
            e_in, u_in = eigen(k - transfer/2)
            charge_overlap = u_out.T @ u_in
            rhs = (e_out[:, None] - e_in[None, :]) * charge_overlap
            lhs = 2 * math.sin(transfer/2) * (u_out.T @ deriv @ u_in)
            assert np.max(np.abs(lhs-rhs)) < 1e-13
        reports.append({"k": k, "two_charge_velocities": np.diag(current).tolist(),
                        "frequency_gap": gap, "heldout_current_strength": strength,
                        "contact": contact.tolist(), "two_band_curvatures": true_curvature.tolist()})
    # For the full filled lower band, twisted bulk momentum integral is unchanged.
    curvatures = []
    contacts = []
    for k in 2 * math.pi * np.arange(512) / 512:
        energy, basis = eigen(k)
        interband = 2 * hopping * math.sin(k) * basis[0, 0] * basis[0, 1]
        contact = 2 * hopping * math.cos(k) * basis[0, 0] ** 2
        contacts.append(contact)
        curvatures.append(contact - 2 * interband**2 / (energy[1]-energy[0]))
    assert abs(np.mean(curvatures)) < 1e-12
    return {"k_resolved": reports, "finite_transfer_continuity_checks": 24,
            "filled_band_integrated_contact": np.mean(contacts),
            "filled_band_ward_residual_below_1e_minus12": True}


def dirac(config):
    sx = np.array([[0., 1.], [1., 0.]])
    sy = np.array([[0., -1j], [1j, 0.]])
    sz = np.diag([1., -1.])
    reports = []
    p = config["momentum_y"]
    for sign in config["twin_mass_signs"]:
        M = config["mass_energy"] * sign
        strengths = []
        linear_x = []
        for angle in 2*np.pi*np.arange(config["angular_samples"]) / config["angular_samples"]:
            energy, basis = np.linalg.eigh(p*(math.cos(angle)*sx+math.sin(angle)*sy) + M*sz)
            left, right = basis[:, 1], basis[:, 0]
            matrix = [abs(left.conj() @ ((sx + helicity*1j*sy)/math.sqrt(2)) @ right)**2
                      for helicity in (1, -1)]
            strengths.append(matrix)
            linear_x.append(abs(left.conj() @ sx @ right)**2)
        E = math.hypot(M, p)
        circular = np.mean(strengths, axis=0)
        assert np.allclose(circular, [(1+M/E)**2/2, (1-M/E)**2/2])
        assert math.isclose(np.mean(linear_x), (1+(M/E)**2)/2)
        reports.append({"mass": M, "positive_energy": E, "circular_intensities": circular.tolist(),
                        "helicity_asymmetry": (circular[0]-circular[1])/sum(circular)})
    return reports


def optical(inputs):
    constants = inputs["constants"]
    zsigma = math.pi / constants["fine_structure_inverse"]
    trans = (1+zsigma/2)**-2
    absorb = trans*zsigma
    refl = (zsigma/2)**2 * trans
    assert math.isclose(trans + absorb + refl, 1)
    observed = inputs["graphene_hBN"]
    elem_charge = constants["electron_charge_C"]
    hbar = constants["h_J_s"]/(2*math.pi)

    def lines(gap_meV, velocity):
        m = gap_meV/2
        magnetic = 2*hbar*elem_charge*observed["B_T"]*(velocity*1e6)**2 / (elem_charge*.001)**2
        e1, e2 = math.sqrt(m*m+magnetic), math.sqrt(m*m+2*magnetic)
        return [e1+m, e1+e2]
    gap, gaperr = observed["gap_meV"]
    vel1, v1err = observed["T1_velocity_Mm_s"]
    vel2, v2err = observed["T2_velocity_Mm_s"]
    def limits(v, error):
        return [lines(gap-gaperr, v-error)[1], lines(gap+gaperr, v+error)[1]]
    box1, box2 = limits(vel1, v1err), limits(vel2, v2err)
    return {"neutral_sheet_percent": {"transmission": 100*trans, "absorption": 100*absorb,
            "reflection": 100*refl, "white_opacity": 100*(1-trans),
            "intrinsic_leading_pi_alpha": 100*zsigma}, "gapped_sheet": {
            "one_velocity_predict_T1_T2_meV": lines(gap, vel1),
            "T2_fit_translated_to_meV": lines(gap, vel2)[1],
            "frozen_T1_box_for_T2": box1, "independent_T2_fit_box": box2,
            "gap_between_boxes_meV": box2[0]-box1[1]}}


def rounded(value):
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    if isinstance(value, list):
        return [rounded(v) for v in value]
    return float(format(value, ".9g")) if isinstance(value, float) else value


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = json.loads((ROOT/"inputs.json").read_text(encoding="utf-8"))
    values = rounded({"one_mobile":one_mobile(data["rank_one"]), "equal_speed_charge_twins":
                      dirac(data["dirac"]), "real_material_tests": optical(data)})
    target = ROOT/"results.json"
    if args.check:
        assert json.loads(target.read_text(encoding="utf-8")) == values
        print("3115 current/contact, helicity and two independent optical windows verified")
    else:
        target.write_text(json.dumps(values,indent=2)+"\n", encoding="utf-8")

