"""Audit a passive channel with uncollected diffraction orders and a physical recoil."""
import argparse
import json
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parent
H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Z = np.diag([1, -1]).astype(complex)
I = np.eye(2, dtype=complex)
PHI = I.reshape(4) / np.sqrt(2)
ETA = 0.6
SINE = 0.8
COSINE = 0.6
C = 299792458.0
PLANCK = 6.62607015e-34
LAMBDA = 1047e-9


def scatter(unitary, displacement, omega):
    """k_x/k only; displacement in k0^-1, omega in omega0 units."""
    splitter = np.block([[np.sqrt(ETA)*I, -np.sqrt(1-ETA)*I],
                         [np.sqrt(1-ETA)*unitary, np.sqrt(ETA)*unitary]])
    out_momentum = np.array([0., 0., SINE, -SINE])
    return np.diag(np.exp(-1j * displacement * omega * out_momentum)) @ splitter


def recoil_and_reduced_state(u):
    port = scatter(u, 0, 1)
    assert np.allclose(port.conj().T @ port, np.eye(4))
    step = 1e-5
    ds = (scatter(u, step, 1)-scatter(u, -step, 1)) / (2*step)
    impulse = (-1j * port.conj().T @ ds)[:2, :2]
    assert np.allclose(impulse, -(1-ETA)*SINE*u.conj().T@Z@u, atol=1e-10)
    joint_pointer = np.vdot(PHI, np.kron(X, impulse) @ PHI).real
    # Physical isometry: visible photon H,V with hidden vacuum, or visible
    # vacuum with photon in one of two orthogonal uncollected directions.
    out = np.zeros((2, 3, 3), dtype=complex)  # partner, visible, hidden
    for ref in range(2):
        out[ref, 1:, 0] = port[:2, ref] / np.sqrt(2)
        out[ref, 0, 1:] = port[2:, ref] / np.sqrt(2)
    rv = np.einsum("abj,cdj->abcd", out, out.conj())
    pt = rv.transpose(0, 3, 2, 1).reshape(6, 6)
    negativity = -np.minimum(np.linalg.eigvalsh(pt), 0).sum()
    assert np.isclose(negativity, ETA/2)
    return impulse, rv, joint_pointer, negativity


def compute():
    bare = H
    flipped = H @ Z
    for w in (0.8, 1., 1.2):
        for x in (-0.7, 0., 1.53):
            assert np.allclose(scatter(bare,x,w)[:2,:2], scatter(flipped,x,w)[:2,:2])
    imp_a, rv_a, corr_a, neg = recoil_and_reduced_state(bare)
    imp_b, rv_b, corr_b, _ = recoil_and_reduced_state(flipped)
    assert np.allclose(rv_a, rv_b) and np.allclose(imp_a, -imp_b)
    assert np.allclose(abs(bare)**2, abs(flipped)**2)
    assert np.allclose(imp_a.diagonal(), [0,0]) and np.isclose(corr_a, -0.32)
    photon_p = PLANCK / LAMBDA
    design_power = 1e-3
    m = 1e-19
    xi = photon_p / (m*C) * (1-COSINE)
    ratio = 1 / (1+xi)
    # Retain the tiny difference before rounding (ratio is 1 in binary64).
    lost_freq = C / LAMBDA * xi / (1 + xi)
    px = photon_p * ratio * SINE
    pz = photon_p * ((1-COSINE)+xi) / (1+xi)
    p_squared = px**2 + pz**2
    kinetic_energy = C*C*p_squared / (np.hypot(m*C*C, C*np.sqrt(p_squared)) + m*C*C)
    assert np.isclose(kinetic_energy / (PLANCK*lost_freq), 1, atol=2e-14)
    tag_negativities = []
    for extra in (I, Z):
        orthogonal_tag_branch = np.kron(I, extra) @ PHI
        stored = (ETA*np.outer(PHI, PHI.conj())
                  + (1-ETA)*np.outer(orthogonal_tag_branch, orthogonal_tag_branch.conj()))
        tag_pt = stored.reshape(2, 2, 2, 2).transpose(0, 3, 2, 1).reshape(4, 4)
        tag_negativities.append(float(-np.minimum(np.linalg.eigvalsh(tag_pt), 0).sum()))
    assert np.allclose(tag_negativities, [.5, .1])
    mirror_angle = np.deg2rad(8.75)
    return {
        "designed_single_photon_chance_visible": ETA,
        "visible_Bell_negativity_unconditional": neg,
        "visible_Bell_negativity_given_retrieval": .5,
        "mean_transverse_recoil_H_or_V_over_hbar_k": 0.0,
        "Bell_partner_X_times_recoil_over_hbar_k": [corr_a, corr_b],
        "incident_D_transverse_recoil_kg_m_per_s": [corr_a*photon_p, corr_b*photon_p],
        "mean_axial_support_impulse_over_hbar_k": (1-ETA)*(1-COSINE),
        "unpolarized_input_rms_transverse_recoil_over_hbar_k": float(SINE*np.sqrt(1-ETA)),
        "difference_in_transverse_force_pN_at_designed_1_mW": (corr_b-corr_a)*design_power/C*1e12,
        "comparison_reflecting_mirror_force_pN_per_1_mW_at_published_angle": 2*np.cos(mirror_angle)*design_power/C*1e12,
        "one_hidden_photon_free_mass_design_mass_kg": m,
        "free_mass_recoil_frequency_shift_Hz": lost_freq,
        "free_mass_each_hidden_order_kinetic_energy_J": kinetic_energy,
        "fixed_calibrated_exit_plane_example_extra_hidden_delay_ns": 5.0,
        "corresponding_extra_mean_delay_ns": (1-ETA)*5,
        "visible_negativities_if_orthogonal_degenerate_tag_can_reemit_in_same_ports": tag_negativities,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    out = compute()
    path = BASE / "independent_results.json"
    if parser.parse_args().check:
        saved = json.loads(path.read_text(encoding="utf-8"))
        assert out.keys() == saved.keys()
        for key, value in out.items():
            assert np.allclose(value, saved[key], rtol=1e-9, atol=0), key
    else:
        path.write_text(json.dumps(out, indent=2)+"\n", encoding="utf-8")
    print("3244 independent: identical visible erasure, opposite partner/recoil, energy and flux checked")
