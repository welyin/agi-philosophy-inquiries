"""Compression of the canonical neutral resolvent, tested at the actual 1799 masses."""
import argparse
import json
from math import sqrt
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def norm(matrix):
    return float(np.linalg.norm(matrix, ord=2))


def lower_gap(m, d, eta):
    if d*d > m*m + eta:
        raise ValueError("The measured normal moment and transfer norm are incompatible.")
    if d*d <= eta:
        return 0.0
    # Rationalized lower bound remains accurate for weak transfers.
    return (d*d - eta) / (m + sqrt(max(0.0, m*m + eta - d*d)))


def weak_basis(row):
    _, theta13_amplitude, s12_sq, s23_sq = row["low_ratio_A13_solar_atmospheric"]
    s13_sq = (1 - sqrt(1 - theta13_amplitude)) / 2
    s12, s13, s23 = np.sqrt([s12_sq, s13_sq, s23_sq])
    c12, c13, c23 = np.sqrt([1-s12_sq, 1-s13_sq, 1-s23_sq])
    z = np.exp(1j * np.deg2rad(row["low"]["delta_deg"]))
    return np.array([[c12*c13, s12*c13, s13/z],
                     [-s12*c23-c12*s23*s13*z, c12*c23-s12*s23*s13*z, s23*c13],
                     [s12*s23-c12*c23*s13*z, -c12*s23-s12*c23*s13*z, c23*c13]])


def doubled_resolvent(mass, q):
    zero = np.zeros_like(mass)
    b = np.block([[zero, mass.conj().T], [mass, zero]])
    return np.linalg.inv(1j*q*np.eye(len(b)) - b)


def compression_defects(mass, visible, q):
    n = len(mass)
    selected = np.r_[np.arange(visible), n+np.arange(visible)]
    other = np.setdiff1d(np.arange(2*n), selected)
    g = doubled_resolvent(mass, q)
    core = g[np.ix_(selected, selected)]
    leak = g[np.ix_(selected, other)]
    back = g[np.ix_(other, selected)]
    minus_im = (core.conj().T-core)/(2j)
    lhs_left = minus_im - q*core @ core.conj().T
    lhs_right = minus_im - q*core.conj().T @ core
    assert norm(lhs_left - q*leak @ leak.conj().T) < 2e-13
    assert norm(lhs_right - q*back.conj().T @ back) < 2e-13
    return norm(lhs_left), norm(lhs_right)


def evaluate(c):
    row = read(ROOT/c["fit_1799"])["same_two_tensor_mixed_type_I_and_II"][c["fit_branch"]]
    current = read(ROOT/c["six_mode_2830"])
    m = np.array(row["low"]["masses_eV"])
    largest = max(m)
    u = weak_basis(row)
    ratio = current["minimum_worst_majorana_fraction"]
    q = c["spacelike_Q_eV"]
    l = ratio*m*np.exp(-2j*np.angle(u[0]))
    d = m*np.sqrt(1-ratio**2)
    a = u.conj() @ np.diag(l.conj()) @ u.conj().T
    transfer = u.conj() @ np.diag(d)
    six = np.block([[a, transfer],[transfer.T, -np.diag(l)]])
    k0 = (u*m**2) @ u.conj().T
    normalized_error = norm((six.conj().T@six)[:3,:3] - k0)
    assert normalized_error < 1e-15
    assert abs(abs(a[0,0])-row["low"]["mbb_eV"]) < 2e-15
    expected = (1-ratio)*largest
    observed = lower_gap(largest, norm(transfer), 0.)
    assert abs(expected-observed) < 8e-16
    high_q_correction = 2*largest**3/(q*q+largest**2)
    # The modulus-only row in the heaviest eigen-direction is independent of unknown Majorana phases.
    relative_loss = largest**2/(q*q+largest**2)
    projected_mass_gap = (1-ratio)*largest * (1-relative_loss)
    noisy = lower_gap(largest, norm(transfer), c["illustrative_normal_square_error_eV2"])
    assert noisy > .04 and projected_mass_gap > .042

    # A separate complex one-pair example saturates the lower bound up to the permitted common phase.
    alpha = .35*np.exp(.8j)
    hidden = sqrt(1-abs(alpha)**2)
    toy = np.array([[alpha.conjugate(),hidden],[hidden,-alpha]], complex)
    assert norm(toy.conj().T@toy-np.eye(2))<1e-14
    assert abs(lower_gap(1, hidden, 0.)-(1-abs(alpha)))<1e-14
    rng = np.random.default_rng(c["independent_complex_test_seed"])
    mat = rng.normal(size=(5,5))+1j*rng.normal(size=(5,5))
    mat = (mat+mat.T)/5
    leaking = compression_defects(mat, 2, .73)
    assert min(leaking) > .001
    closed = mat.copy()
    closed[:2,2:]=0
    closed[2:,:2]=0
    lossless = compression_defects(closed, 2, .73)
    assert max(lossless) < 1e-13
    # The same fixed nonzero mixing may be hidden to finite precision by a heavy extra state.
    heavy = {}
    for extra in (20.,200.,2000.):
        full = np.array([[1.,.4],[.4,extra]])
        g = doubled_resolvent(full, 1.)
        heavy[str(extra)] = norm(g[np.ix_([0,2],[0,2])] - doubled_resolvent(np.array([[1.]]),1.))
    assert heavy["2000.0"] < heavy["200.0"]/9 < heavy["20.0"]/80
    return {"old_light_masses_eV":m.tolist(),"r":ratio,"maximum_dirac_transfer_eV":norm(transfer),
            "old_and_new_ee_coefficient_modulus_eV":float(abs(a[0,0])),
            "normal_moment_error_eV2":normalized_error,"normal_square_tolerance_eV2":c["illustrative_normal_square_error_eV2"],
            "anomalous_mass_gap_exact_K_eV":observed,"anomalous_mass_gap_noisy_K_eV":noisy,
            "two_sides_high_Q_error_eV":high_q_correction,"direction_three_gap_at_Q_eV":projected_mass_gap,
            "relative_finite_Q_change_in_direction_three":relative_loss,
            "per_candidate_error_ceiling_for_direction_three_eV":projected_mass_gap/2,
            "toy_phase_optimized_gap":1-abs(alpha),"open_defect_norms":leaking,
            "closed_defect_norms":lossless,"heavy_spectator_single_frequency_errors":heavy}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--write",action="store_true")
    result=evaluate(read(ROOT/"inputs.json"))
    text=json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n"
    if p.parse_args().write:
        (ROOT/"results.json").write_text(text,encoding="utf-8")
    print(text,end="")
