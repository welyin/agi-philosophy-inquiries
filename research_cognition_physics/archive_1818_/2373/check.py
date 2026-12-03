"""Energy-preserving parent writes the old pointer and supplies the very same remainder."""
import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import runpy

import numpy as np

HERE = Path(__file__).resolve().parent


def distribution(values):
    x = np.asarray(values, dtype=float)
    return x/x.sum()


def budget(seed_pop, upper):
    demand = np.convolve([1/3, 2/3], [1-upper, upper])
    return float(np.min(seed_pop[demand > 0]/demand[demand > 0])), demand


def make_write(native, seed, residual, eta):
    # out=(reference,pointer,business), in=(reference,business), two neutral flags.
    n = len(seed)
    success = np.zeros((n, 6, 3, n, 3), dtype=complex)
    failure = np.zeros_like(success)
    for level in range(n):
        for e in range(6):
            dest = level - int(e > 0)
            if 0 <= dest < len(residual) and seed[level] != 0:
                success[dest, e, :, level, :] = (
                    math.sqrt(eta)*residual[dest]/seed[level]*native[e])
        block = success[:, :, :, level, :].reshape(-1, 3)
        gram = block.conj().T @ block
        assert np.allclose(gram, gram[0, 0]*np.eye(3))
        prob = gram[0, 0].real
        assert -1e-12 <= prob <= 1+1e-12
        failure[level, 0, :, level, :] = math.sqrt(max(0, 1-prob))*np.eye(3)

    energies_in = np.repeat(np.arange(n), 3)
    energies_out = np.broadcast_to(np.arange(n)[:, None, None]
                                   + np.array([0, 1, 1, 1, 1, 1])[None, :, None], (n, 6, 3))
    norm = np.zeros((3*n, 3*n), dtype=complex)
    for flag in (failure, success):
        m = flag.reshape(-1, 3*n)
        assert np.max(abs((energies_out.ravel()[:, None]-energies_in[None, :])*m)) < 1e-13
        norm += m.conj().T @ m
    assert np.allclose(norm, np.eye(3*n), atol=1e-12)
    accepted = np.einsum("teanj,n->teaj", success, seed)
    expected = np.zeros_like(accepted)
    expected[:len(residual)] = math.sqrt(eta)*residual[:, None, None, None]*native
    assert np.allclose(accepted, expected, atol=1e-13)
    return accepted


def calculate(data):
    old = runpy.run_path(str(HERE / data["readout_implementation"]))
    basis, native = old["spin_basis"]()
    old["check_native_phase_basis"](basis, native)
    for group, weight in ((native[:1], 1/3), (native[1:], 2/3)):
        assert np.allclose(np.einsum("eai,eaj->ij", group, group), weight*np.eye(3))
    assert data["pointer_gap_over_unit"] == 1 and data["program_gap_over_unit"] == 0
    pop = distribution(data["ancestor_populations"])
    initial = np.sqrt(pop)*np.exp(1j*np.array(data["ancestor_phases_rad"]))
    r = float(Fraction(data["retained_upper_population"]))
    residual = np.sqrt([1-r, r])
    eta, demand = budget(pop, r)
    accepted = make_write(native, initial, residual, eta)
    read_strength, reader = old["joint_read"](*old["spin_readout_vectors"](), r)
    read_c = 2/27*read_strength
    assert np.isclose(eta, 7/12) and np.isclose(read_c, 1/21)

    # Include the remote partner by testing all matrix elements of the successful Kraus.
    for axis in ([0., 0., 1.], [-2., 1., 3.], [1., -3., -5.]):
        u = np.array(axis)/np.linalg.norm(axis)
        program = np.einsum("pij,i,j->p", basis, u, u)
        k = np.einsum("ept,p,teij->ij", reader.conj(), program, accepted[:2])
        assert np.allclose(k, np.outer(u, u)/6, atol=1e-13)
    phi = np.eye(3).ravel()/math.sqrt(3)
    z = np.eye(3)[2]
    joint = np.kron(np.outer(z, z)/6, np.eye(3)) @ phi
    success_choi = np.outer(joint, joint.conj())
    write_choi = eta*sum(np.outer(v, v.conj()) for v in
                           (np.kron(k, np.eye(3)) @ phi for k in native))
    assert np.allclose(success_choi*108, np.outer(np.kron(z, z), np.kron(z, z)))
    assert np.linalg.eigvalsh(write_choi-success_choi).min() > -1e-13

    # Example with the same average ancestor energy but exactly divisible populations.
    s = float(Fraction(data["matched_source_target_upper_population"]))
    matched_pop = np.convolve([1/3, 2/3], [1-s, s])
    assert np.isclose(matched_pop @ np.arange(3), pop @ np.arange(3))
    eta_det, _ = budget(matched_pop, s)
    eta_unif, _ = budget(pop, s)
    assert np.isclose(eta_det, 1.) and np.isclose(eta_unif, 3/5)
    make_write(native, np.sqrt(matched_pop), np.sqrt([1-s, s]), eta_det)
    # Only the central energy stock is needed for the universal bound, even with many flags.
    test = np.linspace(0., 1., 1001)
    assert np.allclose((2-test)*(2+23*test)-72*test*(1-test), (7*test-2)**2)
    g = float(Fraction(data["bath_initial_ground_probability"]))
    swap = np.eye(4)[[0, 2, 1, 3]]
    e = np.diag([0, 1, 1, 2])
    assert np.allclose(e @ swap, swap @ e)

    def heat_ledger(axis_overlap):
        selected = eta*read_c*axis_overlap
        p = {"write_no": 1-eta, "write_yes_read_no": eta-selected,
             "read_yes_no_heat": (1-g)*selected, "read_yes_plus_heat": g*selected}
        assert np.isclose(sum(p.values()), 1)
        return p

    def clean(x):
        if isinstance(x, dict):
            return {k: clean(v) for k, v in x.items()}
        if isinstance(x, list):
            return [clean(v) for v in x]
        if isinstance(x, (float, np.floating)):
            return float(format(x, ".12g"))
        return x

    return clean({"round": data["round"], "sector_gram_scalar_weights": [1/3, 2/3],
                  "uniform_seed": {"optimal_accepted_write_rate": eta,
                                   "residual_upper_level_probability": r,
                                   "accepted_write_energy_profile": demand.tolist(),
                                   "accept_given_initial_energy_level": (eta*demand/pop).tolist(),
                                   "read_given_write_axis_coefficient": read_c,
                                   "best_same_axis_per_registered_ancestor": eta*read_c,
                                   "aligned_complete_ledger": heat_ledger(1),
                                   "orthogonal_complete_ledger": heat_ledger(0),
                                   "maximally_entangled_complete_ledger": heat_ledger(1/3)},
                  "mean_matched_example": {"ancestor_target_populations": matched_pop.tolist(),
                                           "residual_upper": s,
                                           "seed_mean_energy_in_gaps": float(pop @ np.arange(3)),
                                           "write_probability_matched": eta_det,
                                           "write_probability_uniform": eta_unif,
                                           "aligned_joint_probability_matched": 2*s*(1-s)/(2+23*s)},
                  "total_energy_intertwining_verified": True, "all_flag_isometry_verified": True})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    inp = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
    raw = (json.dumps(calculate(inp), indent=2, allow_nan=False) + "\n").encode()
    target = HERE / "results.json"
    if args.check:
        if target.read_bytes() != raw:
            raise SystemExit("2373 result mismatch")
    else:
        with target.open("xb") as out:
            out.write(raw)
    print("2373", hashlib.sha256(raw).hexdigest()[:12])
