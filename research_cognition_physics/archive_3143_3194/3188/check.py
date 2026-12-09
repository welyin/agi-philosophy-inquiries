"""Angular momentum spectroscopy of the five-orbital branch with a dynamical rotor."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
LEAF = 2
P = np.diag([0., 0., 1., 0., 0.])


def material(phase, leaf_coupling):
    t = np.array([[1, 1, leaf_coupling], [1, phase, 0]], complex)
    return np.block([[np.zeros((3, 3)), t.conj().T], [t, np.zeros((2, 2))]])


def sector(h0, recoil, k):
    return h0 + recoil * (k**2 * np.eye(5) + (1-2*k)*P)


def check_joint_space(h0, recoil):
    # Exact complete sectors k = -1,0,1 with a wider mechanical display cutoff.
    ls = np.arange(-3, 4)
    eye = np.eye(len(ls))
    lower = np.diag(np.ones(len(ls)-1), 1)
    bare = h0.copy()
    bare[LEAF, :] = 0
    bare[:, LEAF] = 0
    into_leaf = P @ h0
    joint = (np.kron(bare, eye) + np.kron(into_leaf, lower)
             + np.kron(into_leaf.conj().T, lower.T)
             + np.kron(np.eye(5), recoil*np.diag(ls**2)))
    total_k = np.kron(np.eye(5), np.diag(ls)) + np.kron(P, eye)
    assert np.max(np.abs(joint @ total_k - total_k @ joint)) < 1e-13
    for k in (-1, 0, 1):
        indices = [j*len(ls) + int(k - P[j, j] - ls[0]) for j in range(5)]
        assert np.allclose(joint[np.ix_(indices, indices)], sector(h0, recoil, k))


def ramp(phase, strength, recoil, time, steps):
    state = np.eye(5, dtype=complex)[:, LEAF]
    for j in range(steps):
        h = sector(material(phase, strength*(j+0.5)/steps), recoil, 0)
        val, vec = np.linalg.eigh(h)
        state = vec @ (np.exp(-1j*val*time/steps)*(vec.conj().T @ state))
    return state


def case(phase, strength, recoil, data):
    h0 = material(phase, strength)
    check_joint_space(h0, recoil)
    ev, basis = np.linalg.eigh(h0)
    gap = ev[3]
    z = abs(basis[LEAF, 2])**2
    weights = abs(basis[LEAF, :])**2
    heavy = np.abs(ev) > 1e-10
    inverse_gap_sum = sum(weights[heavy]/ev[heavy]**2)
    assert math.isclose(z, 1/(1+strength**2))
    eigen = {k: np.linalg.eigh(sector(h0, recoil, k)) for k in (-1, 0, 1)}
    energy0 = eigen[0][0][2]
    v0 = eigen[0][1][:, 2]
    z0 = abs(v0[LEAF])**2
    assert math.isclose(eigen[1][0][2] + energy0, recoil, abs_tol=1e-13)
    branch = {}
    for k in (-1, 0, 1):
        t = (1-2*k)*recoil
        light = eigen[k][0][2] - k*k*recoil
        norm_bound = z**2*(1-z)*abs(t)**3/(gap**2-z**2*t**2)
        assert z*abs(t) < gap and abs(light-z*t) <= norm_bound + 2e-14
        expected = z*t-z**2*t**3*inverse_gap_sum
        # Independent finite-rank secular equation, retaining all heavy poles.
        green = z/light + sum(weights[heavy]/(light-ev[heavy]))
        assert abs(t*green-1) < 2e-12
        branch[str(k)] = {"energy_J": light + k*k*recoil, "first_order_error_J": light-z*t,
                          "rigorous_error_bound_J": norm_bound, "cubic_approximation_error_J": light-expected}
    lines = {}
    for kick in data["kick_quanta"]:
        energies, vectors = eigen[kick]
        weights_out = np.abs(vectors.conj().T @ v0)**2
        changes = energies - energy0
        center = weights_out @ changes
        variance = weights_out @ (changes-center)**2
        assert abs(sum(weights_out)-1) < 2e-14
        assert abs(center-recoil*(1-2*kick*z0)) < 2e-14
        assert abs(variance-4*recoil**2*z0*(1-z0)) < 2e-14
        lines[str(kick)] = {"light_line_J": changes[2], "light_line_weight": weights_out[2],
                            "all_lines_center_J": center, "all_lines_variance_J2": variance,
                            "emission_weight": sum(weights_out[changes < -1e-12])}
    split = lines["-1"]["light_line_J"] - lines["1"]["light_line_J"]
    loaded = ramp(phase, strength, recoil, data["load_time_hbar_over_J"], data["load_steps"])
    scale = data["independent_rotor_scale_E_over_h_Hz"] / recoil
    return {"z_static": z, "unperturbed_gap_J": gap, "cubic_coefficient_for_light": -z**2*inverse_gap_sum,
            "z_dressed_at_k0": z0, "ramp_light_weight": abs(np.vdot(v0, loaded))**2, "branch": branch,
            "two_signed_spectra": lines, "light_splitting_minus_vs_plus_J": split,
            "leading_splitting_from_static_leaf_J": 4*z*recoil,
            "weakest_positive_line_Hz_if_external_scale": lines["1"]["light_line_J"]*scale,
            "directional_splitting_Hz_if_external_scale": split*scale}


def rounded(value):
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    return round(float(value), 10)


def run():
    data = json.loads((HERE/"inputs.json").read_bytes())
    archived = json.loads((HERE/data["reference_round"]).read_bytes())["cases"]
    out = {}
    for r in data["fixed_face_labels"]:
        phase = np.exp(2j*np.pi*data["gauge_charge"]*r/data["angle_modulus"])
        for strength in data["leaf_to_original_J"]:
            key = f"r{r}_leaf{strength}"
            sets = {str(er): rounded(case(phase, strength, er, data)) for er in data["E_rot_over_J"]}
            z = sets["0.1"]["z_static"]
            assert abs(z-archived[key]["partner_light_mass_slope"]**2) < 2e-9
            assert abs(z + abs(archived[key]["difference_plus_minus"]) - 1) < 2e-9
            if r == 11:
                assert sets == out[f"r5_leaf{strength}"]
            out[key] = sets
    return {"round": data["round"], "cases": out}


if __name__ == "__main__":
    parse = argparse.ArgumentParser()
    parse.add_argument("--check", action="store_true")
    args = parse.parse_args()
    res = run()
    dest = HERE/"results.json"
    if args.check:
        assert json.loads(dest.read_bytes()) == res
        print("3188 checked")
    else:
        dest.write_text(json.dumps(res, indent=2)+"\n", encoding="utf-8")
