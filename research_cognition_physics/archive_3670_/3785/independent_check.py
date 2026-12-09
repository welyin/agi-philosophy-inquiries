"""Full-count and cross-contact tests on the same 18-site, two-electron sheet."""
import argparse
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"
sys.dont_write_bytecode = True
import numpy as np

HERE = Path(__file__).resolve().parent
SET = json.loads((HERE / "independent_inputs.json").read_text(encoding="utf-8"))
module = importlib.util.spec_from_file_location("physical_seam", HERE.parent / "3784" / "independent_check.py")
seam = importlib.util.module_from_spec(module)
module.loader.exec_module(seam)


def regional_counts(lattice, sites):
    return np.isin(lattice.r, sites).astype(int) + np.isin(lattice.s, sites).astype(int)


def expectation(rho, op):
    return float(np.einsum("ij,ji->", rho, op).real)


def repetitions(signal):
    margin = abs(signal)/2 - SET["absolute_systematic_error_per_mean"]
    if margin <= 0:
        return None
    return math.ceil(2*math.log(4/SET["familywise_error"])/margin**2)


def compute():
    lattice = seam.sheet.ChargedSheet(6, 3, SET["flux_chirality"])
    h = seam.hamiltonian(lattice, SET["twist_radians"])
    energy, vectors = np.linalg.eigh(h)
    left, right, three = [regional_counts(lattice, SET[name]) for name in
                          ("left_plaquette", "right_plaquette", "three_site_control")]
    a, b = SET["analyzer_link"]
    single = np.zeros((lattice.sites, lattice.sites))
    single[a,b] = single[b,a] = 1
    analyzer = lattice.pair_hamiltonian(single)
    labels = left[:, None] == left
    out = {}
    for state in SET["states"]:
        if isinstance(state, str):
            rho = vectors[:, :3] @ vectors[:, :3].conj().T / 3
        else:
            thermal_scale = seam.settings["h_over_kB_K_GHz"]*seam.settings["interaction_over_h_GHz"]
            prob = np.exp(-(energy-energy[0])*thermal_scale/state)
            rho = (vectors*(prob/prob.sum())) @ vectors.conj().T
        tagged = labels * rho
        prob = rho.diagonal().real
        assert np.array_equal(rho.diagonal(), tagged.diagonal()) and abs(prob.sum()-1) < 1e-12
        joint = np.bincount(3*left+right, weights=prob, minlength=9).reshape(3,3)
        signal, tagged_signal = [expectation(r, analyzer) for r in (rho, tagged)]
        added_energy = expectation(tagged-rho, h)
        assert added_energy >= -1e-12 and abs(tagged_signal) < 1e-12
        assert abs(prob@three-1/3) < 1e-10
        out[str(state)] = {
            "left_right_full_count_probabilities_row_NL_column_NR": joint.tolist(),
            "left_mean": float(prob@left), "right_mean": float(prob@right),
            "left_variance": float(prob@(left**2)-(prob@left)**2),
            "three_site_control_mean": float(prob@three),
            "three_site_control_variance": float(prob@(three**2)-(prob@three)**2),
            "full_readout_variation_after_tag": 0,
            "cross_contact_untagged": signal, "cross_contact_tagged": tagged_signal,
            "mean_extra_tag_energy_over_V": added_energy,
            "extra_energy_over_h_GHz": added_energy*seam.settings["interaction_over_h_GHz"],
            "required_shots_per_preparation": repetitions(signal-tagged_signal)}

    u, v, spectator = SET["ordinary_transfer_sites"]
    def pair_state(site):
        pair = sorted((site, spectator))
        return ((lattice.r == pair[0]) & (lattice.s == pair[1])).astype(float)
    lu, rv = pair_state(u), pair_state(v)
    q = SET["integer_transfer_probability"]
    pure = np.sqrt(q)*lu+np.sqrt(1-q)*rv
    p = pure**2
    mixed = q*np.outer(lu,lu)+(1-q)*np.outer(rv,rv)
    assert np.allclose(mixed.diagonal(), p, atol=1e-15)
    transition = np.outer(lu,rv)+np.outer(rv,lu)
    # Partner is a real extra two-level memory with labels 0 and 1.
    branch0 = np.kron([1,0], lu)
    branch1 = np.kron([0,1], rv)
    joint_state = np.sqrt(q)*branch0+np.sqrt(1-q)*branch1
    witness = np.outer(branch0,branch1)+np.outer(branch1,branch0)
    correlated_mixture = q*np.outer(branch0,branch0)+(1-q)*np.outer(branch1,branch1)
    reduced = joint_state.reshape(2,-1).T @ joint_state.reshape(2,-1)
    assert np.allclose(reduced, mixed)
    out["ordinary_integer_transfer"] = {
        "mean_left_excess": float((p-rv**2)@left),
        "mean_right_excess": float((p-rv**2)@right),
        "left_variance": float(p@(left**2)-(p@left)**2),
        "left_right_covariance": float(p@(right*left)-(p@left)*(p@right)),
        "complete_image_variation_pure_vs_mixed": 0,
        "two_mode_interference_pure": float(pure@transition@pure),
        "two_mode_interference_mixed": expectation(mixed, transition),
        "original_partner_joint_coherence": float(joint_state@witness@joint_state),
        "classically_correlated_joint_coherence": expectation(correlated_mixture, witness)}
    return out


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if a is None:
        return b is None
    return bool(np.allclose(a,b,rtol=3e-8,atol=1e-10))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    results = compute()
    path = HERE / "independent_results.json"
    if args.check:
        assert same(results,json.loads(path.read_text(encoding="utf-8")))
        print("3785 independent regional counting audit passed")
    else:
        path.write_text(json.dumps(results,indent=2,allow_nan=False)+"\n", encoding="utf-8")
