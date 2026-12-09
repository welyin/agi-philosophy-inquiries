"""Finite-interval tensor and vector modes; reconstruct matter from a separate current."""
import argparse
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np


HERE = Path(__file__).resolve().parent


def integral_exp(left, right, rate):
    if rate == 0:
        return right-left
    return np.exp(rate*left)*np.expm1(rate*(right-left))/rate


def grid_modes(n, warp, p_power, w_power):
    ends = np.arange(n+1)/n
    centers = (ends[:-1]+ends[1:])/2
    weights = integral_exp(ends[:-1], ends[1:], -w_power*warp)
    face = 1/integral_exp(centers[:-1], centers[1:], p_power*warp)
    diagonal = np.r_[0, face]+np.r_[face, 0]
    inv_sqrt = 1/np.sqrt(weights)
    off_diagonal = -face*inv_sqrt[:-1]*inv_sqrt[1:]
    matrix = (np.diag(diagonal*inv_sqrt**2)
              + np.diag(off_diagonal, 1)+np.diag(off_diagonal, -1))
    eig, vec = np.linalg.eigh(matrix)
    assert abs(eig[0]) < 5e-9 and eig[1] > 0
    modes = (math.sqrt(sum(weights))*inv_sqrt[:, None])*vec[:, :3]
    modes *= np.sign(modes[-1, :])
    np.testing.assert_allclose(modes[:, 0], 1, atol=2e-9)
    assert min(np.diff(modes[:, 1])) > 0
    return eig[1:3]**.5, modes[:, 1:], weights/sum(weights)


def matter_weights(n, warp, c):
    ends = np.arange(n+1)/n
    weights = integral_exp(ends[:-1], ends[1:], (1-2*c)*warp)
    return weights/sum(weights)


def invert(n, warp, vector, target):
    lo, hi = -6., 6.
    assert matter_weights(n, warp, lo) @ vector > target > matter_weights(n, warp, hi) @ vector
    for unused in range(64):
        mid = (lo+hi)/2
        if matter_weights(n, warp, mid) @ vector > target:
            lo = mid
        else:
            hi = mid
    c = (lo+hi)/2
    np.testing.assert_allclose(matter_weights(n, warp, c)@vector, target, atol=1e-13)
    return c


def run(n, data):
    warp = data["k_times_length"]
    mv, vectors, photon = grid_modes(n, warp, 2, 0)
    mg, tensors, scalar = grid_modes(n, warp, 4, 2)
    v, t = vectors[:, 0], tensors[:, 0]
    np.testing.assert_allclose(scalar@tensors, 0, atol=2e-9)
    np.testing.assert_allclose(photon@vectors, 0, atol=2e-9)
    first_photon = photon@t
    scans = []
    for target in data["signed_gauge_couplings_to_invert"]:
        c = invert(n, warp, v, target)
        matter = matter_weights(n, warp, c)
        ff = matter@t
        scans.append({"gauge_calibration":target, "inferred_five_dimensional_mass_over_k":c,
                      "first_tensor_coupling":ff, "second_tensor_coupling":matter@tensors[:, 1],
                      "first_tensor_mixed_pole_residue_in_zero_units":ff*first_photon,
                      "width_one_dirac_species_over_two_photons":.5*(ff/first_photon)**2})
    # Reweight a flat current without changing either of its vector calibrations (0,1).
    design = np.column_stack([np.ones(n), v])
    fit = np.linalg.solve(design.T@(photon[:, None]*design), design.T@(photon*t))
    residual = t-design@fit
    modulation = data["profile_modulation_limit"]*residual/max(abs(residual))
    alternate = []
    for sign in [-1, 1]:
        weights = photon*(1+sign*modulation)
        assert min(weights) > 0
        np.testing.assert_allclose([sum(weights), weights@v],[1, 0],atol=2e-9)
        g = weights@t
        alternate.append({"first_tensor_coupling":g,
                          "one_species_width_over_diphoton":.5*(g/first_photon)**2})
    return {"vector_masses_times_length":mv.tolist(), "tensor_masses_times_length":mg.tolist(),
            "photon_tensor_couplings":(photon@tensors).tolist(),
            "scalar_first_two_tensor_couplings_analytic":[0,0],
            "c_three_halves_first_vector_coupling":scalar@v,
            "cross_channel_predictions":scans, "same_null_gauge_readout_variable_mass":alternate}


def rounded(d):
    if isinstance(d,dict):
        return {k:rounded(v) for k,v in d.items()}
    if isinstance(d,list):
        return [rounded(v) for v in d]
    return float(format(d,".8g"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    data = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    grids = [run(n, data) for n in data["grid_sizes"]]
    final = grids[-1]
    convergence = [r["photon_tensor_couplings"][0] for r in grids]
    assert abs(convergence[-1]-convergence[-2]) < abs(convergence[-2]-convergence[-3])/3
    for a,b in zip(grids[-2]["cross_channel_predictions"], final["cross_channel_predictions"]):
        np.testing.assert_allclose(list(a.values()), list(b.values()), rtol=1e-4, atol=2e-5)
    output = rounded({"grids_first_photon_tensor":convergence, "finest_grid":final})
    file = HERE/"results.json"
    if args.check:
        assert json.loads(file.read_text(encoding="utf-8")) == output
        print("3135 main OK")
    elif args.write:
        file.write_text(json.dumps(output,indent=2)+"\n",encoding="utf-8")
    else:
        print(json.dumps(output, indent=2))
