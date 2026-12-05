"""Optimal equiprobable next-action choice and the two-ray energy quadrupole."""
import argparse
import json
from pathlib import Path

import numpy as np

from check import directions


def predictions():
    here = Path(__file__).resolve().parent
    wavelength = json.loads((here / "inputs.json").read_text(encoding="utf8"))["wavelength_nm"]
    e1, e2 = 1 / np.asarray(wavelength)
    n, weights = directions()
    tensors = n[:, :, None]*n[:, None, :] - np.eye(3)/3
    D = (e1*tensors[:, None] + e2*tensors) / (e1 + e2)
    observable = np.sum(D*D, axis=(-1,-2))
    dot = n @ n.T
    W = np.array([0.1, 0.04])
    # Is the second preparation available from the same scalar parent?
    # The six rank-one instrument outcomes act only on its intermediate daughter.
    g = (1+np.sqrt(5))/2
    v = np.array([[0,1,g],[0,1,-g],[1,g,0],[1,-g,0],[g,0,1],[-g,0,1]])/np.sqrt(1+g*g)
    L = np.einsum("ia,ib->iab", v, v)/np.sqrt(2)
    assert np.allclose(np.einsum("iab,ibc->ac", L, L), np.eye(3))
    scalar = np.eye(3).reshape(9)/np.sqrt(3)
    states = np.array([np.kron(np.eye(3), op) @ scalar for op in L])
    assert np.allclose(np.sum(states**2, axis=1), 1/6)
    swap = np.eye(9).reshape(3,3,3,3).transpose(1,0,2,3).reshape(9,9)
    haar_real = (np.eye(9) + swap + 3*np.outer(scalar,scalar))/15
    assert np.max(abs(states.T @ states - haar_real)) < 1e-14
    assert np.allclose(np.linalg.eigvalsh(haar_real), [0]*3+[2/15]*5+[1/3])
    assert abs(np.mean((v @ v[0])**6) - 13/75) < 1e-14
    node, weight = np.polynomial.legendre.leggauss(6)
    assert abs(np.sum(weight*node**6)/2 - 1/7) < 1e-14
    rows = []
    for w in W:
        prob = np.outer(weights, weights)*(1 + 5*w*(3*dot**2-1)/2)
        recovered = np.sum(prob*observable)
        predicted = 2*(e1**2+e2**2+2*e1*e2*w)/(3*(e1+e2)**2)
        assert abs(recovered-predicted) < 3e-14
        rows.append(round(float(recovered), 9))
    z, weight = np.polynomial.legendre.leggauss(10)
    area = 0.
    weighted_area = 0.
    acceptance = np.zeros(2)
    for lo, hi in zip([-1, -1/np.sqrt(3), 1/np.sqrt(3)], [-1/np.sqrt(3), 1/np.sqrt(3), 1]):
        x = (lo+hi)/2 + (hi-lo)*z/2
        densities = (1 + 5*W[:,None]*(3*x*x-1)/2)/2
        accept = (1 + (35*x**4-30*x**2+3)/8)/2
        acceptance += (hi-lo)/2*np.sum(weight*densities*accept, axis=1)
        weighted_area += (hi-lo)/2*np.sum(weight*densities.max(axis=0)*accept)
        area += (hi-lo)*np.sum(weight*densities.max(axis=0))/2
    success = area/2
    assert np.max(np.abs(acceptance-0.5)) < 1e-12
    assert abs(weighted_area-(0.5+7/(120*np.sqrt(3)))) < 1e-13
    assert abs(success-(0.5+1/(20*np.sqrt(3)))) < 2e-14
    return {"round":2354, "normalized_quadrupole_second_moment_scalar_and_aligned":rows,
            "equiprobable_single_pair_best_correct":round(float(success), 9),
            "all_raw_starts_best_correct_if_paid_conversion_is_perfect":round(float(0.5+0.08*(success-0.5)), 9),
            "fully_stopped_thermal_only_correct":0.5}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    out = Path(__file__).with_name("feedback_results.json")
    raw = (json.dumps(predictions(), indent=2)+"\n").encode()
    if cli.parse_args().check:
        if raw != out.read_bytes():
            raise SystemExit("feedback mismatch")
    else:
        with out.open("xb") as fp:
            fp.write(raw)
    print("2354 downstream choice verified")
