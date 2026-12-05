"""Two collective recoil profiles on a mixed-flavour trimer, including meter back-action."""
import argparse
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def epsilon():
    amplitudes = np.zeros((3, 3, 3))
    for order in permutations(range(3)):
        inversions = sum(a > b for j, a in enumerate(order) for b in order[j + 1:])
        amplitudes[order] = (-1)**inversions / np.sqrt(6)
    return amplitudes.ravel()


def moments(charges, weights):
    state = epsilon()
    total = np.zeros((27, 27), dtype=complex)
    centered = []
    means = []
    for leg, (matrix, weight) in enumerate(zip(charges, weights, strict=True)):
        operator = np.kron(np.eye(3**leg), np.kron(matrix, np.eye(3**(2-leg))))
        total += weight * operator
        trace_mean = np.trace(matrix).real/3
        means.append(trace_mean)
        centered.append(weight*(matrix-trace_mean*np.eye(3)))
    action = total @ state
    mean = float(np.vdot(state, action).real)
    variance = float(np.linalg.norm(action-mean*state)**2)
    formula = sum(np.linalg.norm(a-b)**2 for j, a in enumerate(centered)
                  for b in centered[j+1:])/6
    np.testing.assert_allclose([mean, variance], [np.dot(weights, means), formula], atol=1e-13)
    return mean, variance, total


def pointer_stats(total, sigma):
    vals, vecs = np.linalg.eigh(total)
    weights = np.abs(vecs.conj().T @ epsilon())**2
    active = weights > 1e-14
    vals, weights = vals[active], weights[active]
    # Momentum units make the impulse from one calibrating elementary charge equal to one.
    p = np.linspace(-10., 12., 22001)
    delta_p = p[1]-p[0]
    gaussian = np.exp(-(p[:,None]-vals)**2/(4*sigma**2))/(2*np.pi*sigma**2)**.25
    full_density = np.abs(gaussian)**2 @ weights
    singlet_density = (gaussian @ weights)**2
    integral = lambda a: float(np.sum(a)*delta_p)
    mean = integral(p*full_density)
    variance = integral((p-mean)**2*full_density)
    singlet = integral(singlet_density)
    overlaps = np.exp(-(vals[:,None]-vals[None,:])**2/(8*sigma**2))
    np.testing.assert_allclose([integral(full_density), mean, variance, singlet],
                               [1, weights@vals, sigma**2+weights@vals**2-(weights@vals)**2,
                                weights@overlaps@weights], atol=2e-11, rtol=1e-12)
    return {"mean_impulse": round(mean, 10), "excess_variance": round(variance-sigma**2, 10),
            "added_relative_kinetic_energy_unit_mass": round((variance+mean**2-sigma**2)/2, 10),
            "singlet_return_with_meter_outstanding": round(singlet, 10)}


def calculate():
    unit = np.eye(3)
    uniform = [1, 1, 1]
    gradient = [1, 2, 3]
    scalar_u, scalar_d = 2*unit/3, -unit/3
    integer_u, integer_d = np.diag([1., 1., 0.]), np.diag([0., 0., -1.])
    meter = {}
    for name, up, down in (("scalar", scalar_u, scalar_d), ("integer", integer_u, integer_d)):
        for profile, w in (("uniform", uniform), ("gradient", gradient)):
            _, _, total = moments([up, up, down], w)
            meter[name+"_"+profile] = pointer_stats(total, sigma=.5)
    np.testing.assert_allclose(meter["integer_gradient"]["excess_variance"], 2/3, atol=1e-10)
    # No common charge basis or commutation is assumed for the inference.
    u = np.array([[.9,.4j,.2],[-.4j,.1,-.3j],[.2,.3j,-.2]])
    d = np.array([[.3,.2,-.1j],[.2,-.6,.4],[.1j,.4,.7]])
    assert np.linalg.norm(u@d-d@u) > .1
    mean, var, _ = moments([u,u,d], gradient)
    exact = np.linalg.solve(np.array([[2.,1.],[3.,3.]]), [1.,1.])
    np.testing.assert_allclose(exact, [2/3,-1/3], atol=1e-15)
    holdouts = [moments(q, w)[0] for q,w in (([scalar_d,scalar_u,scalar_u], gradient),
                                               ([scalar_u,scalar_d,scalar_d], uniform))]
    v = .03
    bounds = [2*np.sqrt(v), np.sqrt(4*v/3)]
    direction = np.diag([1.,-1.,0.])/np.sqrt(2)
    for coeff_u, coeff_d in ((bounds[0],bounds[0]/2), (1.5*bounds[1],bounds[1])):
        test_u = scalar_u+coeff_u*direction
        test_d = scalar_d+coeff_d*direction
        np.testing.assert_allclose(moments([test_u,test_u,test_d],gradient)[1],v,atol=1e-14)
    return {"profiles": [uniform, gradient], "pointer_sigma_in_single_unit_impulses": .5,
            "calibration_mean_inputs": [1,1], "inferred_trace_means": np.round(exact,12).tolist(),
            "holdout_moved_down_and_second_flavour_mix": np.round(holdouts,12).tolist(),
            "meter": meter, "noncommuting_test_mean_and_variance": np.round([mean,var],12).tolist(),
            "variance_allowance_example": v, "traceless_frobenius_bounds": np.round(bounds,12).tolist()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    result = (json.dumps(calculate(), indent=2)+"\n").encode()
    path = HERE/"independent_results.json"
    if parser.parse_args().check:
        if result != path.read_bytes():
            raise SystemExit("Recoil and singlet-return predictions changed")
    else:
        path.write_bytes(result)
    print("2288 independent", sha256(result).hexdigest()[:12])
