"""Direct finite-region entropies and a distinct speed test for the same field family."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def correlations(size, mass):
    squared = (2*np.sin(math.pi*np.fft.fftfreq(size)))**2
    k2 = squared[:, None, None]+squared[None, :, None]+squared[None, None, :]+mass**2
    transfer_energy = 2*np.arcsinh(np.sqrt(k2)/2)
    kernel = np.sinh(transfer_energy)
    return np.fft.ifftn(0.5/kernel).real, np.fft.ifftn(0.5*kernel).real


def entropy(sites, x, p):
    ids = np.asarray(sites)
    delta = (ids[:, None, :]-ids[None, :, :]) % x.shape[0]
    key = tuple(delta.transpose(2, 0, 1))
    chol = np.linalg.cholesky(x[key])
    nu = np.sqrt(np.linalg.eigvalsh(chol.T @ p[key] @ chol))
    assert np.min(nu)>0.5-1e-11
    population = np.maximum(nu-0.5, 0.)
    active = population > 0
    return np.sum((1+population)*np.log1p(population)) - np.dot(population[active], np.log(population[active]))


def direct_regions():
    size = 12
    x, p = correlations(size, 0.15)
    base = [(i, j, k) for i in range(size//2) for j in range(size) for k in range(size)]
    first = (size//2, 0, 0)
    s0, s1 = entropy(base, x, p), entropy(base+[first], x, p)
    rows = {}
    for shift in (3, 4):
        second = (size//2, shift, 0)
        both = entropy(base+[first, second], x, p)
        cmi = 2*s1 - s0 - both
        assert cmi>0
        rows[str(shift)] = {"both_entropy": both, "cmi_nats": cmi}
    return {"base_entropy": s0, "one_extra_entropy": s1, "two_extra": rows}


def rate_indicator(q):
    return (1+q**2)/2 * ((1+q**-3)/2)**(2/3)


def thermal(capacity_temperature, speed, order=48):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    k = math.pi*(1+nodes)/2
    sine = np.sin(k/2)**2
    omega = 2*np.arcsinh(np.sqrt(sine[:, None, None]+sine[None, :, None]+sine[None, None, :]))
    u = speed*omega/capacity_temperature
    cv = u**2*np.exp(-u)/(-np.expm1(-u))**2
    w = weights/2
    return np.einsum("i,j,k,ijk->",w,w,w,cv,optimize=True)


def compute():
    q = 2.
    low = ((1+q**-3)/2)**(1/3)
    speeds = np.array([low, q*low])
    assert abs(np.mean(speeds**-3)-1)<1e-14
    lower, upper = 1., 2.
    for _ in range(50):
        mid = (lower+upper)/2
        if rate_indicator(mid) < 1.01:
            lower = mid
        else:
            upper = mid
    rows = {}
    for t in (0.03, 0.05, 0.08):
        common = 2*thermal(t,1.)
        unequal = sum(thermal(t,v) for v in speeds)
        assert abs(sum(thermal(t,v,64) for v in speeds)/unequal-1)<1e-8
        rows[str(t)] = {"equal_speed_heat_capacity_per_cell": common,
                        "unequal_speed_heat_capacity_per_cell": unequal,
                        "ratio": unequal/common}
    return {"finite_grid": direct_regions(), "two_speeds": speeds.tolist(),
            "shear_ratio_to_equal_speeds": rate_indicator(q),
            "upper_speed_ratio_if_indicator_below_1p01": upper,
            "subleading_heat_coefficient_ratio": np.mean(speeds**-5),
            "single_scalar_relative_T_squared_coefficient": 20*math.pi**2/21,
            "thermal_lattice": rows}


def rounded(x):
    if isinstance(x,dict):
        return {k:rounded(v) for k,v in x.items()}
    if isinstance(x,list):
        return [rounded(v) for v in x]
    return float(f"{x:.7g}") if isinstance(x,(float,np.floating)) else x


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    result = rounded(compute())
    path = HERE/"independent_results.json"
    if parser.parse_args().check:
        assert result == json.loads(path.read_text(encoding="utf8"))
    else:
        path.write_text(json.dumps(result, indent=2)+"\n", encoding="utf8")
    print("3232 direct region entropies, unequal speed and thermal holds checked")
