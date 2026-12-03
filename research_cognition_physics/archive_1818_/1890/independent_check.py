"""Distinguish isospectral matter couplings with the actual received colour held fixed."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def evolution(h, time):
    levels, basis = np.linalg.eigh(h)
    return (basis*np.exp(-1j*time*levels)) @ basis.conj().T


def echo(h0, h1, time):
    return np.trace(evolution(h0, time).conj().T @ evolution(h1, time))/3


def thermal_summary(h0, h1, beta):
    spec = np.hstack([np.linalg.eigvalsh(h0), np.linalg.eigvalsh(h1)])
    weights = np.exp(-beta*spec)
    return np.array([np.sum(weights), np.sum(weights[3:])/np.sum(weights), weights@spec/np.sum(weights)])


def rounded(value):
    if isinstance(value, dict):
        return {key: rounded(item) for key, item in value.items()}
    if isinstance(value, list):
        return [rounded(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return 0.0 if abs(value) < 1e-10 else float(f"{value:.9g}")
    return value


def calculate():
    src = json.loads((HERE.parent/"1882/results.json").read_bytes())
    gap = src["equation_of_state"]["gap"]
    betas = [src["thermal"]["cold_beta"], src["thermal"]["hot_beta"]]
    d = np.diag([-1., 0., 1.])
    fourier = np.exp(2j*np.pi*np.outer(np.arange(3), np.arange(3))/3)/np.sqrt(3)
    rotated = fourier @ d @ fourier.conj().T
    identity = np.eye(3)
    thermo = []
    for q in (0.0, 0.02, 0.04, -0.04):
        a = q*0.75*gap
        h0 = a*d
        align = gap*identity+a*d
        turn = gap*identity+a*rotated
        for beta in betas:
            matched, twisted = [thermal_summary(h0, h, beta) for h in (align, turn)]
            assert np.allclose(matched, twisted)
            assert abs(matched[1]-1/(1+np.exp(beta*gap))) < 1e-12
            thermo.append([q, beta, *twisted])

    a = 0.04*0.75*gap
    h0, h1 = a*d, gap*identity+a*rotated
    diff = h1-h0-gap*identity
    variance = (np.trace(diff@diff)/3).real
    assert abs(variance/a**2 - 4/3) < 1e-12
    windows = []
    for angle in (0.1, np.pi/4, 2*np.pi/3, 2*np.pi):
        time = angle/a
        aligned = echo(h0, gap*identity+h0, time)
        twisted = echo(h0, h1, time)
        assert abs(abs(aligned)-1) < 1e-12
        assert abs(abs(twisted)-((1+2*np.cos(angle))/3)**2) < 1e-12
        row = {"splitting_times_clock": angle, "aligned_visibility": abs(aligned),
               "rotated_visibility": abs(twisted)}
        if 4*angle <= np.pi+1e-12:
            z = (1-abs(twisted)**2)/(angle**2)
            row["variance_in_splitting_units_lower_upper"] = [z, z*np.pi**2/4]
            assert z-1e-12 <= variance/a**2 <= z*np.pi**2/4+1e-12
        windows.append(row)
    assert abs(windows[-2]["rotated_visibility"]) < 1e-12
    assert abs(windows[-1]["rotated_visibility"]-1) < 1e-12

    # Work distribution for noncommuting test pairs, independently from the propagation.
    rng = np.random.default_rng(1890)
    for _ in range(16):
        pair = []
        for _ in range(2):
            m = rng.normal(size=(3, 3))+1j*rng.normal(size=(3, 3))
            pair.append((m+m.conj().T)/2)
        x, y = pair
        eps0, u0 = np.linalg.eigh(x)
        eps1, u1 = np.linalg.eigh(y)
        weights = np.abs(u1.conj().T@u0)**2/3
        work = eps1[:, None]-eps0[None, :]
        work_variance = np.sum(weights*(work-np.sum(weights*work))**2)
        t = np.pi/(np.ptp(eps0)+np.ptp(eps1))
        z = echo(x, y, t)
        assert abs(z-np.sum(weights*np.exp(-1j*t*work))) < 1e-12
        assert 4/np.pi**2*t*t*work_variance-1e-12 <= 1-abs(z)**2 <= t*t*work_variance+1e-12
    return rounded({"equilibrium_rows_strain_beta_partition_high_mean_energy": thermo,
                    "noncommuting_splitting_variance_in_units_a2": variance/a**2,
                    "resolved_windows": windows, "random_nondegenerate_pairs_checked": 16})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    result = calculate()
    body = json.dumps(result, indent=2)+"\n"
    path = HERE/"independent_results.json"
    if parser.parse_args().check:
        assert result == json.loads(path.read_bytes())
    else:
        path.write_text(body, encoding="utf-8")
    print("1890 independent", hashlib.sha256(body.encode()).hexdigest()[:12])
