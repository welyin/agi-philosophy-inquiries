"""Recover a rank-one molecular response from two finite-temperature spectra."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def load(relative):
    return json.loads((HERE / relative).read_bytes())


def spectrum_from_partition(sums, beta):
    s1, s2, s3 = sums
    coeff = [1., -s1, (s1*s1-s2)/2, -(s1**3-3*s1*s2+2*s3)/6]
    roots = np.roots(coeff)
    assert np.max(abs(roots.imag)) < 1e-9 and np.min(roots.real) > 0
    return np.sort(-np.log(roots.real)/beta)


def dwell(h, time):
    energies, vec = np.linalg.eigh(h)
    return (vec*np.exp(-1j*time*energies)) @ vec.conj().T


def composite_order(p, b, phase, duration):
    q = dwell(p, phase)
    v = dwell(p-b, duration)
    w = q @ v @ q.conj().T
    return np.trace((w@v).conj().T @ v @ w)/3


def rounded(a):
    return np.round(np.asarray(a), 8).tolist()


def audit():
    old = load("../2316/inputs.json")
    register = load("../2314/independent_results.json")
    expected = load("../2316/results.json")["composite_order_trace"]
    assert register["same_initial_tag_j_W_R_H"] == [3, 1, 2, 14, 0]
    counts = [old["daughter_stock_levels"][1], 5+8]
    assert counts == [10,13] and old["baseline"] == 14
    x1, x2 = xs = [(r-old["baseline"])*old["count_slope_in_clock_units"] for r in counts]
    g = old["rank_one_frequency_in_clock_units"]
    v = np.ones(3)/math.sqrt(3)
    # Choose independent phase conventions on the three eigenlines of the diagonal term.
    p = np.outer(v,v)
    b = np.diag(old["singlet_shifts"])
    beta = 1.
    powers = []
    scaled_polys = []
    spectra = []
    for x in xs:
        eigen = np.linalg.eigvalsh(g*p+x*b)
        sums = [sum(np.exp(-j*beta*eigen)) for j in (1,2,3)]
        recovered = spectrum_from_partition(sums, beta)
        np.testing.assert_allclose(recovered, eigen, atol=1e-9)
        spectra.append(recovered)
        powers.append(sums)
        scaled_polys.append(np.poly(recovered/x))
    l1, l2 = g/x1, g/x2
    poly1, poly2 = scaled_polys
    qpoly = ((poly2-poly1)/(l1-l2))[1:]
    ppoly = poly1 + l1*np.r_[0, qpoly]
    eigen_b = np.sort(np.real_if_close(np.roots(ppoly)))
    weights = np.polyval(qpoly, eigen_b)/np.polyval(np.polyder(ppoly), eigen_b)
    np.testing.assert_allclose(eigen_b, [0,1,3], atol=3e-8)
    np.testing.assert_allclose(weights, v**2, atol=3e-8)
    determinant = math.prod(weights)*math.prod((i-j)**2 for n,i in enumerate(eigen_b)
                                              for j in eigen_b[n+1:])
    reverse_prediction = composite_order(np.outer(np.sqrt(weights),np.sqrt(weights)),
                                         np.diag(eigen_b), old["rank_one_phase_time"], old["hold_time"])
    np.testing.assert_allclose([reverse_prediction.real, reverse_prediction.imag], expected, atol=2e-8)
    centered = []
    for x, sums, offset in zip(xs, powers, (.2, -.16)):
        shifted_sums = [s*math.exp(-n*beta*offset) for n,s in enumerate(sums, 1)]
        shifted_e = spectrum_from_partition(shifted_sums, beta)
        centered.append(np.poly((shifted_e-shifted_e.mean()+g/3)/x))
    q_center = ((centered[1]-centered[0])/(l1-l2))[1:]
    p_center = centered[0]+l1*np.r_[0,q_center]
    b_center = np.sort(np.real_if_close(np.roots(p_center)))
    w_center = np.polyval(q_center,b_center)/np.polyval(np.polyder(p_center),b_center)
    np.testing.assert_allclose(b_center,eigen_b-eigen_b.mean(),atol=3e-8)
    np.testing.assert_allclose(w_center,weights,atol=3e-8)
    # Exact commuting fit to both nonzero settings at the first temperature.
    p0 = np.diag([1.,0.,0.])
    e = math.exp(-1.)
    m = (powers[1][0]-e)/2
    d = math.sqrt(-3*m*m+math.sqrt(8*m**4+(powers[0][0]-e)/2))
    roots = [1., m+d, m-d]
    assert min(roots)>0
    b0 = np.diag(4*np.log(roots))
    rival = [[sum(np.exp(-j*(p0+x*b0).diagonal())) for j in (1,2,3)] for x in xs]
    np.testing.assert_allclose(np.array(rival)[:,0], np.array(powers)[:,0], atol=1e-12)
    z0 = composite_order(p0, b0, old["rank_one_phase_time"], old["hold_time"])
    assert abs(z0-1) < 1e-12
    # A second commuting affine fit reproduces the whole spectrum at x=-1 and at x=0.
    b_one_window = (np.diag(spectra[0])-g*p0)/x1
    np.testing.assert_allclose(np.diag(g*p0+x1*b_one_window), spectra[0], atol=1e-12)
    return {
        "round": 2317, "daughter_counts": counts, "relative_slopes": xs,
        "dimensionless_beta": beta, "partition_at_beta_2beta_3beta": rounded(powers),
        "recovered_energies_by_window": rounded(spectra),
        "characteristic_coefficients_of_B": rounded(ppoly), "rank_one_minor_coefficients": rounded(qpoly),
        "inferred_B_eigenvalues": rounded(eigen_b), "inferred_weights": rounded(weights),
        "squared_krylov_determinant": round(float(determinant),8),
        "predicted_order_real_imag": rounded([reverse_prediction.real, reverse_prediction.imag]),
        "unknown_offsets_centered_spectrum_and_weights": [rounded(b_center), rounded(w_center)],
        "commuting_single_temperature_B_spectrum_in_v_basis": rounded(b0.diagonal()),
        "rival_partition_at_beta_2beta_3beta": rounded(rival),
        "rival_order_real_imag": rounded([z0.real,z0.imag]),
        "commuting_full_spectra_match_at_r14_and_r10_B_diagonal": rounded(b_one_window.diagonal()),
        "experimental": False,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    raw = (json.dumps(audit(), indent=2, allow_nan=False) + "\n").encode()
    target = HERE / "independent_results.json"
    if cli.parse_args().check:
        if target.read_bytes() != raw:
            raise SystemExit("2317 independent result mismatch")
    else:
        with target.open("xb") as fp:
            fp.write(raw)
    print("2317 independent", hashlib.sha256(raw).hexdigest()[:12])
