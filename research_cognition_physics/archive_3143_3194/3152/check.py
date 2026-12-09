"""Recover the compact-ring update from calibration; check its chiral spectra."""
import argparse
from fractions import Fraction
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def raw_matrices(c, t):
    e0 = np.eye(4) - np.diag(np.ones(3), 1)
    base = (e0 + e0.T) / 2
    right = np.array([float(Fraction(x)) for x in c["right_fifth_G_minus_B"]])
    left = np.array([0., 0., t, 0.])
    vector = (left+right)/2
    gg = c["fifth_schur_complement"] + vector @ np.linalg.solve(base, vector)
    e = np.block([[e0, right[:,None]], [left[None,:], np.array([[gg]])]])
    return (e+e.T)/2, (e-e.T)/2


def norm(a, inverse):
    return float((a.conj() @ inverse @ a).real)


def calibrate(g, b):
    """Independent ordinary momentum and signed winding-sector energies."""
    basis = np.eye(5)
    inv = np.linalg.inv(g)
    def e(m, w):
        return norm(m-b@w, inv) + w@g@w
    empty = np.zeros(5)
    q = np.array([e(v,empty) for v in basis])
    recovered = np.diag(q)
    for i,j in itertools.combinations(range(5),2):
        recovered[i,j] = recovered[j,i] = (e(basis[i]+basis[j],empty)-q[i]-q[j])/2
    differences = np.array([[e(u,v)-e(-u,v) for v in basis] for u in basis])
    metric = np.linalg.inv(recovered)
    antisym = -metric @ differences/4
    np.testing.assert_allclose(metric,g,atol=1e-12)
    np.testing.assert_allclose(antisym,b,atol=1e-12)
    return metric, antisym, recovered, differences


def chiral(m, w, g, b):
    inv = np.linalg.inv(g)
    n = m-b@w
    return [norm(n+sign*g@w,inv)/4 for sign in (1,-1)]


def number(x):
    return round(float(x), 10)


def pulse(g,b,m,w,length,velocity):
    """Traveling-wave energy and total energy from a real space local kick."""
    inv = np.linalg.inv(g)
    momenta = np.zeros((length,5))
    strain = np.zeros_like(momenta)
    momenta[0], strain[0] = m, w
    mechanical = momenta - (strain+np.roll(strain,1,axis=0)) @ b.T/2
    work = math.pi*velocity*(np.sum((mechanical@inv)*mechanical)+np.sum((strain@g)*strain))
    p = np.fft.fft(mechanical, axis=0, norm="ortho")
    modes = np.fft.fft(strain, axis=0, norm="ortho")
    accounted = math.pi*velocity*(norm(p[0],inv)+norm(modes[0],g))
    first = None
    for r in range(1,(length+1)//2):
        k = 2*math.pi*r/length
        staggered = np.exp(-.5j*k)*g@modes[r]
        energies = [math.pi*velocity*norm(p[r]+sign*staggered, inv) for sign in (1,-1)]
        accounted += sum(energies)
        if r == 1:
            first = energies
    assert abs(accounted-work) < 1e-10
    return {"size":length,"first_pair_plus_fraction":number(first[0]/sum(first)),
            "injected_work":number(work)}


def calc(c):
    t = c["left_fifth_coupling"][2]
    original_g, original_b = raw_matrices(c,t)
    g,b,measured_inv,measured_signed = calibrate(original_g,original_b)
    shell = []
    # Base A4 simple-root identity implies all candidates have |w_i|<=1.
    for part in itertools.product((-1,0,1),repeat=4):
        w = np.array([*part,0])
        if abs(w@g@w-1)<1e-10:
            shell.append(w)
    def isintegral(u):
        return np.max(np.abs(np.rint(u)-u))<1e-9
    left = [w[:4].tolist() for w in shell if isintegral((g+b)@w)]
    right = [w[:4].tolist() for w in shell if isintegral((b-g)@w)]
    g0,b0 = raw_matrices(c,0)
    assert len(shell) == sum(isintegral((g0+b0)@w) for w in shell) == 20
    assert len(left)==8 and not right
    out = {"G55": number(g[-1,-1]), "G_inverse_from_momentum":np.round(measured_inv,9).tolist(),
           "signed_cross_calibrations_in_pi_v_over_L":np.round(measured_signed,9).tolist(),
           "left_roots_base_coefficients": left, "right_roots": right, "removed_left_count":12,
           "pulse_results":{}}
    twist = c["fifth_momentum_flux"]
    for name, (start,end) in c["pulse_root_intervals_one_based"].items():
        w = np.zeros(5)
        w[start-1:end]=1
        ideal = (b-g if name=="near_right" else b+g)@w
        m = np.rint(ideal)
        m[-1] = 0
        hs = chiral(m,w,g,b)
        out["pulse_results"][name] = {
            "m":m.astype(int).tolist(), "w":w.astype(int).tolist(), "weights":[number(x) for x in hs],
            "finite_pulse":[pulse(g,b,m,w,L,c["velocity"]) for L in c["ring_sizes"]]}
        if name=="broken":
            high = m.copy()
            high[-1] += 1
            np.testing.assert_allclose(chiral(high,w,g,b),hs)
            a = np.eye(5)[-1]*twist
            diff = 2*(sum(chiral(high-a,w,g,b)) - sum(chiral(m-a,w,g,b)))
            assert abs(diff + .125)<1e-10
            out["fifth_flux_split_in_pi_v_over_L"] = number(diff)
            out["broken_minus_allowed_gap_in_2pi_v_over_L"] = number(sum(hs)-1)
    assert np.allclose(out["pulse_results"]["broken"]["weights"], [33/32,1/32])
    assert np.allclose(out["pulse_results"]["near_right"]["weights"], [1/392,1+1/392])
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    out = HERE/"results.json"
    result = calc(json.loads((HERE/"inputs.json").read_text(encoding="utf-8")))
    if args.check:
        if result != json.loads(out.read_text(encoding="utf-8")):
            raise SystemExit("3152 results differ")
        print("3152 OK")
    else:
        out.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
