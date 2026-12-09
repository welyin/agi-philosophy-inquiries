"""A local phase-and-link impulse. Compare real-space energy to resolved chiral modes."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def numbers(x):
    return [round(float(t), 10) for t in x]


def antisymmetric(b):
    return np.array([[0., b], [-b, 0.]])


def weights(m,w,G,B):
    n = m-B@w
    return np.array([x @ np.linalg.solve(G, x)/4 for x in (n+G@w, n-G@w)])


def from_bulk(G,B):
    # Energies in units pi*v/L and the oscillator speed are independent calibrations.
    first, second = np.eye(2)
    empty = np.zeros(2)
    def gap(m,w):
        return 2*sum(weights(m,w,G,B))
    one,two,both = [gap(m,empty) for m in (first,second,first+second)]
    cross = (both-one-two)/2
    inverse = np.array([[one,cross],[cross,two]])
    signed = gap(second,first)-gap(-second,first)
    return np.linalg.inv(inverse), signed/(4*inverse[1,1]), [one,two,both,signed]


def impulse(L,G,B,m,w,v):
    # p is in units 1, link extensions in units of 2*pi. Only the two ends
    # of the changed link receive a shift of mechanical momentum.
    s = np.zeros((L,2))
    p = np.zeros_like(s)
    s[0] = w
    p[0] = m
    covariant = p-(s+np.roll(s,1,axis=0))@B.T/2
    Ginv = np.linalg.inv(G)
    work = math.pi*v*np.sum((covariant@Ginv)*covariant+(s@G)*s)
    freq = 2*math.pi*np.fft.fftfreq(L)
    phat = np.fft.fft(covariant,axis=0,norm="ortho")
    shat = np.exp(-1j*freq[:,None]/2)*np.fft.fft(s,axis=0,norm="ortho")
    def norm(vec):
        return float((vec.conj() @ Ginv @ vec).real)
    zero = math.pi*v*(norm(np.sum(covariant,axis=0))+w@G@w)/L
    resolved = []
    for r in range(1,(L+1)//2):
        k = freq[r]
        amplitudes = (phat[r]+G@shat[r],phat[r]-G@shat[r])
        energies = math.pi*v*np.array([norm(t) for t in amplitudes])
        shape = np.exp(1j*k/2)*m-math.cos(k/2)*(B@w)
        predicted = math.pi*v*np.array([norm(shape+G@w),norm(shape-G@w)])/L
        np.testing.assert_allclose(energies,predicted,atol=1e-12)
        resolved.append(energies)
    np.testing.assert_allclose(sum(sum(x) for x in resolved)+zero,work)
    D = (np.roll(np.eye(L),-1,axis=0)-np.roll(np.eye(L),1,axis=0))/2
    connection = np.kron(D,B)
    np.testing.assert_allclose(connection,connection.T)
    return {"L":L,"first_pair_energy":numbers(resolved[0]),
            "first_mode_opposite_direction_fraction":round(float(resolved[0][1]/sum(resolved[0])),10),
            "injected_energy":round(float(work),10),"zero_mode_energy":round(float(zero),10)}


def run(c):
    G = np.array(c["metric"])
    B = antisymmetric(c["antisymmetric_12"])
    g_rec,b_rec,readings = from_bulk(G,B)
    np.testing.assert_allclose(g_rec,G)
    np.testing.assert_allclose(b_rec,B[0,1])
    m,w = np.array(c["pulse_m"]),np.array(c["pulse_w"])
    left,right = [],[]
    # w G w <= 1 is necessary. The smallest metric eigenvalue bounds the enumeration.
    bound = math.ceil(1/math.sqrt(np.min(np.linalg.eigvalsh(G))))
    for pair in itertools.product(range(-bound,bound+1),repeat=2):
        wind = np.array(pair)
        if not math.isclose(wind@G@wind,1,abs_tol=1e-12):
            continue
        for sign,roots in ((1,left),(-1,right)):
            candidate = (B+sign*G)@wind
            if np.max(np.abs(candidate-np.round(candidate))) < 1e-10:
                roots.append([np.rint(candidate).astype(int).tolist(),list(pair)])
    assert (len(left),len(right)) == (2,0)
    samples = [impulse(L,G,B,m,w,c["velocity"]) for L in c["sites"]]
    detuned = antisymmetric(c["detuned_12"])
    detuned_weights = weights(m,w,G,detuned)
    spin = detuned_weights[0]-detuned_weights[1]
    np.testing.assert_allclose(spin,m@w)
    return {"bulk_calibrations_in_pi_v_over_L":numbers(readings),"deduced_B12":round(b_rec,10),
            "vector_roots_left":left,"vector_roots_right":right,
            "desired_chiral_weights":numbers(weights(m,w,G,B)),
            "mirror_momentum_weights":numbers(weights(-m,w,G,B)),
            "detuned_weights":numbers(detuned_weights),
            "detuned_opposite_direction_fraction_at_long_wavelength":
            round(float(detuned_weights[1]/sum(detuned_weights)),10),
            "samples":samples}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    data = run(json.loads((HERE/"inputs.json").read_bytes()))
    if args.check:
        assert data == json.loads((HERE/"results.json").read_bytes())
        print("3150 finite lattice and chiral impulses OK")
    else:
        print(json.dumps(data,indent=2))
