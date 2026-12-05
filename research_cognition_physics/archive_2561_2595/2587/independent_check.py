"""Flux-reversed Hubbard-ring arrival vs calibrated local singlet returns. hbar=J=1."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


def swap(first, second):
    out = np.zeros((8,8))
    for spins in itertools.product(range(2), repeat=3):
        row = list(spins)
        row[first], row[second] = row[second], row[first]
        out[4*row[0]+2*row[1]+row[2], 4*spins[0]+2*spins[1]+spins[2]] = 1
    return out


def single_mask(spins):
    return sum(1 << (2*j+s) for j,s in enumerate(spins, start=1))


def double_count(mask):
    return sum(((mask >> (2*j)) & 3) == 3 for j in range(4))


def arrival(flux, u, allow_double_out):
    masks = [x for x in range(256) if x.bit_count() == 3 and (u is not None or not double_count(x))]
    idx = {mask:i for i,mask in enumerate(masks)}
    h = np.zeros((len(masks),len(masks)), complex)
    for col, mask in enumerate(masks):
        h[col,col] = (u or 0) * double_count(mask)
        for site, spin, step in itertools.product(range(4), range(2), (-1,1)):
            x, y = 2*site+spin, 2*((site+step)%4)+spin
            if (mask >> x & 1) and not (mask >> y & 1):
                tmp = mask ^ (1 << x)
                hopped = tmp | (1 << y)
                if hopped in idx:
                    parity = ((mask & ((1 << x)-1)).bit_count() + (tmp & ((1 << y)-1)).bit_count()) % 2
                    h[idx[hopped],col] -= (-1)**parity * np.exp(1j*step*flux/4)
    assert np.allclose(h,h.conj().T)
    e, v = np.linalg.eigh(h)
    prop = (v * np.exp(-.5j*np.pi*e)) @ v.conj().T
    ins = [idx[single_mask(s)] for s in itertools.product(range(2), repeat=3)]
    outs = [i for i,mask in enumerate(masks) if not (mask >> 4 & 3)
            and (allow_double_out or not double_count(mask))]
    a = prop[np.ix_(outs,ins)]
    return a.conj().T @ a


def analytic(x):
    return .25 * (math.cos(math.pi*math.cos(x/4))-math.cos(math.pi*math.sin(x/4)))**2


def run():
    eye = np.eye(8)
    k, l = swap(0,1), swap(1,2)
    p12, p23 = (eye-k)/2, (eye-l)/2
    c = k @ l
    chi = (c-c.T)/(1j*math.sqrt(3))
    plus, minus = (eye-1j*k)/math.sqrt(2), (eye+1j*k)/math.sqrt(2)
    p = plus.conj().T @ p23 @ plus
    assert np.allclose(p-minus.conj().T @ p23 @ minus, math.sqrt(3)*chi/2)
    modes = [(c*0 + eye + c*np.exp(-1j*j*2*np.pi/3) + c.T*np.exp(1j*j*2*np.pi/3))/3
             for j in (0,1,-1)]
    phi = math.pi/2
    q = [analytic(phi+j*2*math.pi/3) for j in (0,1,-1)]
    assert np.allclose(sum(modes), eye)
    assert np.allclose(arrival(phi,None,False), sum(x*a for x,a in zip(q,modes)))
    assert np.allclose(arrival(phi,None,False)-arrival(-phi,None,False), (q[1]-q[2])*chi)
    for h in (0, .36, .8, 1.):
        m = eye - p + math.sqrt(1-h)*p
        old = modes[1]/2
        post = h*p @ old @ p + m @ old @ m
        assert np.allclose(np.trace(chi@post), .75+.25*math.sqrt(1-h))

    basis = (chi, p12-p23)
    norms = [np.trace(v@v).real for v in basis]
    rows = []
    for u in (4.0, 8.0):
        for raw in (False, True):
            d = arrival(phi,u,raw) - arrival(-phi,u,raw)
            coeff = [np.trace(v@d).real / n for v,n in zip(basis,norms)]
            assert np.linalg.norm(d - sum(a*v for a,v in zip(coeff,basis))) < 1e-12
            rows.append({"U_over_J": u, "empty_opposite_includes_other_double": raw,
                         "coefficient_chi": round(coeff[0],12),
                         "coefficient_singlet12_minus23": round(coeff[1],12)})
    return {
        "round":2587, "status":"conditional four-site model calculations, not measured",
        "flux_rad":round(phi,12), "Jt_over_hbar":round(np.pi/2,12),
        "infinite_U_q_for_cycle_eigenphase_0_plus_minus": [round(x,12) for x in q],
        "infinite_U_heat_rate_difference_to_flux_contrast_for_response_span_one":
            round(2*(q[1]-q[2])/math.sqrt(3),12),
        "chiral_plus_thermal_singlet_odd_rates_in_analyzers_plus_minus":
            [round(np.trace(modes[1]@v).real/2,12) for v in (p,minus.conj().T@p23@minus)],
        "chirality_after_first_record_inverted_analysis_and_ignored_flag_at_h_point36":.95,
        "finite_U":rows,
    }


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    data=(json.dumps(run(), indent=2)+"\n").encode()
    out=Path(__file__).with_name("independent_results.json")
    if parser.parse_args().check:
        if out.read_bytes()!=data:
            raise SystemExit("independent 2587 mismatch")
    else:
        out.write_bytes(data)
    print("2587 independent",hashlib.sha256(data).hexdigest()[:12])
