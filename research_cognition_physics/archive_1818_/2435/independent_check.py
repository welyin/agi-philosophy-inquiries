"""Absolute circular spectral weight and finite-band torque bound on a frustrated six-spin specimen."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def local(mat, site, number):
    out = np.ones((1,1))
    for i in range(number):
        out = np.kron(out, mat if i == site else np.eye(2))
    return out


def check_spectrum(h0, moment, probe, h, thermal_energy, width):
    eig, basis = np.linalg.eigh(h0-h*moment)
    weights = np.exp(-(eig-eig.min())/thermal_energy)
    weights /= weights.sum()
    amp = basis.conj().T @ probe @ basis
    energy = eig[:,None] - eig[None,:]
    intensity = abs(amp)**2
    signed = intensity*(weights[None,:]-weights[:,None])
    actual = 2*np.dot(weights, np.diag(basis.conj().T @ moment @ basis).real)
    assert np.isclose(signed.sum(), actual)
    mask = abs(energy-h) <= width
    window = signed[mask].sum()
    # Independent commutator computation in the physical site basis, including the reverse channel.
    c = (h0-h*moment) @ probe - probe @ (h0-h*moment) - h*probe
    torque = c.conj().T@c + c@c.conj().T
    moment2 = np.dot(weights, np.diag(basis.conj().T@torque@basis).real)
    abs_second = np.sum(intensity*(weights[:,None]+weights[None,:])*(energy-h)**2)
    assert np.isclose(moment2,abs_second)
    assert abs(actual-window) <= moment2/width**2 + 2e-12
    return actual,window,moment2


def compute():
    n=6
    sx0=np.array([[0,1],[1,0]])/2
    sy0=np.array([[0,-1j],[1j,0]])/2
    sz0=np.diag([.5,-.5])
    axes=[[local(s,i,n) for i in range(n)] for s in (sx0,sy0,sz0)]
    sx,sy,sz=axes
    moment=sum(sz)
    probe=sum(sx)-1j*sum(sy)
    h0=np.zeros((2**n,2**n),complex)
    bonds=[(i,(i+1)%n,.442 if i%2==0 else .106) for i in range(n)]
    bonds.extend([(0,2,.037),(0,4,-.021)])
    for i,j,strength in bonds:
        h0+=strength*sum(s[i]@s[j] for s in axes)
    thermal_energy=.224*.08617333262
    fields=[2.82,3.13,3.62,4.03,4.20]
    zeeman_per_tesla=2.33*.05788381806
    for b in fields:
        m,line,torque=check_spectrum(h0,moment,probe,b*zeeman_per_tesla,thermal_energy,.001)
        assert abs(m-line)<1e-10 and abs(torque)<1e-17
    anis=h0+.018*sz[1]@sz[3]-.012*sx[0]@sx[4]
    m,line,torque=check_spectrum(anis,moment,probe,.47,thermal_energy,.003)
    assert abs(m-line)>.01 and torque>1e-6
    m_wide,line_wide,t_wide=check_spectrum(anis,moment,probe,.47,thermal_energy,.090)
    wide_bound=t_wide/(n*.090**2)
    assert abs(m_wide-line_wide)/n <= wide_bound and .0052 < wide_bound < .0054
    deficit=.0020109532
    gs=.580
    return {"round":2435,"finite_matrix_test":"six spins; scalar next-neighbor and ferromagnetic bonds allowed",
            "field_values_T":fields,"conditional_ESR_frequency_range_GHz":
            [round(2.33*13.99624555*b,5) for b in (fields[0],fields[-1])],
            "isotropic_exact_line_checks":len(fields),"anisotropic_test_magnet_fraction":round(m/n,7),
            "narrow_window_fraction":round(line/n,7),
            "torque_bound_on_missing_fraction":round(torque/(n*.003**2),7),
            "fraction_of_saturation_tolerance_fixed_endpoint":round(2*deficit/gs,9),
            "fraction_tolerance_independent_endpoint":round(deficit/gs,9)}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    out=Path(__file__).with_name("independent_results.json")
    data=(json.dumps(compute(),ensure_ascii=False,indent=2)+"\n").encode()
    if args.check or out.exists():
        assert out.read_bytes()==data
    else:
        out.write_bytes(data)
    print("2435 independent",hashlib.sha256(data).hexdigest()[:12])
