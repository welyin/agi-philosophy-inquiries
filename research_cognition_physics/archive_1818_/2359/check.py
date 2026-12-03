"""Finite open history clock, exact rational Bessel enclosures, and decoded propagation."""
import argparse
import hashlib
import json
from fractions import Fraction as F
from math import factorial
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE/path).read_text(encoding="utf-8"))


def sig(x):
    return float(f"{float(x):.12g}")


def exp_hermitian(h,t):
    e,Q=np.linalg.eigh(h)
    return (Q*np.exp(-1j*t*e))@Q.conj().T


def bessel_interval(m,s,terms=80):
    term=F(s**m,factorial(m))
    partial=term
    for j in range(1,terms+1):
        term *= F(-s*s,j*(m+j))
        partial += term
    next_term = term*F(-s*s,(terms+1)*(m+terms+1))
    assert s*s < (terms+1)*(m+terms+1)
    return sorted((partial,partial+next_term))


def square_interval(lo,hi):
    return (0 if lo<=0<=hi else min(lo*lo,hi*hi),max(lo*lo,hi*hi))


def finite_path(s,N):
    q=np.pi*np.arange(1,N+1)/(N+1)
    values=2*np.cos(q)
    mu=2*np.sin(q)**2/(N+1)
    sinc=np.sin(np.outer(np.arange(1,N+1),q))
    amp=(2/(N+1))*sinc@(np.sin(q)*np.exp(-1j*s*values))
    assert abs(mu@values)<1e-13 and abs(mu@(values**2)-1)<1e-13
    return amp


def solve():
    model=read("inputs.json")
    times=read(model["old_pulses"])["pulse_times_Jt_over_hbar"]
    p=320/441
    theta=(2/3)*np.arcsin(np.sqrt((2/3)/(4*p*(1-p))))
    assert abs(theta-times[1])<1e-9
    D=np.diag(np.sqrt([16/3,5/3]),1)
    D=D+D.T
    Z=np.diag([-2.,-1.,1.])
    eye=np.eye(3)
    R=eye-2*(D@D)/7
    roots=(-2,-1,1)
    W=np.zeros((3,3),dtype=complex)
    for lam in roots:
        projector=eye.copy()
        for other in roots:
            if other!=lam:
                projector=projector@(Z-other*eye)/(lam-other)
        W += np.exp(-1j*theta*lam)*projector
    assert np.allclose(R,exp_hermitian(D,np.pi/np.sqrt(7)))
    assert np.allclose(W,exp_hermitian(Z,theta))
    final=R@W@R
    assert np.allclose(abs(final[:,0])**2,[1/3,0,2/3])
    # A separate finite matrix run, in the physical (undecoded) multiplicity basis.
    n=12
    links=[R,W,R]+[eye]*(n-4)
    H=np.zeros((3*n,3*n),complex)
    hist=[eye]
    for j,U in enumerate(links):
        H[3*j+3:3*j+6,3*j:3*j+3]=U
        H[3*j:3*j+3,3*j+3:3*j+6]=U.conj().T
        hist.append(U@hist[-1])
    pulse=exp_hermitian(H,2.6)
    amps=finite_path(2.6,n)
    for j,amp in enumerate(amps):
        assert np.linalg.norm(pulse[3*j:3*j+3,:3]-amp*hist[j])<2e-13
    rows=[]
    total=model["finite_total_sites"]
    first_photon=model["clock_sites_before_photon"]
    for s in model["sample_g_times"]:
        occupied_lo=F(0)
        occupied_hi=F(0)
        for j in range(first_photon):
            lo,hi=bessel_interval(j+1,s)
            lo,hi=square_interval(lo,hi)
            mass=F((j+1)**2,s**2)
            occupied_lo+=mass*lo
            occupied_hi+=mass*hi
        finite=finite_path(s,total)
        accepted=np.sum(abs(finite[first_photon:])**2)
        # Norm distance of the states <= 2*tail. Probability distance <= norm distance.
        x=2*s
        tail=2*F(x**total,factorial(total))/(1-F(x,total+1))
        assert 1-occupied_hi-tail <= F(99,100) or s==10
        if s==10:
            assert 1-occupied_hi-tail > F(9953,10000)
        assert abs(accepted-float(1-occupied_hi))<3e-13
        rows.append({"gt":s,"half_line_success":sig(1-occupied_hi),
                     "rational_interval_width":sig(occupied_hi-occupied_lo),
                     "finite_96_success":sig(accepted),"finite_truncation_norm_bound":sig(tail)})
    return {"four_clock_positions_then_single_emission_link":True,
            "physical_gate_polynomial_highest_degree_in_leaf_swaps":2,
            "exit_sector_weights_from_scaled_history":[sig(x) for x in abs(final[:,0])**2],
            "centre_and_rms_in_hbar_g_after_subtracting_packet_centre":[0,1],
            "half_bandwidth_in_hbar_g":2,"cutoff_snapshots":rows,
            "material_hopping_comparison_tolerance":2e-13}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    raw=(json.dumps(solve(),indent=2)+"\n").encode()
    output=HERE/"results.json"
    if args.check:
        if output.read_bytes()!=raw:
            raise SystemExit("2359 mismatch")
    else:
        with output.open("xb") as stream:
            stream.write(raw)
    print("2359",hashlib.sha256(raw).hexdigest()[:12])
