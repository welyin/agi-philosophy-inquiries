"""Two reserved addresses in the four-rail finite ancestor, all-start outcomes."""
import argparse
from fractions import Fraction as F
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
COUNTS=((604,302,151),(1024,32,1),(1024,32,1),(604,302,151))
FINAL=(0,2,2,0)


def perm(n,r):
    return math.perm(n,r) if 0<=r<=n else 0


def no_active(remaining):
    m=sum(remaining[0])
    result=F(0)
    for r in range(min(a[1] for a in remaining)+1):
        for s in range(min(a[f] for a,f in zip(remaining,FINAL))+1):
            term=F((-1)**(r+s),math.factorial(r)*math.factorial(s)*perm(m,r+s)**3)
            for a,f in zip(remaining,FINAL):
                term*=perm(a[1],r)*perm(a[f],s)
            result+=term
    return result


def prefix(mixed):
    m=sum(COUNTS[0])
    probability=F(1)
    rest=[list(a) for a in COUNTS]
    for row,f in zip(rest,FINAL):
        if mixed:
            probability*=F(2*row[1]*row[f],m*(m-1))
            row[1]-=1
            row[f]-=1
        else:
            probability*=F(row[1]*(row[1]-1),m*(m-1))
            row[1]-=2
    outside=no_active(rest)
    return probability,outside


def pulse(phase=0):
    u=np.eye(16,dtype=complex)
    u[0,0]=u[-1,-1]=1/math.sqrt(2)
    u[-1,0]=-1j*np.exp(1j*phase)/math.sqrt(2)
    u[0,-1]=-1j*np.exp(-1j*phase)/math.sqrt(2)
    return u


def calculate():
    swap_phase=.64
    active=np.array([16*k+(15-k) for k in range(16)])
    joint=np.kron(pulse(swap_phase),pulse(swap_phase))
    pair=joint[active,0]
    plus=np.zeros(16); plus[[0,15]]=1/math.sqrt(2)
    minus=plus.copy(); minus[15]*=-1
    rho=np.outer(pair,pair.conj())
    np.testing.assert_allclose(rho,.5*np.outer(plus,plus),atol=1e-12)
    # Conditional on mixed unordered leftovers, each of sixteen input orientations is uniform.
    middle=joint[np.ix_(active,active)]
    raw=middle@middle.conj().T/16
    p=float(np.trace(raw).real)
    assert abs(p-15/16)<1e-12
    target=(np.eye(16)-np.outer(plus,plus))/15
    np.testing.assert_allclose(raw/p,target,atol=1e-12)
    assert abs(np.linalg.norm(middle[:,[0,15]]@np.array([1,1])/math.sqrt(2)))<1e-12
    assert abs(np.linalg.norm(middle[:,[0,15]]@np.array([1,-1])/math.sqrt(2))-1)<1e-12
    # Finite fully separable preparation in local logical dual rails, with the opposite GHZ sign.
    separable=np.zeros((16,16),dtype=complex)
    for powers in itertools.product(range(3),repeat=3):
        phases=[2*math.pi*k/3 for k in powers]
        phases.append(math.pi-sum(phases))
        v=np.array([1.],dtype=complex)
        for phase in phases:
            v=np.kron(v,np.array([1,np.exp(1j*phase)])/math.sqrt(2))
        separable+=(8/15/27)*np.outer(v,v.conj())
    separable[np.arange(1,15),np.arange(1,15)]+=1/30
    np.testing.assert_allclose(separable,target,atol=1e-12)
    honest,out_i=prefix(False)
    mixed,out_m=prefix(True)
    good=honest*out_i/2
    gamma=.99999210
    for real in (0.,.001,.003):
        # Propagate two identical independent active-block channels in the logical subspace.
        local=np.array([[(1+real)/2,-.5j*gamma],[.5j*gamma,(1-real)/2]],dtype=complex)
        assert min(np.linalg.eigvalsh(local))>=0
        selected=np.kron(local,local)[np.ix_([1,2],[1,2])]
        rate=float(np.trace(selected).real)
        fidelity=float(selected.sum().real/(2*rate))
        assert rate>=gamma**2/2 and fidelity>=(1+gamma**2)/2-1e-14
    for drift in (0.,.16,.52,1.2):
        keep=np.kron(pulse(swap_phase),pulse(swap_phase+drift))[active,0]
        assert abs(np.linalg.norm(keep)**2-.5)<1e-12
        assert abs(2*abs(np.vdot(plus,keep))**2-(1+math.cos(drift))/2)<1e-12
    return {
        "round":2525, "M":1057, "reserved_addresses":2,
        "two_i_opportunity_all_other_dark":float(honest*out_i),
        "two_i_success_per_full_ancestor":float(good),
        "average_full_ancestors_per_success_if_independent":float(1/good),
        "two_i_outside_dark_given_leftovers":float(out_i),
        "mixed_unordered_leftovers_and_dark_elsewhere":float(mixed*out_m),
        "mixed_local_total_filter_fraction":round(p,13),
        "mixed_conditional_GHZ_minus_fidelity":round(float(minus@target@minus),13),
        "mixed_all_start_if_aligned_incoming_words_marked_before_pulse":float(mixed*out_m/16),
        "pre_read_uniform_purification_Bell_full_label":1/16,
        "pre_read_uniform_purification_Bell_binary_alignment_only":25/32,
        "same_independent_flying_controllers_conditional_fidelity_lower":round((1+gamma**2)/2,12),
        "same_independent_flying_controllers_two_i_all_start_success_lower":float(honest*out_i)*gamma**2/2,
    }


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    opts=parser.parse_args()
    result=calculate()
    data=(json.dumps(result,indent=2,sort_keys=True)+"\n").encode()
    dest=HERE/"independent_results.json"
    if opts.check:
        if json.loads(data)!=json.loads(dest.read_bytes()):
            raise SystemExit("2525 independent results changed")
    else:
        dest.write_bytes(data)
    print("2525 independent",hashlib.sha256(data).hexdigest()[:12])
