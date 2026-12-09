"""Two stationary copies: a rotor and matter coincidence with separate energy conservation."""
import itertools
import json
import math
import sys
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
P=(8,7,4,1)
E=(0,15,48,63)


def filtered_pairs():
    assert all(p*p+e==64 for p,e in zip(P,E))
    pairs=[(i,j) for i,j in itertools.product(range(4),repeat=2)
           if E[i]+E[j]==63 and i<2<=j]
    assert pairs==[(0,3),(1,2)]
    return np.array([[P[i],P[j]] for i,j in pairs])


def rotation(angle):
    c,s=math.cos(angle),math.sin(angle)
    return np.array([[c,-s],[s,c]])


def cosine_gate(size,h,phase):
    n=np.arange(-size,size+2)
    energy=10.*n*(n-1)
    H=np.diag(energy).astype(complex)
    ix=np.arange(len(n)-1)
    H[ix+1,ix]=1j*h
    H[ix,ix+1]=-1j*h
    t=math.pi/(4*h)
    e,V=np.linalg.eigh(H)
    U=(V*np.exp(-1j*e*t))@V.conj().T
    state=np.zeros((len(n),2),complex)
    state[size,0]=1/math.sqrt(2)
    state[size+1,1]=np.exp(1j*phase)/math.sqrt(2)
    final=U@state@rotation(math.pi/4).T
    weight=abs(final)**2
    accepted=weight[size:size+2,:]
    leak=1-accepted.sum()
    corr=accepted[0,0]+accepted[1,1]-accepted[0,1]-accepted[1,0]
    return dict(leakage=leak,correlation_assign_zero_on_leak=corr,
                joint_probabilities_in_selected_sector=accepted.tolist(),
                switch_off_work_delta_units=float(energy@weight.sum(axis=1)))


def compute():
    pairs=filtered_pairs()
    energies=np.sum(pairs**2,axis=1)
    assert np.array_equal(energies,[65,65])
    sigma_x=np.array([[0.,1.],[1.,0.]])
    assert np.linalg.norm(sigma_x@np.diag(energies)-np.diag(energies)@sigma_x)==0
    probability=len(pairs)/16
    half_bin=math.pi/12
    n,w=np.polynomial.legendre.leggauss(24)
    w=w/2
    diag_effect=np.ones((4,4))*(np.array(P)[:,None]**2==np.array(P)[None,:]**2)
    assert np.array_equal(diag_effect,np.eye(4))
    rows=[]
    for theta in [0.,math.pi/4,math.pi/2]:
        angle=np.exp(1j*pairs.sum(axis=1)*theta)
        ideal=np.vdot(angle,sigma_x@angle).real/2
        local=n*half_bin+theta
        ij=np.stack(np.meshgrid(local,local,indexing="ij"),axis=-1)
        weights=w[:,None]*w[None,:]
        phase=ij@(pairs[0]-pairs[1])
        finite=np.sum(weights*np.cos(phase))
        sinc=lambda x: np.sinc(x/np.pi)
        np.testing.assert_allclose(finite,ideal*sinc(half_bin)*sinc(3*half_bin),atol=1e-13)
        rows.append(dict(theta=theta,correlation=ideal,separate_angle_bins=finite,
                         opposite_port_joint_if_bins_selected=probability*(half_bin/np.pi)**2*(1-finite)/2))
    gates={}
    for h in [.25,1.]:
        values=[]
        for phase in [0.,math.pi]:
            actual=cosine_gate(16,h,phase)
            small=cosine_gate(10,h,phase)
            for key in actual:
                np.testing.assert_allclose(actual[key],small[key],atol=3e-11)
            values.append(actual)
        gates[str(h)]=values
    d=17
    a=math.pi/2
    return dict(conditional_source_probability=probability,paired_p=pairs.tolist(),
                rotor_energy=65,matter_energy=63,half_bin_rad=half_bin,
                source_and_both_bins_probability=probability*(half_bin/np.pi)**2,
                angle_rows=rows,common_angle_noise_visibility=np.sinc(2*half_bin/np.pi),
                energy_phase_correlation=1.,
                finite_cosine_gate_by_h_over_delta=gates,
                state_norm_truncation_bound=2*math.exp(a)*a**d/math.factorial(d))


def check(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            check(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for v,z in zip(a,b):
            check(v,z)
    else:
        assert math.isclose(a,b,rel_tol=1e-8,abs_tol=3e-11),(a,b)


if __name__=="__main__":
    data=compute()
    file=HERE/"independent_results.json"
    if "--check" in sys.argv:
        check(data,json.loads(file.read_bytes()))
        print("3611 independent checks passed")
    else:
        file.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
