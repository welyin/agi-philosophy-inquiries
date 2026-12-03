"""Fermion beam splitter on actual target spinors followed by two recoiling receivers."""
import argparse
import hashlib
import importlib.util
from itertools import combinations
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def spin_columns(m, e, theta):
    # The independently replayable 2542 spinor calculation fixes canonical spin and normalization.
    path = HERE.parent/"2542"/"independent_check.py"
    spec = importlib.util.spec_from_file_location("round2542_spinor", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.spin_columns(m,e,theta)


def splitter():
    single=np.kron(np.array([[1,1],[1,-1]])/np.sqrt(2),np.eye(2))
    outcomes=list(combinations(range(4),2))
    inputs=[(i,j) for i in (0,1) for j in (2,3)]
    orbit=np.array([[np.linalg.det(single[np.ix_(o,i)]) for i in inputs] for o in outcomes])
    assert np.allclose(orbit.conj().T@orbit,np.eye(4))
    return orbit, np.array([i//2==j//2 for i,j in outcomes])


def receivers(m,M,E,ep,ns):
    p_e = np.array([-ep,0.,E])
    ee = m+E-ep
    flux = 2*(np.diag([ep,0.,-E]))
    heat = 0.
    for n in ns:
        total=M+n*ee
        momentum=n*p_e
        flux=flux+np.outer(momentum,momentum)/total
        heat+=np.sqrt(total**2-momentum@momentum)-(M+n*m)
    return np.array([flux[2,2]-flux[0,0],2*flux[0,2]]),heat


def num(v):
    return 0.0 if abs(v)<1e-11 else round(float(np.real(v)),10)


def report():
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    m,M,E=cfg["mass"],cfg["catcher_mass"],cfg["beam_energy"]
    assert cfg["angle_deg"]==90
    ep=E/(1+E/m)
    _,d,_=spin_columns(m,E,np.pi/2)
    u,collect=splitter()
    ss,hs=receivers(m,M,E,ep,[1,1])
    bb,hb=receivers(m,M,E,ep,[2,0])
    assert np.allclose(receivers(m,M,E,ep,[0,2])[0],bb)
    coeff=2*M/((M+m+E-ep)*(M+2*(m+E-ep)))
    q=np.array([-ep,0.,E])
    assert np.allclose(bb-ss,coeff*np.array([q[2]**2-q[0]**2,2*q[0]*q[2]]))
    rows=[]
    rates=[]
    for gr in cfg["right_amplitudes"]:
        joint=d@np.array([cfg["left_amplitude"],gr])
        f=float(np.vdot(joint,joint).real)
        pair=joint.reshape(2,2)
        rho=pair@pair.conj().T/f
        eig=np.linalg.eigvalsh(rho)
        entropy=-sum(v*np.log(v) for v in eig if v>1e-14)
        double_density=u@np.kron(rho,rho)@u.conj().T
        prob=np.diag(double_density).real
        b=sum(prob[collect])
        assert np.isclose(b,np.linalg.det(rho)) and np.isclose(b,(1-np.trace(rho@rho))/2)
        conditional_wave=(1-b)*ss+b*bb
        conditional_heat=(1-b)*hs+b*hb
        geometry_inference=np.dot(conditional_wave-ss,bb-ss)/np.dot(bb-ss,bb-ss)
        pair_rate=(cfg["common_single_event_window_factor"]*f)**2
        rates.append(pair_rate*b)
        assert np.isclose(geometry_inference,b)
        assert np.isclose((conditional_heat-hs)/(hb-hs),b)
        rows.append({"gR":num(gr),"dimensionless_hard_yield":num(f),
                     "spin_eigenvalues":[num(t) for t in eig],"spin_entropy_nats":num(entropy),
                     "both_at_same_receiver_given_two_hits":num(b),
                     "two_hard_hits_per_raw_pair":num(pair_rate),"both_at_same_receiver_per_raw_pair":num(pair_rate*b),
                     "conditional_plus_cross":[num(t) for t in conditional_wave],"conditional_internal_gain":num(conditional_heat)})
    assert np.isclose(rates[0],rates[1])
    sing=np.array([0.,1.,-1.,0.])/np.sqrt(2)
    trip=np.array([0.,1.,1.,0.])/np.sqrt(2)
    correlated=[]
    for psi in (sing,trip):
        assert np.allclose(psi.reshape(2,2)@psi.reshape(2,2).T,np.eye(2)/2)
        correlated.append(num(np.linalg.norm((u@psi)[collect])**2))
    assert np.allclose(correlated,[1,0])
    return {"split_heat":num(hs),"same_catcher_heat":num(hb),"split_plus_cross":[num(v) for v in ss],
            "same_catcher_plus_cross":[num(v) for v in bb],"rows":rows,"equal_marginal_correlated_singlet_triplet_bunch":correlated}


if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("--check",action="store_true")
    data=(json.dumps(report(),indent=2)+"\n").encode()
    path=HERE/"results.json"
    if arg.parse_args().check:
        assert path.read_bytes()==data
        print("2545 main",hashlib.sha256(data).hexdigest()[:12])
    else:
        path.write_bytes(data)
