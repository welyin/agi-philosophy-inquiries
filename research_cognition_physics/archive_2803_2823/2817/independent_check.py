"""Direct massive-spinor transverse amplitudes and an absorbing heat-bit instrument."""
import argparse
import json
import math
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
I=np.eye(2)
pauli=np.array([[[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]]],complex)


def sl(x):return np.tensordot(x,pauli,axes=(0,0))


def left(direction,energy,momentum):
    E,V=np.linalg.eigh(energy*I-sl(momentum))
    inv=(V*(1/np.sqrt(E)))@V.conj().T
    return direction/np.linalg.norm(inv@direction)


def perp(v):
    w=np.array([-v[1].conjugate(),v[0].conjugate()])
    return w/np.linalg.norm(w)


def current(b,a):
    return np.array([np.vdot(b,a),*[-np.vdot(b,s@a) for s in pauli]])


def mdot(x,y):return x[0]*y[0]-x[1:]@y[1:]


def run():
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    energy=cfg["com_energy"];m1,m2,m3,m4=cfg["nondegenerate_kinematics_check"]
    e1=(energy**2+m1*m1-m2*m2)/(2*energy)
    e3=(energy**2+m3*m3-m4*m4)/(2*energy)
    pi=math.sqrt(e1**2-m1*m1);pf=math.sqrt(e3**2-m3*m3)
    qi=np.array([0.,0,pi])
    a=left(np.array([1.,0]),e1,qi)
    c=left(np.array([0.,1]),energy-e1,-qi)
    heights=[];res=[]
    for low,high in cfg["bins"]:
        for z in np.linspace(low,high,21):
            cos=(pi*pi+pf*pf-(e1-e3)**2-z)/(2*pi*pf)
            assert abs(cos)<1
            final=pf*np.array([math.sqrt(1-cos*cos),0.,cos])
            q=np.r_[e1-e3,qi-final];D=q[0]*I+sl(q[1:])
            b=left(perp(D@a),e3,final);d=left(perp(D@c),energy-e3,-final)
            u,v=current(b,a),current(d,c)
            res.extend([abs(mdot(q,u)),abs(mdot(q,v))]);heights.append(abs(mdot(u,v)))
    assert max(res)<1e-13 and min(heights)>.01
    g=cfg["g"];v=cfg["v"];lum=cfg["exposure_times_flattened_kernel_per_pair"];N=cfg["incident_pairs"]
    nodes,weights=np.polynomial.legendre.leggauss(24)
    h=[]
    for lo,hi in cfg["bins"]:
        z=(hi+lo)/2+(hi-lo)*nodes/2
        h.append(lum*(hi-lo)/2*float(weights@((g*g/(2*(z+(g*v/2)**2)))**2)))
    # States: ready/cold,ready/hot,hit/cold,hit/hot. Hit-1 flips D, hit-2 preserves D.
    transition=np.eye(4)
    for bit in (0,1):
        transition[bit,bit]=1-h[0]-h[1]
        transition[2+bit,bit]=h[1]
        transition[2+1-bit,bit]=h[0]
    total=np.linalg.matrix_power(transition,N)
    old=json.loads((HERE/cfg["old_receiver"]).read_text(encoding="utf8"))
    rows=[]
    for case in old["cases"]:
        p=case["flag"];final=total@np.array([1-p,p,0,0])
        A=sum(final[2:]);Q=final[3];s=(Q/A-p)/(1-2*p)
        assert abs(final.sum()-1)<2e-10 and abs(s-2/3)<1e-11
        rows.append([round(A,9),round(Q,9)])
    return {"massive_spinor_samples":len(heights),"minimum_abs_contracted_currents":round(min(heights),9),
            "transversality_tolerance":1e-13,"probabilities_A_Q_from_finite_state_process":rows,
            "held_out_third_click":round(1-(1-h[2])**N,9)}


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--write",action="store_true")
    check=run();path=HERE/"independent_results.json"
    if ap.parse_args().write:path.write_text(json.dumps(check,indent=2)+"\n",encoding="utf8")
    else:assert check==json.loads(path.read_text(encoding="utf8"))
    print("2817 independent: massive vertices and finite absorbing receiver")
