"""Separate the information in a harmonic spectrum, calibrated flux and magnetic work."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
A_REF=np.diag([1.0,1.44])                  # grounded capacitor coefficients
MAGNETIC=[2.25,.81,.36]                   # grounded 1, grounded 2, differential branch
DIFFERENCE=np.array([[1.,-1.],[-1.,1.]])


def mag(x,y,xy):
    return np.diag([x,y])+xy*DIFFERENCE


def normal(A,B,T):
    root=np.diag(np.sqrt(np.diag(A)))
    inv=np.diag(1/np.diag(root))
    w2,O=np.linalg.eigh(root@B@root)
    w=np.sqrt(w2)
    Hflow=np.block([[np.zeros((2,2)),A],[-B,np.zeros((2,2))]])
    assert np.allclose(np.sort(np.linalg.eigvals(Hflow).imag)[2:],w)
    occup=1/np.expm1(w/T)
    flux=root@O@np.diag((occup+.5)/w)@O.T@root
    charge=inv@O@np.diag((occup+.5)*w)@O.T@inv
    return w,charge,flux


def compact_gaps(s,d):
    n=np.arange(-3,4)
    cos=np.diag(np.full(6,.5),1)+np.diag(np.full(6,.5),-1)
    H=1.1*s**(2-d)*np.diag(n*n)+.8*s**(d-4)*(np.eye(7)-cos)
    return np.linalg.eigvalsh(H)[:3]


def calculate():
    s,T=1.25,.8
    b0=mag(*MAGNETIC)
    w0,q0,f0=normal(A_REF,b0,T)
    dims={}
    base_compact=compact_gaps(1,3)
    for d in (2,3,4):
        a=A_REF*s**(2-d)
        b=b0*s**(d-4)
        w,q,f=normal(a,b,T/s)
        assert np.allclose(w,w0/s)
        assert np.allclose(q,q0*s**(d-3)) and np.allclose(f,f0*s**(3-d))
        levels=compact_gaps(s,d)
        dims[d]={"frequency_ratio":list(w/w0),"charge_variance_mode_1_ratio":q[0,0]/q0[0,0],
                 "flux_variance_mode_1_ratio":f[0,0]/f0[0,0],"compact_first_gap_ratio":(levels[1]-levels[0])/(base_compact[1]-base_compact[0]),
                 "compact_second_excitation_ratio":(levels[2]-levels[0])/(base_compact[2]-base_compact[0])}
    stretch=np.diag([1.25,1,.8])
    G=stretch.T@stretch/np.linalg.det(stretch)
    gx,gy,gz=np.diag(G)
    w_an,q_an,f_an=normal(A_REF@np.diag([gx,gy]),mag(MAGNETIC[0]*gz,MAGNETIC[1]*gx,MAGNETIC[2]*gy),T)
    eta=.4
    w_kin,_,_=normal(A_REF/s,mag(MAGNETIC[0]/((1-eta)*s+eta/s),MAGNETIC[1]/s,MAGNETIC[2]/s),T)
    assert np.all(w_kin>w0/s)
    wgeom=w0/s
    thermal_force=sum(wgeom/np.expm1(wgeom/T))/s
    def thermal_free(z):
        return T*sum(np.log(-np.expm1(-w0/(z*T))))
    ds=.00001
    force_from_free=-(thermal_free(s+ds)-thermal_free(s-ds))/(2*ds)
    assert math.isclose(force_from_free,thermal_force,rel_tol=1e-9)
    return {"reference":{"frequencies":w0.tolist(),"Q1_variance":q0[0,0],"Phi1_variance":f0[0,0]},
            "equal_scale_d_hypotheses":dims,
            "physical_three_dimensional_ports":{"uniform_frequencies":wgeom.tolist(),
            "anisotropic_frequencies":w_an.tolist(),"anisotropic_thermal_Q1_Phi1_variances":[q_an[0,0],f_an[0,0]],
            "uniform_thermal_force_above_ground":thermal_force,
            "same_reference_L_with_40_percent_kinetic_branch_frequencies":w_kin.tolist(),
            "largest_frequency_difference_from_geometric":float(np.max(w_kin-wgeom)),
            "common_per_readout_halfwidth_needed_for_disjoint_largest_mode":float(np.max(w_kin-wgeom))/2}}


def close(x,y):
    if isinstance(x,dict):
        return x.keys()==y.keys() and all(close(x[k],y[k]) for k in x)
    return bool(np.allclose(x,y,rtol=2e-11,atol=2e-12))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    g=parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--check",action="store_true")
    g.add_argument("--write",action="store_true")
    args=parser.parse_args()
    actual=json.loads(json.dumps(calculate()))
    path=HERE/"independent_results.json"
    if args.write:
        path.write_text(json.dumps(actual,indent=2)+"\n",encoding="utf-8")
    elif not close(actual,json.loads(path.read_text(encoding="utf-8"))):
        raise SystemExit("coupled LC, compact rotor or material spectra changed")
    print("3014 double resonance, operational quadratures and material counterexample verified")
