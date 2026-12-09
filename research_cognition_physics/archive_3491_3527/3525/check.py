"""Angular-momentum conserving susceptibility of a self-gravitating affine body."""
import argparse
import json
import math
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
CFG=json.loads((ROOT/"inputs.json").read_bytes())
z,w=np.polynomial.legendre.leggauss(CFG["quadrature_order"])
z=(z+1)/2
w=w/2


def scalar(values,exponents):
    values=np.array(values)
    exponents=np.array(exponents)
    return values.sum(),values@exponents,(exponents.T*values)@exponents


def geometry(point,bulk):
    b,d=point
    a2,c2=math.exp(2*(b+d)),math.exp(2*(b-2*d))
    ex=[[2,2],[2,-4]]
    S=scalar([2*a2/5,c2/5],ex)
    Q=scalar([-a2/5,c2/5],ex)
    I=scalar([2*a2/5,0.],ex)
    x=a2*(1-z*z)+c2*z*z
    xd=2*a2*(1-z*z)-4*c2*z*z
    xdd=4*a2*(1-z*z)+16*c2*z*z
    grav=-.6*sum(w/np.sqrt(x))
    gd=.3*sum(w*xd/x**1.5)
    gdd=.3*sum(w*(xdd/x**1.5-1.5*xd**2/x**2.5))
    kval=0. if bulk is None else bulk
    base=grav-.6*b+(kval+.6)*b*b/2
    grad=np.array([-grav-.6+(kval+.6)*b,gd])
    hess=np.array([[grav+kval+.6,-gd],[-gd,gdd]])
    return (base,grad,hess),S,Q,I


def equilibrium(bulk,omega=None,J=None,probes=(0.,0.)):
    assert (J is None)!=(omega is None)
    x=np.zeros(2)
    active=np.array([1] if bulk is None else [0,1])
    for _ in range(18):
        energy,S,Q,I=geometry(x,bulk)
        rate=omega if J is None else J/I[0]
        grad=energy[1]+probes[0]*S[1]+probes[1]*Q[1]-rate**2*I[1]/2
        K=energy[2]+probes[0]*S[2]+probes[1]*Q[2]-rate**2*I[2]/2
        if J is not None:
            K+=rate**2/I[0]*np.outer(I[1],I[1])
        K=K[np.ix_(active,active)]
        assert min(np.linalg.eigvalsh(K))>0
        if np.linalg.norm(grad[active])<8e-14:
            break
        x[active]-=np.linalg.solve(K,grad[active])
    else:
        raise ArithmeticError("stationary branch did not converge")
    return {"point":x,"S":S[0],"Q":Q[0],"I":I[0],"J":rate*I[0],
            "energy":energy[0]+rate**2*I[0]/2}


def measure(bulk,rate):
    base=equilibrium(bulk,omega=rate)
    J=base["J"]
    h=CFG["force_step"]
    columns=[]
    for axis in range(2):
        p=np.eye(2)[axis]*h
        hi=equilibrium(bulk,J=J,probes=p)
        lo=equilibrium(bulk,J=J,probes=-p)
        columns.append([-(hi[key]-lo[key])/(2*h) for key in ("S","Q")])
    chi=np.array(columns).T
    assert abs(chi[1,0]-chi[0,1])<1e-7
    v=np.array([2/3,-2/3])
    X=v@chi@v
    inertia=base["I"]
    loss=inertia/(1-rate*rate*X/inertia)
    dh=CFG["spin_step"]
    plus=equilibrium(bulk,omega=rate+dh)
    minus=equilibrium(bulk,omega=rate-dh)
    dJ=(plus["J"]-minus["J"])/(2*dh)
    energy_loss=(plus["energy"]-minus["energy"])/(2*dh*rate)
    assert abs(loss-dJ)<1e-7 and abs(loss-energy_loss)<1e-7
    # What a quadrupole-only port would infer by dropping the unknown trace response.
    quad_only=inertia/(1-rate*rate*(4/9)*chi[1,1]/inertia)
    body_e=math.sqrt(-math.expm1(-6*base["point"][1]))
    if bulk is None:
        r=math.sqrt(1-body_e**2)
        omega2=1.5*r/body_e**3*((3-2*body_e**2)*math.asin(body_e)-3*body_e*r)
        assert abs(omega2-rate**2)<1e-12
    return {"spin":rate,"b_d":base["point"].tolist(),"I_current":inertia,
            "static_chi_at_fixed_J":chi.tolist(),"dJ_domega_prediction":loss,
            "dJ_domega_direct":dJ,"dE_domega_over_omega":energy_loss,
            "quadrupole_only_estimate":quad_only,"fractional_excess":loss/inertia-1,
            "equilibrium_eccentricity":body_e}


def compute():
    result=[]
    for bulk in CFG["bulk_stiffness"]:
        chiS=0 if bulk is None else 1.44/bulk
        chiQ=1.5
        result.append({"bulk":bulk,"static_zero_spin_SS_QQ":[chiS,chiQ],
                       "radial_breathing_frequency":None if bulk is None else math.sqrt(bulk/.6),
                       "leading_excess_over_omega_squared":4/9*(chiS+chiQ)/.4,
                       "runs":[measure(bulk,spin) for spin in CFG["angular_velocities"]]})
    return result


def close(a,b):
    if a is None:
        return b is None
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    return math.isclose(a,b,abs_tol=1e-8,rel_tol=1e-6)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    out=compute()
    dest=ROOT/"results.json"
    if args.check:
        assert close(out,json.loads(dest.read_bytes()))
        print("3525 torque-free readouts, energy, J and Maclaurin benchmark verified")
    else:
        dest.write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
