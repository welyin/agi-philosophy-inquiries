"""Three actual scalars, fixed global charge and a finite-range neutral response."""
import argparse
import json
from math import pi, sqrt, isclose
from pathlib import Path
import numpy as np


HERE = Path(__file__).resolve().parent


def analytic_trial(q, R, w):
    # The neutral field is one in the core, then (R+w-r)/w throughout the shell.
    gradient = 2*pi*(R*R/w+R+w/3)
    mass = 2*pi*(R**3/3+w*(R**2/3+R*w/6+w**2/30))
    energy = pi*q/R+gradient+mass
    return {"Q":q,"core_radius":R,"support_radius":R+w,
            "charged_time_plus_gradient":pi*q/R,"neutral_gradient":gradient,
            "neutral_mass":mass,"bound":energy,"bound_divided_by_Q":energy/q}


def inverse_blocks(a, b, c, d, rhs, off):
    """Solve a two-field block tridiagonal system with several right hand sides."""
    n = len(a)
    inverse = np.empty((n,2,2))
    y = np.array(rhs,copy=True)
    for i in range(n):
        block = np.array([[a[i],b[i]],[c[i],d[i]]])
        if i:
            block -= off*off*inverse[i-1]
            y[i] -= off*y[i-1]
        aa,bb,cc,dd = block.ravel()
        inverse[i] = np.array([[dd,-bb],[-cc,aa]])/(aa*dd-bb*cc)
        y[i] = inverse[i] @ y[i]
    for i in range(n-2,-1,-1):
        y[i] -= off*inverse[i] @ y[i+1]
    return y


def lap(u,h):
    return (2*u-np.pad(u,(1,0))[:-1]-np.pad(u,(0,1))[1:])/h**2


def residual(r,h,u,s,omega,q):
    factor = 1-s/r
    ru = lap(u,h)+(factor**2-omega**2)*u
    rs = lap(s,h)+(1+2*(u/r)**2)*s-2*u*u/r
    rq = 8*pi*omega*h*(u@u)/q-1
    return ru,rs,rq


def solve(q,box,n,seed=None):
    h=box/n
    r=np.arange(1,n)*h
    if seed is None:
        width = 2.6*(q/2000)**.25
        omega = .55*(q/2000)**(-.20)
        f=np.exp(-.5*(r/width)**2)
        u=r*f*sqrt(q/(8*pi*omega*h*np.sum((r*f)**2)))
        x=(u/r)**2
        s=r*2*x/(1+2*x)
    else:
        old_r,old_u,old_s,omega=seed
        u=np.interp(r,old_r,old_u,left=0,right=0)
        s=np.interp(r,old_r,old_s,left=0,right=0)
        left=r<old_r[0]
        u[left]=r[left]*old_u[0]/old_r[0]
        s[left]=r[left]*old_s[0]/old_r[0]
    for _ in range(60):
        ru,rs,rq=residual(r,h,u,s,omega,q)
        err=max(np.max(abs(ru)), np.max(abs(rs)), abs(rq))
        if err < 1e-9:
            assert min(u) >= -1e-8 and min(s) >= -1e-8
            return (r,u,s,omega)
        base=2/h**2
        src=np.zeros((len(r),2,2))
        src[:,0,0]=-ru
        src[:,1,0]=-rs
        src[:,0,1]=2*omega*u
        b=-2*(1-s/r)*u/r
        moves=inverse_blocks(base+(1-s/r)**2-omega**2,b,2*b,base+1+2*(u/r)**2,src,-1/h**2)
        qu=16*pi*omega*h*u/q
        dw=(-rq-qu@moves[:,0,0])/(8*pi*h*(u@u)/q+qu@moves[:,0,1])
        du,ds=(moves[:,:,0]+dw*moves[:,:,1]).T
        for power in range(18):
            k=0.5**power
            next_state=(u+k*du,s+k*ds,omega+k*dw)
            trials=residual(r,h,*next_state,q)
            if max(np.max(abs(val)) for val in trials) < err:
                u,s,omega=next_state
                break
        else:
            raise RuntimeError("fixed-Q Newton step could not reduce the residual")
    raise RuntimeError("fixed-Q iteration failed")


def observables(state,probe):
    r,u,s,omega=state
    h=r[0]
    f=u/r
    sigma=s/r
    x=f*f
    I=4*pi*h*(u@u)
    pref=4*pi*h
    gu=pref*np.sum((np.diff(np.pad(u,(1,1)))/h)**2)
    gs=pref*np.sum((np.diff(np.pad(s,(1,1)))/h)**2)/2
    comp=pref*np.sum(u*u*(1-sigma)**2)
    smass=pref*np.sum(s*s)/2
    actual=gs+comp+smass
    s0=2*x/(1+2*x)
    local=pref*np.sum(u*u/(1+2*x))
    leading_grad=pref*np.sum((np.diff(np.pad(r*s0,(1,1)))/h)**2)/2
    mismatch=pref*np.sum(r*r*(1+2*x)*(sigma-s0)**2)/2
    assert isclose(actual-local,gs+mismatch,rel_tol=1e-9)
    assert 0 <= actual-local <= leading_grad
    e=omega**2*I+gu+actual
    # A separate continuum reading of local stress employs f',sigma', not derivatives of r*f.
    r_all=np.r_[0.,r,r[-1]+h]
    f_all=np.r_[(4*f[0]-f[1])/3,f,0.]
    s_all=np.r_[(4*sigma[0]-sigma[1])/3,sigma,0.]
    fp=np.gradient(f_all,h)[1:-1]
    sp=np.gradient(s_all,h)[1:-1]
    grad=fp**2+sp**2/2
    pot=x*(1-sigma)**2+sigma**2/2
    rho=omega**2*x+grad+pot
    pr=omega**2*x+grad-pot
    pt=omega**2*x-grad-pot
    def integrate(values):
        return pref*np.sum(r*r*values)
    active=4*omega**2*x-2*pot
    assert np.allclose(rho+pr+2*pt,active)
    k=round(probe/h)-1
    interior=lambda z: pref*(np.sum(r[:k]**2*z[:k])+0.5*r[k]**2*z[k])
    return {
        "omega":omega,"Q":2*omega*I,"E":e,"central_f":f_all[0],"central_sigma":s_all[0],
        "charge_rms_radius":sqrt(np.sum(r*r*u*u)/np.sum(u*u)),
        "ledger_time_gradpsi_gradsigma_interaction_masssigma":[omega**2*I,gu,gs,comp,smass],
        "partner_local_minimum_energy":local,"actual_excess_over_local":actual-local,
        "upper_bound_excess_from_local_gradient":leading_grad,
        "excess_partner_mismatch":mismatch,
        "integrated_pressure_trace":integrate(pr+2*pt),
        "active_soft_monopole_if_minimal_tensor":integrate(active),
        "fixed_charge_lapse_readout_at_width":integrate(np.exp(-(r/probe)**2)*rho),
        "r_probe":r[k],"at_r_active_enclosed":interior(active),
        "at_r_energy_enclosed":interior(rho),"at_r_boundary_pressure":4*pi*r[k]**3*pr[k],
        "tail_f_s_at_last_interior_node":[f[-1],sigma[-1]],
    }


def analyze(cfg):
    trials=[analytic_trial(q,R,cfg["compact_trial_neutral_shell_width"])
            for q,R in zip(cfg["charges"],cfg["compact_trial_core_radii"])]
    lo,hi=0.,1.
    for _ in range(60):
        x=(lo+hi)/2
        if x*(1+2*x)**2<1:
            lo=x
        else:
            hi=x
    c=sqrt(1/(1+2*x)+x*x)
    assert all(t["bound"]<t["Q"] for t in trials) and trials[-1]["bound_divided_by_Q"]<c
    sequences=[]
    for q in cfg["charges"]:
        seed=None
        seq=[]
        for n in cfg["radial_intervals"]:
            seed=solve(q,cfg["dirichlet_box_radius"],n,seed)
            seq.append(observables(seed,cfg["local_lapse_probe_width"]))
        outer=solve(q,cfg["larger_dirichlet_box_radius"],cfg["larger_box_intervals"],seed)
        out=observables(outer,cfg["local_lapse_probe_width"])
        assert abs(out["E"]-seq[1]["E"])<.001
        assert abs(seq[-1]["integrated_pressure_trace"])<.08
        sequences.append({"Q":q,"meshes":seq,"larger_box":out})
    low,high=[a["meshes"][-1] for a in sequences]
    w2=cfg["uniform_clamped_density"]
    response={}
    for k in cfg["density_probe_wavenumbers"]:
        response[str(k)]={}
        for w in cfg["density_probe_frequencies"]:
            response[str(k)][str(w)]=2/((1+2*w2)*(1+2*w2+k*k-w*w))
    return {"compact_variational_upper_bounds":trials,"six_point_counterexample_minimizer_x":x,
            "six_point_counterexample_lower_E_over_Q":c,"fixed_Q_stationary_solutions":sequences,
            "two_separated_minus_combined_energy_on_branch":2*low["E"]-high["E"],
            "heldout_combined_over_initial_pair_active_monopole":high["active_soft_monopole_if_minimal_tensor"]/(2*low["active_soft_monopole_if_minimal_tensor"]),
            "clamped_density_to_neutral_field_response_k_then_omega":response}


def matches(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(matches(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(matches(x,y) for x,y in zip(a,b))
    return isclose(a,b,rel_tol=3e-7,abs_tol=1e-8)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    opt=parser.parse_args()
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    data=analyze(cfg)
    out=HERE/"results.json"
    if opt.check:
        assert matches(data,json.loads(out.read_text(encoding="utf-8")))
    else:
        out.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("PASS compact trial, elliptic partner, fixed-Q radial energies, spatial stress and sixth-order control")
