"""Time-dependent Peierls current from four ring orientations on both checkerboards."""
import argparse
import json
from math import cos, isclose, pi, sin, sqrt
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/name).read_text(encoding="utf-8"))


def setup(p):
    forward,onsite=[],[]
    for sign in (-1,1):
        for orientation in range(4):
            links=np.roll(p["real_bonds"],orientation)
            m=np.diag(links[:3],-1)
            m[0,-1]=links[-1]
            forward.append(m)
            onsite.append(np.diag(np.roll(p["onsite"],orientation)))
    return np.array(forward),np.array(onsite),np.repeat([-1.,1.],4),p["comparison_inverse_temperature"]


def pea(phi,forward,onsite):
    pos=np.exp(1j*phi/4)[:,None,None]*forward
    neg=pos.conj().transpose(0,2,1)
    return onsite-pos-neg,1j*(pos-neg)/4,(pos+neg)/16


def trace(rho,op):
    return np.einsum("kij,kji->k",rho,op).real


def initial(h,beta):
    vals,u=np.linalg.eigh(h)
    weights=np.exp(-beta*(vals-vals[:,0,None]))
    weights/=weights.sum(axis=1)[:,None]
    return (u*weights[:,None,:])@u.conj().transpose(0,2,1)


def dynamics(cfg,components,velocity,extra,step):
    fwd,sites,signs,beta=components
    U,K=cfg["electric_U"],cfg["magnetic_K"]
    root=sqrt(8)
    def unpack(y):
        return y[:4].real,y[4:].reshape(-1,4,4)
    def rhs(y):
        (ab,ad,vb,vd),rho=unpack(y)
        h,current,_=pea(signs*root*ab,fwd,sites)
        bright=root*np.mean(signs*trace(rho,current))
        accel_b=U*(-8*K*ab+bright)
        accel_d=-U*(8*K*ad+8*extra*(1-cos(2*ad))*sin(2*ad))
        return np.r_[vb,vd,accel_b,accel_d,(-1j*(h@rho-rho@h)).ravel()]
    def diagnostics(y):
        (ab,ad,vb,vd),rho=unpack(y)
        h,current,_=pea(signs*root*ab,fwd,sites)
        energy=(vb**2+vd**2)/(2*U)+4*K*(ab**2+ad**2)+np.mean(trace(rho,h))+2*extra*(1-cos(2*ad))**2
        populations=rho.diagonal(axis1=1,axis2=2).real.reshape(2,4,4).mean(axis=1)
        assert np.max(abs(populations-.25))<5e-12
        return energy,root*ab,ad,np.mean(signs*trace(rho,current))
    h,_,_=pea(0.*signs,fwd,sites)
    y=np.r_[0.,0.,velocity,velocity,initial(h,beta).ravel()].astype(complex)
    baseline=diagnostics(y)[0]
    report={}
    at=0
    for time in cfg["times"]:
        stop=round(time/step)
        assert isclose(step*stop,time)
        for _ in range(at,stop):
            a=rhs(y); b=rhs(y+step*a/2); c=rhs(y+step*b/2); d=rhs(y+step*c)
            y+=step*(a+2*b+2*c+d)/6
        at=stop
        energy,flux,ad,cur=diagnostics(y)
        assert abs(energy-baseline)<1e-7*max(velocity**2,0.01)
        w=sqrt(8*K*U)
        if extra==0:
            assert abs(ad/velocity-sin(w*time)/w)<1e-7
        report[str(time)]={"xy_flux_over_initial_speed":float(flux/velocity),
                           "dark_potential_over_initial_speed":float(ad/velocity),
                           "signed_ring_current_over_initial_speed":float(cur/velocity)}
    return report


def clamped(cfg,components,bias):
    fwd,sites,signs,beta=components
    h,current,contact=pea(np.full(8,bias),fwd,sites)
    e,u=np.linalg.eigh(h[0]); j=u.conj().T@current[0]@u
    weights=np.exp(-beta*(e-e[0])); weights/=sum(weights)
    jmean=weights@np.diag(j).real
    dia=weights@np.diag(u.conj().T@contact[0]@u).real
    vanish=beta*(weights@(np.diag(j).real-jmean)**2)
    ret=sum(2*(weights[i]-weights[k])*abs(j[i,k])**2/(e[k]-e[i]) for i in range(4) for k in range(i+1,4))
    frozen=dia-ret
    def free(phi):
        levels=np.linalg.eigvalsh(pea(np.repeat(phi,8),fwd,sites)[0][0])
        return levels[0]-np.log(sum(np.exp(-beta*(levels-levels[0]))))/beta
    eps=0.001
    fd=(free(bias+eps)-2*free(bias)+free(bias-eps))/eps**2
    assert abs(fd-(frozen-vanish))<2e-8
    return {"diamagnetic":float(dia),"paramagnetic":float(ret),"fixed_population_curvature":float(frozen),
            "isothermal_curvature":float(frozen-vanish)}


def calc():
    cfg=read("independent_inputs.json")
    pieces=setup(read(cfg["ring"]))
    report={"clamped_zero":clamped(cfg,pieces,0.),"clamped_bias":clamped(cfg,pieces,cfg["flux_bias"])}
    for v in cfg["shared_initial_velocities"]:
        report[f"both_polarizations_v_{v}"]=dynamics(cfg,pieces,v,0.,cfg["step"])
    v=cfg["shared_initial_velocities"][-1]
    contact=cfg["comparison_quartic_contact"]
    report["extra_material_quartic"]=dynamics(cfg,pieces,v,contact,cfg["step"])
    fine=dynamics(cfg,pieces,v,contact,cfg["step"]/2)
    assert all(abs(value-fine[t][k])<1e-7 for t,row in report["extra_material_quartic"].items() for k,value in row.items())
    return report


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(v,b[k]) for k,v in a.items())
    return isclose(a,b,rel_tol=2e-8,abs_tol=1e-11)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calc()
    if args.check:
        assert close(result,read("independent_results.json"))
        print("3296 direct two-polarization field and retained charge dynamics, contacts and work verified")
    else:
        (HERE/"independent_results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
