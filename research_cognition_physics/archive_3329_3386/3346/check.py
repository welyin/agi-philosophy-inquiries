"""Two four-hop paths between singlet and adjoint ports on one physical SU(4) face."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
H = np.array([1.,-1,0,0])
Y = np.array([1.,1,-1,-1])/2
Z = np.array([0.,0,1,-1])/math.sqrt(2)


def bisect(fun,lo,hi):
    low = fun(lo)
    assert low*fun(hi)<=0
    for _ in range(72):
        mid = (lo+hi)/2
        if low*fun(mid)<=0:
            hi = mid
        else:
            lo = mid
            low = fun(lo)
    return (lo+hi)/2


def architecture(g0,params):
    m = params["intermediate_energy"]
    lam = m*params["middle_hopping_over_intermediate_energy"]
    tau2 = g0*m*(m*m-2*lam**2)/lam**2
    a0 = 2*tau2*(m*m-lam**2)/(m*(m*m-2*lam**2))
    delta = params["bare_endpoint_gap_over_zero_energy_effective_hop"]*g0
    return m,lam,tau2,a0,delta


def green(E,model):
    m,lam,tau2,a0,_ = model
    z = E-m
    den = z*(z*z-2*lam*lam)
    dd = 3*z*z-2*lam*lam
    sigma = 2*tau2*(z*z-lam*lam)/den
    ds = 2*tau2*(2*z/den-(z*z-lam*lam)*dd/den**2)
    g = -tau2*lam*lam/den
    return E-a0-sigma,1-ds,g,-g*dd/den


def ground(s,model):
    delta = model[-1]
    def eq(E):
        r,_,g,_ = green(E,model)
        return r+2*g*g*s/(delta+math.sqrt(delta**2+4*g*g*s))
    E = bisect(eq,-5.,1e-12) if s>1e-28 else 0.
    r,dr,g,dg = green(E,model)
    slope = g*g/(dr*(2*r-delta)-2*g*dg*s)
    return E,slope


def invariant(angles):
    sine = np.sin(angles)
    return float(np.sum((sine-sine.mean())**2))


def stiffness(h,model,t):
    c,s = math.cos(h),math.sin(h)
    e,der = ground(2*s*s,model)
    d = 2*s*s+(1-c)**2/2
    ky = t*(1+math.cos(h/4))/16 + der*(2-d)
    kz = t/8+2*der
    return e,ky,kz


def second_slope(s,model):
    E,first = ground(s,model)
    m,lam,tau2,_,delta = model
    r,dr,g,dg = green(E,model)
    z = E-m
    den = z*(z*z-2*lam*lam)
    dd = 3*z*z-2*lam*lam
    numer = z*z-lam*lam
    ddr = -2*tau2*(2/den-(4*z*dd+numer*6*z)/den**2+2*numer*dd**2/den**3)
    ddg = g*(2*(dd/den)**2-6*z/den)
    fe = dr*(2*r-delta)-2*g*dg*s
    fee = ddr*(2*r-delta)+2*dr*dr-2*(dg*dg+g*ddg)*s
    return -(fee*first**2-4*g*dg*first)/fe


def adjoint_basis():
    mats = [np.diag(v) for v in (H/math.sqrt(2),Y,Z)]
    for a in range(4):
        for b in range(4):
            if a!=b:
                m = np.zeros((4,4))
                m[a,b] = 1.
                mats.append(m)
    return np.array(mats).reshape(15,16).T


def hamiltonian(links,model):
    m,lam,tau2,a0,delta = model
    tau = math.sqrt(tau2)
    mat = np.diag([a0]+[a0+delta]*15+[m]*96).astype(complex)
    adj = adjoint_basis()
    src = (np.eye(4)/2).ravel()[:,None]
    def leg(a,b,hop):
        mat[b,a] += hop
        mat[a,b] += hop.conj().T
    for arm,path in enumerate((links,[u.conj().T for u in reversed(links)])):
        u = [np.kron(link,np.eye(4)) for link in path]
        corners = [slice(16+48*arm+16*i,32+48*arm+16*i) for i in range(3)]
        leg(slice(0,1),corners[0],tau*u[0]@src)
        leg(corners[0],corners[1],lam*u[1])
        leg(corners[1],corners[2],lam*u[2])
        leg(corners[2],slice(1,16),(-1j if arm==0 else 1j)*tau*adj.T@u[3])
    return mat


def direct(angles,model):
    edge = np.diag(np.exp(1j*np.array(angles)/4))
    return np.linalg.eigvalsh(hamiltonian([edge]*4,model))


def total_direct(angles,model,t):
    return float(direct(angles,model)[0]+4*t*np.sum(np.sin(angles/8)**2))


def curvature(h,direction,step,model,t):
    values = [total_direct(h*H+i*step*direction,model,t) for i in (-2,-1,0,1,2)]
    return np.dot([-1,16,-30,16,-1],values)/(12*step**2)


def random_su4(seed):
    rng = np.random.default_rng(seed)
    h = rng.normal(size=(4,4))+1j*rng.normal(size=(4,4))
    h = (h+h.conj().T)/8
    val,vec = np.linalg.eigh(h)
    return (vec*np.exp(1j*(val-val.mean())))@vec.conj().T


def run_model(cfg,rule):
    t = cfg["ring_hopping"]
    star = math.pi*cfg["matching_flux_over_pi"]
    def match(g):
        model = architecture(g,cfg)
        if rule=="weak_quartic":
            return -ground(0,model)[1]-t/1024
        _,ky,kz = stiffness(star,model,t)
        return ky-kz
    g0 = bisect(match,1e-5,.02)
    model = architecture(g0,cfg)
    _,k0,_ = stiffness(0,model,t)
    assert g0*g0/model[-1] < t/16 and k0>0
    rows = []
    for hpi in cfg["test_fluxes_over_pi"]:
        h = math.pi*hpi
        e,ky,kz = stiffness(h,model,t)
        dy,dz = [curvature(h,axis,cfg["direct_stiffness_step"],model,t) for axis in (Y,Z)]
        spec = direct(h*H,model)
        assert abs(spec[0]-e)<3e-12 and max(abs(ky-dy),abs(kz-dz))<1e-7
        rows.append({"h_over_pi":hpi,"aux_ground":e,"aux_many_body_gap_one_excitation":float(spec[1]-spec[0]),
                     "k_Y":ky,"k_Z":kz,"direct_k_Y":dy,"direct_k_Z":dz,
                     "speed_Y_over_zero":math.sqrt(ky/k0),"speed_Z_over_zero":math.sqrt(kz/k0)})
    h,k = [math.pi*v for v in cfg["connected_fluxes_over_pi"]]
    arg1,arg2 = h*H,np.array([0,0,k,-k])
    mixed = total_direct(arg1+arg2,model,t)-total_direct(arg1,model,t)-total_direct(arg2,model,t)+total_direct(0*H,model,t)
    s1,s2 = invariant(arg1),invariant(arg2)
    expected = ground(s1+s2,model)[0]-ground(s1,model)[0]-ground(s2,model)[0]
    assert mixed>0 and abs(mixed-expected)<3e-12
    links = [random_su4(v) for v in (12,19,28,64)]
    gauges = [random_su4(v) for v in (1,2,3,4)]
    changed = [gauges[(l+1)%4]@u@gauges[l].conj().T for l,u in enumerate(links)]
    orig = np.linalg.eigvalsh(hamiltonian(links,model))
    other = np.linalg.eigvalsh(hamiltonian(changed,model))
    assert np.max(abs(orig-other))<1e-12
    wilson = np.linalg.multi_dot(links[::-1])
    e,_ = ground(invariant(np.angle(np.linalg.eigvals(wilson))),model)
    assert abs(e-orig[0])<1e-12
    s = 2*math.sin(star)**2
    slope = ground(s,model)[1]
    grad1 = t*math.sin(star/4)/2+slope*math.sin(2*star)
    radial = t*math.cos(star/4)/8+2*slope*math.cos(2*star)+2*math.sin(2*star)**2*second_slope(s,model)
    assert grad1>0 and abs(curvature(star,H/math.sqrt(2),cfg["direct_stiffness_step"],model,t)-radial)<1e-7
    v = math.pi*np.array([-.25,.75,.25,-.75])
    charged = [k0*abs(1-np.exp(1j*(v[a]-v[b])))**2-3*grad1*abs(H[a]-H[b])
               for a in range(4) for b in range(a+1,4)]
    assert min(charged)>0 and radial>0
    _,sky,skz = stiffness(star,model,t)
    factor = 2*math.sin(math.pi*cfg["mode_number"]/cfg["periodic_side"])/math.sqrt(cfg["rotor_inertia"])
    return {"calibration":rule,"g_zero":g0,"bare_gap":model[-1],"endpoint_hop":math.sqrt(model[2]),
            "bare_singlet_energy":model[3],"K_zero":k0,"probes":rows,"connected_disjoint_source_energy":mixed,
            "charged_quadratic_lower_bounds_root_order":charged,"radial_stiffness_at_target":radial,
            "weak_common_K_h_squared_if_matched":4*second_slope(0,model),
            "BO_frequencies_at_target":{"xY":factor*math.sqrt(sky),"xZ":factor*math.sqrt(skz),
                                        "zY_and_zZ":factor*math.sqrt(k0)}}


def consistent(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(consistent(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(consistent(x,y) for x,y in zip(a,b))
    if isinstance(a,float):
        return math.isclose(a,b,rel_tol=2e-7,abs_tol=7e-8)
    return a==b


if __name__=="__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--check",action="store_true")
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    result = {rule:run_model(cfg,rule) for rule in ("finite_flux","weak_quartic")}
    path = HERE/"results.json"
    if args.parse_args().check:
        assert consistent(result,json.loads(path.read_bytes()))
    else:
        path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print("3346 physical four-hop spectrum, Gauss covariance and two neutral curvatures verified")
