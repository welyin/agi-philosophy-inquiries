"""A movable support shared by many thermal four-site rings. Units hbar=k_B=1."""
import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def weights(e, beta):
    val = np.exp(-beta*(e-e.min()))
    return val/val.sum()


def equilibrium_shift(force_at, static_force):
    lower, upper = -0.05, 0.05
    def balance(q):
        return force_at(q)+static_force
    assert balance(lower)>0 and balance(upper)<0
    for _ in range(55):
        mid = (lower+upper)/2
        if balance(mid)>0:
            lower = mid
        else:
            upper = mid
    return (lower+upper)/2


def simulate(h, force, i0, i_deriv, rho, preload, m, k, area, dt, times):
    """Nonlinear mean-field equations in the site basis, with initially fixed occupations."""
    q,vel,state = 0.0,area/m,rho.astype(complex).copy()
    def rhs(q,v,r):
        local_h = h-q*force
        acceleration = (np.trace(r@force).real-preload-k*q)/m
        return v,acceleration,-1j*(local_h@r-r@local_h)
    result = []
    indices = set(round(t/dt) for t in times)
    for step in range(1,max(indices)+1):
        a,b,c = rhs(q,vel,state)
        d,e,f = rhs(q+dt*a/2,vel+dt*b/2,state+dt*c/2)
        g,j,l = rhs(q+dt*d/2,vel+dt*e/2,state+dt*f/2)
        v2,a2,r2 = rhs(q+dt*g,vel+dt*j,state+dt*l)
        q += dt*(a+2*d+2*g+v2)/6
        vel += dt*(b+2*e+2*j+a2)/6
        state += dt*(c+2*f+2*l+r2)/6
        if step in indices:
            current = np.trace(state@(i0+q*i_deriv)).real
            result.append([q,current])
    return np.array(result)


def calculate():
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    src = json.loads((HERE/cfg["ring_inputs"]).read_bytes())
    beta = src["comparison_inverse_temperature"]
    forward = np.diag(src["real_bonds"][:3],-1)
    forward[0,3] = src["real_bonds"][3]
    h = np.diag(src["onsite"])-forward-forward.T
    ring_i = 1j*(forward-forward.T)/4
    edge = np.zeros_like(h)
    bond = cfg["deformable_bond"]
    edge[(bond+1)%4,bond] = 1
    hop = edge+edge.T
    force = -src["edge_slope"]*hop
    i_deriv = -1j*src["edge_slope"]*(edge-edge.T)/4
    m,k = cfg["bare_mass_per_ring"],cfg["bare_spring_per_ring"]
    e,v = np.linalg.eigh(h)
    p = weights(e,beta)
    fe,ie = v.T@force@v,v.T@ring_i@v
    preload = p@np.diag(fe)
    rho = (v*p)@v.T
    left,right = np.array(list(combinations(range(4),2))).T
    gaps,dp = e[right]-e[left],p[left]-p[right]
    osc = 2*dp*abs(fe[left,right])**2*gaps
    magnetic = -2*dp*np.imag(ie[left,right]*fe[right,left])
    retarded = sum(osc/gaps**2)
    diag = beta*(p@np.diag(fe)**2-preload**2)
    iso = retarded+diag
    curvature = cfg["comparison_bond_curvature"]
    contact = -curvature*np.trace(rho@hop)
    def stiffness(curved):
        extra = contact if curved else 0.
        return {"isothermal":float(k+extra-iso),"frozen_populations":float(k+extra-retarded)}
    def force_at(q, rethermalize):
        energy,vec = np.linalg.eigh(h-q*force)
        occ = weights(energy,beta) if rethermalize else p
        return occ@np.diag(vec.T@force@vec)-preload-k*q
    fext = cfg["static_force_per_ring"]
    shifts = {kind:equilibrium_shift(lambda q:force_at(q,thermal),fext)
              for kind,thermal in (("isothermal",True),("frozen_populations",False))}
    for thermal,name in ((True,"isothermal"),(False,"frozen_populations")):
        fd = -(force_at(1e-5,thermal)-force_at(-1e-5,thermal))/2e-5
        np.testing.assert_allclose(fd,stiffness(False)[name],rtol=1e-9)
        def curved_force(q):
            energy,vec = np.linalg.eigh(h-q*force-curvature*(1-np.cos(q))*hop)
            occ = weights(energy,beta) if thermal else p
            transformed = vec.T @ (force+curvature*np.sin(q)*hop) @ vec
            return occ@np.diag(transformed)-preload-k*q
        curved_fd = -(curved_force(1e-5)-curved_force(-1e-5))/2e-5
        np.testing.assert_allclose(curved_fd,stiffness(True)[name],atol=2e-11)

    # The six transition coordinates are harmonic representations of retarded poles.
    dyn = np.diag(np.r_[k/m,gaps**2])
    dyn[1:,0]=dyn[0,1:]=-np.sqrt(osc/m)
    vals,vecs = np.linalg.eigh(dyn)
    frequencies = np.sqrt(vals)
    fraction = vecs[0]**2
    assert np.all(vals>0)
    np.testing.assert_allclose(sum(fraction),1)
    np.testing.assert_allclose(np.sum(fraction/vals)/m,1/(k-retarded))
    c = np.r_[0,magnetic/np.sqrt(osc)]
    couplings = (c@vecs)*vecs[0]/np.sqrt(m)
    responses = {}
    for drive in cfg["mechanical_drive_frequencies"]:
        compliance = np.sum(fraction/(vals-drive**2))/m
        i_quadrature = -drive*np.sum(couplings/(vals-drive**2))
        np.testing.assert_allclose(compliance,1/(k-m*drive**2-sum(osc/(gaps**2-drive**2))))
        responses[str(drive)] = {"Q_cosine_per_force":float(compliance),
                                 "I_sine_per_force":float(i_quadrature)}
    times = np.array(cfg["impulse_read_times"])
    angle = np.outer(times,frequencies)
    signal = np.c_[np.sin(angle)@(fraction/(m*frequencies)),np.cos(angle)@couplings]
    area,dt = cfg["finite_impulse_area_per_ring"],cfg["time_step"]
    def direct(area):
        return simulate(h,force,ring_i,i_deriv,rho,preload,m,k,area,dt,times)
    rk = (direct(area)-direct(-area))/(2*area)
    np.testing.assert_allclose(rk,signal,atol=2e-7)
    return {
        "beta":beta,"mean_ring_force":preload,"bias_force_on_support":-preload,
        "bare_frequency":np.sqrt(k/m),"chi_frozen":retarded,
        "population_readjustment":diag,"chi_isothermal":iso,
        "stiffness":stiffness(False),"alternative_contact_curvature":contact,
        "alternative_stiffness":stiffness(True),"exact_finite_load_displacements":shifts,
        "bare_transition_gaps":gaps.tolist(),"squared_mode_frequencies":vals.tolist(),
        "positive_mode_frequencies":frequencies.tolist(),"support_spectral_fractions":fraction.tolist(),
        "driven":responses,"impulse_Q_I_per_area":signal.tolist(),
        "nonlinear_RK4_symmetric_difference_Q_I":rk.tolist(),
        "max_time_domain_check_error":np.max(abs(rk-signal))}


def compare(got,saved):
    if isinstance(got,dict):
        assert got.keys()==saved.keys()
        for key in got:
            compare(got[key],saved[key])
    else:
        np.testing.assert_allclose(got,saved,rtol=2e-8,atol=3e-10)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    checking=parser.parse_args().check
    data=calculate()
    target=HERE/"results.json"
    if checking:
        compare(data,json.loads(target.read_bytes()))
        print("3289 shared support: equilibrium curvatures, hybrid spectrum, force/magnetic impulse checked")
    else:
        target.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
