"""Root-resolved BPS monopole recoils. Check the conic solution by integration in lab time."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EX, EY, EZ = np.eye(3)


def invariants(state, mu, c, charge):
    x, p = state[:3], state[3:]
    r = np.linalg.norm(x)
    n = x/r
    f = mu+c/r
    energy = p@p/(2*f)+charge**2*f/(2*c*c)
    j = np.cross(x,p)+charge*n
    kepler = c*energy-mu*charge**2/c
    return energy, j, np.cross(p,j)-kepler*n


def scattering(mu,c,charge,b,speed):
    p = mu*speed
    if c == 0:
        return {"turning_radius":b,"scattering_degrees":0.,"impulse_first":[0.,0.,0.],
                "impulse_second":[0.,0.,0.],"out_direction":EX.tolist()}
    ell = b*p
    kepler = mu*c*(speed**2-(charge/c)**2)/2
    a, d = kepler/(p*ell), charge/ell
    norm = 1+a*a+d*d
    direction = np.array([2/norm-1,-2*a/norm,-2*d/norm])
    impulse = p*(direction-EX)
    r_turn = (math.sqrt(kepler**2+p*p*(ell*ell+charge**2))-kepler)/(p*p)
    return {"turning_radius":r_turn,"scattering_degrees":math.degrees(2*math.atan(math.hypot(a,d))),
            "impulse_first":impulse.tolist(),"impulse_second":(-impulse).tolist(),
            "out_direction":direction.tolist()}


def at_detector(mu,c,charge,b,speed,r,outgoing):
    p = mu*speed
    ell = b*p
    k = mu*c*(speed**2-(charge/c)**2)/2
    j = -charge*EX-ell*EZ
    runge = k*EX+p*ell*EY
    constraints = np.array([j,runge])
    rhs = np.array([charge,ell**2/r-k])
    base = constraints.T @ np.linalg.solve(constraints@constraints.T,rhs)
    normal = np.cross(j,runge)
    offset = math.sqrt(1-base@base)*normal/np.linalg.norm(normal)
    # Normal points near the outgoing asymptote; radial momentum tags the branch.
    n = base+offset if outgoing else base-offset
    pr = math.sqrt(p*p+2*k/r-(ell*ell+charge**2)/r**2)
    return np.r_[r*n,(pr if outgoing else -pr)*n+np.cross(j,n)/r]


def derivative(state,mu,c,q):
    x, p = state[:3], state[3:]
    r = np.linalg.norm(x)
    n = x/r
    vel = p/(mu+c/r)
    force = (-c*(vel@vel-(q/c)**2)*n/2-q*np.cross(vel,n))/(r*r)
    return np.r_[vel,force]


def rkstep(state,dt,mu,c,q):
    def f(y):
        return derivative(y,mu,c,q)
    a = f(state)
    b = f(state+dt*a/2)
    d = f(state+dt*b/2)
    e = f(state+dt*d)
    return state+dt*(a+2*b+2*d+e)/6


def propagate(mu,c,q,b,v,r,fraction):
    initial = at_detector(mu,c,q,b,v,r,False)
    target = at_detector(mu,c,q,b,v,r,True)
    state = initial.copy()
    time = 0.
    for count in range(20000):
        dt = fraction*np.linalg.norm(state[:3])/v
        nxt = rkstep(state,dt,mu,c,q)
        if nxt[:3]@nxt[3:]>0 and np.linalg.norm(nxt[:3])>=r:
            lo,hi = 0.,dt
            for _ in range(40):
                trial = (lo+hi)/2
                if np.linalg.norm(rkstep(state,trial,mu,c,q)[:3])<r:
                    lo = trial
                else:
                    hi = trial
            time += hi
            state = rkstep(state,hi,mu,c,q)
            break
        time += dt
        state = nxt
    else:
        raise AssertionError("Outgoing detector was not reached")
    assert np.linalg.norm(state[:3]-target[:3])/r < 3e-8
    assert np.linalg.norm(state[3:]-target[3:]) < 6e-8
    before = invariants(initial,mu,c,q)
    after = invariants(state,mu,c,q)
    assert max(np.linalg.norm(x-y)/max(1,np.linalg.norm(x)) for x,y in zip(before,after))<7e-8
    vel_in = initial[3:]/(mu+c/r)
    vel_out = state[3:]/(mu+c/r)
    return {"R":r,"time":float(time),"steps":count+1,
            "incoming_relative_speed":float(np.linalg.norm(vel_in)),
            "delta_mu_times_core_velocity":(mu*(vel_out-vel_in)).tolist(),
            "delta_moduli_mechanical_momentum":(state[3:]-initial[3:]).tolist(),
            "analytic_exit_momentum_residual":float(np.linalg.norm(state[3:]-target[3:]))}


def compute(cfg):
    roots = np.eye(4)[:-1]-np.eye(4)[1:]
    duals = roots/cfg["root_length_squared"]
    gram = duals@duals.T
    e = math.sqrt(math.pi*cfg["electric_coupling_squared_over_pi"])
    g = 4*math.pi/e
    masses = np.array(cfg["neutral_masses"])
    h = np.r_[0.,-np.cumsum(2*masses/g)]
    h -= h.mean()
    assert np.allclose(g*duals@h,masses)
    b,v = cfg["impact_parameter"],cfg["relative_incoming_speed"]
    runs = []
    for case in cfg["runs"]:
        i,j = (x-1 for x in case["pair"])
        mu = masses[i]*masses[j]/(masses[i]+masses[j])
        c = -g*g*gram[i,j]/(4*math.pi)
        n1,n2 = case["electric_integers"]
        q1,q2 = 2*e*np.array([n1,n2])
        # Lambda=-2 alpha_i^* . alpha_j^*: a disconnected pair has no common fiber.
        q = (-gram[i,j])*(q1-q2)/e
        gauge = gram[i,j]*(g*g+q1*q2)/(4*math.pi)
        scalar = -gram[i,j]*math.hypot(g,q1)*math.hypot(g,q2)/(4*math.pi)
        assert abs(gauge+scalar-(q*q/(2*c) if c else 0.))<3e-12
        runs.append({**case,"mu":float(mu),"C":float(c),"q_psi":float(q) if c else None,
                     "static_1_over_r_gauge":float(gauge),"static_1_over_r_scalar":float(scalar),
                     "static_1_over_r_net":float(gauge+scalar),**scattering(mu,c,q,b,v)})
    fit = 2*runs[0]["mu"]*b*math.tan(math.radians(runs[0]["scattering_degrees"])/2)
    chosen = runs[cfg["finite_detector_run_index"]]
    detectors = [propagate(chosen["mu"],chosen["C"],chosen["q_psi"],b,v,r,cfg["finite_step_fraction"])
                 for r in cfg["detector_radii"]]
    accurate = propagate(chosen["mu"],chosen["C"],chosen["q_psi"],b,v,cfg["detector_radii"][0],
                         cfg["finite_step_fraction"]/2)
    assert np.max(np.abs(np.subtract(detectors[0]["delta_moduli_mechanical_momentum"],
                                    accurate["delta_moduli_mechanical_momentum"])))<1e-8
    assert abs(fit-runs[5]["C"])<1e-10
    assert abs(runs[1]["impulse_first"][2]+runs[2]["impulse_first"][2])<1e-13
    assert abs(runs[3]["impulse_first"][1])<1e-12 and runs[4]["impulse_first"][1]>0
    profiles = []
    nodes,weights = np.polynomial.legendre.leggauss(64)
    for end in (1.,5.,10.):
        x = end*(nodes+1)/2
        k = x/np.sinh(x)
        scalar = 1/np.tanh(x)-1/x
        dk = k*(1/x-1/np.tanh(x))
        ds = 1/x**2-1/np.sinh(x)**2
        density = dk**2+(1-k**2)**2/(2*x*x)+x*x*ds**2/2+k**2*scalar**2
        energy = float(end*np.dot(weights,density)/2)
        boundary = (1/math.tanh(end)-1/end)*(1-(end/math.sinh(end))**2)
        assert abs(energy-boundary)<1e-12
        profiles.append({"radius_in_core_units":end,"fraction_of_neutral_mass":energy})
    return {"dual_root_gram":gram.tolist(),"higgs_vector":h.tolist(),"core_inverse_W_mass":
            (1/(e*(roots@h))).tolist(),"single_core_profile":profiles,
            "C_from_neutral_angle":fit,"scattering":runs,"finite_detectors":detectors}


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    if isinstance(a,float):
        return math.isclose(a,b,rel_tol=1e-8,abs_tol=3e-10)
    return a==b


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    data = compute(json.loads((HERE/"inputs.json").read_bytes()))
    path = HERE/"results.json"
    if parser.parse_args().check:
        assert close(data,json.loads(path.read_bytes()))
    else:
        path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print("3340 root forces, signed double-monopole recoils and finite detector trajectories verified")
