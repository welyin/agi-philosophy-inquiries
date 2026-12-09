"""Local Q-ball binding, variational tensor source, and a charge-preserving preparation."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/"inputs.json").read_bytes())
M,V = CFG["small_field_mass"], CFG["threshold_amplitude"]
nodes,weights = leggauss(CFG["radial_quadrature_order"])


def ball(w):
    decay = math.sqrt(M*M-w*w)
    x = math.pi-math.asin(w/M)
    R = x/w
    A = V*R/math.sin(x)
    inside_I = 4*np.pi*A*A*(R/2-math.sin(2*x)/(4*w))
    outside_I = 2*np.pi*V*V*R*R/decay
    Q = 2*w*(inside_I+outside_I)
    return decay,R,A,Q,w*Q+4*np.pi/3*M*M*V*V*R**3


def profile(r,w,info):
    decay,R,A,_,_ = info
    r = np.atleast_1d(r)
    f = np.empty_like(r,dtype=float)
    df = f.copy()
    core = r<=R
    y = r[core]
    f[core] = A*np.sin(w*y)/y
    df[core] = A*(w*y*np.cos(w*y)-np.sin(w*y))/y**2
    y = r[~core]
    f[~core] = V*R*np.exp(-decay*(y-R))/y
    df[~core] = -(decay+1/y)*f[~core]
    return f,df


def components(r,w,info):
    f,df = profile(r,w,info)
    time,gradient,pot = (w*f)**2,df**2,M*M*np.minimum(f*f,V*V)
    rho = time+gradient+pot
    pr,pt = time+gradient-pot,time-gradient-pot
    return np.array([2*w*f*f,time,gradient,pot,rho,pr+2*pt,rho+pr+2*pt])


def integrate(lo,hi,w,info):
    r = lo+(1+nodes)*(hi-lo)/2
    return components(r,w,info)@(4*np.pi*r*r*weights*(hi-lo)/2)


def characterize(w):
    info = ball(w)
    decay,R,A,Q,E = info
    inside = integrate(0,R,w,info)
    total = inside+integrate(R,R+CFG["quadrature_tail_in_decay_lengths"]/decay,w,info)
    np.testing.assert_allclose(total[[0,4,6]],[Q,E,E],rtol=3e-13)
    assert abs(total[5]) < 3e-10
    delta = 1e-5*M
    deriv = (ball(w+delta)[3]-ball(w-delta)[3])/(2*delta)
    de = (ball(w+delta)[4]-ball(w-delta)[4])/(2*delta)
    np.testing.assert_allclose(de/deriv,w,rtol=2e-9)
    assert deriv<0 and E<M*Q
    probes = []
    for distance in CFG["holdout_wavelengths_past_matching_surface"]:
        r = R+distance/decay
        fsq = (V*R/r)**2*np.exp(-2*distance)
        df2 = fsq*(decay+1/r)**2
        pr = w*w*fsq+df2-M*M*fsq
        enclosed = inside.copy() if distance==0 else inside+integrate(R,r,w,info)
        active = E-(4*w*w-2*M*M)*2*np.pi*V*V*R*R/decay*np.exp(-2*distance)
        np.testing.assert_allclose(active,enclosed[6],rtol=3e-13)
        np.testing.assert_allclose(active,enclosed[4]+4*np.pi*r**3*pr,rtol=3e-13)
        imp = -8*np.pi*CFG["stress_improvement_coefficient"]*r*r*fsq*(decay+1/r)
        probes.append({"outside_decay_lengths":distance,"r":r,
                       "mass_from_integrating_energy_only":enclosed[4],
                       "radial_pressure_surface_contribution":4*np.pi*r**3*pr,
                       "static_mass_from_orbit_or_acceleration":active,"signed_outward_acceleration_per_G":-active/r**2,
                       "force_over_far_monopole_extrapolation":active/E,
                       "with_stress_improvement_force_ratio":(active+imp)/E})
    return {"omega":w,"charge":Q,"total_energy":E,"matching_radius":R,
            "tail_inverse_length":decay,"center_amplitude":A*w,
            "time_gradient_potential_energy":total[1:4].tolist(),"Laue_integral":total[5],
            "dQ_domega":deriv,"dE_dQ":de/deriv,"energy_below_free_charge_threshold":M*Q-E,
            "slow_probe":probes}


def controls(wi,wf):
    n = CFG["control_mesh_radial_cells_per_register"]
    def register(w,count):
        info = ball(w)
        decay,R,_,Q,_ = info
        cutoff = R+CFG["control_mesh_tail_in_decay_lengths"]/decay
        edges = np.linspace(0,cutoff,count+1)
        centers = (edges[1:]+edges[:-1])/2
        vol = 4*np.pi/3*np.diff(edges**3)
        field = profile(centers,w,info)[0]*np.sqrt(vol)
        return field*np.sqrt(Q/(2*w))/np.linalg.norm(field), edges
    def grid_energy(state,edges):
        vol = 4*np.pi/3*np.diff(edges**3)
        f = state[:,0]/np.sqrt(vol)
        dr = edges[1]-edges[0]
        grad = np.dot(4*np.pi*edges[1:-1]**2,np.diff(f)**2)/dr
        wall = 8*np.pi*edges[-1]**2*f[-1]**2/dr
        return np.dot(state[:,1],state[:,1])/4+grad+wall+np.dot(vol,M*M*np.minimum(f*f,V*V))
    fi,ei = register(wi,n)
    ff,ef = register(wf,n)
    seed = np.r_[fi,fi,np.zeros(n)]
    target = np.r_[np.zeros(2*n),ff]
    # Columns are real field coordinate and perpendicular (imaginary-field) canonical momentum.
    state = np.stack((seed,2*wi*seed),axis=1)
    charge = float(state[:,0]@state[:,1])
    def gather(v):
        work = v.copy()
        gates = []
        for i in reversed(range(len(v)-1)):
            x,y = work[i:i+2]
            if y==0:
                continue
            norm = np.hypot(x,y)
            rot = np.array([[x,y],[-y,x]])/norm
            gates.append((i,rot))
            work[i:i+2] = rot@work[i:i+2]
        return gates
    out = gather(target)
    gates = gather(seed)+[(i,g.T) for i,g in reversed(out)]
    err = 0.
    for i,g in gates:
        state[i:i+2] = g@state[i:i+2]
        err = max(err,abs(state[:,0]@state[:,1]-charge))
    squeeze = np.sqrt(wi/wf)
    state *= np.array([squeeze,1/squeeze])
    np.testing.assert_allclose(state[:,0],target,atol=2e-12)
    np.testing.assert_allclose(state[:,1],2*wf*target,atol=2e-12)
    original = np.stack([fi,2*wi*fi],axis=1)
    recovered = 2*grid_energy(original,ei)-grid_energy(state[2*n:],ef)
    grid_checks = []
    for count in (2*n,4*n):
        def e_one(w):
            x,edge = register(w,count)
            return grid_energy(np.stack([x,2*w*x],axis=1),edge)
        grid_checks.append({"radial_cells_per_register":count,"endpoint_energy_release":2*e_one(wi)-e_one(wf)})
    return {"cells_per_register":n,"nearest_neighbor_rotations":len(gates),
            "common_coordinate_squeeze":squeeze,"total_input_charge":charge,
            "finite_mesh_energy_return_after_gates":recovered,"finer_endpoint_energy_checks":grid_checks,
            "max_relative_gate_charge_error":err/charge,
            "final_relative_charge_misfit":abs(state[:,0]@state[:,1]/charge-1)}


def cofactor_test():
    gradients = np.array([[2,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1],
                          [.1,.3,0,.2],[.1,-.1,.2,0]],dtype=float)
    signs = np.array([1,-1,-1,-1,-1,-1])
    B = gradients.T@(signs[:,None]*gradients)
    a,b = np.array([.4,-.5,.1,.7]),np.array([.2,.9,-.3,.1])
    value = 0.
    for triple in itertools.combinations(range(len(signs)),3):
        rows = gradients[list(triple)]
        value += np.prod(signs[list(triple)])*np.linalg.det(np.vstack([rows,a]))*np.linalg.det(np.vstack([rows,b]))
    ref = np.linalg.det(B)*a@np.linalg.solve(B,b)
    np.testing.assert_allclose(value,ref)
    return {"triple_sum":value,"cofactor_contraction":ref,"determinant":np.linalg.det(B)}


def compute():
    wi = CFG["initial_omega_over_mass"]*M
    initial = characterize(wi)
    count = CFG["initial_independent_balls"]
    target = count*initial["charge"]
    lo,hi = wi/2,wi
    assert ball(lo)[3]>target>ball(hi)[3]
    for _ in range(64):
        mid = (lo+hi)/2
        if ball(mid)[3]>target:
            lo = mid
        else:
            hi = mid
    wf = (hi+lo)/2
    final = characterize(wf)
    return {"cofactor_test":cofactor_test(),"one_initial_ball":initial,"merged_ground_branch_profile":final,
            "two_ball_charge_minus_target":target-final["charge"],
            "controller_energy_gain_if_quasistatic_or_ideal_reversible_preparation":count*initial["total_energy"]-final["total_energy"],
            "remnant_far_monopole_over_two_separated_balls":final["total_energy"]/(count*initial["total_energy"]),
            "control_protocol":controls(wi,wf)}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list) and a and isinstance(a[0],dict):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    else:
        np.testing.assert_allclose(a,b,atol=3e-9,rtol=3e-9)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result=compute()
    path=HERE/"results.json"
    if parser.parse_args().check:
        compare(result,json.loads(path.read_bytes()))
        print("3302 OK")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
