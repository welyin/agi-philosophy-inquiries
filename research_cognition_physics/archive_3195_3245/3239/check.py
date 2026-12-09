"""Three-atom mechanical release and an independently testable six-body virial ledger."""
import argparse
import json
import math
from pathlib import Path
import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
RING = json.loads((HERE/CFG["ring_inputs"]).read_text(encoding="utf8"))
OLD = json.loads((HERE/CFG["ring_results"]).read_text(encoding="utf8"))


def quadrature(s, order):
    if s == 1:
        return 0.
    nodes, weights = np.polynomial.legendre.leggauss(order)
    u_max = math.sqrt(s-1)
    u = (nodes+1)*u_max/2
    return float(u_max*np.dot(weights,u/np.sqrt(-np.expm1(-6*np.log1p(u*u)))))


def root(fn, lo, hi):
    assert fn(lo) <= 0 <= fn(hi)
    for _ in range(62):
        mid = (lo+hi)/2
        if fn(mid) > 0:
            hi = mid
        else:
            lo = mid
    return (lo+hi)/2


def release(mass, c6, t_read):
    a = RING["spacing_m"]
    d0 = math.sqrt(3)*a
    u0 = c6/d0**6
    v = math.sqrt(2*u0/mass)
    scale = a/v
    eps = CFG["radial_fractional_budget"]
    s = root(lambda y: quadrature(y,32)-t_read/scale,1,1+t_read/scale)
    assert abs(quadrature(s,48)*scale-t_read) < 1e-13
    f = 6*u0/a
    trap_static = math.sqrt(f/(mass*a*eps*(1+eps)**7))
    trap_step = v/a*math.sqrt(-math.expm1(-6*math.log1p(eps)))/eps
    trap_scale = 2*math.pi*CFG["other_state_reported_trap_kHz"]*1e3
    def turning(x):
        return .5*mass*trap_scale**2*a*a*x*x + u0*math.expm1(-6*math.log1p(x))
    trap_excursion = root(turning,1e-12,1)
    return {"seconds_to_2pct":scale*quadrature(1+eps,48),
            "seconds_to_2pct_for_isolated_pair_at_same_distance":
            math.sqrt(3/2)*scale*quadrature(1+eps,48),
            "radial_force_per_excited_atom_N":f,"initial_pair_separation_m":d0,
            "one_atom_terminal_radial_velocity_m_s":v,
            "triangle_relative_terminal_velocity_m_s":math.sqrt(3)*v,
            "radial_scale_at_read_time":s,
            "excited_pair_distance_um_at_read":s*d0*1e6,
            "fraction_of_initial_potential_converted_to_kinetic":1-s**-6,
            "ground_excited_nearest_neighbor_length_over_a":math.sqrt(s*s-s+1),
            "ground_excited_opposite_length_over_2a":(s+1)/2,
            "sufficient_radial_trap_Hz_for_adiabatic_equilibrium":trap_static/(2*math.pi),
            "sufficient_radial_trap_Hz_for_sudden_release_into_trap":trap_step/(2*math.pi),
            "conditional_turning_fraction_if_other_state_59kHz_applied":trap_excursion}


def frozen_drive(mass,t_read):
    a = RING["spacing_m"]
    n = RING["isolated_sites"]
    bit = (np.arange(2**n)[:,None] >> np.arange(n))&1
    start = sum(int(b)<<j for j,b in enumerate(RING["seed_bits"]))
    left,right = np.triu_indices(n,1)
    steps = np.minimum(right-left,n-right+left)
    distance = 2*np.sin(np.pi*steps/n)
    pairs = bit[:,left]*bit[:,right]
    interaction = pairs @ distance**-6
    h = np.diag(interaction-RING["relative_detuning"]*bit.sum(axis=1))
    for j in range(n):
        h[np.arange(len(bit)),np.arange(len(bit))^(1<<j)] += RING["relative_onsite_flip"]
    e,v = np.linalg.eigh(h)
    v1 = RING["C6_J_m6"]/a**6
    hbar = RING["h_J_s"]/(2*math.pi)
    t = t_read*v1/hbar
    assert np.isclose((e[1]-e[0])*t,math.pi,rtol=1e-8)
    k = (e[:,None]-e[None,:])*t
    averaged = (v[start,:,None]*v[start,None,:])*np.sinc(k/(2*math.pi))**2
    probs = np.einsum("ai,ij,aj->a",v,averaged,v)
    assert abs(probs.sum()-1)<5e-13 and min(probs)>-1e-13
    energies = v1*distance**-6*(probs @ pairs)
    v0 = interaction[start]*v1
    assert np.isclose(v0/v1,1/9)
    i0 = 6*mass*a*a
    eps = CFG["radial_fractional_budget"]
    cap = i0*math.expm1(2*math.log1p(eps))/(6*t_read*t_read)
    return {"time_s":t_read,"initial_interaction_J":v0,
            "frozen_time_weighted_energy_over_initial":energies.sum()/v0,
            "weighted_energy_by_separation_over_initial":{str(j):energies[steps==j].sum()/v0 for j in (1,2,3)},
            "maximum_weighted_true_energy_over_initial_for_free_rms_2pct":cap/v0,
            "maximum_weighted_nominal_pair_energy_over_initial_if_all_distances_within_2pct":cap*(1+eps)**6/v0,
            "frozen_energy_over_true_free_budget":energies.sum()/cap,
            "frozen_occupation_over_pair_confinement_budget":energies.sum()/(cap*(1+eps)**6),
            "required_min_inward_time_weighted_support_virial_J_if_frozen_occupations_and_pair_budget":
                max(0.,6*(energies.sum()/(1+eps)**6-cap))}


def dark_cartesian_check(mass,c6,read):
    """Independent 3-vector velocity Verlet, with the three ground atoms free."""
    a = RING["spacing_m"]
    phi = np.pi*np.arange(6)/3
    xyz = a*np.stack((np.cos(phi),np.sin(phi),np.zeros(6)),axis=1)
    vel = np.zeros_like(xyz)
    pairs = [(0,2),(0,4),(2,4)]
    def force(pos):
        f = np.zeros_like(pos)
        potential = 0.
        for i,j in pairs:
            dr = pos[i]-pos[j]
            r2 = dr@dr
            one = 6*c6/r2**4*dr
            f[i] += one
            f[j] -= one
            potential += c6/r2**3
        return f,potential
    f,u0 = force(xyz)
    step = read/3200
    for i in range(3200):
        vel += .5*step*f/mass
        xyz += step*vel
        f,potential = force(xyz)
        vel += .5*step*f/mass
    lengths = np.array([np.linalg.norm(xyz[i]-xyz[j]) for i,j in pairs])
    assert abs(sum(lengths)/3-lengths[0])<1e-16
    assert np.linalg.norm(vel.sum(axis=0))<1e-12
    err = abs((.5*mass*(vel**2).sum()+potential)/u0-1)
    assert err < 2e-7
    return {"excited_pair_distance_um_at_read":lengths[0]*1e6,"relative_energy_drift":err}


def compute():
    time = OLD["half_exchange_s"]
    c6 = RING["C6_J_m6"]
    dc6 = RING["C6_total_width_J_m6"]
    masses = [CFG[f"mass_Rb{i}_u"]*CFG["u_kg"] for i in (85,87)]
    known_r = CFG["measured_85_pair_initial_um"]*1e-6
    recovered = masses[0]/4*known_r**6*CFG["measured_85_pair_terminal_m_s"]**2
    cartesian = dark_cartesian_check(masses[0],c6,time)
    dark85 = release(masses[0],c6,time)
    assert abs(cartesian["excited_pair_distance_um_at_read"]-dark85["excited_pair_distance_um_at_read"])<1e-6
    return {"replication_of_calibrating_pair_C6_J_m6":recovered,
            "Rb85_central":dark85, "Rb85_cartesian_cross_check":cartesian,
            "Rb85_width_endpoint_lower_C6":release(masses[0],c6-dc6,time),
            "Rb85_width_endpoint_upper_C6":release(masses[0],c6+dc6,time),
            "Rb87_central":release(masses[1],c6,time),
            "Rb87_width_endpoint_lower_C6":release(masses[1],c6-dc6,time),
            "Rb87_width_endpoint_upper_C6":release(masses[1],c6+dc6,time),
            "Rb85_driven_frozen_hypothesis_and_free_motion_budget":frozen_drive(masses[0],time),
            "Rb87_driven_frozen_hypothesis_and_free_motion_budget":frozen_drive(masses[1],time)}


def rounded(obj):
    if isinstance(obj,dict):
        return {k:rounded(v) for k,v in obj.items()}
    return float(f"{obj:.10g}")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    result=rounded(compute())
    dest=HERE/"results.json"
    if p.parse_args().check:
        saved=json.loads(dest.read_text(encoding="utf8"))
        def check(a,b):
            if isinstance(a,dict):
                assert a.keys()==b.keys()
                for key in a:
                    check(a[key],b[key])
            else:
                assert np.isclose(a,b,rtol=1e-8,atol=0), (a,b)
        check(result,saved)
    else:
        dest.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print("3239: dark triangle release, finite trap and weighted 64-state driven virial checked")
