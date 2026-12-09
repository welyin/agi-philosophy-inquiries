"""Phase-ordered tripod control, thermal readouts, and a four-level loss bound."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
DARK = np.array([[1/np.sqrt(2),1/np.sqrt(6)],[-1/np.sqrt(2),1/np.sqrt(6)],
                 [0.,-2/np.sqrt(6)]])
Q1, Q2 = [np.outer(row,row) for row in DARK[:2]]


def exponential(generator):
    values, vectors = np.linalg.eigh(generator)
    return (vectors*np.exp(1j*values)) @ vectors.conj().T


def ordered(legs, name):
    total = np.eye(len(legs["a"]), dtype=complex)
    for label in name:
        total = legs[label] @ total
    return total


def compute(params):
    amu = 1.66053906660e-27
    hbar = 1.054571817e-34
    kb = 1.380649e-23
    mass = amu*params["isotope_mass_approx_u"]
    k = 2*np.pi/(params["wavelength_nm"]*1e-9)
    recoil = hbar*k*k/(2*mass)
    vth = np.sqrt(kb*params["temperature_microK"]*1e-6/mass)
    dt = params["single_leg_microseconds"]*1e-6
    phase = np.pi*params["loop_excursion_pi"]
    angles = params["control_increments_in_phi1_phi2_units_of_excursion"]
    sequences = params["sequences"]
    second = np.array(params["second_input_d1_d2_moduli"],dtype=complex)
    second[1] *= np.exp(1j*np.pi*params["second_input_d2_relative_phase_pi"])
    states = {"D2":np.array([0,1],dtype=complex), "measured_preparation":second}

    def projected(delta, excursion=phase):
        return {label:exponential(excursion*(x*Q1+y*Q2)-delta*dt*Q2)
                for label,(x,y) in angles.items()}

    pinned = projected(0)
    u = ordered(pinned,"abc")
    v = ordered(pinned,"cab")
    tr = np.trace(u.conj().T@v)
    assert np.isclose(tr,47/64)
    distance = np.sqrt(2-abs(tr))
    result = {"ideal_pinned_relative_trace":float(tr.real), "ideal_pinned_distance":float(distance),
              "recoil_Hz":recoil/(2*np.pi),"one_recoil_velocity_mm_per_s":1e3*hbar*k/mass,
              "thermal_time_microseconds":1e6*3/(2*k*vth)}

    def distribution(state,seq,nodes,weights,excursion):
        rho = np.zeros((2,2),complex)
        for node,weight in zip(nodes,weights):
            # Difference of two independent Cartesian velocities has variance 2 vth^2.
            leg = projected(2*recoil+2*k*vth*node,excursion)
            out = ordered(leg,seq) @ state
            rho += weight*np.outer(out,out.conj())
        return rho

    nodes, w = np.polynomial.hermite.hermgauss(24)
    w /= np.sqrt(np.pi)
    cases = {}
    for label, state in states.items():
        cases[label]={}
        initial_p2=abs((DARK@state)[1])**2
        for seq in sequences:
            static = ordered(pinned,seq)@state
            static_pop = abs(DARK@static)**2
            rho = distribution(state,seq,nodes,w,phase)
            thermal = np.diag(DARK@rho@DARK.T).real
            cases[label][seq] = {
                "pinned_bare":static_pop.tolist(),"thermal_bare":thermal.tolist(),
                "thermal_purity":float(np.trace(rho@rho).real),
                "thermal_impulse_along_k3_minus_k2_in_vector_units":float(thermal[1]-initial_p2)}
    result["sequences"]=cases
    baseline = distribution(states["D2"],"abc",nodes,w,0)
    p0 = (DARK@baseline@DARK.T).diagonal().real
    analytic_contrast = .5*np.cos(4*recoil*dt)*np.exp(-4*(k*vth*dt)**2)
    # At 3dt, Eq.(5) has cos(4 omega_R dt) exp(-4 (k vth dt)^2).
    assert np.isclose(p0[2]-p0[0],analytic_contrast)
    result["zero_excursion_thermal_pinned_population_distance"]=float(np.linalg.norm(p0-abs(DARK[:,1])**2))
    result["pi_thermal_pinned_population_distance"]=float(np.linalg.norm(
        np.array(cases["D2"]["abc"]["thermal_bare"])-cases["D2"]["abc"]["pinned_bare"]))

    # A finite-gap stress test with the entire four-level Hamiltonian and no emitted jump.
    # The unobserved jump trajectories contribute positive probability of total weight 1-survival.
    omega = 2*np.pi*params["one_beam_rabi_over_2pi_kHz"]*1e3
    gamma = 2*np.pi*params["excited_linewidth_over_2pi_kHz"]*1e3
    def four_level(quadrature):
        xx,ww = np.polynomial.hermite.hermgauss(quadrature)
        ww /= np.sqrt(np.pi)
        rows = {seq:np.zeros(4) for seq in sequences}
        for ix,x in enumerate(xx):
            vx=np.sqrt(2)*vth*x
            for iy,y in enumerate(xx):
                vy=np.sqrt(2)*vth*y
                # k3=k1 along x, k2 along y. Remove common incident kinetic energy.
                excited=k*vx+recoil
                state2=k*(vx-vy)+2*recoil
                legs={}
                for label,(da,db) in angles.items():
                    h=np.diag(np.array([-phase*da,state2*dt-phase*db,0,(excited-.5j*gamma)*dt]))
                    h[:3,3]=omega*dt/2
                    h[3,:3]=omega*dt/2
                    ev,vec=np.linalg.eig(h)
                    legs[label]=(vec*np.exp(-1j*ev))@np.linalg.inv(vec)
                for seq in sequences:
                    out=ordered(legs,seq)@np.r_[DARK[:,1],0.]
                    rows[seq]+=ww[ix]*ww[iy]*abs(out)**2
        return rows

    full=four_level(16)
    coarse=four_level(12)
    result["four_level_D2_thermal_finite_gap"]={}
    for seq,row in full.items():
        assert np.max(abs(row-coarse[seq]))<3e-9
        result["four_level_D2_thermal_finite_gap"][seq]={
            "unjumped_ground_and_excited_probabilities":row.tolist(),
            "probability_of_at_least_one_spontaneous_event":float(1-row.sum())}
    lower=full["abccab"][2]
    upper=full["cababc"][2]+1-full["cababc"].sum()
    alpha=math.asin(math.sqrt(lower))
    beta=math.asin(math.sqrt(upper))
    angle=math.acos(math.sqrt(params["reported_D2_preparation_fidelity"]))
    result["conditional_joint_preparation_test"]={
        "sufficient_squared_fidelity_threshold":math.cos((alpha-beta)/2)**2,
        "lower_for_abccab_at_joint_0_95":math.sin(alpha-angle)**2,
        "upper_for_cababc_at_joint_0_95":math.sin(beta+angle)**2}
    return result


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=2e-9,abs_tol=2e-12)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result=compute(json.loads((HERE/"inputs.json").read_text(encoding="utf8")))
    path=HERE/"results.json"
    if parser.parse_args().check:
        assert same(result,json.loads(path.read_text(encoding="utf8")))
        print("3410 tripod order, thermal populations, impulse and finite-gap bounds verified.")
    else:
        path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
