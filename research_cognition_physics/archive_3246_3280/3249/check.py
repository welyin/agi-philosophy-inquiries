"""Round 3249. Units and Raman inventory from 2932. All pulse steps are physical."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def low(d, j):
    return (d - np.hypot(d, 2*j))/2


def occupancy(d, j):
    return (1 - d / np.hypot(d, 2*j))/2


def cross(values):
    return values[3] - values[1] - values[2] + values[0]


def stationary(delta, j, a, b, q):
    energies = np.array([0, a, b, a+b])
    d = delta+energies
    f = low(d, j)
    n = occupancy(d, j)
    for i,x in enumerate(d):
        values, vectors = np.linalg.eigh([[0,j],[j,x]])
        assert np.isclose(values[0], f[i])
        assert np.isclose(abs(vectors[1,0])**2, n[i])
    # Recover double-readout from only blank and two solo shifts, once J is calibrated.
    inferred_gap = f[1:3]-j*j/f[1:3]-(f[0]-j*j/f[0])
    predicted_double = low(delta+inferred_gap.sum(),j)
    assert abs(predicted_double-f[3]) < 2e-15
    tilt = float(cross(f))
    modulus = lambda x: 2*j*j / np.hypot(x, 2*j)**3
    assert a*b*modulus(d[-1])-1e-14 <= -tilt <= a*b*modulus(d[0])+1e-14
    return {"delta":delta, "f":f.tolist(), "on_probabilities":n.tolist(),
            "solo_clock_scales":[(f[1]-f[0])/a,(f[2]-f[0])/b],
            "A_scale_with_B_up":(f[3]-f[2])/a,
            "common_infinitesimal_scale":n[0], "connected_energy":tilt,
            "connected_magnitude_bounds":[a*b*modulus(d[-1]),a*b*modulus(d[0])],
            "solo_derived_double":predicted_double, "hold_for_pi":math.pi/abs(tilt),
            "adiabatic_ramp_support_impulses":(q*n).tolist(),
            "shared_switch_excess_impulse_vs_blank_for_both":q*(n[3]-n[0]),
            "joint_on_probability_from_solo_linearization":n[1]+n[2]-n[0]}


def staircase(delta, jmax, a, b, momentum, kick, mass, config, hold):
    d = delta + np.array([0, a, b, a+b])
    nsteps = config["physical_staircase_segments"]
    duration = config["ramp_duration"]
    dt = duration/nsteps
    unitary = np.broadcast_to(np.eye(2,dtype=complex),(4,2,2)).copy()
    schedule = jmax*(1-np.cos(np.pi*(np.arange(nsteps)+0.5)/nsteps))/2
    for j in schedule:
        splitting = np.hypot(d, 2*j)
        sn = -1j*np.sin(dt*splitting/2)/splitting
        cs = np.cos(dt*splitting/2)
        gate = np.zeros_like(unitary)
        gate[:,0,0] = cs - d*sn
        gate[:,1,1] = cs + d*sn
        gate[:,0,1] = gate[:,1,0] = 2*j*sn
        unitary = np.exp(-1j*dt*d/2)[:,None,None] * (gate @ unitary)
    assert np.max(abs(unitary.conj().transpose(0,2,1)@unitary-np.eye(2))) < 2e-12
    up = unitary[:,:,0]
    leaks, returns, hold_zero, phase_errors = [], [], [], []
    for x, u in zip(d,unitary):
        val, vec = np.linalg.eigh([[0,jmax],[jmax,x]])
        coefficients = vec.T @ u[:,0]
        leak = abs(coefficients[1])**2
        leaks.append(leak)
        amplitudes = []
        for dwell in [0,hold]:
            v = u.T @ (vec @ (np.exp(-1j*dwell*val)*coefficients))
            reference = np.exp(2j*np.angle(coefficients[0])-1j*dwell*val[0])
            assert np.real(reference.conjugate()*v[0]) >= 1-2*leak-3e-12
            assert abs(v[1])**2 < 4*leak+3e-12
            amplitudes.append(v)
        hold_zero.append(abs(amplitudes[0][1])**2)
        returns.append(abs(amplitudes[1][1])**2)
        phase_errors.append(np.angle(amplitudes[1][0]/amplitudes[0][0]*np.exp(1j*hold*val[0])))
    n = abs(up[:,1])**2
    j_work = np.array([np.vdot(v, np.array([[0,jmax],[jmax,x]])@v).real for x,v in zip(d,up)])
    assert np.allclose(j_work, low(d,jmax) + np.array(leaks)*np.hypot(d,2*jmax), atol=4e-12)
    return {"leak_into_high_dressed_branch":leaks, "actual_on_probabilities_end_up":n.tolist(),
            "mechanical_impulse_end_up":(kick*n).tolist(),
            "support_kinetic_energy_gain_up":(((momentum*kick+kick*kick/2)/mass)*n).tolist(),
            "switching_work_on_joint_system_up":j_work.tolist(),
            "failed_switch_return_without_hold":hold_zero, "failed_switch_return_at_pi":returns,
            "protocol_work_after_pi_return":(d*np.array(returns)).tolist(),
            "phase_bias_with_blank_subtraction_rad":phase_errors,
            "connected_phase_error_rad":cross(phase_errors),
            "arbitrary_partner_joint_fidelity_lower":(1-2*max(leaks))**2}


def calculate(config):
    material = json.loads((HERE/config["exchange_material"]).read_bytes())
    comparison = json.loads((HERE/config["comparison_material"]).read_bytes())
    a = comparison["holdout_detuning"]
    b = max(comparison["calibration_added_detunings"])
    j = material["origin_resonant_half_gap"]
    mass = material["support_mass"]
    unit_p = 2*np.pi*material["hbar"]/material["length"]
    q = unit_p*(material["positive_beam_mode"]-material["negative_beam_mode"])
    p = unit_p*config["prepared_momentum_mode"]
    delta = p*q/mass
    first = stationary(delta,j,a,b,q)
    alt = stationary(unit_p*config["alternate_momentum_mode"]*q/mass,j,a,b,q)
    run = staircase(delta,j,a,b,p,q,mass,config,first["hold_for_pi"])
    eps_j = material["origin_half_gap_error"]
    eps_delta = material["net_differential_detuning_error"]
    bound = math.expm1((2*eps_j+.75*eps_delta)/(j-eps_j))
    return {"round":3249,"clock_gaps":[a,b],"J":j,"q":q,"primary":first,"other_momentum":alt,
            "two_independent_switches_connected_energy":0.0,"protocol":run,
            "fractional_connected_energy_bound_for_two_common_calibrations":bound}


def clean(x):
    if isinstance(x,dict):
        return {k:clean(v) for k,v in x.items()}
    if isinstance(x,list):
        return [clean(v) for v in x]
    if isinstance(x,(float,np.floating)):
        return float(format(x,".11g"))
    return x


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--check",action="store_true")
    check = args.parse_args().check
    out = clean(calculate(json.loads((HERE/"inputs.json").read_bytes())))
    file = HERE/"results.json"
    if check:
        def compare(x,y):
            if isinstance(x,dict):
                return x.keys()==y.keys() and all(compare(x[k],y[k]) for k in x)
            if isinstance(x,list):
                return len(x)==len(y) and all(compare(a,b) for a,b in zip(x,y))
            return math.isclose(x,y,rel_tol=2e-9,abs_tol=3e-13)
        assert compare(out,json.loads(file.read_bytes()))
        print("3249 OK")
    else:
        file.write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
