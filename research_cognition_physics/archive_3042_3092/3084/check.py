"""Controlled rotor readout, using both the full 3083 graph and integer-mode tests."""
import argparse
import importlib.util
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def rotor_source():
    path = HERE.parent / "3083" / "check.py"
    spec = importlib.util.spec_from_file_location("material_rotor_3083",path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    params = json.loads(path.with_name("inputs.json").read_text(encoding="utf-8"))
    return (*module.operators(params),params)


def snapshot(spectra, time, ground_ports):
    states = []
    for values, vectors in spectra:
        states.append((vectors*np.exp(-1j*time*values))@vectors.conj().T[:,ground_ports])
    return states


def readable(k, angle):
    a = k*angle/2
    visibility = abs(math.cos(a))
    distinguishability = abs(math.sin(a))
    return {"k":k,"D":round(distinguishability,10),"sector_clock_guess_equal_prior":
            round((1+distinguishability)/2,10),"visibility":round(visibility,10),
            "balanced_partner_fidelity_without_phase_correction":round((1+math.cos(a)**2)/2,10),
            "balanced_partner_fidelity_after_known_phase_correction":round((1+visibility)/2,10),
            "qutrit_Choi_fidelity_after_known_phase_correction":round((5+4*visibility)/9,10)}


def run():
    config = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    design = config["design"]
    hops, rotor, ports, prior = rotor_source()
    p = prior["dimensionless"]
    assert math.isclose(p["cos_theta"],-13/27)
    er = p["rotor_constant_over_J"]
    assert math.isclose(er,2/9) and p["spin_states"]==[0,1,-1]
    kappa = (math.sqrt(340)-2)/9
    tstar = 9*math.pi/2
    omega = design["ratio_clock_bare_energy_to_J"]
    spectra = []
    clock_occupation = np.diag(rotor/er)
    for n in (0,1):
        material = hops+np.diag(rotor)+n*kappa*clock_occupation
        spectra.append(np.linalg.eigh(material))
    targets = [3*len(rotor)//4+i for i in ports]
    phase_angle = math.pi*(math.sqrt(340)-2)
    rows = []
    peaks = []
    for k in range(1,design["max_odd_k"]+1,2):
        info = readable(k,phase_angle)
        peaks.append(info)
        if k in (1,3,5,11):
            rows.append(info)
    best = max(peaks,key=lambda x:x["D"])
    worst = min(peaks,key=lambda x:x["D"])
    exact_grid = sorted({1,2,3,best["k"],worst["k"]})
    for k in exact_grid:
        states = snapshot(spectra,k*tstar,ports)
        output = targets if k%2 else ports
        for n,mat in enumerate(states):
            ideal = np.zeros_like(mat)
            ideal[output,np.arange(3)] = (-1)**k*np.array([1]+[np.exp(-1j*n*k*phase_angle)]*2)
            assert np.linalg.norm(ideal-mat)<2e-10
        # Include the calibrated free clock phase; it cancels from trace distance.
        local = [np.array([states[0][output[i],i], np.exp(-1j*omega*k*tstar)*states[1][output[i],i]])
                 /math.sqrt(2) for i in range(3)]
        assert abs(abs(np.vdot(local[0],local[1]))-abs(math.cos(k*phase_angle/2)))<2e-10
        rel = np.angle(np.vdot(local[0],local[1]))
        align = np.exp(-1j*rel)
        choi_f = np.linalg.norm((local[0]+align*local[1]+align*local[2])/3)**2
        assert abs(choi_f-(5+4*abs(math.cos(k*phase_angle/2)))/9)<2e-10
    at_half = snapshot(spectra,tstar/2,ports)
    balance = []
    for n,mat in enumerate(at_half):
        vec = mat[:,1]
        e_rotor = float(abs(vec)**2 @ rotor)
        e_read = float(n*kappa*np.vdot(vec,clock_occupation@vec).real)
        e_bond = float(np.vdot(vec,hops@vec).real)
        assert abs(e_rotor+e_read+e_bond)<1e-12
        balance.append({"clock_n":n,"intermediate_arm_probability":round(e_rotor/(4*er),10),
                        "rotor_energy_J":round(e_rotor,10),"interaction_energy_J":round(e_read,10),
                        "bond_energy_J":round(e_bond,10)})
    eps = design["output_window_halfwidth_in_hbar_over_J"]
    lowest = 1.
    for dt in np.linspace(-eps,eps,21):
        for mat in snapshot(spectra,tstar+dt,ports):
            lowest = min(lowest,min(abs(mat[targets,np.arange(3)])**2))
    assert lowest>=1-2*eps**2-1e-12
    pairs = [(u,v) for u in range(1,40) for v in range(1,u) if u*u-v*v==39]
    assert pairs==[(8,5),(20,19)]
    return {"round":3084,"integers":pairs,"second_rotor_constant_over_J":math.sqrt(340)/9,
        "clock_rotor_coupling_over_J":kappa,"clock_free_gap_over_J":omega,
        "branch_phase_mod_2pi":phase_angle%(2*math.pi),"time_J_t_over_hbar":tstar,
        "first_time_for_3083_J_over_h_s":tstar/(2*math.pi*prior["acoustic"]["J_over_h_Hz"]),
        "selected_odd_returns":rows,"best_clock_among_first_odd_returns_to_101":best,
        "least_clock_among_first_odd_returns_to_101":worst,
        "half_time_energy_balance_for_nonzero_label":balance,
        "timing_certificate":{"half_window_in_hbar_over_J":eps,
            "all_states_delivery_probability_lower":1-2*eps**2,
            "sampled_branch_minimum":round(float(lowest),12),
            "maximum_single_clock_trace_distance_from_ideal_in_clock_frame":math.sqrt(2)*eps},
        "direct_clock_model_includes_a_propagating_field":False}


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    if isinstance(a,float):
        return math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-12)
    return a==b


if __name__=="__main__":
    cmd=argparse.ArgumentParser()
    cmd.add_argument("--check",action="store_true")
    verify=cmd.parse_args().check
    new=run()
    path=HERE/"results.json"
    if verify:
        if not close(new,json.loads(path.read_text(encoding="utf-8"))):
            raise SystemExit("3084 saved joint clock results differ")
        print("3084 autonomous clock and entangled-transfer checks passed")
    else:
        path.write_text(json.dumps(new,indent=2)+"\n",encoding="utf-8")
