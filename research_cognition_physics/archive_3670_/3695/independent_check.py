"""One-excitation density matrix, two exactly local-identical phase channels and work storage."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def rows_thermal(out, temperatures, f, h, kb, length, base, pop):
    cold, hot = temperatures
    occupancy = [1/math.expm1(h*f/(kb*t)) for t in temperatures]
    dn = occupancy[1]-occupancy[0]
    out["thermal_occupation"] = occupancy
    out["heat_removed_from_430_mode_difference_J"] = 3*h*f*dn
    out["remaining_427_mode_heat_J"] = base["Q_clamped_J"]-3*h*f*dn
    out["work_infimum_per_3_fresh_thermal_buffers_J"] = [
        -3*kb*t*math.log1p(-math.exp(-h*f/(kb*t))) for t in temperatures]
    out["force_rows"] = []
    for entry in base["rows"]:
        alpha,beta = entry["alpha_beta"]
        dfdX = f*(alpha+3*beta)/(4*length)
        baseline = entry["thermal_force_aN"]+3*h*dfdX*dn*1e18
        extra = -h*dfdX*pop*1e18
        out["force_rows"].append({"alpha_beta": [alpha,beta],
            "hold_averaged_one_quantum_force_aN": extra,
            "thermal_force_difference_427_aN": baseline})


def calculate():
    cfg = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    dev = json.loads((HERE/"../3692/inputs.json").read_text(encoding="utf8"))
    base = json.loads((HERE/"../3692/results.json").read_text(encoding="utf8"))
    f0 = dev["f0_Hz"]
    lam = dev["lambda"]
    f = f0*math.sqrt(8*(1+4*lam))
    h = dev["Planck_Js"]
    kb = dev["Boltzmann_J_per_K"]
    g_Hz = cfg["swap_rate_Hz"]
    tau = 1/(4*g_Hz)
    t1 = cfg["common_population_lifetime_s"]
    hold = cfg["force_gate_after_swap_s"]
    eta = cfg["relative_phase_visibility"]
    # Basis |vac>,|A>,|B>,|R>. Coupler generator in ordinary Hz.
    Hgate = np.zeros((4,4))
    Hgate[1:3,1:3] = g_Hz*np.array([[1,-1],[-1,1]])
    eig, basis = np.linalg.eigh(Hgate)
    unitary = (basis*np.exp(-2j*math.pi*tau*eig)) @ basis.T
    psi = np.array([0,1,0,1])/math.sqrt(2)
    rho0 = np.outer(psi,psi)
    p = math.exp(-tau/t1)
    rho = p*unitary @ rho0 @ unitary.conj().T
    rho[0,0] += 1-p
    on_work = h*np.trace(rho0@Hgate).real
    off_work = -h*np.trace(rho@Hgate).real
    work = on_work+off_work
    bath = (h*f+on_work)*(1-p)
    assert abs(bath-(h*f*(1-p)+work))<1e-37
    hold_pop = p*(-math.expm1(-hold/t1))/(hold/t1)
    out = {"f_Hz": f,"survival_end_of_gate": p,
           "survival_end_of_force_read":p*math.exp(-hold/t1),"mean_occupation_during_force_read":hold_pop,
           "switch_on_work_J":on_work,"switch_off_work_J":off_work,"net_switch_work_J":work,
           "bath_energy_above_vacuum_during_gate_J":bath,"phase_channels":[]}
    for overlap in (eta,0.):
        output = np.zeros((4,4),complex)
        local = np.zeros(3)
        for c,z in itertools.product((-1,1), repeat=2):
            weight = (1+z*overlap)/4
            phases = np.array([1,c,c*z,c])
            output += weight*phases[:,None]*rho*phases[None,:]
            local += weight*phases[1:]
        assert np.max(abs(local))<1e-12
        np.testing.assert_allclose(output.diagonal(),[1-p,0,p/2,p/2],atol=3e-15,rtol=0)
        vis = 2*output[2,3].real
        np.testing.assert_allclose(vis,overlap*p,atol=3e-15,rtol=0)
        out["phase_channels"].append({"relative_overlap":overlap,"single_end_sign_means": [0,0,0],
          "partner_visibility_gate_end":vis,"unconditional_Bell_fidelity":(p+vis)/2})
    rows_thermal(out,dev["temperatures_K"],f,h,kb,dev["length_unit_m"],base,hold_pop)
    # Every axis of this finite 6-cell device has v=0,1,3,4. The v=0 winding is dark.
    earlier = json.loads((HERE/cfg["frequencies_for_calibration"]).read_text(encoding="utf8"))
    A, B, C = earlier["basis_force_coefficients_aN"]
    w = np.array([A-B/2+C/6,(B-C)/2,C/3])
    dn = out["thermal_occupation"][1]-out["thermal_occupation"][0]
    w[2] += 3*h*f*dn/(4*dev["length_unit_m"])*1e18
    shot_gain = -h*f*hold_pop/(4*dev["length_unit_m"])*1e18
    for entry in out["force_rows"]:
        u,v = entry["alpha_beta"]
        r = [u, u+2*v, entry["hold_averaged_one_quantum_force_aN"]/shot_gain]
        np.testing.assert_allclose(w @ r,entry["thermal_force_difference_427_aN"],rtol=1e-11)
    out["427_thermal_force_weight_at_v_1_3_4_aN"] = w.tolist()
    out["r4_halfwidth_from_1_aN_single_excitation_force"] = 1/abs(shot_gain)
    out["427_force_halfwidth_from_only_1_aN_r4_calibration_aN"] = abs(w[2]/shot_gain)
    return out


def check(result, ref):
    if isinstance(result,dict):
        assert result.keys()==ref.keys()
        for k,v in result.items():
            check(v,ref[k])
    elif isinstance(result,list):
        assert len(result)==len(ref)
        for v,w in zip(result,ref):
            check(v,w)
    else:
        np.testing.assert_allclose(result,ref,atol=0,rtol=1e-10)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calculate()
    if args.check:
        check(result,json.loads((HERE/"independent_results.json").read_text(encoding="utf8")))
        print("3695 partner channels, switch work, thermal force and holds verified")
    else:
        print(json.dumps(result,indent=2))
