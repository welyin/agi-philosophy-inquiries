"""Finite two-frequency absorption, residual time averaging, and nested photon windows."""
import argparse
import cmath
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def finite_reference(n, p, phi):
    # Coordinate k counts photons in mode 1. Output rows have total n-1.
    k = np.arange(n+1)
    state = np.array([math.sqrt(math.comb(n,int(j))*p**j*(1-p)**(n-j))*
                      cmath.exp(1j*(n-j)*phi) for j in k])
    left = np.diag(np.sqrt(np.arange(1,n+1))) @ np.eye(n,n+1,k=1)
    right = np.diag(np.sqrt(np.arange(n,0,-1))) @ np.eye(n,n+1)
    result = {}
    for name,rho in [("coherent_fixed_N",np.outer(state,state.conj())),
                     ("dephased_same_energy_distribution",np.diag(abs(state)**2))]:
        first = np.trace(left @ rho @ left.T).real
        second = np.trace(right @ rho @ right.T).real
        cross = np.trace(left @ rho @ right.T.conj())
        coherence = abs(cross)/math.sqrt(first*second)
        assert abs(first-n*p) < 2e-12 and abs(second-n*(1-p)) < 2e-12
        assert np.allclose(rho.diagonal(),abs(state)**2)
        result[name] = {"mode_occupations":[first,second],"relative_coherence":coherence,
                        "conditional_Bell_fidelity_with_calibrated_phase_equal_rates":(1+coherence)/2,
                        "mean_k":np.dot(k,rho.diagonal()).real,
                        "var_k":np.dot((k-n*p)**2,rho.diagonal()).real}
    assert abs(result["coherent_fixed_N"]["relative_coherence"]-1) < 1e-12
    assert result["dephased_same_energy_distribution"]["relative_coherence"] == 0
    return result


def exact_one_photon():
    # Two input states and two drive frequencies, two emitted colours of polarization,
    # one common final ion. The two resonant pairs are energy-conserving swaps.
    u = np.eye(6,dtype=complex)
    for i,j in [(0,4),(3,5)]:
        u[i,i]=u[j,j]=0
        u[j,i]=u[i,j]=-1j
    assert np.allclose(u.conj().T@u,np.eye(6))
    # E(S)=0,E(S')=1, omega1=11,omega2=10, common D plus photon is 11.
    E = np.diag([11,10,12,11,11,11])
    assert np.allclose(u@E,E@u)
    K = np.column_stack((u[4:,0:2].sum(axis=1),u[4:,2:4].sum(axis=1)))/math.sqrt(2)
    assert np.allclose(K,-1j*np.eye(2)/math.sqrt(2))
    return {"success_each_input":float(np.trace(K.conj().T@K).real/2),
            "success_ideal_Bell_fidelity":float(abs(np.trace(K))**2/(2*np.trace(K.conj().T@K).real))}


def outside(f_wide,f_narrow,w):
    return (f_wide-w*f_narrow)/(1-w)


def calculate(d):
    ex=d["calcium_40_experiment"]
    fn,en=ex["process_fidelity_narrow"]
    fl,el=ex["process_fidelity_wide"]
    # Aggregate detection rates interpreted for equal mixture/Choi input, as stated in proof.
    p=ex["success_narrow_per_attempt"]
    wmax=p/ex["success_wide_strict_lower"]
    wmin=p # From the coarse upper bound p_wide<=1.
    rest = [outside(fl,fn,wmax),outside(fl,fn,wmin)]
    errs = [outside(fl-el,fn+en,wmax),outside(fl+el,fn-en,wmin)]
    assert errs[0]>.5
    # Endpoint dimensionality and regular windows in a calibrated rectangular-wavepacket test.
    width_us=ex["narrow_window_us"][1]-ex["narrow_window_us"][0]
    mismatch=ex["Larmor_Hz"]
    t=math.pi*mismatch*width_us*1e-6
    sinc_abs=abs(math.sin(t)/t)
    phases={}
    for name,V in [("short_window_process_fidelity",2*fn-1),("other_8_phase_scan",d["phase_scan_other_preparation"]["contrast"][0])]:
        phases[name]=V
    ref=d["finite_drive_test"]
    tensor=ex["individual_fidelities_S_Sprime_minus_plusi"][:2]
    zmax=max(item[0] for item in tensor)
    zmin=min(item[0] for item in tensor)
    looser_max=max(item[0]+item[1] for item in tensor)
    path_overlap=2*fn/zmax-1
    return {"correct_polarization_environment_at_common_Choi_normalization":{
              "right_fraction_without_assuming_equal_input_success":[zmin,zmax],
              "two_times_real_overlap_divided_by_total_weight":[2*fn-zmax,2*fn-zmin],
              "normalized_overlap_lower":path_overlap,
              "normalized_overlap_lower_one_marginal_width":2*(fn-en)/looser_max-1,
              "smaller_correct_path_fraction_among_correct_events_lower":(1-math.sqrt(1-path_overlap**2))/2},
            "nested_windows_if_same_Choi_denominator":{"narrow_fraction_of_wide_upper":wmax,
              "outside_narrow_fidelity_from_centres":rest,"outside_narrow_one_width_sensitivity":errs,
              "narrow_accepted_choi_overlap_per_attempt":p*fn,
              "wide_accepted_choi_overlap_per_attempt_strictly_above":ex["success_wide_strict_lower"]*fl,
              "other_window_exceeds_narrow_in_accepted_overlap_by_at_least":ex["success_wide_strict_lower"]*fl/(p*fn)-1},
            "time_and_work":{"12_6MHz_drive_photon_energy_difference_J":d["planck_J_s"]*mismatch,
              "uncompensated_2us_flat_intensity_visibility_after_constant_phase_alignment":sinc_abs,
              "corresponding_Bell_fidelity":(1+sinc_abs)/2,
              "minimum_visibility_in_simple_dephasing_branch_and_other_real_fringe":phases},
            "same_supply_two_predictions":finite_reference(ref["N"],ref["first_mode_probability"],ref["phase_rad"]),
            "exact_one_pump_photon":exact_one_photon()}


def tidy(value):
    if isinstance(value,dict): return {k:tidy(v) for k,v in value.items()}
    if isinstance(value,list): return [tidy(v) for v in value]
    if isinstance(value,(float,np.floating)): return float(format(value,".12g"))
    return value


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=tidy(calculate(json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))))
    rendered=json.dumps(result,ensure_ascii=False,indent=2,sort_keys=True)+"\n"
    out=HERE/"results.json"
    if args.check:
        if result!=json.loads(out.read_text(encoding="utf-8")):
            raise SystemExit("Stored results differ.")
    else:
        out.write_text(rendered,encoding="utf-8")
    print("1932 Raman transfer OK",hashlib.sha256(rendered.encode()).hexdigest()[:12])
