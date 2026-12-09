"""Local parity preservation, finite charge and independent mechanical readouts."""
import argparse
import json
import math
from pathlib import Path
import numpy as np

BASE=Path(__file__).resolve().parent


def read(name):
    return json.loads((BASE/name).read_text(encoding="utf-8-sig"))


def run(d):
    src=read(d["load"])
    prior=read(d["clamp"])
    n=d["initial_pairs"]
    assert n==src["holdout_occupation"] and d["upper_even_n"]==n+1
    cap=src["capacitance_F"]
    assert math.isclose(cap,d["island_C_fF"]*1e-15)
    e,h=src["e_C"],src["h_Js"]
    unit_force=next(row["mean_stroke_force_aN"] for row in prior["rows"] if row["n"]==1)
    even_mix=unit_force*.5*(n*n+(n+1)**2)
    odd_force=unit_force*(n+.5)**2
    assert math.isclose(even_mix-odd_force,unit_force/4)
    charges=np.array([2*n,2*n+1,2*n+2],dtype=float)
    energies=(charges*e)**2/(2*cap)
    du=np.diff(energies)
    assert math.isclose((du[1]-du[0])/h,e**2/(h*cap),rel_tol=1e-11)
    # Algebra on the three material sectors (a link shift is still needed for Gauss' law).
    parity=np.diag([1.,-1.,1.])
    direct=np.array([[0.,0.,1.],[0.,0.,0.],[1.,0.,0.]])
    split=np.array([[0.,1.,0.],[1.,0.,1.],[0.,1.,0.]])
    assert np.linalg.norm(parity@direct-direct@parity)==0
    assert np.linalg.norm(parity@split-split@parity)>0
    delta_u=e/cap*1e6
    safe_threshold=delta_u/(2*(1+d["rel_C_half"]))-d["pickup_reference_abs_offset_uV"]
    worst_false=.5*math.erfc(safe_threshold/(math.sqrt(2)*d["pickup_sigma_uV"]))
    bad=d["arrival_and_bandwidth_unclassified_fraction_max"]
    upper=worst_false+bad
    lower=d["phase_or_half_voltage_holdout_design_odd_occupation"]*(1-2*worst_false)-bad
    half=(lower-upper)/2
    trials=math.ceil(math.log(d["family_cases"]/d["total_family_risk"])/(2*half**2))
    return {"base_and_intermediate_and_final_uV":list(charges*delta_u),
            "single_half_step_uV":delta_u,
            "incremental_electrostatic_substep_work_micro_eV":list(du/e*1e6),
            "substep_energy_spacing_over_h_MHz":(du[1]-du[0])/h*1e-6,
            "single_intermediate_mechanical_force_aN":odd_force,
            "mean_even_mixture_mechanical_force_aN":even_mix,
            "mechanical_difference_aN":even_mix-odd_force,
            "max_even_misclassification_Gaussian_before_failures":worst_false,
            "even_only_fraction_upper":upper,"quarter_odd_fraction_lower":lower,
            "example_independent_trials_one_sided_per_setting":trials,
            "illustrative_two_gap_frequency_GHz":2*d["al_gap_micro_eV_example"]*1e-6*e/h*1e-9,
            "physical_odd_sector_in_original_preparation":False}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    verify=parser.parse_args().check
    data=run(read("sector_inputs.json"))
    out=BASE/"sector_results.json"
    if verify:
        assert data==json.loads(out.read_text(encoding="utf-8"))
        print("even-sector algebra, split state, midpoint voltage/force and all-shot count checked")
    else:
        if out.exists():raise FileExistsError(out)
        out.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
