"""Independent finite-stroke fixed-charge/fixed-voltage balances and reversal test."""
import argparse
import json
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def round_tree(obj):
    if isinstance(obj,dict):
        return {k:round_tree(v) for k,v in obj.items()}
    if isinstance(obj,list):
        return [round_tree(v) for v in obj]
    if isinstance(obj,(float,np.floating)):
        return float(f"{obj:.11g}")
    return obj


def compute():
    spec=read(HERE/"independent_inputs.json")
    d=read(HERE/spec["main"])
    q=d["e_C"]*d["q_e"]
    e=d["e_C"]
    n=spec["test_count_magnitude"]
    charge=q*n
    cap0=d["collector_fF"]*1e-15
    area=d["moving_area_um2"]*1e-12
    gap=d["nominal_gap_nm"]*1e-9
    step=d["x_nm"]*1e-9
    eps_area=d["epsilon0_F_m"]*area
    def cap(x):
        return cap0-eps_area/gap+eps_area/(gap-x)
    cm,cp=cap(-step),cap(step)
    dc=cp-cm
    travel=2*step
    v=charge/cm
    def open_force(qload):
        return qload**2*dc/(2*cm*cp*travel)
    isolated=open_force(charge)
    clamped=dc*v*v/(2*travel)
    source_work=v*v*dc
    charged_w=v*(cp*v-charge)
    np.testing.assert_allclose(charged_w,source_work,rtol=1e-11,atol=0)
    np.testing.assert_allclose(clamped/isolated,cp/cm,rtol=1e-13)
    # Independent integration of F at actual local voltage, with fixed geometry.
    nodes,weights=np.polynomial.legendre.leggauss(20)
    dg=eps_area/(gap-step*nodes)**2
    np.testing.assert_allclose(weights @ ((charge/cap(step*nodes))**2*dg)/4,isolated,rtol=1e-11,atol=0)
    np.testing.assert_allclose(weights @ (v*v*dg)/4,clamped,rtol=1e-11,atol=0)
    cap_err=d["total_C0_rel_halfwidth"]
    diff_err=d["differential_capacitance_relative_halfwidth"]
    travel_err=d["stroke_relative_halfwidth"]
    em=cap_err*cap0+diff_err*abs(cm-cap0)
    ep=cap_err*cap0+diff_err*abs(cp-cap0)
    factor_lo=(1-diff_err)/(1+travel_err)*cm*cp/((cm+em)*(cp+ep))
    factor_hi=(1+diff_err)/(1-travel_err)*cm*cp/((cm-em)*(cp-ep))
    per_setting_err=d["force_difference_aN_halfwidth"]+d["source_residual_aN"]+d["hidden_force_aN"]
    # A fixed floating charge in the second node; C^{-1} is positive by square completion.
    def test_energy(Q,x):
        cs=0.5*cap0
        gamma=0.37+0.9*x/gap
        offs=4.3*e
        inv=np.array([[1/cap(x),gamma/cap(x)],[gamma/cap(x),gamma**2/cap(x)+1/cs]])
        assert np.linalg.eigvalsh(inv).min()>0
        charges=np.array([Q,offs])
        return charges@inv@charges/2+Q*(7e-6*x/gap)
    works=[test_energy(k*charge,-step)-test_energy(k*charge,step) for k in [-1,0,1]]
    even=(works[0]+works[2]-2*works[1])/(2*travel)
    np.testing.assert_allclose(even,isolated,rtol=1e-12,atol=0)
    offset_examples=[]
    for ne in spec["test_offset_in_elementary_e"]:
        delta=(open_force(charge+ne*e)-open_force(-charge+ne*e))*1e18
        offset_examples.append({"offset_e":ne,"signed_difference_force_aN":delta,
            "guaranteed_excludes_analog_null_given_registered_one_measurement_budget":
                bool(delta*factor_lo > 2*per_setting_err)})
    return round_tree({"endpoint_capacitances_fF":[cm*1e15,cp*1e15],
        "stroke_increase_at_fixed_V_in_e":(cp*v-charge)/e,
        "same_initial_V_microV":v*1e6,"isolated_endpoint_voltage_change_nV":(charge/cp-v)*1e9,
        "force_isolated_aN":isolated*1e18,"force_voltage_clamped_aN":clamped*1e18,
        "force_difference_aN":(clamped-isolated)*1e18,
        "source_work_on_sample_J":source_work,"source_work_over_h_MHz":source_work/d["h_Js"]/1e6,
        "voltage_clamp_mechanical_work_out_J":clamped*travel,
        "voltage_clamp_electrical_energy_increase_J":dc*v*v/2,
        "isolated_mechanical_work_out_J":isolated*travel,
        "isolated_electrical_energy_change_J":-isolated*travel,
        "conservative_cap_and_stroke_force_interval_aN":[isolated*factor_lo*1e18,isolated*factor_hi*1e18],
        "one_registered_force_setting_hard_halfwidth_aN":per_setting_err,
        "odd_offset_resolution_in_e_for_distinction_from_exact_zero":
            2*per_setting_err/(4*isolated*1e18)*charge/e/factor_lo,
        "offset_examples":offset_examples,"two_port_exact_even_force_aN":even*1e18,
        "shielded_counterexample_same_V_C_on_main_force_total_if_secondary_loaded_aN":2*isolated*1e18,
        "secondary_extra_force_at_counts_1_4_8_aN":[open_force(float(k)*q)*1e18 for k in [1,4,8]],
        "gap_between_isolated_and_double_force_hard_intervals_including_readout_aN":
            (2*factor_lo-factor_hi)*isolated*1e18-2*per_setting_err,
        "secondary_stored_energy_at_initial_endpoint_J":charge*charge/(2*cm)})


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    data=compute()
    if args.check:
        assert data==read(HERE/"independent_results.json")
        print("3769 isolated field work, source-clamped energy and reversal verified")
    else:
        print(json.dumps(data,indent=2,allow_nan=False))
