"""Two locally reflected probe quanta per station, real heat tickets and a clock comparison."""
import argparse
from decimal import Decimal, localcontext
import hashlib
import importlib.util
import json
from math import sqrt
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
INPUT=json.loads((HERE/"inputs.json").read_bytes())


def tidy(x):
    return round(float(x),11) or 0.0


def paid_provenance():
    cfg=json.loads((HERE/INPUT["star_parameters"]).read_bytes())
    beta=1/json.loads((HERE/INPUT["temperature"]).read_bytes())["k_B_T_over_link_stiffness"]
    old=importlib.util.spec_from_file_location("page",HERE/INPUT["star_instrument"])
    instrument=importlib.util.module_from_spec(old)
    old.loader.exec_module(instrument)
    h=np.zeros((4,4))
    h[:3,3]=h[3,:3]=-sqrt(cfg["squared_real_hopping_over_K_squared"])
    h[3,3]=cfg["hub_detuning_over_K"]
    e,u=np.linalg.eigh(h)
    p=np.exp(-beta*e)
    p/=sum(p)
    both=np.kron(u,u)
    prep=np.kron(p,p)
    previous=json.loads((HERE/INPUT["paid_heat"]).read_bytes())
    assert abs(p[0]**2-previous["prefill_probabilities"][0])<1e-10
    values={}
    for sign in [1,-1]:
        page0=both.T@instrument.pages(sign)[0]@both
        # Complete first and second star energy reads. Initial Gibbs is block-scalar;
        # final locally resolved energies commute with the original final total energy.
        joint=p[0]**2*np.dot(abs(page0[3,:])**2,prep)
        values[str(sign)]=tidy(joint)
    return {"probability_per_original_ready_pair":values,
            "neutral_A_B_individual_heat_over_K":[0,tidy(e[-1]-e[0])]}


def ratios(lightplus,mass,probe):
    """Local on-shell collinear reflection; E+pc increases by 2 epsilon each time."""
    x=lightplus
    echoes=[]
    for _ in range(2):
        reflected=probe*mass**2/(x*(x+2*probe))
        assert abs((mass**2/x-2*reflected)*(x+2*probe)-mass**2)<1e-12
        echoes.append(reflected/probe)
        x+=2*probe
    return echoes


def doppler_squared(d1,d2,side):
    # exp(-2 eta), before the two pulses or after the two pulses.
    return (d1*(1+d1/d2) if side=="before" else d2*(1+d2/d1))/2


def gamma_from_d(d):
    return (sqrt(d)+1/sqrt(d))/2


def intervals(echo,err,side):
    d1,d2=echo
    corners=[doppler_squared(d1+x,d2+y,side) for x in (-err,err) for y in (-err,err)]
    assert 0<min(corners)<=max(corners)<1
    return [gamma_from_d(max(corners)),gamma_from_d(min(corners))]


def signed_interval(local1,local2,high1,high2,r,er):
    dl=[local2[0]-local1[1],local2[1]-local1[0]]
    dh=[high2[0]-high1[1],high2[1]-high1[0]]
    assert dh[0]>0
    return ([dl[0]-(r+er)*dh[1],dl[1]-(r-er)*dh[0]],
            [dl[0]/dh[1],dl[1]/dh[0]])


def material(m,velocity_ratio,inputs,clock):
    mass=m["rest_energy"]
    u=m["local_potential_offset_in_rest_units"]
    probe=inputs["local_incident_probe_energy"]
    err=inputs["absolute_error_each_echo_ratio"]
    er=inputs["absolute_error_clock_ratio"]
    rows=[]
    low,high=[],[]
    for gamma_l in inputs["launch_local_gamma_after_low_radar"]:
        gamma_h=(gamma_l+u)/velocity_ratio
        row={}
        for label,g,side,target in [("L",gamma_l,"after",low),("H",gamma_h,"before",high)]:
            target_x=mass*(g+sqrt(g*g-1))
            echo=ratios(target_x-(4*probe if side=="after" else 0),mass,probe)
            central=gamma_from_d(doppler_squared(*echo,side))
            assert abs(central-g)<1e-12
            extracted_mass=4*probe*sqrt(doppler_squared(*echo,"before"))/(echo[0]/echo[1]-1)
            assert abs(extracted_mass/mass-1)<1e-10
            def recoil_mass(d1,d2):
                return 4*probe*sqrt(d1*d2*(d1+d2)/2)/(d1-d2)
            d1,d2=echo
            assert d1-d2>2*err
            mb=[recoil_mass(d1+err,d2-err),recoil_mass(d1-err,d2+err)]
            assert mb[0]<mass<mb[1]
            target.append(intervals(echo,err,side))
            row[label]={"local_echo_ratios":list(map(tidy,echo)),"gamma":tidy(central),
                        "rest_energy_from_finite_recoil":tidy(extracted_mass),
                        "rest_energy_hard_range_given_exact_incident_quantum":list(map(tidy,mb))}
        rows.append(row)
    interval,ratio_interval=signed_interval(low[0],low[1],high[0],high[1],clock,er)
    assert interval[0]<0<interval[1] and ratio_interval[0]>1
    held=rows[0]["H"]["gamma"]+(rows[2]["L"]["gamma"]-rows[0]["L"]["gamma"])/clock
    assert abs(held-rows[2]["H"]["gamma"])<2e-11
    # Conservative hard enclosure of the held-out upper g using only the first upper result.
    dl=(low[2][0]-low[0][1],low[2][1]-low[0][0])
    third_bounds=[high[0][0]+dl[0]/(clock+er),high[0][1]+dl[1]/(clock-er)]
    alternative=(rows[0]["H"]["gamma"]+
                 (rows[1]["L"]["gamma"]-rows[0]["L"]["gamma"])/
                 (clock*inputs["alternative_slope_ratio"]))
    assert not high[1][0]<=alternative<=high[1][1]
    third_loss=held-inputs["hidden_third_pass_energy_loss_over_m_c_squared_in_low_units"]/clock
    assert third_loss<third_bounds[0]
    return {"shots":rows,"first_two_residual_interval":list(map(tidy,interval)),
            "two_shot_ratio_interval":list(map(tidy,ratio_interval)),
            "third_upper_gamma_prediction_range":list(map(tidy,third_bounds)),
            "one_shot_matched_alternative_upper_gamma_second":tidy(alternative),
            "two_shot_matched_loss_upper_gamma_third":tidy(third_loss)}


def terrestrial(cfg):
    with localcontext() as ctx:
        ctx.prec=70
        c=Decimal(cfg["c_m_per_s"])
        v=[Decimal(t) for t in cfg["launch_speeds_m_per_s"]]
        red=Decimal(str(cfg["g_m_per_s2"]))*Decimal(cfg["height_m"])/c**2
        gs=[1/(1-(t/c)**2).sqrt() for t in v]
        interval=(gs[1]-gs[0])/(1+red)
        separation=red*interval
        max_error=separation/(4*(2+red))
        return {"lapse_minus_one":float(f"{red:.8g}"),"delta_gamma_high":float(f"{interval:.8g}"),
                "residual_separating_unit_slope":float(f"{separation:.8g}"),
                "each_gamma_error_for_disjoint_halfwidths_clock_exact":float(f"{max_error:.8g}"),
                "speed_error_at_100m_s_equivalent_m_per_s":float(f"{max_error*c*c/(v[1]*gs[1]**3):.8g}")}


def evaluate():
    clock=json.loads((HERE/INPUT["clock_model"]).read_bytes())["static"]["K"]
    return {"model_clock_ratio":clock,"actual_heat_selection":paid_provenance(),
            "independent_local_pulse_examples":{m["name"]:material(m,clock,INPUT,clock)
                                                 for m in INPUT["illustrative_materials"]},
            "terrestrial_nominal_sensitivity_only":terrestrial(INPUT["terrestrial_design_only"])}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    checking=parser.parse_args().check
    raw=(json.dumps(evaluate(),indent=2,ensure_ascii=False)+"\n").encode()
    out=HERE/"results.json"
    if checking:
        if out.read_bytes()!=raw:
            raise ValueError("Pair selection, local radar packets or clock holdout changed")
    else:
        out.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])
