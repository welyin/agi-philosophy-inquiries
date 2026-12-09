"""Conditional two-edge writes to one thermal oscillator with a finite ring-down time."""
import argparse
import json
import math
from pathlib import Path
from statistics import NormalDist

HERE = Path(__file__).resolve().parent

def evaluate(design, occupation, linewidth, efficiency, decision_error):
    f = design["mode_frequency_Hz"]
    gap = design["gap_in_mode_periods"] / f
    gamma = 2*math.pi*linewidth
    lost_per_final_quantum = math.expm1(gamma*gap)
    minimum_visibility = design["minimum_pair_visibility"]
    signal_scale = (1 + 2*efficiency*occupation) / efficiency
    z = -NormalDist().inv_cdf(decision_error)
    hom = signal_scale*z*z
    required = signal_scale*(-math.log(4*decision_error*(1-decision_error)))
    max_allowed = -2*math.log(minimum_visibility)/((2*occupation+1)*lost_per_final_quantum)
    def output(signal):
        bath = signal*lost_per_final_quantum
        visibility = math.exp(-0.5*(2*occupation+1)*bath)
        return {"signal_quanta":signal, "pair_visibility":visibility,
                "entanglement_fidelity":(1+visibility)/2,
                "excess_bath_quanta_early_minus_late":bath,
                "excess_early_minus_late_J":bath*design["h_Js"]*f,
                "gap_limit_us":1e6*math.log1p(-2*math.log(minimum_visibility)/((2*occupation+1)*signal))/gamma}
    result = {"gap_us":1e6*gap,"mode_energy_survival":math.exp(-gamma*gap),
              "maximum_signal_quanta_for_visibility":max_allowed,
              "homodyne":output(hom),"any_pointer_measurement_necessary_bound":output(required)}
    assert required <= hom and 0 < result["mode_energy_survival"] <= 1
    assert abs(NormalDist().cdf(-math.sqrt(hom/signal_scale))-decision_error)<1e-12
    return result

def rounded(item):
    if isinstance(item,dict):
        return {k:rounded(v) for k,v in item.items()}
    return float(format(item,".10g"))

def run():
    d = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))["design"]
    box = d["optimistic_box"]
    p = d["maximum_decision_error"]
    n, xi = d["thermal_occupation"], d["receiver_efficiency"]
    main = evaluate(d,n,d["energy_decay_rate_divided_by_2pi_Hz"],xi,p)
    optimistic = evaluate(d,box["thermal_occupation"],box["energy_decay_rate_divided_by_2pi_Hz"],box["receiver_efficiency"],p)
    alternative = evaluate(d,n,d["alternative_linewidth_Hz"],xi,d["operating_point_design_error"])
    assert optimistic["any_pointer_measurement_necessary_bound"]["pair_visibility"] < d["minimum_pair_visibility"]
    assert alternative["homodyne"]["pair_visibility"]-d["plan_systematic_budget"]["visibility_absolute"] > d["minimum_pair_visibility"]
    assert d["operating_point_design_error"]+d["plan_systematic_budget"]["error_absolute"] < p
    return rounded({"nominal":main,"best_corner_in_declared_box":optimistic,
                    "hypothetical_low_loss_homodyne_operating_point":alternative})

if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    result = run()
    destination = HERE/"results.json"
    if args.check:
        assert result == json.loads(destination.read_text(encoding="utf8"))
        print("3855 ringdown, information and energy checks match")
    else:
        destination.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
