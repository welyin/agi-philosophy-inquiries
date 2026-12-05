"""Two flux-sensitive electronic records on separately compensated tree links."""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def calculate():
    cfg = read(HERE / "inputs.json")
    def source(key):
        return read(HERE / cfg[key])
    old = source("trap")
    joint = source("joint")
    weak = source("weak")
    pmin,pmax = source("colour")["one_way_all_trials_probability_interval"]
    flag_cap = pmax + source("relay")["preparation_instrument_half_diamond_error"]
    qp = cfg["probe_charge_units"]
    live = cfg["deposited_charge_units"]
    lam = old["lambda"]
    def edge_energy(flux):
        return lam*flux*(flux-live)
    gap = edge_energy(qp)-edge_energy(0)
    assert math.isclose(edge_energy(live+qp)-edge_energy(live),0,abs_tol=1e-20)
    assert math.isclose(edge_energy(0),edge_energy(live))
    cross = edge_energy(live+2*qp)-2*edge_energy(live+qp)+edge_energy(live)
    s = joint["trial_weak_per_e"]
    b = joint["rescaled_background"]
    dp = weak["flavor_probability_error"]
    rel = weak["relative_accepted_operator_error"]
    arms = {}
    for name, reduction, jitter in (
        ("original_hop",1,cfg["original_sample_error_s"]),
        ("slower_hop",cfg["slow_hop_ratio"],cfg["slow_sample_error_s"])):
        g = old["g"]*reduction
        tau = math.pi*old["hbar_GeV_s"]/(2*g)
        detuning = cfg["live_detuning_bound_over_g"] * g
        off = 4*g*g/((gap-detuning)**2+4*g*g)
        # At signal arrival the unknown vacuum wait leaves in-port weight <= off.
        phase = g*jitter/old["hbar_GeV_s"]
        r = detuning / (2*g)
        width = phase + (math.pi/2+phase)*r*r/(math.sqrt(1+r*r)+1)
        miss = (math.hypot(math.sin(width), r) + math.sqrt(off))**2
        local_hit = (1-miss)*(1-cfg["local_false_negative_given_in"])
        hit = 2*local_hit - 1  # Union bound, even with correlated live read errors.
        dark_each = off+(1-off)*cfg["local_false_positive_given_out"]
        dark = flag_cap*dark_each**2
        assert hit > 0.99 and dark < b
        budgets = {}
        for k,run in joint["conditions_by_flight"].items():
            f = run["vacuum_antimu_to_antie"]
            gamma = s*(dp+(f+dp)*((1+rel)**2-1))
            cap = 4*(1+rel)**2*(f+dp)*s
            one_menu_error = cap*joint["shared_state_error"] + pmax*gamma
            late_upper = pmax*f*s+one_menu_error
            lower = pmin*f*s/2 - 2*one_menu_error - (1-hit)*late_upper - 2*b
            assert lower > 0
            budgets[k] = {"ideal_late_upper_with_science_error":late_upper,
                          "all_starts_late_minus_early_lower":lower}
        arms[name] = {"g_GeV":g, "sampling_delay_s":tau, "one_empty_edge_population_envelope":off,
                      "all_starts_one_empty_click_envelope":flag_cap*off,
                      "all_starts_two_ideal_empty_click_envelope":flag_cap*off**2,
                      "all_starts_two_empty_click_with_read_noise":dark,
                      "background_left_for_other_sources":b-dark,
                      "live_double_hit_lower":hit, "detuning_bound_GeV":detuning, "shared_edge_live_double_hit_upper":8*g*g/(cross*cross),
                      "flight_prediction":budgets}
    return {"unit_charge_energy_GeV":lam,"off_resonant_gap_GeV":gap,"shared_edge_cross_GeV":cross,
            "background_quota":b,"colour_flag_upper":flag_cap,"arms":arms}

def matches(x,y):
    if isinstance(x,dict):
        return x.keys()==y.keys() and all(matches(v,y[k]) for k,v in x.items())
    return math.isclose(x,y,rel_tol=2e-13,abs_tol=1e-90)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calculate()
    path=HERE/"results.json"
    if args.check:
        assert matches(result,read(path))
    else:
        path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    for name, row in result["arms"].items():
        print(name, row["live_double_hit_lower"], row["all_starts_two_empty_click_with_read_noise"])
