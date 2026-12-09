"""Brass/lead complex response envelope, alias test, and finite-dwell identifiability."""
import argparse
import cmath
import hashlib
import itertools
import json
import math
import statistics
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def sector_radius(rmin, rmax, angle):
    return max(abs(r*cmath.exp(1j*angle)-1) for r in (rmin,rmax))


def branch_gap(turn, ratio_range, theta_deg):
    """Distance in degrees from the closed predicted phase interval to 360 Z."""
    values = [ratio*(360*turn + sign*theta_deg)
              for ratio,sign in itertools.product(ratio_range, (-1,1))]
    lo,hi = min(values),max(values)
    first = math.ceil(lo/360)*360
    if first<=hi:
        return 0.0
    return min(first-hi,lo-(first-360))


def dwell(tau, d, window):
    """Contrast between means in the last window of two periodic steady-state dwells."""
    a = math.exp(-d/tau)
    avg_transient = math.exp(-(d-window)/tau)*(-math.expm1(-window/tau))*tau/window
    return {"endpoint":(1-a)/(1+a), "tail_mean":1-2*avg_transient/(1+a)}


def calculate(inputs):
    screen, design = inputs["intervention"], inputs["design"]
    b,p,da,theta_deg=[screen[k] for k in ("brass_m","lead_m","fractional_magnitude_window","phase_window_deg")]
    theta=math.radians(theta_deg)
    g,eta,atten,small=[design[k] for k in ("grav_fraction_in_phase_min","differential_other_force_bound",
                                           "test_attenuation","hidden_fraction")]
    # Upper corners of the two independent sectors give the exact outer moduli.
    fractions=[1-da,1+da]
    response_limit=sector_radius(*fractions,theta)
    ratio_radius=sector_radius(fractions[0]/fractions[1],fractions[1]/fractions[0],2*theta)
    ratio=p/b
    e=design["thickness_allowance_m"]
    uncertain=((p-e)/(b+e),(p+e)/(b-e))
    turns=range(design["alias_search_count"]+1)
    nominal=[m for m in turns if branch_gap(m,(ratio,ratio),theta_deg)<=theta_deg]
    possible=[m for m in turns if branch_gap(m,uncertain,theta_deg)<=theta_deg]
    assert nominal==[0,9,18]
    assert abs(branch_gap(1,(ratio,ratio),theta_deg)-39.4444444444)<1e-8
    assert branch_gap(1,uncertain,theta_deg)>25 and len(possible)>len(nominal)
    assert 1-da<=1-small*atten<=1+da
    # Same observed normalized signals for two different physical decompositions.
    t=1-atten
    cancellation=(1-g)+g*(1-t)  # support contribution in the shielded case
    assert abs(g*t+cancellation-1)<1e-14
    hist=load(ROOT/inputs["historical_data"])["records"]
    tau=[2*r["quality_factor"]/r["omega_rad_s"] for r in hist]
    width=[r["omega_rad_s"]/(4*math.pi*r["quality_factor"]) for r in hist]
    middle=statistics.median(tau)
    prev_d,tail=design["previous_step_s"],design["previous_tail_window_s"]
    detune=[f*math.tan(theta)*1e6 for f in width]
    slope=abs(load(ROOT/inputs["temperature_fit"])["slope_Hz_per_K"])
    scenarios={str(d):dwell(middle,d,d) for d in design["half_dwell_s"]}
    # Independent integration of many alternating dwells for a representative case.
    d=design["half_dwell_s"][1]
    steps=1600
    factor=math.exp(-d/(steps*middle))
    x=0
    for cycle in range(35):
        bins=[]
        for target in (1,0):
            samples=[]
            for _ in range(steps):
                y=target+(x-target)*factor
                samples.append((x+y)/2)
                x=y
            bins.append(statistics.mean(samples))
    assert abs((bins[0]-bins[1])-scenarios[str(d)]["tail_mean"])<5e-8
    return {
        "screen_summary_approx_windows":{
            "max_abs_normalized_complex_change":response_limit,
            "max_abs_ratio_of_two_normalized_responses_minus_one":ratio_radius,
            "ratio_magnitude_range":[fractions[0]/fractions[1],fractions[1]/fractions[0]],
            "ratio_phase_abs_max_deg":2*theta_deg},
        "conditional_common_effective_propagation":{
            "predicted_lead_amplitude_min_from_brass":(1-da)**ratio,
            "lead_phase_abs_limit_near_each_alias_from_brass_deg":ratio*theta_deg,
            "single_brass_turn_lead_nearest_zero_gap_nominal_deg":branch_gap(1,(ratio,ratio),theta_deg),
            "single_brass_turn_lead_nearest_zero_gap_example_tolerance_deg":branch_gap(1,uncertain,theta_deg),
            "compatible_nonnegative_brass_turns_through_max_nominal":nominal,
            "compatible_nonnegative_brass_turns_example_tolerance":possible,
            "nominal_common_alias_spacing_rad_per_m":2*math.pi/.01,
            "nominal_halfwidth_rad_per_m":theta/p,
            "nominal_passive_max_attenuation_per_m":-math.log(1-da)/p},
        "grav_fraction_design":{"simple_pure_attenuation_exclusion_above_at_fixed_floor":(da+eta)/g,
            "minimum_other_increment_to_hide_test_at_fixed_floor":max(0,g*atten-da),
            "weak_gravity_fraction_same_transfer_ratio":1-small*atten,
            "same_observation_exact_cancellation_in_units_of_bare_signal":cancellation-(1-g)},
        "archived_unshielded_beam":{"count":len(hist),"tau_amplitude_s_range":[min(tau),max(tau)],
            "tau_median_s":middle,"hypothetical_dwell_response_fractions":scenarios,
            "mechanical_tail_fraction_if_old_sweep_timing_used_range":
                 [min(dwell(t,prev_d,tail)["tail_mean"] for t in tau),
                  max(dwell(t,prev_d,tail)["tail_mean"] for t in tau)],
            "one_state_detuning_uHz_for_half_degree_range":[min(detune),max(detune)],
            "temperature_mK_equivalent_for_half_degree_range":[min(detune)*1e-3/slope,max(detune)*1e-3/slope]}}


def stable(v):
    if isinstance(v,float):
        return float(f"{v:.10g}")
    if isinstance(v,list):
        return list(map(stable,v))
    if isinstance(v,dict):
        return {k:stable(x) for k,x in v.items()}
    return v


def original(xml_path, archived):
    data=xml_path.read_bytes()
    assert hashlib.sha256(data).hexdigest()==archived["sha256"]
    raw=ET.fromstring(data)
    raw_pairs=[(float(r.findtext("BendingVelocity/SDOFfit/Parameters/Q/value")),
                float(r.findtext("BendingVelocity/SDOFfit/Parameters/omega0/value"))) for r in raw]
    assert sorted(raw_pairs)==sorted((v["quality_factor"],v["omega_rad_s"]) for v in archived["records"])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--source-xml",type=Path)
    args=parser.parse_args()
    inp=load(ROOT/"inputs.json")
    if args.source_xml:
        original(args.source_xml,load(ROOT/inp["historical_data"]))
    out=stable(calculate(inp))
    dest=ROOT/"results.json"
    if args.check:
        assert load(dest)==out
    else:
        with dest.open("x",encoding="utf8",newline="\n") as stream:
            stream.write(json.dumps(out,indent=2)+"\n")
    print("3838 shield sectors, alias and dynamic response checked")
