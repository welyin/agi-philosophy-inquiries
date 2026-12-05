"""Witnesses and analytic bounds for the three-receipt central-to-exterior relay."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def eta_for_time(s, c):
    # Branch 0 <= eta < pi, before shell focusing.
    lo, hi = 0., math.pi
    for _ in range(64):
        mid = (lo+hi)/2
        if mid+math.sin(mid) < 2*s*math.sqrt(c):
            lo = mid
        else:
            hi = mid
    return (lo+hi)/2


def core_handoff(c, mirror, delay, x):
    root = math.sqrt(c)
    time = lambda eta: (eta + math.sin(eta)) / (2*root)
    emission_s = time(2*math.asin(root*mirror)) + delay
    emission_angle = eta_for_time(emission_s,c)
    reception_angle = emission_angle + math.asin(root*x)
    return emission_s, time(reception_angle), x*(1+math.cos(reception_angle))/2


def light_bound(start, end, cap):
    return end-start+cap*math.log((end-cap)/(start-cap))


def central_deadline(s_handoff, r_handoff, station, cap, time_unit):
    """Common-start upper time for any externally augmented cap < r_handoff."""
    if cap >= r_handoff:
        raise ValueError("ADM budget reaches the certified inner handoff radius")
    inner_time = s_handoff / (1-cap/r_handoff)
    return time_unit * (inner_time + light_bound(r_handoff,station,cap))


def main():
    cfg = read(HERE / "inputs.json")
    old_geometry = read(HERE/cfg["source_geometry"])
    old_wall = read(HERE/cfg["wall_parameters"])
    transfer = read(HERE/cfg["operational_transfer"])["refitted_material_faster_gate"]
    assert old_geometry["baseline_wall_center_over_core"] == cfg["wall_center_over_core"]
    k = old_wall["wall_inverse_length_eV"]
    hbar=6.582119569e-16
    unit_s=hbar/k
    r_m=299792458*unit_s
    gate=transfer["four_port_gate_time_s"]
    x=cfg["handoff_comoving_x"]
    d=cfg["collector_areal_radius_over_core"]
    wall_r=[cfg["wall_center_over_core"]+sign*math.log(3)/2 for sign in (-1,1)]
    # Uniform proof over mirror, compactness and launch timing boxes.
    c_sup=max(cfg["nominal_core_compactness"])+cfg["core_compactness_error"]
    mirror_sup=cfg["mirror_radius_fraction"]*(1+cfg["mirror_relative_error"])
    delay_sup=(gate+cfg["extra_central_launch_delay_s"])/unit_s
    # Echo time <= 2*mirror; da/ds gives eta upper using the largest compactness.
    emission_sup=2*mirror_sup+delay_sup
    eta_emit_sup=eta_for_time(emission_sup,c_sup)
    ch=math.asin(math.sqrt(c_sup)*x)
    # In the homogeneous core ds/dx=a/sqrt(1-C x²) <= 1/sqrt(1-Csup x²).
    handoff_sup=emission_sup + ch/math.sqrt(c_sup)
    eta_sup=eta_for_time(handoff_sup,c_sup)
    a_inf=(1+math.cos(eta_sup))/2
    safe_r=x*a_inf
    first_ingress=(cfg["scalar_first_support_over_core"]-x)*a_inf
    assert first_ingress>handoff_sup
    assert eta_emit_sup+ch < math.pi
    nodes, weights=leggauss(48)
    seeds=[]
    for c in cfg["nominal_core_compactness"]:
        # All true masses and times of this preparation are bracketed by these suprema.
        c_plus=c+cfg["core_compactness_error"]
        cap=c_plus*cfg["dust_taper_mass_ratio"]+cfg["total_external_compactness_allowance"]
        nominal=core_handoff(c,cfg["mirror_radius_fraction"],gate/unit_s,x)
        for cm in np.linspace(c-cfg["core_compactness_error"],c_plus,15):
            for mirror_factor in (1-cfg["mirror_relative_error"],1+cfg["mirror_relative_error"]):
                _, sh, rh=core_handoff(cm,cfg["mirror_radius_fraction"]*mirror_factor,delay_sup,x)
                assert sh <= handoff_sup and rh >= safe_r
        assert safe_r>cap
        incoming_t=handoff_sup/(1-cap/safe_r)
        outward_t=light_bound(safe_r,d,cap)
        # Exact integral check in log-radius away from its pole.
        lo,hi=math.log(safe_r-cap),math.log(d-cap)
        y=(lo+hi)/2+(hi-lo)*nodes/2
        quadrature=(hi-lo)/2*float(weights@(np.exp(y)+cap))
        assert abs(quadrature-outward_t)<2e-12
        wall_times=[cfg["wall_read_and_launch_proper_time_s"]/(1-cap/r)
                    +unit_s*light_bound(r,d,cap) for r in wall_r]
        central=central_deadline(handoff_sup,safe_r,d,cap,unit_s)
        assert abs(central-unit_s*(incoming_t+outward_t))<1e-14
        latest=max([central]+wall_times)
        assert latest<cfg["receiver_run_proper_s"]
        more_cap=cap+cfg["robustness_example_added_external_2GM_over_Rc"]
        augmented=central_deadline(handoff_sup,safe_r,d,more_cap,unit_s)
        assert augmented<cfg["receiver_run_proper_s"]
        acceleration=(cap/(2*d*d)+d*cfg["receiver_pressure_bound_4piG_Rc2_abs_p"])/math.sqrt(1-cap/d)
        rapidity=acceleration*cfg["receiver_run_proper_s"]/unit_s
        seeds.append(dict(C=c, nominal_launch_s_over_Rc=nominal[0],
                  nominal_handoff_s_over_Rc=nominal[1], nominal_handoff_areal_r_over_Rc=nominal[2],
                  total_ADM_2GM_over_Rc_upper=cap,
                  first_safe_sphere_margin_over_Rc=safe_r-cap,
                  normalized_time_handoff_upper=incoming_t, normalized_exterior_null_time_upper=outward_t,
                  combined_central_latest_s=central,
                  central_latest_s_if_extra_external_stock_is_added=augmented,
                  two_wall_latest_s=wall_times,
                  station_proper_acceleration_bound_over_c_per_Rc_time=acceleration,
                  ideal_rocket_fuel_kg_upper=cfg["receiver_dry_mass_kg"]*math.expm1(rapidity)))
    area=4*math.pi*(d*r_m)**2
    chance=cfg["collector_aperture_m2"]/area*cfg["conditional_link_efficiency"]
    n=cfg["independent_emission_quanta_per_bit"]
    count=cfg["receipt_count"]
    # Conditional iid reception in the specified band. Energy/time tags are separate inputs.
    opportunities=count*cfg["bits_per_receipt"]
    assert cfg["bits_per_receipt"]*cfg["bit_slot_duration_s"] < cfg["extra_central_launch_delay_s"]
    miss=opportunities*math.exp(n*math.log1p(-chance))
    assert miss<1e-12
    qprime=2000.
    shell_s=.05
    return dict(material_threshold_mass_GeV=transfer["pole_mass_GeV"],physical_gate_s=gate,
        common_scale_s=unit_s,core_areal_m=r_m,
        central_emission_s_over_Rc_upper=emission_sup,handoff_s_over_Rc_uniform_upper=handoff_sup,
        first_foreign_influence_lower_over_Rc_on_candidate_domain=first_ingress,
        inner_certificate_areal_r_over_Rc_lower=safe_r,preparations=seeds,
        aperture_one_opportunity=chance,union_probability_bound_for_any_missing=miss,
        transmitted_bits=opportunities,emitted_energy_J_all_tickets=opportunities*n*cfg["local_emission_energy_eV_per_quantum"]*1.602176634e-19,
        shell_counterexample=dict(x=8.5,x_q_prime=qprime,added_2Gm_over_Rc=.0001,
            time_to_crossing_upper_Rc=shell_s,R_x_upper_at_test_time=1-qprime*shell_s**2/4))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    report=main()
    target=HERE/"results.json"
    if args.check:
        assert read(target)==report
    else:
        target.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print("2844: protected launch, ADM null-time bound, three finite tickets, and external shell control checked")
