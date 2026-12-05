"""Evaluate a dimensional material change on the original 1305 affine cap."""
import argparse
import json
import math
from fractions import Fraction
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent


def load(p):
    return json.loads(p.read_text(encoding="utf-8"))


def run():
    cfg=load(HERE/"inputs.json")
    grav=load(HERE/cfg["gravity"])
    kg=grav["calibrated_kappa_in_field_units"]
    c0=grav["c0"]
    assert math.isclose(kg,1/18000) and c0==4 and grav["cosmological_term"]==0
    assert cfg["lambda_old"]==0
    ell=1024/int(cfg["reference_cap_derivative_bound"])
    b0=8192*ell**4
    delta=cfg["old_field_gap"]
    populations=[v["flag"] for v in load(HERE/cfg["clock_and_cargo"])["cases"]]
    pd=abs(populations[0]-populations[1])
    pair=load(HERE/cfg["pair"])
    M=pair["recoil_mass"]
    vs=cfg["light_holder_volume_scaled"]
    vf=cfg["fixed_device_volume_scaled"]
    budget=cfg["null_budget_fraction_b0"]
    threshold=budget*4096*vf/(delta*pd)
    dp=0.0001  # per-cargo calibration allowance, as in round 2812
    safe_L=budget*4096*vf/(delta*(pd+2*dp))
    ruled_L=budget*4096*vf/(delta*(pd-2*dp))
    exact_ell=Fraction(1024,int(cfg["reference_cap_derivative_bound"]))
    hit_probability=4*exact_ell**3/Fraction(vs)
    # exp(-3)<0.05; use an exact integer ceiling even for this very small cap.
    copies_95=math.ceil(3/hit_probability)
    best_r=1-2*min(populations)
    max_clock_distance=best_r*delta*threshold*ell/2
    timing_scale_needed=.004/(best_r*delta*ell)
    assert max_clock_distance<1e-24 and timing_scale_needed>threshold
    n=cfg["battery_coherent_levels"]
    # Resonant partial transfer on the admitted input sectors. Initial purse
    # is 1..n, excited input deposits a further full difference quantum.
    w=np.zeros(n+2);w[1:n+1]=1/math.sqrt(n)
    shifted=np.r_[0,w[:-1]]
    echo=float(w@shifted)
    assert math.isclose(echo,(n-1)/n)
    rows=[]
    nodes,weights=np.polynomial.legendre.leggauss(6)
    def direct(amount,length,volume):
        # No division by tiny length in the cap integral.
        t=length*(nodes+1)/2
        return float((2*length)**2*length/2*np.dot(weights,length-t)*amount/volume)
    for L in cfg["material_scales"]:
        kl=kg/L**2
        window=L*ell
        rf=delta*L*pd/(4096*vf)
        rl=delta*pd/(4096*vf)
        ra=(M+delta)/(4096*vs)
        fixed_num=direct(delta*pd,window,L**3*vf)/b0
        light_num=direct(delta*pd/L,window,L**3*vf)/b0
        absolute_num=direct((M+delta)/L,window,L**3*vs)/b0
        np.testing.assert_allclose([rf,rl,ra],[fixed_num,light_num,absolute_num],rtol=2e-13)
        assert ra<budget and rl<budget and ((rf<budget)==(L<threshold))
        # Known phase of the pair and independently measured flight as clocks scale.
        t=pair["latest_time"]*L
        E0=pair["E0"]/L
        assert math.isclose(E0*t,pair["E0"]*pair["latest_time"])
        R=L*(3*vs/(4*math.pi))**(1/3)
        phi=1.5*(kg/(8*math.pi))*((M+delta)/L)/R
        cost=delta-delta/L
        assert np.allclose((np.arange(1,n+1)+1)*cost+delta/L,
                           np.arange(1,n+1)*cost+delta)
        rows.append(dict(L=L,dimensionless_kappa=kl,scaled_gap_old_field=delta/L,
                         scaled_gap_earlier_cargo=c0*delta/L,proper_pair_time_cargo=t/c0,
                         carrier_pair_energy_old_field=E0,comparison_rocket_mass_old_field=M/L,
                         paid_difference_quantum=cost,mean_purse_energy_before=(n+1)*cost/2,
                         mean_purse_increase_matched=populations[0]*cost,
                         fixed_device_history_J_over_b0=rf,light_device_history_J_over_b0=rl,
                         maximum_light_absolute_J_over_b0=ra,
                         absolute_light_cap_margin_in_b0=budget-ra,
                         fixed_device_history_pass=(rf<budget),
                         light_sphere_central_newton_potential=phi,
                         potential_in_dimensionless_kappa=phi/kl,
                         physical_cap_width_old_field=window))
    return dict(cap_length=ell,b0=b0,numerical_L_are_examples=True,
                measured_populations=populations,fixed_L_threshold_for_history_rows=threshold,
                fixed_L_sufficient_after_population_error=safe_L,
                fixed_L_upper_after_population_error=ruled_L,
                light_holder_probability_of_single_crossing=4*ell**3/vs,
                copies_sufficient_for_95_percent_at_least_one_crossing=copies_95,
                same_holder_max_cap_clock_distance_before_source_failure=max_clock_distance,
                necessary_scale_for_two_timing_errors_of_0_001=timing_scale_needed,
                one_leg_channel_half_diamond_error=(1-echo)/2,
                maximum_allowed_vacuum_density_at_fixed_L="epsilon_E/(kappa_old*L^2)",
                actual_1305_small_coupling_certified=None,rows=rows)


if __name__=="__main__":
    a=argparse.ArgumentParser(); a.add_argument("--write",action="store_true");a.add_argument("--check",action="store_true")
    cli=a.parse_args();res=run();path=HERE/"results.json"
    if cli.write:path.write_text(json.dumps(res,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    if cli.check:
        old=load(path)
        assert old.keys()==res.keys()
        for l,r in zip(res["rows"],old["rows"]):
            for k in l:np.testing.assert_allclose(l[k],r[k],rtol=2e-13,atol=0)
        for k in res.keys()-{"rows"}:
            assert old[k]==res[k]
    print("2814 PASS",res["fixed_L_threshold_for_history_rows"],res["rows"][-1]["maximum_light_absolute_J_over_b0"])
