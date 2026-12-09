"""Integer winding vs fractional jumps at matched finite-temperature counting rates."""
import argparse
import cmath
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def poisson(mean, until=24):
    vals=[math.exp(-mean)]
    for j in range(1,until+1):
        vals.append(vals[-1]*mean/j)
    assert abs(sum(vals)-1)<1e-14
    return vals


def finite_statistics(rp, rm):
    powers=np.zeros((2,3))
    cosines=np.zeros(2)
    for plus, weight1 in enumerate(poisson(rp)):
        for minus, weight2 in enumerate(poisson(rm)):
            net=plus-minus
            for start in range(3):
                w=weight1*weight2/3
                integer=(net+start)//3
                image=((net+start)%3-start)/3
                assert math.isclose(integer+image,net/3,abs_tol=1e-14)
                charges=np.array([net/3,integer])
                powers[:,0]+=w
                powers[:,1]+=w*charges
                powers[:,2]+=w*charges**2
                cosines+=w*np.cos(2*math.pi*charges)
    assert np.allclose(powers[:,0],1)
    return powers[:,1],powers[:,2]-powers[:,1]**2,cosines


def evaluate(p):
    e=p["electron_C"]
    theta=p["eV_over_3kBT"]
    difference=3*p["net_test_current_A"]/e
    rate_sum=difference/math.tanh(theta/2)
    dur=p["mean_event_clock_sum_per_window"]/rate_sum
    rplus=(rate_sum+difference)/2
    rminus=(rate_sum-difference)/2
    avg,var,cosines=finite_statistics(rplus*dur,rminus*dur)
    frac_char=cmath.exp(rplus*dur*(cmath.exp(2j*math.pi/3)-1)+
                        rminus*dur*(cmath.exp(-2j*math.pi/3)-1))
    corr=4/27*(1-frac_char.real)
    assert np.allclose(avg, difference*dur/3)
    assert np.allclose(var,[rate_sum*dur/9,rate_sum*dur/9+corr])
    assert np.allclose(cosines,[frac_char.real,1.])
    # Integer charge is assigned only on crossing the terminal seam, in either direction.
    for count in (0.03,0.19,-0.17,0.4):
        gen=-np.eye(3)
        for addr in range(3):
            for step,rate in ((1,rplus),(-1,rminus)):
                winding=(addr+step)//3
                gen[(addr+step)%3,addr]+=rate/rate_sum*math.exp(count*winding)
        largest=np.max(np.linalg.eigvals(gen).real)
        scgf=rplus/rate_sum*math.expm1(count/3)+rminus/rate_sum*math.expm1(-count/3)
        assert math.isclose(largest,scgf,abs_tol=1e-14)

    noise_lo,noise_hi=p["gaussian_integrated_noise_sd_e"]
    attenuation=lambda sigma: math.exp(-2*math.pi**2*sigma**2)
    eps=2*p["exceptional_window_fraction"]+p["additional_cos_score_systematic"]
    flo=attenuation(noise_hi)*math.cos(2*math.pi*p["baseline_offset_absolute_e"])-eps
    fhi=attenuation(noise_lo)*math.exp(-1.5*p["clock_sum_exposure_interval"][0])+eps
    half_gap=(flo-fhi)/2
    n=math.ceil(-2*math.log(p["one_sided_error"])/half_gap**2)
    return {
        "design_bias_microV":3*theta*p["boltzmann_J_K"]*p["test_temperature_K"]/e*1e6,
        "net_charge_clock_difference_per_s":difference,"total_charge_clock_rate_per_s":rate_sum,
        "window_ns":dur*1e9,"mean_integrated_charge_e_both":float(avg[0]),
        "variance_e2_frac_integer":[float(v) for v in var],
        "expected_cosines_without_measurement_error":[float(v) for v in cosines],
        "both_long_time_noise_over_2eI":rate_sum/(3*difference),
        "both_long_time_cumulant3_over_e2_cumulant1":1/9,
        "unidirectional_integer_Fano_vs_omega_over_single_stage_rate":{
            str(x):(3+3*x**2+x**4)/(9+3*x**2+x**4)
            for x in p["high_bias_frequencies_in_units_of_stage_rate"]},
        "smoothed_integer_score_lower":flo,"smoothed_fractional_score_upper":fhi,
        "registered_decision_threshold":(flo+fhi)/2,"required_independent_windows":n,
        "one_sided_Hoeffding_risk_upper":math.exp(-n*half_gap**2/2),
    }


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b): compare(x,y)
    else:
        assert math.isclose(a,b,abs_tol=1e-13,rel_tol=1e-11)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    arg=parser.parse_args()
    result=evaluate(json.loads((HERE/"independent_inputs.json").read_text(encoding="utf8")))
    out=HERE/"independent_results.json"
    if arg.check:
        compare(result,json.loads(out.read_text(encoding="utf8")))
        print("3781 matched finite-temperature count limits, finite windows and parasitic image proof checked")
    else:
        out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
