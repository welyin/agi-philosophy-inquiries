"""Entropic cost and dark relaxation for one reconstructed mechanical preparation."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT/name).read_text(encoding="utf8"))


def bose_entropy(n):
    return math.log1p(n)+n*math.log1p(1/n)


def relaxed(mean, var, bath, eta):
    evolved_mean = eta*mean+(1-eta)*bath
    variance = (eta**2*var + (1-eta)**2*bath*(bath+1)
                + eta*(1-eta)*((2*bath+1)*mean+bath))
    # Independent integration of the Lindblad moment equations for <n>, <n(n-1)>.
    fact2 = (eta**2*(var+mean**2-mean) + 4*eta*(1-eta)*mean*bath
             + 2*(1-eta)**2*bath**2)
    np.testing.assert_allclose(variance,fact2+evolved_mean-evolved_mean**2,rtol=1e-12)
    return evolved_mean, variance/evolved_mean


def calculate():
    data = read("thermal_inputs.json")
    mean = data["mean"]
    hf = data["h"]*data["frequency_Hz"]
    gamma = 2*math.pi*data["energy_relaxation_per_second_over_2pi"]
    rows=[]
    for fano in data["fano_cases"]:
        var = fano*mean
        entropy_bound = math.log(2*math.pi*math.e*(var+1/12))/2
        for bath in data["thermal_means"]:
            kb_t = hf/math.log1p(1/bath)
            delta_s = bose_entropy(bath)-entropy_bound
            delta_f = hf*(mean-bath)+kb_t*delta_s
            # Scale-free zero of Var(N)-<N> under phase-insensitive thermal loss.
            r = (mean-var)/(math.sqrt(mean**2+mean-var)+mean)
            crossing = math.log1p(r/bath)/gamma
            np.testing.assert_allclose(relaxed(mean,var,bath,math.exp(-gamma*crossing))[1],1.)
            # Unknown rejected distribution illustrated by a thermal rejected branch.
            def excess(p):
                return p*(var-mean)+(1-p)*bath**2+p*(1-p)*(mean-bath)**2
            lo,hi=0.,1.
            for _ in range(56):
                mid=(lo+hi)/2
                if excess(mid)>0:
                    lo=mid
                else:
                    hi=mid
            assert abs(excess(hi))<1e-10
            rows.append({
                "fano":fano,"bath_mean":bath,"temperature_equivalent_mK":1000*kb_t/data["k_B"],
                "entropy_upper_nats":entropy_bound,"entropy_reduction_lower_nats":delta_s,
                "energy_increase_J":hf*(mean-bath),"free_energy_increase_lower_J":delta_f,
                "free_energy_lower_in_phonon_energies":delta_f/hf,
                "Fano_one_time_us":crossing*1e6, "minimum_accepted_fraction_if_rejected_thermal":hi,
                "unprobed_delay":[{"us":time,"mean":float(v[0]),"Fano":float(v[1])}
                                  for time in data["delay_us"]
                                  for v in [relaxed(mean,var,bath,math.exp(-gamma*time*1e-6))]]
            })
    fano_max = max(data["fano_cases"])
    min_bath,max_bath = min(data["thermal_means"]),max(data["thermal_means"])
    def time_us(fano,bath):
        r = (1-fano)/(math.sqrt(1+(1-fano)/mean)+1)
        return 1e6*math.log1p(r/bath)/gamma
    bounds=[time_us(fano_max,max_bath),time_us(0.,min_bath)]
    assert bounds[0]>10 and bounds[1]<200
    return {"rows":rows,"uncertain_fano_in_0_to_0p30_crossing_window_us":bounds}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for v,w in zip(a,b):
            compare(v,w)
    else:
        np.testing.assert_allclose(a,b,rtol=1e-11,atol=0)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calculate()
    if args.check:
        compare(result,read("thermal_results.json"))
        print("3756 energy, entropy, time holdouts and accepted fractions verified")
    else:
        print(json.dumps(result,indent=2,allow_nan=False))
