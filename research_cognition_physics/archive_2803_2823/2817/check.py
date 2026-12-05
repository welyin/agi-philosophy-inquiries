"""Infer a finite W mass scale and weak coupling from the first hit and a spent thermal receiver."""
import argparse
import itertools
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent


def shape(band,r):
    a,b=band
    return (b-a)/((r+a)*(r+b))


def fit_ratio(bands,t):
    lo,hi=0.,4.
    def ratio(r):return shape(bands[0],r)/shape(bands[1],r)
    assert ratio(hi)<t<ratio(lo)
    for _ in range(65):
        mid=(lo+hi)/2
        if ratio(mid)>t:lo=mid
        else:hi=mid
    return (lo+hi)/2


def readout(h,N):
    return -math.expm1(N*math.log1p(-h))


def per_pair(A,N):
    return -math.expm1(math.log1p(-A)/N)


def run():
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    pold=json.loads((HERE/cfg["old_receiver"]).read_text(encoding="utf8"))
    b=cfg["bins"];g=cfg["g"];v=cfg["v"];r=(g*v/2)**2
    m,M=cfg["neutral_and_charged_seed_masses"];com=cfg["com_energy"]
    pcm2=(com**2-(m+M)**2)*(com**2-(m-M)**2)/(4*com**2)
    q0sq=((M*M-m*m)/com)**2
    zrange=[-q0sq,4*pcm2-q0sq]
    assert zrange==[-9/16,6.] and all(zrange[0]<lo<hi<zrange[1] for lo,hi in b)
    N=cfg["incident_pairs"];lum=cfg["exposure_times_flattened_kernel_per_pair"]
    h1,h2,h3=[lum*g**4*shape(band,r)/4 for band in b]
    A=readout(h1+h2,N);s=h1/(h1+h2)
    da=cfg["born_error_budget_each_reported_probability"];dp=cfg["old_history_population_error"]
    rows=[]
    for case in pold["cases"]:
        p=case["flag"]; Q=A*(p+(1-2*p)*s)
        possible=[((Q+dq)/(A+da0)-(p+dp0))/(1-2*(p+dp0))
                  for da0,dq,dp0 in itertools.product((-da,da),(-da,da),(-dp,dp))]
        slo,shi=min(possible),max(possible)
        rlo=fit_ratio(b,shi/(1-shi));rhi=fit_ratio(b,slo/(1-slo))
        glo=(4*per_pair(A-da,N)*slo/(lum*shape(b[0],rlo)))**.25
        ghi=(4*per_pair(A+da,N)*shi/(lum*shape(b[0],rhi)))**.25
        vlo=2*math.sqrt(rlo)/ghi;vhi=2*math.sqrt(rhi)/glo
        third=[readout(lum*g0**4*shape(b[2],r0)/4,N) for g0,r0 in ((glo,rhi),(ghi,rlo))]
        assert rlo<r<rhi and glo<g<ghi and vlo<v<vhi and third[0]<readout(h3,N)<third[1]
        rows.append({"history":case["history"],"start_hot":p,"full_first_hit":A,
                     "joint_first_hit_and_hot":Q,"conditional_first_bin":s,
                     "mass_squared_interval":[rlo,rhi],"g_interval":[glo,ghi],
                     "v_interval":[vlo,vhi],"held_out_third_click_interval":third})
    poisson=1-math.exp(-N*(h1+h2))
    bound=N*(h1+h2)**2/(2*(1-h1-h2))
    assert 0<A-poisson<bound<6e-6
    # Unknown normalization leaves g -> c*g, v -> v/c and luminosity -> luminosity/c^4.
    c=1.13
    for band in b:
        assert math.isclose(lum*g**4*shape(band,r),(lum/c**4)*(c*g)**4*shape(band,((c*g)*(v/c)/2)**2))
    return {"seed_kinematic_z_range":zrange,"rows":rows,"held_out_third_click":readout(h3,N),"poisson_difference":A-poisson,
            "poisson_error_upper":bound,"prepared_pairs_per_run":N,
            "mean_cargo_energy_gain_old_for_matched":.8*(1-2*rows[0]["start_hot"])*A*s}


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--write",action="store_true")
    obj=run();target=HERE/"results.json"
    if ap.parse_args().write:target.write_text(json.dumps(obj,indent=2)+"\n",encoding="utf8")
    else:
        import numpy as np
        old=json.loads(target.read_text(encoding="utf8"))
        for current,prior in zip(obj["rows"],old["rows"]):
            assert current["history"]==prior["history"]
            for key in current.keys()-{"history"}:np.testing.assert_allclose(current[key],prior[key],rtol=2e-11,atol=2e-13)
        for key in obj.keys()-{"rows"}:np.testing.assert_allclose(obj[key],old[key],rtol=2e-10,atol=2e-14)
    print("2817: first transfer in separated physical scattering bins")
