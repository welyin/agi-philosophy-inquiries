"""Two-rest-frame recoil, a common null cut and independent interval vertices."""
import argparse
import itertools
import json
import math
from pathlib import Path


HERE=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def endpoints(values):
    return min(values), max(values)


def audit():
    d=read(HERE/"inputs.json")
    R=d["emitter_ground_rest_energy_per_cell"]
    z=2**(-8/5)
    old_upper=lambda p: z/(3+z)+3/(3+z)*(1-p)*z/(1+z)
    populations={"low": (2,1,d["low_matched_population"]),
                 "matched": (3.2,1.5,old_upper(1/3)), "hot": (3.2,1.5,old_upper(9/20))}
    dp=d["maximum_population_error"]
    de=d["relative_photon_calibration_error"]
    dw=d["relative_normalized_boost_weight_error"]
    dark=d["unassigned_measured_charge_per_cell_upper"]
    opt=d["hypothetical_relative_differential_optics_error"]
    Vmax=d["cut_end_over_reference_radius"]
    offsets=[0, d["held_out_common_emission_rapidity_shift"]]
    h=d["proper_rapidity_halfwidth"]
    checks={}
    for label,(gap, factor, pop) in populations.items():
        # Bisection on four-momentum conservation in the instantaneous rest frame.
        lo,hi=0,gap
        for _ in range(64):
            trial=(lo+hi)/2
            if trial+math.hypot(R, trial) > R+gap:
                hi=trial
            else:
                lo=trial
        line=(lo+hi)/2
        assert abs(line+math.hypot(R,line)-R-gap)<1e-12
        local, common, optical = [], [], []
        for sp,se,sw,sd,sa in itertools.product([-1,1], repeat=5):
            here=(pop+sp*dp)*line*(1+se*de)
            full=here*(1+sw*dw)/factor+sd*dark
            local.append(here)
            common.append(full)
            optical.append(full*(1+sa*opt))
        signals=[]
        heavy=[]
        for delay,jitter in itertools.product(offsets,[-h,0,h]):
            eta=math.log(factor)+delay+jitter
            # Work in units rho_0=1. Direct Minkowski boost of (rest energy, p_z).
            t,y=math.sinh(eta)/factor, math.cosh(eta)/factor
            photon=line*(math.cosh(eta)-math.sinh(eta))
            rawcharge=photon*(t+y)
            assert abs(rawcharge-line/factor)<1e-13
            e1=math.hypot(R,line)
            e=e1*math.cosh(eta)+line*math.sinh(eta)
            p=e1*math.sinh(eta)+line*math.cosh(eta)
            dt=(y-t)/(1-p/e)
            heavy.append(2*(t+dt))
            signals.append(t+y)
        assert max(signals)<Vmax<min(heavy)
        checks[label]={"p":pop,"photon_per_cell":line,"local_band":endpoints(local),
                       "full_common_band":endpoints(common),"conditional_area_band":endpoints(optical),
                       "last_tested_photon_cut":max(signals),"first_tested_massive_cut":min(heavy)}
    low=checks["low"]
    for q in [checks["matched"],checks["hot"]]:
        assert q["local_band"][0] > low["local_band"][1]
        assert q["full_common_band"][1] < low["full_common_band"][0]
        assert q["conditional_area_band"][1] < low["conditional_area_band"][0]
        assert q["full_common_band"][0]+0.30 > low["full_common_band"][1]

    # Exact finite congruence r1=1+a*V, r2=1+b*V+c*V^2; no endpoint equilibrium.
    a,b,c,V=0.0125,0.03125,-0.00625,1.25
    r1,r2=1+a*V,1+b*V+c*V**2
    dA=a*r2+r1*(b+2*c*V)
    nonlinear=2*a*(b*V**2/2+2*c*V**3/3)
    boundary=r1*r2-1-V*dA
    direct=-2*c*(V**2/2+a*V**3/3)
    assert abs(boundary+nonlinear-direct)<1e-15
    assert abs(r1*r2-1+nonlinear-direct)>0.01
    return {"round":2800,"status":"PASS","by_station":checks,"audited_extra_common_charge_per_trial":0.3,
            "finite_screen_direct_weighted_Ricci":direct,"finite_screen_boundary_and_nonlinear":boundary+nonlinear}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--write",action="store_true")
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    result=audit()
    target=HERE/"independent_results.json"
    if args.write:
        target.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    if args.check:
        equivalent=json.loads(json.dumps(result))
        assert read(target)==equivalent
    print("2800 independent PASS")
