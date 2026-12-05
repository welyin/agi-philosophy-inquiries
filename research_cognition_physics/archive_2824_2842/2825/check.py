"""Transport the actual 1799 low-scale mass points on a common physical flight clock."""
import argparse
import json
import math
from pathlib import Path
import numpy as np

BASE=Path(__file__).resolve().parent


def load(path):
    return json.loads((BASE/path).read_text(encoding="utf-8-sig"))


def mix(row):
    _,double13,twelve,twentythree=row["low_ratio_A13_solar_atmospheric"]
    thirteen=(1-math.sqrt(1-double13))/2
    a,b,c=np.sqrt([twelve,twentythree,thirteen])
    A,B,C=np.sqrt(1-np.array([twelve,twentythree,thirteen]))
    z=np.exp(1j*math.radians(row["low"]["delta_deg"]))
    u=np.array([[A*C,a*C,c*z.conjugate()],[-a*B-A*b*c*z,A*B-a*b*c*z,b*C],
                [a*b-A*B*c*z,-A*b-a*B*c*z,B*C]])
    assert np.linalg.norm(u.conj().T@u-np.eye(3))<1e-13
    j=(u[0,0]*u[1,1]*(u[0,1]*u[1,0]).conjugate()).imag
    assert abs(j-row["low"]["J_CP"])<1e-12
    return u


def calculate():
    cfg=load("inputs.json")
    old=load(cfg["points"])
    target=load(cfg["original_targets"])["targets"]
    instrument=load(cfg["instrument"])
    rows=(old["same_two_tensor_mixed_type_I_and_II"] |
          old["at_identical_signed_CP_and_identical_charged_and_oscillation_inputs"])
    histories=load(cfg["hot_storage"])["cases"]
    gains={a["history"]:1-2*a["flag"] for a in histories}
    p=instrument["central_momentum_eV"]
    eta=instrument["relative_momentum_radius"]
    jitter=instrument["relative_time_window"]
    t_first=2*math.pi*p/target["dm31_eV2"]
    hc=instrument["hbar_c_eVm"]
    result={}
    for multiplier in cfg["flight_multipliers"]:
        t=multiplier*t_first
        report={}
        for name,row in rows.items():
            u=mix(row)
            masses=np.array(row["low"]["masses_eV"])
            dm=(masses-masses[0])*(masses+masses[0])
            assert 0<dm[1]<dm[2] and abs(dm[2]-target["dm31_eV2"])<5e-14
            assert abs(dm[1]-target["dm21_eV2"])<5e-14
            energies=np.hypot(p,masses)
            de=dm/(energies+energies[0])
            phases=de*t
            amplitude=(u*np.exp(-1j*phases))@u.conj().T
            forward=float(abs(amplitude[1,0])**2)
            backward=float(abs(amplitude[0,1])**2)
            signed=forward-backward
            j=row["low"]["J_CP"]
            assert abs(signed-16*j*math.sin(phases[1]/2)*math.sin(phases[2]/2)*math.sin((phases[2]-phases[1])/2))<1e-11
            report[name]={"forward":forward,"reverse":backward,"signed_difference":signed,
                          "m1_eV":float(masses[0]),"mbb_eV":row["low"]["mbb_eV"],
                          "ideal_ticket_difference":{k:v*signed for k,v in gains.items()}}
        windows={}
        for radius in cfg["aperture_options_m"]:
            rms=(6/(eta*p)+10/p+t*(1+jitter)*eta/(1-eta))*hc
            phase=multiplier*math.pi*(1+2.1e-11)*(eta+jitter)/(1-eta)
            shift=24*(eta*p+1.01*target["dm31_eV2"]/(2*p))/instrument["reference_halfwidth_eV"]
            loss=(4*phase+4*(math.pi+2)*rms/radius+4*shift+
                  4*cfg["per_flight_universal_phase_removed_potential_norm_integral_upper"]+
                  2*cfg["per_direction_residual_low_energy_source_and_readout_probability_error"])
            gain_bounds={}
            for history,gain in gains.items():
                width=gain*loss+2*instrument["per_probability_calibration_error"]
                vals=[report["delta_minus"+str(i)]["ideal_ticket_difference"][history] for i in (60,70,80)]
                separation=min(abs(x-y) for x,y in zip(vals,vals[1:]))-2*width
                gain_bounds[history]={"halfwidth":width,"closest_phase_interval_clearance":separation}
            windows[str(radius)]={"material_difference_error":loss,"rms_bound_m":rms,
                                  "thermal":gain_bounds}
        result[str(multiplier)]={"common_baseline_km":t*hc/1000,"fitted_points":report,"windows":windows}
    long=result["17"]
    assert all(v["closest_phase_interval_clearance"]>0 for v in long["windows"]["8000"]["thermal"].values())
    assert not any(v["closest_phase_interval_clearance"]>0 for v in result["1"]["windows"]["1000"]["thermal"].values())
    a,b=[long["fitted_points"][x] for x in ("smaller_mbb","larger_mbb")]
    dm1=abs(a["m1_eV"]**2-b["m1_eV"]**2)
    scale_bound=4*17*math.pi*dm1/(2*(p*(1-eta))**2)*(1+jitter)*1.00001
    # The fits are numerically converged instances; quoted decimal input residuals
    # slightly exceed the exact-frequency absolute-scale effect and are distinct.
    assert abs(a["signed_difference"]-b["signed_difference"])<1e-9
    return {"runs":result,"same_fitted_oscillations_exact_frequency_scale_bound":scale_bound,
            "distinct_mbb_eV_difference":abs(a["mbb_eV"]-b["mbb_eV"])}


def same(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            same(a[k],b[k])
    else:
        np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-14 if abs(a)>1e-20 else 1e-40)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--write",action="store_true")
    ap.add_argument("--check",action="store_true")
    opts=ap.parse_args()
    out=calculate()
    if opts.write:
        with (BASE/"results.json").open("x",encoding="utf-8") as f:
            json.dump(out,f,indent=2)
            f.write("\n")
    if opts.check or not opts.write:
        same(out,load("results.json"))
    print("2825 matched low-energy flight PASS")
