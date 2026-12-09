"""Finite load closure and an indistinguishable single-port two-mode pair."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def verify_workbook(path, a):
    import openpyxl
    if hashlib.sha256(path.read_bytes()).hexdigest() != a["source"]["sha256"]:
        raise ValueError("Unexpected Figure2.xlsx hash")
    wb=openpyxl.load_workbook(path,read_only=True,data_only=True)
    try:
        for arm in a["mechanics"].values():
            cells=list(wb[arm["sheet"]].values)
            f,y=np.asarray(cells[1:]).T
            assert len(f)==a["scan"]["points_per_arm"]
            assert abs(np.median(np.diff(f))-a["scan"]["median_step_Hz"]) < 0.001
            assert abs(f[np.argmax(y)]-arm["measured_peak_Hz"]) < 0.001
    finally:
        wb.close()


def poles(mass, stiffness, f0):
    l=np.linalg.cholesky(mass)
    il=np.linalg.solve(l,np.eye(len(mass)))
    return np.sqrt(np.linalg.eigvalsh(il @ stiffness @ il.T))*f0


def solve(data):
    design=data["design_only"]
    h=data["planck_J_s"]
    hbar=h/(2*math.pi)
    g=data["single_photon_rate_Hz_approx"]
    m=design["local_modal_mass_fg"]*1.e-18
    mass=design["inertial_standard_fg"]*1.e-18
    ratio=mass/m
    threshold=design["registered_center_halfwidth_Hz"]
    per_arm={}
    for key,arm in data["mechanics"].items():
        f=arm["freq_Hz"]
        omega=2*math.pi*f
        x=math.sqrt(hbar/(2*m*omega))
        f1=f/math.sqrt(1+ratio)
        f2=f/math.sqrt(1+2*ratio)
        # Invert a finite shift, not a linearized mass calibration.
        def local_inertia(mtest, bare, loaded):
            return mtest*loaded**2/((bare-loaded)*(bare+loaded))
        dm=design["mass_relative_error"]
        interval=[local_inertia(mass*(1-dm),f+threshold,f1-threshold),
                  local_inertia(mass*(1+dm),f-threshold,f1+threshold)]
        def combo(p,q,b):
            return 1/math.sqrt(1/p**2+1/q**2-1/b**2)
        pred_interval=[combo(f1-threshold,f1-threshold,f+threshold),combo(f1+threshold,f1+threshold,f-threshold)]
        def freq(mul):
            return f/math.sqrt(1+ratio*mul)
        per_arm[key]={
            "linewidth_if_lifetime_limited_kHz":1/(2*math.pi*arm["T1_s"])/1000,
            "peak_minus_reported_center_kHz":(arm["measured_peak_Hz"]-f)/1000,
            "per_photon_equilibrium_position_in_zpf":2*g/f,
            "single_photon_relaxation_energy_over_h_Hz":g*g/f,
            "design_x_zpf_fm":x*1e15,"design_force_per_photon_pN":h*g/x*1e12,
            "double_modal_mass_x_zpf_fm":x*1e15/math.sqrt(2),
            "double_modal_mass_force_pN":h*g/x*math.sqrt(2)*1e12,
            "one_load_shift_at_double_modal_mass_kHz":(freq(.5)-f)/1000,
            "fourfold_mass_x_zpf_fm":x*1e15/2,"fourfold_mass_force_pN":h*g/x*2e12,
            "one_load_shift_kHz":(f1-f)/1000,"two_load_shift_kHz":(f2-f)/1000,
            "one_load_local_mass_bounds_fg":[v*1e18 for v in interval],
            "one_load_x_zpf_bounds_fm":[math.sqrt(hbar/(4*math.pi*mm*ff))*1e15
                                        for mm,ff in [(interval[1],f+threshold),(interval[0],f-threshold)]],
            "joint_pred_minus_nominal_kHz":[(val-f2)/1000 for val in pred_interval],
            "loaded_shift_at_fourfold_mass_kHz":(freq(.25)-f)/1000
        }

    f=data["mechanics"]["A"]["freq_Hz"]
    delta=design["relative_hidden_mode_detuning"]
    stiffness=np.diag([1.,(1+delta)**2])
    base=np.eye(2)
    p=np.array([1.,1.])
    s=poles(base+ratio*np.outer(p,p),stiffness,f)
    response_grid=np.linspace(0.999,1.001,101)
    def response(M):
        return np.array([np.linalg.inv(stiffness-(v+1.e-6j)**2*M)[0,0] for v in response_grid])
    closures={}
    prime=None
    for sign in [1,-1]:
        q=np.array([1.,float(sign)])
        qmass=base+ratio*np.outer(q,q)
        assert np.allclose(poles(qmass,stiffness,f),s,rtol=1.e-14,atol=1.e-5)
        resp=response(qmass)
        if prime is None: prime=resp
        else: assert np.allclose(resp,prime,rtol=1e-12)
        pq=poles(base+ratio*(np.outer(p,p)+np.outer(q,q)),stiffness,f)
        scalar=1/math.sqrt(2/s[0]**2-1/f**2)
        closures[str(sign)]={"single_shifts_kHz":((s-np.array([f,f*(1+delta)]))/1000).tolist(),
                             "double_pole_relative_to_f0_kHz":((pq-f)/1000).tolist(),
                             "lower_minus_scalar_prediction_kHz":(pq[0]-scalar)/1000}
    gap=abs(closures["1"]["double_pole_relative_to_f0_kHz"][0]-
            closures["-1"]["double_pole_relative_to_f0_kHz"][0])
    assert gap>2*threshold/1000
    return {"measured_frequency_step_kHz":data["scan"]["median_step_Hz"]/1000,"arms":per_arm,
            "bare_A_B_difference_MHz":(data["mechanics"]["B"]["freq_Hz"]-f)*1.e-6,
            "both_A_loads_only_predicted_B_minus_A_MHz":
            (data["mechanics"]["B"]["freq_Hz"]-f/math.sqrt(1+2*ratio))*1.e-6,
            "two_mode_counterexamples":closures,"two_model_joint_lower_split_kHz":gap}


def clean(v):
    if isinstance(v,dict):return {k:clean(i) for k,i in v.items()}
    if isinstance(v,list):return [clean(i) for i in v]
    if isinstance(v,(float,np.floating)):return float(format(v,".10g"))
    return v


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    p.add_argument("--source-xlsx",type=Path,help="Optional verification of authors' original workbook")
    args=p.parse_args()
    data=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    if args.source_xlsx: verify_workbook(args.source_xlsx,data)
    result=clean(solve(data))
    dest=HERE/"results.json"
    if args.check:
        if result!=json.loads(dest.read_text(encoding="utf-8")):
            raise SystemExit("3739 main mismatch")
        print("3739 main: OK")
    else:
        dest.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
