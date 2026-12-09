"""Conditional two-charge-state bridge. Frequencies in GHz and times in ns."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def driven(controls, delta, j, q, eps, steps):
    carrier = controls["carrier_Hz"]*1e-9
    duration = controls["duration_s"]*1e9
    dt = duration/steps
    t = (np.arange(steps)+.5)*dt
    # Equal static paths at phase pi, flux parameter clamped to zero.
    offset = eps*(1-np.cos(2*np.pi*t/duration))/2*np.cos(2*np.pi*carrier*t)
    phasor = -np.exp(1j*offset)
    coupling = j*(1+phasor)
    radius = np.sqrt((delta/2)**2+abs(coupling)**2)
    angle = 2*np.pi*radius*dt
    co, si = np.cos(angle), -1j*np.sin(angle)/radius
    upper_diag, lower_diag = co-si*delta/2, co+si*delta/2
    upper_off, lower_off = si*coupling.conj(),si*coupling
    left, right = 1.+0j, 0j
    current_coeff = np.empty(steps)
    occ = 0.
    for i in range(steps):
        l2=upper_diag[i]*left+upper_off[i]*right
        r2=lower_off[i]*left+lower_diag[i]*right
        # Trapezoid over each constant-step Hamiltonian for the current observable.
        current_coeff[i]=-2*np.pi*(np.conj(right)*1j*j*phasor[i]*left+
                                   np.conj(r2)*1j*j*phasor[i]*l2).real
        left,right=l2,r2
        occ=max(occ,abs(right)**2)
    assert abs(abs(left)**2+abs(right)**2-1)<2e-10
    area=np.dot(current_coeff,np.exp(2j*np.pi*carrier*t))*dt
    phase_area=np.dot(offset,np.exp(2j*np.pi*carrier*t))*dt
    return {"phase_peak_rad":eps,"peak_right_occupation":occ,
            "resonant_current_area_real":float(area.real),
            "resonant_current_area_imag":float(area.imag),
            "measured_susceptibility_per_static":
                 float((area/phase_area).real/(4*np.pi*j*j/delta)),
            "mean_current_peak_pA":q*1e21*np.max(np.abs(current_coeff))}


def run(d):
    det=read(HERE/d["bridge_material"])[d["gap_key"]]*1e-9
    j=read(HERE/d["hop_pulse"])["pulse_J_Hz"]*1e-9
    controls=read(HERE/d["rf_controls"])
    q=read(HERE/d["unit_charge"])["charge_quantum_C"]
    duration=controls["duration_s"]*1e9
    carrier=controls["carrier_Hz"]*1e-9
    assert abs(carrier*duration-round(carrier*duration))<1e-8
    scale=2*np.pi*q*1e21  # pA per GHz of flux-energy slope
    gapmax=math.sqrt(det**2+16*j*j)
    static=(gapmax-det)/4
    a,b=det**2+8*j*j,8*j*j
    bestcos=-b/(a+math.sqrt(a*a-b*b))
    gap=math.sqrt(a+b*bestcos)
    slope=2*j*j*math.sqrt(1-bestcos**2)/gap
    assert math.isclose(static,slope,rel_tol=1e-13)
    # Checked away from degeneracy by direct diagonalization and centered derivative.
    angle=math.acos(bestcos)
    def lowest(x):
        c=j*(1+np.exp(1j*x))
        return np.linalg.eigvalsh([[0,c.conjugate()],[c,det]])[0]
    assert math.isclose((lowest(angle+1e-6)-lowest(angle-1e-6))/2e-6,static,rel_tol=1e-7)
    records=[]
    for key in ("early_strength","late_strength"):
        strength=controls[key]
        # For the late quadrature this is the envelope ceiling. A point within
        # a quarter-cycle of its center gives the certified minimum peak.
        peak=4*strength/duration*q*1e21
        min_peak=peak*(1+math.cos(2*np.pi/(4*carrier*duration)))/2
        target=min_peak/scale
        records.append({"name":key,"fixed_waveform_peak_pA_between":[min_peak,peak],
                        "static_equal_each_j_min_GHz":math.sqrt(target*det/2+target**2),
                        "p_necessary_for_peak":(1-math.sqrt(1-(target/j)**2))/2,
                        "p_necessary_for_any_same_area":(1-math.sqrt(1-4*(strength/(8*j*duration))**2))/2})
    eps=d["example_population_ceiling"]
    scans=[]
    for phi in d["phase_drive_peaks_rad"]:
        coarse=driven(controls,det,j,q,phi,80000)
        fine=driven(controls,det,j,q,phi,160000)
        assert abs(coarse["resonant_current_area_real"]-fine["resonant_current_area_real"])<2e-5
        scans.append(fine)
    return {"gap_GHz":det,"j_each_GHz":j,"static_peak_pA":scale*static,
            "cos_at_static_peak":bestcos,"right_population_static_peak":(1-det/gap)/2,
            "fixed_p_ceiling_any_drive_peak_pA":scale*2*j*math.sqrt(eps*(1-eps)),
            "fixed_p_ceiling_any_drive_resonant_area":8*j*duration*math.sqrt(eps*(1-eps)),
            "dark_static_to_driven_susceptibility_ratio":det**2/(det**2-carrier**2),
            "required":records,"finite_phase_drives":scans}


def compare(x,y):
    if isinstance(y,dict):
        assert x.keys()==y.keys()
        for k in y: compare(x[k],y[k])
    elif isinstance(y,list):
        assert len(x)==len(y)
        for a,b in zip(x,y):compare(a,b)
    elif isinstance(y,str): assert x==y
    else: assert math.isclose(x,y,rel_tol=5e-8,abs_tol=1e-9),(x,y)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    result=run(read(HERE/"inputs.json"))
    if args.check:
        compare(result,read(HERE/"results.json"))
        print("3916 static current, population bound and RF control verified")
    else: print(json.dumps(result,indent=2))
