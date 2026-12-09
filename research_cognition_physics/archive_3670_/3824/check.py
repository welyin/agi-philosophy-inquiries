"""Matched winding charge, mobile tag check and native finite pulse area bound."""
import argparse
import itertools
import json
import math
import runpy
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/name).read_text(encoding="utf8"))


def checkpoint_ring(length, midpoint, angle):
    # Finite-link transport tensor a winding counter. States are position,
    # checkpoint bit and oriented cut flux. The cut is only the final bond.
    state={(0,0,0):1.0+0j}
    for left in range(length):
        right=(left+1)%length
        out={}
        for (site,visited,w),amp in state.items():
            choices=[(site,w,1)]
            if site in (left,right):
                second=right if site==left else left
                winding=(int(site==left)-int(site==right))*int(right==0)
                choices=[(site,w,math.cos(angle)),(second,w+winding,-1j*math.sin(angle))]
            for s,v,h in choices:
                key=(s,visited^int(left==midpoint-1 and s==midpoint),v)
                out[key]=out.get(key,0)+amp*h
        state=out
    assert abs(sum(abs(i)**2 for i in state.values())-1)<1e-12
    accepted={w:abs(a)**2 for (site,v,w),a in state.items() if site==0 and v and abs(a)>1e-16}
    assert accepted.keys()=={1}
    assert np.isclose(accepted[1],math.sin(angle)**(2*length),atol=1e-28)
    return accepted[1]


def pulse_table(c,dev,old):
    n=dev["cells_per_axis"]
    spec,_,aa,_,_=runpy.run_path(str(HERE/c["modes"]))["decompose"](n,dev["lambda"],0,[0,0,0])
    freqs=spec*dev["f0_Hz"]
    kx=np.repeat([2*np.pi*m[0]/n for m in itertools.product(range(n),repeat=3) if any(m)],2)
    phase=2*np.pi*freqs*c["ideal_impulse_spacing_ns"]*1e-9-kx
    stream=sum(np.exp(1j*s*phase) for s in range(n))
    th=1/np.tanh(dev["Planck_Js"]*freqs/(2*dev["Boltzmann_J_per_K"]*old["calibration_temperature_K"]))
    out={}
    for z in old["z_examples"]:
        q=z*aa/(2*spec)*abs(stream)**2
        zero_mhz=dev["f0_Hz"]*z/(2*n)*1e-6
        rows=[]
        for delay in c["registered_displacement_delay_ps"]:
            dt=delay*1e-12
            thermal=math.exp(-float((q*th)@(1-np.cos(2*np.pi*freqs*dt))))
            bound=math.cos(2*np.pi*dev["f0_Hz"]*z/n*dt*c["p_support_half_width"])
            assert bound>0
            rows.append([delay,round(thermal,8),round(bound,8),round(bound*thermal*c["instrument_overlap_if_qualified"],8)])
        ref0=read(c["old_six_link"])
        transverse_simul=z*aa/(2*spec)*abs(sum(np.exp(-1j*s*kx) for s in range(n)))**2
        old_vis=math.exp(-float(transverse_simul@th)/2-read(c["ring"])["uniform_phase_gaussian_std_rad"]**2/2)
        assert abs(old_vis-ref0["models"][old["z_examples"].index(z)]["uncompensated_straight_visibility_vacuum_and_0p12K"][1])<1e-8
        out[str(z)]=dict(timing=rows,uniform_unit_energy_change_MHz=round(zero_mhz,6),
                         illustrative_impulse_transverse_work_over_h_GHz=round(float(freqs@q)*1e-9,7),
                         initial_mean_harmonic_energy_over_h_MHz=round(zero_mhz*c["p_support_half_width"]**2*(1/3-2/np.pi**2),7))
    return out


def tag_test():
    # Pure maximally entangled qutrit and retained partner. Recover the
    # relative complex control fringe with only a tag eigenvalue weight.
    om=np.eye(3).reshape(-1)/np.sqrt(3)
    z=np.diag(np.exp(2j*np.pi*np.arange(3)/3))
    x=np.roll(np.eye(3),1,axis=0)
    ans={}
    for name,u in [("x",x),("z",z)]:
        both=np.kron(u,np.eye(3))
        rotated=both@om
        assert abs(np.vdot(om,rotated))<1e-12
        mask=[np.kron(v[:,None]@v[:,None].conjugate().T,np.eye(3)) for v in np.linalg.eig(u)[1].T]
        fidelities=sum(abs(np.vdot(om,p@om))**2 for p in mask)
        weight=abs(np.vdot(om,both.conj().T@rotated))
        empty=abs(np.vdot(om,both.conj().T@om))
        assert abs(fidelities-1/3)<1e-12
        ans[name]=dict(weighted_joint_fringe=round(float(weight),9),stationary_bypass=round(float(empty),9),
                       restored_partner_fidelity_after_eigenvalue_copy=round(float(fidelities),9))
    return ans


def calculate():
    c=read("inputs.json")
    dev=read(c["network"])
    old=read(c["ring"])
    gate=read(c["weak_link"])
    length=dev["cells_per_axis"]
    area=2*np.pi*gate["pulse_J_Hz"]*gate["pulse_duration_s"]
    success=checkpoint_ring(length,c["checkpoint_site"],area)
    assert np.isclose(checkpoint_ring(length,c["checkpoint_site"],np.pi/2),1)
    needed=c["positive_chance_budget"]
    bound_time=length*math.asin(needed**(1/(2*length)))/(2*np.pi*gate["pulse_J_Hz"])
    matrix=[[int(r==m) for r in c["known_standards"]] for m in c["candidate_charges"]]
    assert 2*c["p_support_half_width"] < min(abs(i-j) for i in c["candidate_charges"] for j in c["known_standards"] if i!=j)
    return dict(charge_order=c["candidate_charges"],reference_order=c["known_standards"],matched_ideal_conditional_visibility=matrix,
                per_link_pulse_area_rad=round(float(area),10),six_native_pulses_success_upper=float(format(success,'.11g')),
                expected_heralds_per_old_run_upper=float(format(success*read(c["trials"])["source_repetition_count_per_return_setting"],".8g")),
                necessary_total_loaded_gate_time_ns=round(bound_time*1e9,8),
                minimum_all_triggers_fringe_when_qualified=round(needed*c["complex_overlap_requirement"],7),
                timing_thermal_overlap_and_recoil=pulse_table(c,dev,read(c["impedance"])),tag_challenge=tag_test())


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    v=calculate()
    path=HERE/"results.json"
    if ap.parse_args().check:
        assert v==read("results.json")
    else:
        with path.open("x",encoding="utf8",newline="\n") as fp:
            fp.write(json.dumps(v,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps(v))
