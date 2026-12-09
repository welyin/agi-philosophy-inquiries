"""Band mass sum rule, a finite-ramp atomic displacement, and external controls."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def bloch(s, q, side=10):
    momenta=q+2*np.arange(-side,side+1)
    links=np.full(2*side,-s/4)
    h=np.diag(momenta**2+s/2)+np.diag(links,1)+np.diag(links,-1)
    energy,states=np.linalg.eigh(h)
    return energy,states,momenta


def strength(s,recoil_hz,side):
    energy,states,p=bloch(s,0,side)
    gaps=energy[1:]-energy[0]
    matrix_element=states[:,1:].T@(p*states[:,0])
    f=4*abs(matrix_element)**2/gaps
    q=.0005
    # Richardson curvature check independent of momentum matrix elements.
    def curvature(step):
        return (bloch(s,step,side)[0][0]+bloch(s,-step,side)[0][0]-2*energy[0])/(2*step**2)
    curv=(4*curvature(q)-curvature(2*q))/3
    assert abs(curv-(1-sum(f)))<5e-6
    return {"intraband_fraction":float(1-sum(f)),"first_interband_fraction":float(f[0]),
        "higher_interband_fraction":float(sum(f[1:])),"gap_to_first_Hz":float(gaps[0]*recoil_hz),
        "gap_to_next_odd_Hz":float(gaps[2]*recoil_hz),
        "next_odd_fraction":float(f[2]),"above_15_kHz_fraction":float(f[gaps*recoil_hz>15000].sum()),
        "m_star_over_bare":float(1/(1-sum(f)))}


def ramp_probe(data, dt_us, recoil_hz, recoil_velocity):
    ramp=data["ramp_duration_us"]*1e-6
    acceleration=data["applied_F_over_bare_m_m_s2"]
    s=data["measured_depth_Er"]
    windows=data["model_output_windows_us"]
    dt=dt_us*1e-6
    def q(t):
        return acceleration/recoil_velocity*(t*t/(2*ramp) if t<ramp else t-ramp/2)
    side=7
    _,states,p0=bloch(s,0.,side)
    psi=states[:,0].astype(complex)
    recorded={}
    needed={round(v/dt_us) for pair in windows for v in pair}
    for step in range(1,max(needed)+1):
        e,base,_=bloch(s,q((step-.5)*dt),side)
        psi=base@(np.exp(-2j*math.pi*recoil_hz*dt*e)*(base.T@psi))
        if step in needed:
            recorded[step]=float((abs(psi)**2)@(p0+q(step*dt)))*recoil_velocity
    assert abs(np.linalg.norm(psi)-1)<1e-10
    return [(recorded[round(b/dt_us)]-recorded[round(a/dt_us)])/((b-a)*1e-6)/acceleration
            for a,b in windows]


def run():
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    cs,rb,li,sr=[cfg[k] for k in ("constants","Rb","Li","Sr")]
    mass_rb, mass_li=[cs["u_kg"]*cs[k] for k in ("rb87_u","li7_u")]
    d_rb,d_li=[v["lattice_spacing_nm"]*1e-9 for v in (rb,li)]
    h=cs["h_J_s"]
    recoil_rb=h/(8*mass_rb*d_rb*d_rb)
    recoil_li=h/(8*mass_li*d_li*d_li)
    v_r=h/(2*d_rb*mass_rb)
    s=rb["measured_depth_Er"]
    rs=strength(s,recoil_rb,8)
    ref=strength(s,recoil_rb,14)
    assert all(math.isclose(rs[k],ref[k],rel_tol=1e-9,abs_tol=1e-10) for k in rs)
    acceleration=rb["applied_F_over_bare_m_m_s2"]
    bloch_hz=mass_rb*acceleration*d_rb/h
    fitted_gap=strength(rb["GPE_matched_depth_Er"],recoil_rb,8)["gap_to_first_Hz"]
    np_acc=ramp_probe(rb,.125,recoil_rb,v_r)
    coarse=ramp_probe(rb,.25,recoil_rb,v_r)
    assert np.max(np.abs(np.array(np_acc)-coarse))<1e-5
    q_distance=[acceleration*(sum(w)*.5e-6-rb["ramp_duration_us"]*.5e-6)/v_r
                for w in rb["model_output_windows_us"]]
    e0,_,_=bloch(li["real_space_example_depth_Er"],0)
    e1,_,_=bloch(li["real_space_example_depth_Er"],1)
    width=(e1[0]-e0[0])*recoil_li
    exc=d_li*width/li["Bloch_frequency_Hz"]
    effective_ratio=strength(li["real_space_example_depth_Er"],recoil_li,8)["m_star_over_bare"]
    se=li["excited_band_test_depth_Er"]
    wb=np.abs(bloch(se,1)[0][:2]-bloch(se,0)[0][:2])*recoil_li
    sr_delta=sr["g_atom_m_s2"]-sr["g_FG5_m_s2"]
    return {"round":3086,"rubidium":{"recoil_Hz":recoil_rb,"recoil_mm_s":v_r*1000,**rs,
        "slow_Bloch_frequency_Hz":bloch_hz,"fast_period_us":1e6/rs["gap_to_first_Hz"],
        "slow_Bloch_period_us":1e6/bloch_hz,"step_initial_acceleration_m_s2":acceleration,
        "ground_band_only_initial_acceleration_m_s2":acceleration*rs["intraband_fraction"],
        "matched_GPE_input_gap_reference_Hz":fitted_gap,
        "nominal_to_matched_gap_ratio":rs["gap_to_first_Hz"]/fitted_gap,
        "nominal_to_matched_slow_frequency_ratio":acceleration/rb["GPE_matched_acceleration_m_s2"],
        "finite_linear_ramp_window_ratio_a_over_drive":np_acc,
        "window_center_q_over_recoil_k":q_distance,
        "interband_oscillator_strengths_are_excited_atom_fractions":False},
        "lithium":{"period_s":1/li["Bloch_frequency_Hz"],"predicted_bandwidth_Hz":float(width),
            "first_excursion_um":float(exc*1e6),"first_excursion_sites":float(exc/d_li),
            "ground_band_center_mass_ratio_at_5p4_Er":effective_ratio,
            "ordinary_atom_mass_dipole_change_per_atom_kg_m":float(mass_li*exc),
            "erroneous_band_mass_dipole_change_per_atom_kg_m":float(mass_li*exc*effective_ratio),
            "ground_excited_bandwidth_Hz":wb.tolist(),
            "ground_excited_peak_to_peak_um":(wb*d_li*1e6/li["excited_band_test_Bloch_Hz"]).tolist(),
            "excited_to_ground_excursion_ratio":float(wb[1]/wb[0])},
        "strontium":{"g_atom_minus_FG5_m_s2":sr_delta,
            "difference_in_combined_reported_unc":sr_delta/math.hypot(sr["g_atom_unc_m_s2"],
                                                                     sr["g_FG5_unc_m_s2"])},
        "measured_active_source_gravity":False}


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    if isinstance(a,float):
        return math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-10)
    return a==b


if __name__=="__main__":
    cmd=argparse.ArgumentParser()
    cmd.add_argument("--check",action="store_true")
    check=cmd.parse_args().check
    values=run()
    path=HERE/"results.json"
    if check:
        if not close(values,json.loads(path.read_text(encoding="utf-8"))):
            raise SystemExit("3086 saved results differ")
        print("3086 band weight, finite pulse and real-space controls verified")
    else:
        path.write_text(json.dumps(values,indent=2)+"\n",encoding="utf-8")
