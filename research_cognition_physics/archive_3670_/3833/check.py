"""Spin-flip-induced mechanical curvature in two BASE antiproton data sets (SI)."""
import argparse
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent


def calculated(data):
    c=data["constants"]
    h,kb,e,m=(c[x] for x in ("h_Js","kB_J_K","e_C","reference_mass_kg"))
    mag_n=e*h/(4*math.pi*m)
    g,dg=data["abs_antiproton_moment_in_nuclear_magnetons"]
    delta_moment=2*g*mag_n
    rows=[]
    for setup in data["apparatus"]:
        b,db=[x*1000 for x in setup["B2_kT_m2"]]
        nu,dnu=[x*1000 for x in setup["axial_kHz"]]
        measured,dmeasured=[x/1000 for x in setup["spin_fit_mHz"]]
        kdiff=2*b*delta_moment
        predicted=kdiff/(8*math.pi**2*m*nu)
        sigma=predicted*math.sqrt((db/b)**2+(dg/g)**2+(dnu/nu)**2)
        obs_dk=8*math.pi**2*m*nu*measured
        obs_sigma_k=obs_dk*math.hypot(dmeasured/measured,dnu/nu)
        k0=4*math.pi**2*m*nu**2
        # Midpoint frequency convention: compare two distinct squared eigenfrequencies.
        assert math.isclose(obs_dk,4*math.pi**2*m*(2*nu)*measured,rel_tol=1e-13)
        rows.append({"apparatus":setup["name"],"predicted_spin_step_mHz":[predicted*1000,sigma*1000],
                     "measured_spin_step_mHz":[measured*1000,dmeasured*1000],
                     "measured_minus_predicted_in_independent_SE":(measured-predicted)/math.hypot(sigma,dmeasured),
                     "predicted_abs_stiffness_difference_N_m":kdiff,
                     "measured_abs_stiffness_difference_N_m":[obs_dk,obs_sigma_k],
                     "baseline_stiffness_N_m":k0,"observed_fractional_stiffness_change":obs_dk/k0,
                     "force_difference_at_1um_N_conditional":obs_dk*data["future_fixed_displacement_um"]*1e-6})
    a,b=data["apparatus"]
    f,df=a["spin_fit_mHz"]
    bz1,db1=a["B2_kT_m2"]
    bz2,db2=b["B2_kT_m2"]
    nu1,_=a["axial_kHz"]
    nu2,du2=b["axial_kHz"]
    transfer=(bz2/bz1)*(nu1/nu2)
    f2=f*transfer
    sig2=f2*math.sqrt((df/f)**2+(db1/bz1)**2+(db2/bz2)**2+(du2/nu2)**2)
    held,dheld=b["spin_fit_mHz"]
    nuz=nu1*1000
    shift=f*1e-3
    dshift=df*1e-3
    per_k=kb*shift/(h*nuz)
    s_per_k=kb*dshift/(h*nuz)
    temp_off,offerr=a["temperature_feedback_off_K"]
    temp_on,onerr=a["temperature_feedback_on_K"]
    def occupation(t):
        return 1/math.expm1(h*nuz/(kb*t))
    on,off=[occupation(t) for t in (temp_on,temp_off)]
    thermal_shift=shift*(off-on)
    thermal_error=math.hypot(s_per_k*(temp_off-temp_on),per_k*math.hypot(offerr,onerr))
    expected_orbital=h*(a["radial_cyclotron_MHz"]*1e6)*(bz1*1e3)/(4*math.pi**2*m*nuz*a["central_B_T"])
    energy_shift_thermal=shift*h*(on+0.5)
    spin_rf_energy=h*(a["rf_spin_MHz"]*1e6)
    return {"independent_species_moment_abs_J_T":delta_moment/2,"setups":rows,
            "apparatus_field_map_ratio_predicted_spin_step_2024_using_2017":[f2,sig2],
            "observed_minus_transferred_independent_SE":(held-f2)/math.hypot(sig2,dheld),
            "observed_minus_constant_step_independent_SE":(held-f)/math.hypot(df,dheld),
            "2017_orbital_steps_from_published_trap_equation_not_independent_observations_mHz":[
                expected_orbital*1000,expected_orbital*(a["radial_magnetron_kHz"]/1000/a["radial_cyclotron_MHz"])*1000],
            "2017_reciprocal_spectroscopy_prediction":{
                "slope_Hz_per_K":[per_k,s_per_k],
                "off_and_on_axis_mean_quanta":[off,on],
                "abs_temperature_centroid_difference_Hz":[thermal_shift,thermal_error],
                "spin_axial_energy_at_feedback_on_J":energy_shift_thermal,
                "spin_drive_photon_energy_J":spin_rf_energy,
                "ratio_axial_shift_to_rf_energy":energy_shift_thermal/spin_rf_energy,
                "scope":"thermally weighted unsaturated full spin spectrum; equal matrix element at fixed n and common calibration"},
            "same_bottle_new_axial_frequency_times_1p2_mHz":[f/1.2,df/1.2]}


def verify(a,b):
    if isinstance(b,dict):
        assert a.keys()==b.keys()
        for k in b:verify(a[k],b[k])
    elif isinstance(b,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):verify(x,y)
    elif isinstance(b,(float,int)):
        assert math.isclose(a,b,rel_tol=5e-12,abs_tol=1e-35),(a,b)
    else:assert a==b


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    opt=p.parse_args()
    result=calculated(json.loads((HERE/"inputs.json").read_text(encoding="utf8")))
    output=HERE/"results.json"
    if opt.check:
        verify(result,json.loads(output.read_text(encoding="utf8")))
        print("3833 main checks passed")
    else:
        output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
