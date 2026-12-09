"""Rate transfer, independent historical spectra, and the 87Rb cavity budget."""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def integrate(table, column, lo, hi):
    masses, moments = [], []
    for left,right in zip(table,table[1:]):
        x,y=left[0],right[0]
        a,b=max(x,lo),min(y,hi)
        if a>=b:
            continue
        slope=(right[column]-left[column])/(y-x)
        fa=left[column]+slope*(a-x)
        fb=left[column]+slope*(b-x)
        assert fa>=-1e-15 and fb>=-1e-15
        masses.append((b-a)*(fa+fb)/2)
        moments.append((b-a)*((2*a+b)*fa+(a+2*b)*fb)/6)
    return math.fsum(masses),math.fsum(moments)


def compute():
    p=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    yr=p["units"]["julian_year_s"]
    jkev=1e3*p["units"]["eV_J"]
    l, dl, du=p["ingrowth_lambda_per_year"]
    lam=l/yr
    lif=math.log(2)/l
    half_box=[math.log(2)/(l+du),math.log(2)/(l-dl)]
    cr=p["crystal"]
    t=cr["live_s"]
    N,dN=cr["n87"]
    def events(n, fy, exposure):
        return n*(-math.expm1(-fy*exposure/yr))
    all_events=events(N,l,t)
    all_box=[events(N-dN,l-dl,t),events(N+dN,l+du,t)]
    obs,oe=cr["unfolded_10_282"]
    te,td=cr["all_extrapolated"]
    frac=obs/all_events
    frac_box=[(obs-oe)/all_box[1],(obs+oe)/all_box[0]]
    table=p["spectral_data"]["table"]
    top=table[-1][0]
    assert len(table)==315 and top==p["branch"]["Q_keV"]
    windows={}
    for i,name in [(1,"Xi_calculation"),(2,"2007_shape_in_2022_evaluation")]:
        tot,mom=integrate(table,i,0,top)
        count_frac=integrate(table,i,*cr["bin_keV"])[0]/tot
        mean=mom/tot
        assert abs(tot-1)<.001 and abs(mean-p["spectral_data"]["source_mean_keV"][i-1])<.04
        windows[name]={"spectrum_area":tot,"mean_electron_kinetic_keV":mean,
            "fraction_in_unfolded_window":count_frac,"window_prediction":all_events*count_frac,
            "window_minus_measured":all_events*count_frac-obs,
            "difference_divided_by_unfolded_count_uncertainty_only":(all_events*count_frac-obs)/oe,
            "interval_varying_only_ingrowth_and_crystal_inventory":[q*count_frac for q in all_box]}
    weak=p["cold"]
    rb=json.loads((HERE/weak["cavity"]).read_text(encoding="utf8"))["values"]
    sp=json.loads((HERE/weak["optical_scale"]).read_text(encoding="utf8"))
    Ncold=weak["N"]
    assert Ncold==rb["N_Rb87"] and weak["f_Hz"]==rb["frequency_Hz"]
    highQ=(top+p["branch"]["Q_unc_keV"])*jkev
    act=Ncold*lam
    upper_power=Ncold*(l+du)/yr*highQ
    empirical=windows["2007_shape_in_2022_evaluation"]["mean_electron_kinetic_keV"]
    history=[]
    for dt in weak["t_s"]:
        at_least_one=-math.expm1(-act*dt)
        upper_release=events(Ncold,l+du,dt)*highQ
        history.append({"duration_s":dt,"P_any_decay":at_least_one,
            "expected_total_release_upper_J":upper_release,
            "expected_electron_kinetic_emission_J_with_shape":events(Ncold,l,dt)*empirical*jkev,
            "material_trap_absorbed_heat_lower_J":0.0})
    def held_half(pair):
        measured,error=pair
        return {"value_yr":measured,"quoted_error_yr":error,
                "relative_difference_from_ingrowth":(measured-lif)/lif,
                "difference_in_own_error_units":(measured-lif)/error}
    return {"calibration":{"decay_constant_per_s":lam,"half_life_yr":lif,"half_life_box_yr":half_box},
       "electron_half_life_holdouts":{"liquid":held_half(p["liquid_half_life_yr"]),
                                     "crystal":held_half(cr["half_life_yr"])},
       "crystal":{"intrinsic_Bq":N*lam,"predicted_decays_live":all_events,"intrinsic_count_box":all_box,
            "prediction_minus_extrapolated_count_in_own_error_units":(all_events-te)/td,
            "unfolded_window_fraction_inferred_with_independent_rate":frac,
            "window_fraction_printed_error_box":frac_box,
            "inferred_unfolded_complement_below_10_or_above_282":all_events-obs,
            "shape_tests":windows,
            "minimum_mass_to_move_across_window_for_either_spectrum_or_any_convex_mix":
                min(row["fraction_in_unfolded_window"] for row in windows.values())-frac_box[1]},
       "cold":{"initial_activity_Bq":act,"mean_time_to_first_with_no_losses_yr":1/(Ncold*l),
            "max_mean_decay_power_W_in_printed_box":upper_power,
            "upper_power_relative_to_3721_one_photon_peak":upper_power/sp["2012"]["point_scatterer_max_net_heating_W"],
            "expected_electron_emitted_power_W_with_shape":act*empirical*jkev,
            "available_energy_minus_mean_electron_keV":top-empirical,
            "windows":history}}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a: compare(a[key],b[key])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b): compare(x,y)
    else:
        assert math.isclose(a,b,rel_tol=2e-12,abs_tol=1e-45),(a,b)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=compute()
    if args.check:
        compare(result,json.loads((HERE/"results.json").read_text(encoding="utf8")))
        assert result["cold"]["windows"][-1]["P_any_decay"]<2e-17
        assert result["crystal"]["predicted_decays_live"]>1e7
        print("PASS 3725: independent rate, historical two-spectrum test, rare heating bounds")
    else:
        print(json.dumps(result,indent=2))
