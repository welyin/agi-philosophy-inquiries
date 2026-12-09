"""Check a two-channel heat closure and forward-fold both frozen Rb spectra."""
import argparse
import bisect
import itertools
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
SQRT2 = math.sqrt(2)


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def interp(x,xs,ys):
    if x<=xs[0]:
        return ys[0]
    if x>=xs[-1]:
        return ys[-1]
    j=bisect.bisect_right(xs,x)
    f=(x-xs[j-1])/(xs[j]-xs[j-1])
    return ys[j-1]+f*(ys[j]-ys[j-1])


def cdf(z):
    return .5*math.erfc(-z/SQRT2)


def fold(table,col,sigmas,windows,delta):
    energy=[row[0] for row in table]
    density=[row[col] for row in table]
    lines=[0,59.5,186.2,238.6]
    knots=sorted(set(energy+lines))
    groups=[[0.,0.] for _ in range(len(windows)+1)]
    norm=0.
    for ll,rr in zip(knots,knots[1:]):
        parts=math.ceil((rr-ll)/.025)
        for j in range(parts):
            x=ll+(rr-ll)*j/parts
            y=ll+(rr-ll)*(j+1)/parts
            mass=(y-x)*(interp(x,energy,density)+interp(y,energy,density))/2
            norm+=mass
            sig_left,sig_right=interp(x,lines,sigmas),interp(y,lines,sigmas)
            # Probability of missing the fixed absolute-error budget is monotone in sigma.
            tails=[math.erfc(delta/(SQRT2*s)) for s in (sig_left,sig_right)]
            groups[-1][0]+=mass*min(tails)
            groups[-1][1]+=mass*max(tails)
            for g,(low,high) in enumerate(windows):
                cdfs=[]
                for edge in (low,high):
                    z=[(edge-p)/s for p,s in itertools.product((x,y),(sig_left,sig_right))]
                    cdfs.append((cdf(min(z)),cdf(max(z))))
                groups[g][0]+=mass*max(0,cdfs[1][0]-cdfs[0][1])
                groups[g][1]+=mass*min(1,cdfs[1][1]-cdfs[0][0])
    groups=[[max(0,x/norm-1e-11), min(1,y/norm+1e-11)] for x,y in groups]
    low,high,tail=groups
    return {"global_abs_error_exceedance":tail,
            "low_window_probability":low,"high_window_probability":high,
            "conditional_low_fraction":[low[0]/(low[0]+high[1]),low[1]/(low[1]+high[0])]}


def calculate():
    cfg=load(HERE/"inputs.json")
    parent=load(HERE/cfg["old"])
    opt=cfg["measured_instrument"]
    assay=cfg["assay"]
    design=cfg["design"]
    delta=design["delta_keV"]
    gamma_yield=opt["light_keV_per_MeV"]/1000
    capture_yield=.13/1000
    deposited,reported=4784.,5190.
    optical=(1-deposited/reported)/(gamma_yield-capture_yield)
    thermal=1-optical*gamma_yield
    alt_thermal,alt_optical=.8,10.
    trials=[]
    for name,h_meas,l_meas,e_true in [
            ("gamma_example",1000.,1000*gamma_yield,1000.),
            ("capture",reported,reported*capture_yield,deposited)]:
        assert abs(thermal*h_meas+optical*l_meas-e_true)<1e-9
        missing=e_true-alt_thermal*h_meas-alt_optical*l_meas
        assert missing>0
        trials.append({"class":name,"source_keV":e_true,"H_gamma_equiv_keV":h_meas,
                       "L_absorbed_by_Ge_keV":l_meas,"alternative_missing_keV":missing})
    lin_width=optical*opt["light_baseline_sigma_eV"]/1000
    n87=(assay["crystal_g"]*assay["rb_ppb"]*1e-9*assay["NA"]*
         assay["rb87_atom_fraction"]/assay["rb_molar_mass_g_mol"])
    activity=n87*parent["ingrowth_lambda_per_year"][0]/parent["units"]["julian_year_s"]
    recoil_count=activity*assay["exposure_h"]*3600
    candidates={}
    for col,label in enumerate(("Xi","empirical"),1):
        candidates[label]=fold(parent["spectral_data"]["table"],col,[.50,.9,1.3,1.7],
                               [design["L_keV"],design["H_keV"]],delta)
    assert candidates["Xi"]["conditional_low_fraction"][1]<candidates["empirical"]["conditional_low_fraction"][0]
    return {"trace_Rb":{"expected_parent_nuclei":n87,"activity_Bq":activity,
                        "expected_all_decays_98h_gross":recoil_count,
                        "relative_poisson_count_SD":1/math.sqrt(recoil_count),
                        "relative_assay_scale":assay["relative_budget"]},
            "two_standard_means":{"host_heat_per_gamma_equivalent":thermal,
                  "escaping_light_per_Ge_energy":optical,"effective_collection_efficiency":1/optical,
                  "alternative_host_heat_gain":alt_thermal,"alternative_light_gain":alt_optical,
                  "both_compatible_calibration_means":trials,
                  "100keV_pure_heater_gamma_equiv_predictions":[100/thermal,100/alt_thermal]},
            "conditional_noise":{"independent_light_term_rms_keV":lin_width,
                  "gaussian_lower_bound_on_abs_error_exceedance_from_light":
                       math.erfc(delta/(SQRT2*lin_width)),
                  "thermal_gamma_bias_allowable_yield_difference_keV_per_MeV_at_H220keV":
                       1000*delta/(220*optical),
                  "forced_light_3sigma_energy_if_extrapolating_beta_gamma_yield_keV":
                       (3*opt["light_baseline_sigma_eV"]/1000)/gamma_yield},
            "gaussian_heat_only_response":{"gamma_energy_knots_keV":[0,59.5,186.2,238.6],
                  "central_resolution_sigmas_keV":[.5,.9,1.3,1.7],
                  "energy_dependence":"Linear interpolation in sigma, constant beyond 238.6 keV; hypothetical same electron response, full containment, no loss or background.",
                  "fraction_enclosures":candidates}}


def check(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:
            check(a[key],b[key])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            check(x,y)
    elif isinstance(a,str):
        assert a==b
    else:
        assert math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-14),(a,b)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument("--write",action="store_true")
    group.add_argument("--check",action="store_true")
    args=p.parse_args()
    result=calculate()
    dest=HERE/"independent_results.json"
    if args.write:
        dest.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    else:
        check(result,load(dest))
        print("3726 independent heat/light calibration and conditional Gaussian windows passed")
