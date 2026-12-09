"""Cavity sideband thermometry with optical diffusion, finite frequency bins and gain."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import tarfile
import numpy as np


HERE=Path(__file__).resolve().parent


def run(inp):
    pub=inp["published"]
    design=inp["new_validation_design"]
    h_over_k=inp["exact_SI"]["h_J_s"]/inp["exact_SI"]["k_B_J_per_K"]*1e9
    def population(f,t):
        return 1/math.expm1(h_over_k*f/t)
    def temperature(f,n):
        return h_over_k*f/math.log1p(1/n)
    T,dt=pub["atomic_absorption_temperature_critical_nK"]
    k=pub["cavity_amplitude_decay_over_2pi_Hz"]
    det=pub["effective_detuning_magnitude_over_2pi_MHz"][0]*1e6
    width=pub["spectral_bin_Hz"]/2
    freqs=design["selected_bin_centers_Hz"]
    windows=[]
    for f in freqs:
        n=population(f,T)
        merged_low=math.exp(-h_over_k*(f+width)/(T-dt))
        merged_high=math.exp(-h_over_k*(f-width)/(T+dt))
        gain_free=math.exp(2*(f+width)/k)
        gain_exact=((det+f)**2+k*k)/((det-f)**2+k*k)
        windows.append({
            "selected_Hz":f, "thermal_mode_n_at_central_T":n,
            "material_blue_over_red_equilibrium_center":n/(1+n),
            "material_ratio_window_with_T_sensitivity":[merged_low,merged_high],
            "max_ratio_filter_factor_unknown_detuning_including_bin":gain_free,
            "effective_single_pole_max_of_ratio_and_reciprocal_center":gain_exact,
            "backaction_equal_to_thermal_at_D_photons_for_example_gamma":
                n*design["example_damping_over_2pi_Hz"]/k
        })
    f=freqs[0]
    assert freqs[1]==2*f
    assert abs(windows[0]["material_blue_over_red_equilibrium_center"]**2-
               windows[1]["material_blue_over_red_equilibrium_center"])<1e-14
    bath=population(f,T)
    g=design["illustrative_readout_gain"]
    gamma=design["example_damping_over_2pi_Hz"]
    extra=design["matched_frequency_extra_occupations"]
    rows=[]
    for x in extra:
        D=gamma*x/k
        R,B=D*(bath+x+1),D*(bath+x)
        n=B/(R-B)
        assert abs(temperature(f,n-k*(R-B)/gamma)-T)<1e-11
        # Flux convention uses angular damping rates, not quoted cyclic linewidths.
        flux=2*(2*math.pi*k)*(R-B)
        rows.append({"R_intracavity":R,"B_intracavity":B,"ratio_temperature_nK":
                     temperature(f,n),"rate_excess_quanta_per_s":flux,
                     "ux":g*(R-B)*k/gamma,"y":n})
    x=np.array([z["ux"] for z in rows])
    y=np.array([z["y"] for z in rows])
    inv_gain=(y[1]-y[0])/(x[1]-x[0])
    n0=y[0]-inv_gain*x[0]
    assert abs(n0-bath)<1e-14 and abs(inv_gain*g-1)<1e-14
    pred=n0+inv_gain*x[2]
    assert abs(pred-y[2])<1e-14
    lower_T=pub["atomic_absorption_temperature_initial_nK"][0]
    hidden=bath-population(f,lower_T)
    assert hidden>0
    for qq in extra:
        assert abs(population(f,lower_T)+hidden+qq-(bath+qq))<1e-14
    widths_fit=[]
    for power,(p0,p1,p2) in zip(design["test_relative_pump_powers_on_published_linewidth_fit"],
                             pub["linewidth_fit_p0_over_2pi_Hz_p1_p2"],strict=True):
        widths_fit.append(p0*(power-1)/(p1*p1+(power-1)**2)**p2)
    return {"equilibrium_bin_predictions_conditional_on_same_bath":windows,
            "linewidths_from_published_empirical_fit_over_2pi_Hz":widths_fit,
            "excess_per_unit_D_at_each_pump":[k/w for w in widths_fit],
            "ratio_of_excess_per_unit_D_on_the_two_pump_sides":widths_fit[1]/widths_fit[0],
            "virtual_matched_frequency_challenge_not_measured":rows,
            "recovered_gain":1/inv_gain,"recovered_T_nK":temperature(f,n0),
            "heldout_mode_n":pred,"heldout_noise_residual_if_extra_route_is_switched":
                design["third_point_extra_symmetric_noise_occupation"],
            "intercept_absolute_error_multiplier_if_only_y_uncertain":
                (x[1]+x[0])/(x[1]-x[0]),
            "symmetric_noise_occupation_that_hides_20_vs_38_nK":hidden,
            "fbin_width_reciprocal_of_window_Hz":1e3/pub["analysis_window_ms"]}


def rounded(x):
    if isinstance(x,dict): return {k:rounded(v) for k,v in x.items()}
    if isinstance(x,list): return [rounded(v) for v in x]
    if isinstance(x,(float,np.floating)): return float(format(x,".11g"))
    return x


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--source-archive",type=Path)
    args=parser.parse_args()
    inp=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    if args.source_archive:
        with tarfile.open(args.source_archive) as src:
            assert sorted(src.getnames())==sorted(inp["author_source_members"])
            tex=src.extractfile("arxivVersion.tex").read()
            assert hashlib.sha256(tex).hexdigest()==inp["author_tex_sha256"]
    result=rounded(run(inp))
    path=HERE/"results.json"
    if args.check:
        assert result==json.loads(path.read_text(encoding="utf8"))
        print("3869 main results verified")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
