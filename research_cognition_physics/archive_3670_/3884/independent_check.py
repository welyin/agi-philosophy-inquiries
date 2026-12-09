"""Pulse-height holdout and gamma-tag budgeting for qBounce, without image readings."""
import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def calculate(cfg):
    first, second = cfg["branches"]
    peaks = cfg["pulse_peaks_channels"]
    energy_low, energy_high = first["Li_MeV"], first["alpha_MeV"]
    gain = (peaks["alpha_I"]-peaks["Li_I"])/(energy_high-energy_low)
    pedestal = peaks["Li_I"]-gain*energy_low
    high = pedestal+gain*second["alpha_MeV"]
    pred_li = pedestal+gain*second["Li_MeV"]
    galpha=(peaks["alpha_II"]-peaks["alpha_I"])/(second["alpha_MeV"]-energy_high)
    peak = {"affine_gain_channels_per_MeV":gain,"effective_intercept_channels":pedestal,
            "alpha_II_prediction_channel":high,"alpha_II_observed_minus_predicted":peaks["alpha_II"]-high,
            "unresolved_Li_II_prediction_channel":pred_li,
            "alpha_only_gain_channels_per_MeV":galpha,
            "alpha_only_inferred_Li_I_channel":peaks["alpha_I"]+galpha*(energy_low-energy_high),
            "observed_separation_ratio":(peaks["alpha_II"]-peaks["alpha_I"])/(peaks["alpha_I"]-peaks["Li_I"]),
            "energy_separation_ratio":(second["alpha_MeV"]-energy_high)/(energy_high-energy_low)}
    energy = {key:sum(b["fraction"]*b[key] for b in cfg["branches"]) for key in
              ("alpha_MeV","Li_MeV","gamma_MeV")}
    charge = energy["alpha_MeV"]+energy["Li_MeV"]
    upper = charge+energy["gamma_MeV"]
    unit = cfg["counting_example"]["eV_J"]*1e6*cfg["counting_example"]["example_capture_rate_s"]
    balance = {"mean_charged_MeV":charge,"gamma_mean_MeV":energy["gamma_MeV"],
               "whole_event_MeV":upper,"solid_halfspace_stopping_MeV_per_capture_mean_bound":[charge/2,upper],
               "deposited_power_pW_at_example_capture_rate":[v*unit*1e12 for v in [charge/2,upper]]}
    foil = cfg["foil"]
    depth = foil["nominal_thickness_um"]
    rows = {}
    for speed in foil["selected_mono_speeds_m_s"]:
        a = (foil["rho_g_cm3"]*foil["avogadro_mol_inv"]/foil["A_g_mol"]*
             foil["thermal_cross_section_barn"]*1e-24*foil["v0_m_s"]/speed*1e-4)
        capture = -math.expm1(-a*depth)
        remaining = depth/capture-1/a
        tracks=[]
        for branch in cfg["branches"]:
            assert depth < min(branch["alpha_range_um"],branch["Li_range_um"])
            tracks.append([0.5*(1-remaining/branch[key]) for key in ["alpha_range_um","Li_range_um"]])
        eta_major=sum(tracks[0]); eta_minor=sum(tracks[1])
        event_eff=capture*(first["fraction"]*eta_major+second["fraction"]*eta_minor)
        rows[str(speed)]={"capture_per_incident":capture,"mean_remaining_um":remaining,
            "branch_I_track_given_capture":eta_major,"branch_II_track_given_capture":eta_minor,
            "any_track_per_incident":event_eff,
            "ratio_alpha_II_to_alpha_I_all_outgoing":second["fraction"]*tracks[1][0]/(first["fraction"]*tracks[0][0]),
            "unsubtracted_foil_gamma_per_example_coincidences":cfg["counting_example"]["gate_coincidences"]*(1/eta_major-1)}
        # An independent quadrature checks the capture depth calculation.
        n=2000
        dx=depth/n
        integrated=[0.,0.,0.]
        for i in range(n):
            x=(i+0.5)*dx
            mass=a*dx*math.exp(-a*x)
            integrated[0]+=mass
            integrated[1]+=mass*(depth-x)
            integrated[2]+=mass*(1-0.5*(depth-x)*(1/first["alpha_range_um"]+1/first["Li_range_um"]))
        assert math.isclose(integrated[0],capture,rel_tol=5e-7)
        assert math.isclose(integrated[1]/integrated[0],remaining,rel_tol=5e-7)
        assert math.isclose(integrated[2]/integrated[0],eta_major,rel_tol=5e-7)
    return {"pulse_peak_holdout":peak,"energy_ledger":balance,"one_side_converter":rows}


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=1e-11,abs_tol=1e-12)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check",action="store_true")
    group.add_argument("--write",action="store_true")
    parser.add_argument("--thesis-pdf",type=Path)
    args=parser.parse_args()
    cfg=json.loads((HERE/"independent_inputs.json").read_text(encoding="utf8"))
    if args.thesis_pdf:
        assert hashlib.sha256(args.thesis_pdf.read_bytes()).hexdigest()==cfg["thesis_pdf_sha256"]
    result=calculate(cfg)
    out=HERE/"independent_results.json"
    if args.write:
        out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    else:
        assert same(result,json.loads(out.read_text(encoding="utf8")))
        print("3884 independent OK")
