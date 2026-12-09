"""Independent torsional, illumination and double-ratio tests for Virgo WE."""
import argparse
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent


def analyze(v):
    mass=v["legacy_mass_kg"]
    k=mass/v["design_pitch_inertia_kg_m2"]
    obs=v["actual_scan_heldout"]["pc_ratio_change_magnitude_pct"]/100
    w=v["nominal_design_IFO_beam_radius_mm"]
    px,py=v["hotspot_x_y_mm"]
    target=v["independent_test"]["desired_fractional_readout_error"]
    scans={}
    for d in v["scan_down_mm"]:
        m=d/1000
        scans[str(d)]={
            "both_centered_both_moved_pct":100*k*m*m,
            "both_centered_Pcal_fixed_pct":0,
            "fixed_Pcal_O3_20mm_halfwidth_pct_if_carried":100*k*m*v["o3_centering_halfwidth_mm"]["pcal"]/1000,
            "unknown_effective_Pcal_mm_for_observed_magnitude":obs/(k*m)*1000,
            "effective_Pcal_error_mm_for_design_precision":target/(k*m)*1000,
            "angular_readout_pm_per_nrad":d,
            "power_factor_needed_for_equal_flux_at_down_spot":math.exp(2*(2*py*d+d*d)/w**2),
            "spot_intensity_ratio_fixed_incident_power":{
                "down":math.exp(-2*(2*py*d+d*d)/w**2),
                "up":math.exp(-2*(-2*py*d+d*d)/w**2),
                "left":math.exp(-2*(2*px*d+d*d)/w**2)},
        }
    d=v["independent_test"]["main_symmetric_mm"]/1000
    e=v["independent_test"]["pcal_symmetric_mm"]/1000
    s=k*d*e
    g=v["closure_factors_for_numeric_test"]
    y=[[g["row"][i]*g["col"][j]*(1+a*b*s)
        for j,b in enumerate([1,-1])] for i,a in enumerate([1,-1])]
    cross=y[0][0]*y[1][1]/(y[0][1]*y[1][0])
    assert math.isclose((math.sqrt(cross)-1)/(math.sqrt(cross)+1),s,abs_tol=1e-14)
    # A fixed, location-independent angular dither also probes the mechanical/ray lever.
    r=v["radius_m"]
    thick=v["thickness_m"]
    center=v["o3_centering_halfwidth_mm"]
    geom=12/(3*r*r+thick*thick)
    return {"design_M_by_I_per_m2":k,"uniform_cylinder_M_by_I_per_m2":geom,
            "other_transverse_design_M_by_I_per_m2":mass/v["design_other_transverse_inertia_kg_m2"],
            "conditional_O3_same_direction_percent":100*k*center["main"]*center["pcal"]*1e-6,
            "displacements":scans,
            "crossed_four_readouts":{"dimensionless_rotation":s,"example_raw_positive_amplitudes":y,
            "predicted_cross_ratio":cross,"translation_only_cross_ratio":1,
            "log_halfwidth_per_amplitude_for_disjoint_models":math.atanh(s)/2,
            "sufficient_log_halfwidth_to_reject_null_at_central_prediction":math.atanh(s)}}


def verify(a,b):
    if isinstance(b,dict):
        assert a.keys()==b.keys()
        for k in b:
            verify(a[k],b[k])
    elif isinstance(b,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            verify(x,y)
    else:
        assert math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-15),(a,b)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    result=analyze(json.loads((HERE/"inputs.json").read_text(encoding="utf-8")))
    path=HERE/"results.json"
    if args.check:
        verify(result,json.loads(path.read_text(encoding="utf-8")))
        print("PASS 3754: independent inertia, two spot coordinates, local power and cross-ratio")
    else:
        path.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
