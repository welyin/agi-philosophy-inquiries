"""Independent-axis calibration transfer and magnetic-torque identifiability."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def box(value):
    m,d=value
    return m-d,m+d


def rounded(values):
    return [round(float(v),9) for v in values]


def calculate():
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    sample=cfg["dunsmore2022"]
    rows=sample["axis_order"]
    warm=sample["warm_C_aNm_per_mV"]
    cold=sample["cold_C_aNm_per_mV"]
    ratios=[]
    for w,c in zip(warm,cold):
        wlo,whi=box(w)
        clo,chi=box(c)
        ratios.append((clo/whi,chi/wlo))
    anchor=cold[0][0]/warm[0][0]
    table={}
    for j in (1,2):
        lo,hi=box(warm[j])
        rmin,rmax=ratios[0]
        prediction=(rmin*lo,rmax*hi)
        measured=box(cold[j])
        assert prediction[1]<measured[0]
        factor=math.sqrt(ratios[j][0]/rmax)
        independent_fraction=(factor-1)/(factor+1)
        table[rows[j]]={"nominal_predicted_cold":round(anchor*warm[j][0],9),
                        "table_input_boxes_predicted":rounded(prediction),
                        "printed_cold_box":rounded(measured),
                        "possible_extra_per_entry_independent_fraction_to_touch":round(independent_fraction,9)}
    sys=sample["whole_scale_systematic_fraction"]
    stressed=[(a*(1-sys)/(1+sys), b*(1+sys)/(1-sys)) for a,b in ratios]
    common=(max(a for a,b in stressed),min(b for a,b in stressed))
    assert common[0]<common[1]
    phi=math.radians(sample["Hall_azimuth_deg"])
    e=np.array((math.cos(phi),math.sin(phi),0))
    t=np.array((-math.sin(phi),math.cos(phi),0))
    z=np.array((0.,0.,1.))
    bias=1000*sample["Hall_min_field_kA_per_m"]
    drive=np.array([v[0] for v in sample["coil_modeled_perA_Am"]])
    mu=4e-7*math.pi
    area=math.pi*(sample["diameter_measured_um"]*1e-6/2)**2

    def torque(thickness_nm, ms_kAm, coil, stiffness_ratio):
        moment=ms_kAm*1e3*area*thickness_nm*1e-9
        aligned=moment*e
        # Same fixed (illustrative) perpendicular stiffness in the two candidates.
        dm=moment*(np.dot(coil,t)*t/(bias*(1+stiffness_ratio)) +
                   np.dot(coil,z)*z/(bias+1e3*ms_kAm))
        out=mu*(np.cross(aligned,coil)+np.cross(dm,bias*e))*1e18
        return out

    sample_t=sample["magnetic_thickness_nm"]
    sample_m=sample["Ms_68K_kA_per_m"]
    a,b=[torque(sample_t[0],sample_m[0],drive,k) for k in cfg["test"]["extra_azimuthal_stiffness_as_fraction_H"]]
    np.testing.assert_allclose(a[:2],b[:2],atol=1e-12)
    assert abs(a[2])<1e-12 and abs(b[2])>1.
    amps=[]
    for thick,ms,hx,hy in itertools.product(box(sample_t),box(sample_m),
                                            box(sample["coil_modeled_perA_Am"][0]),box(sample["coil_modeled_perA_Am"][1])):
        amps.append(abs(torque(thick,ms,[hx,hy,drive[2]],1)[2]))
    # Vector closure remains exact for arbitrary angular lag when all axes share a frequency.
    rng=np.random.default_rng(3819)
    for _ in range(200):
        h0=rng.normal(size=3)
        if abs(h0[2])<.01:
            continue
        m=rng.normal(size=3)
        h=rng.normal(size=3)+1j*rng.normal(size=3)
        dm=rng.normal(size=3)+1j*rng.normal(size=3)
        tau=np.cross(m,h)+np.cross(dm,h0)
        known=np.cross(m,h)
        held=known[2]-np.dot(h0[:2],tau[:2]-known[:2])/h0[2]
        np.testing.assert_allclose(tau[2],held,atol=1e-12)
    early=cfg["fast2021"]
    torque_peak=early["first_z_magnitude_approx_aNm"]*1e-18
    return {"cold_to_warm_x_ratio":round(anchor,9),"cold_to_warm_boxes":list(map(rounded,ratios)),
            "held_out_table_S1":table,"common_ratio_if_each_entry_has_20pct_independent_extra_error":rounded(common),
            "thin_disk_nominal_volume_m3":float(f"{area*sample_t[0]*1e-9:.12g}"),
            "moment_nominal_Am2":float(f"{area*sample_t[0]*1e-9*sample_m[0]*1e3:.12g}"),
            "synthetic_planar_operating_point_response_aNm_per_A":{"free_in_plane":rounded(a),"pinned_in_plane":rounded(b),
            "abs_cross_axis_difference_box":rounded([min(amps),max(amps)])},
            "synchronous_projection_angular_error_amplification_cot_beta":{
                str(v):round(1/math.tan(math.radians(v)),9) for v in cfg["test"]["prescribed_tilt_deg"]},
            "first_transition_to_vortex_field_span_kA_per_m":early["x_transitions_kA_per_m"][1]-early["x_transitions_kA_per_m"][0],
            "angular_impulse_halfcycle_Js_only_if_z_value_is_peak_sinusoid":float(f"{torque_peak/(math.pi*early['axes_MHz'][2]*1e6):.8g}")}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calculate()
    path=HERE/"results.json"
    if args.check:
        assert result==json.loads(path.read_text(encoding="utf8"))
    else:
        with path.open("x",encoding="utf8",newline="\n") as f:
            f.write(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(result,ensure_ascii=False))
