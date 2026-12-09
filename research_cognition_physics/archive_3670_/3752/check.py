"""Independent-source triplet position predictions and uncertainty geometry for Virgo."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent


def covariance(row):
    theta=np.deg2rad(row[4])
    axis=np.array([math.cos(theta), math.sin(theta)])
    return row[3]**2*np.eye(2)+(row[2]**2-row[3]**2)*np.outer(axis,axis)


def tolerance(displacement, rows, directions):
    """Minkowski sum of the published ellipses, all dilated by the same factor."""
    d=np.array(displacement)
    cov=[covariance(row) for row in rows]
    denom=sum(np.sqrt(np.einsum("ij,jk,ik->i",directions,c,directions)) for c in cov)
    values=abs(directions@d)/denom
    idx=int(np.argmax(values))
    # Support functions are Lipschitz with constant <= major axis.
    a=sum(row[2] for row in rows)
    b=sum(row[3] for row in rows)
    gap=np.linalg.norm(d)*(1/b+a/b**2)*np.pi/(2*len(directions))
    independent_radius=np.sqrt(d@np.linalg.solve(sum(cov),d))
    return {"displacement_mm":d.tolist(),"distance_mm":float(np.linalg.norm(d)),
            "independent_covariance_radius":float(independent_radius),
            "joint_ellipse_dilation_lower":float(values[idx]),
            "joint_ellipse_dilation_upper":float(values[idx]+gap),
            "separating_axis_deg":180*idx/len(directions)}


def calculate(q):
    dates=q["days"]
    near=q["near"]
    far=q["far"]
    assert len(near)==len(far)==len(dates)
    angles=np.arange(q["grid_angles"])*np.pi/q["grid_angles"]
    directions=np.column_stack((np.cos(angles),np.sin(angles)))
    diff=[np.array(n[:2])-np.array(f[:2]) for n,f in zip(near,far)]
    daily={day:tolerance(d,[n,f],directions)
           for day,d,n,f in zip(dates,diff,near,far)}
    pairs={}
    for i,j in itertools.combinations(range(len(dates)),2):
        pairs[f"{dates[i]}/{dates[j]}"]=tolerance(diff[j]-diff[i],
            [near[i],far[i],near[j],far[j]],directions)
    syst=q["systematic_rows"]
    relative_offset=np.subtract(syst["near"][:2],syst["far"][:2])
    sys_result=tolerance(relative_offset,[syst["near"],syst["far"]],directions)
    pre_offset=np.subtract(syst["near"][:2],syst["pre_far"][:2])
    previous_prediction=tolerance(pre_offset,[syst["near"],syst["pre_far"]],directions)

    geom={}
    for d in q["nominal_dist_m"]:
        x=(q["axis_offset_commissioning_mm"]/1000)/d
        closer,farther=(1-x)**-4,(1+x)**-4
        geom[str(d)]={"single_near_fraction":closer-1,
                     "half_sum_fraction":(closer+farther)/2-1,
                     "odd_contrast":(closer-farther)/(closer+farther)}
    s=q["june_injected_strain"]
    base=np.array(s["common_commissioning_F_N"])
    strain={k:(100*(np.array(v)/base-1)).tolist() for k,v in s.items()}
    old=q["o4_normalized_from_2299"]
    er=q["er16_fig8"]
    # The model correction multiplies the finite source prediction at each nominal d.
    lever=math.log(q["nominal_dist_m"][1]/q["nominal_dist_m"][0])
    after=1+old["after_pct"]/100
    before=1+old["before_pct"]/100
    total=old["after_diff_sys_pct"]+old["after_stat_pct"]
    delta_bounds=[-math.log(after+total/100)/lever,-math.log(after-total/100)/lever]
    output={"daily":daily,"first_to_last_fixed_bias":pairs[dates[0]+"/"+dates[-1]],
        "pair_diagnostics":pairs,"june_centers_systematic":sys_result,
        "pre_far_predicts_post_near_systematic":previous_prediction,
        "simple_opposed_pair_radial_model":geom,"reported_2d_minus_commissioning_percent_F_N":strain,
        "unit_relative_response_retrospective":{"march_measurement":1+er["FbyN_minus1_pct"]/100,
          "march_stat_separation":abs(er["FbyN_minus1_pct"])/er["stat_pct"],
          "nominal_freq_cross_group_sys_width_range_pct":[abs(np.diff(er["nom_36_sys_pct"])[0]),sum(er["nom_36_sys_pct"])],
          "o4_early_prediction_using_march_pct":er["FbyN_minus1_pct"],
          "o4_early_minus_march_pct":old["before_pct"]-er["FbyN_minus1_pct"],
          "o4_early_minus_march_independent_stat_width_pct":math.hypot(old["before_stat_pct"],er["stat_pct"])},
        "restricted_extra_radial_exponent":{"log_distance_lever":lever,
           "delta_p_if_same_PVC_no_differential_gain":-math.log(after)/lever,
           "delta_p_registered_margin_bounds_deterministic_only":delta_bounds,
           "al_relative_pvc_if_stable":before/after,"two_logged_observations_rank":2,
           "rank_with_unknown_log_far_near_gain":int(np.linalg.matrix_rank(
                [[1,-lever,1],[0,-lever,1]]))}}
    return output


def compare(value,saved):
    if isinstance(saved,dict):
        assert value.keys()==saved.keys()
        for key in saved:
            compare(value[key],saved[key])
    elif isinstance(saved,list):
        assert len(value)==len(saved)
        for a,b in zip(value,saved):
            compare(a,b)
    elif isinstance(saved,(float,int)):
        assert math.isclose(value,saved,rel_tol=2e-11,abs_tol=2e-11),(value,saved)
    else:
        assert value==saved


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--thesis",type=Path,help="optional original source PDF for exact hash")
    args=parser.parse_args()
    cfg=json.loads((ROOT/"inputs.json").read_text(encoding="utf-8"))
    if args.thesis:
        with args.thesis.open("rb") as src:
            assert hashlib.file_digest(src,"sha256").hexdigest()==cfg["thesis_sha256"]
    result=calculate(cfg)
    path=ROOT/"results.json"
    if args.check:
        compare(result,json.loads(path.read_text(encoding="utf-8")))
        print("PASS 3752: five cross-triplet heldouts, pair differences and geometry")
    else:
        path.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")