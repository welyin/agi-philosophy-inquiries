"""Sequential Weyl instruments and stress of the same relative scalar on the torus."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE/path).read_text(encoding="utf8"))


def calculate():
    cfg=read("inputs.json")
    x,y = read(cfg["geometry"])["rectangles_in_inverse_higgs_mass"]["narrow"]
    z=read(cfg["normal"])["normal_length_in_inverse_mass"]
    vol=x*y*z
    width=cfg["width"]
    cut=cfg["cut"]
    lam=cfg["early_strength"]
    eta=cfg["late_strength"]
    shift=cfg["y_shift"]
    dur=cfg["pulse_width"]
    n=np.arange(-cut,cut+1)
    k=2*np.pi*n/y; om=np.hypot(1,k)
    weights=np.sinc(k*width/(2*np.pi))**8 / ((151/315)*y/width)
    tail=2*(y/(np.pi*width))**8 / (7*(151/315)*y/width*cut**7)
    variance=float(sum(weights/(2*om)))
    rows={}
    for t in cfg["anchor_times"]:
        s=weights*np.cos(k*shift)
        comm=float(sum(s*np.sin(om*t)/om))
        cov=float(sum(s*np.cos(om*t)/(2*om)))
        spacelike=t+4*dur < shift-4*width
        if spacelike: assert abs(comm)<tail + 3e-14
        comm=0. if spacelike else comm
        joint=math.exp(-(lam**2+eta**2)*variance/2)*math.sinh(lam*eta*cov)
        delta=-2*math.exp(-eta**2*variance/2)*math.sin(lam*eta*comm/4)**2
        dp=-lam**2/(4*vol)*float(sum(weights*(k*np.sin(om*t)/om)**2))
        rows[str(t)]={"spacelike":spacelike,"commutator_over_i":comm,"symmetric_covariance":cov,
                      "Y_Y_correlation":joint,"probability_both_plus":(1+joint)/4,
                      "late_X_on_minus_idle":delta,"early_delta_p_x_minus_y_over_m4":dp}
    budget=cfg["instantaneous_compensation_per_active_region_over_m"]
    strength_bound=3*math.sqrt(math.e)/dur
    negative_bound=max(lam,eta)**2*strength_bound**2/8
    assert negative_bound<budget
    distinguish=abs(rows["8.0"]["late_X_on_minus_idle"])-2*cfg["terminal_mean_bias"]-4e-11
    assert distinguish>0
    return {"vacuum_variance":variance,"omitted_normalized_weight_bound":float(tail),
            "pulse_height_bound":strength_bound,"negative_drive_square_completion_bound":negative_bound,
            "one_early_field_work_over_m":lam**2/8,"late_additional_field_work_over_m":eta**2/8,
            "readable_mean_gap_after_two_biases":distinguish,
            "independent_preparations_per_menu_99_percent":math.ceil(8*math.log(400)/distinguish**2),
            "times":rows}


def agree(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:agree(a[k],b[k])
    else:assert math.isclose(a,b,rel_tol=2e-11,abs_tol=3e-16)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    results=calculate()
    f=HERE/"results.json"
    if args.check: agree(results,read(f))
    else:f.write_text(json.dumps(results,indent=2)+"\n",encoding="utf8")
    print("2882 causal finite strength two-copy Ramsey instruments PASS")

