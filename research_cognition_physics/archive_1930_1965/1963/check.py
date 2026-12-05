"""Sharp one-specimen error and a two-specimen, independent-length finite response."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy

import numpy as np

HERE=Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE/path).read_bytes())


def h(p):
    return -p*math.log(p)-(1-p)*math.log1p(-p)


def test_shape(first, second, side1, side2, k1, k2, target):
    # Independent Heron survey; the legs are mechanical, the third range is held out.
    lengths=[side1*(1+k1*(first-target)),side2*(1+k2*(second-target))]
    lengths.append(math.hypot(*lengths))
    s=sum(lengths)/2
    return math.sqrt(s*math.prod(s-x for x in lengths))


def calculate(cfg):
    native=runpy.run_path(str(HERE/cfg["circuit"]))
    u=native["compose"](read(cfg["heat_config"]))
    a=cfg["population_B"]
    old=read(cfg["old_results"])
    s0=cfg["calibration_to_entropy"]
    lower_pa,upper_pa=cfg["lower_upper_excitation_A"]
    vertices=read(cfg["mechanical_positions"])["survey_vertices"]
    ly,lz=vertices[2][1],vertices[3][2]
    reference=ly*lz/2
    slope=math.log((1-a)/a)
    quad=-1/(2*a*(1-a))
    k1=(s0*slope+math.sqrt((s0*slope)**2-4*s0*quad))/2
    k2=s0*slope-k1
    def pop(pa):
        return native["scenario"](u,a,pa,a,pa*a,0)["left_relative_occupation"]
    lo,hi=pop(lower_pa),pop(upper_pa)
    mid=pop(cfg["operating_excitation_A"])
    assert max(abs(lo-.2375),abs(hi-.2625),abs(mid-a))<1e-12
    chord=(h(hi)-h(lo))/(hi-lo)
    contact=1/(1+math.exp(chord))
    line=lambda x:h(lo)+(x-lo)*chord
    sharp=(h(contact)-line(contact))/2
    np.testing.assert_allclose([h(lo)-line(lo)-sharp,h(contact)-line(contact)-sharp,
                                 h(hi)-line(hi)-sharp],[-sharp,sharp,-sharp],rtol=0,atol=1e-12)
    rows={}
    for b in (lo,a,hi,old["cases"]["D_product"]["left_relative_occupation"]):
        j=b-a
        step=h(b)-h(a)
        table=np.array([[test_shape(y,z,ly,lz,k1,k2,a) for z in (0,1)] for y in (0,1)])
        weights=np.array([1-b,b])
        predicted=(weights @ table @ weights/reference-1)/s0
        np.testing.assert_allclose(predicted,slope*j+quad*j*j)
        # A shared word at the two stops: same marginals but linear mean over the entire family.
        reused=(weights @ table.diagonal()/reference-1)/s0
        np.testing.assert_allclose(reused-predicted, quad*b*(1-b))
        rows[f"{b:.9f}"]=[round(j,11),round(step,11),round(predicted,11),round(predicted-step,11),
                            round(reused-predicted,11)]
    eps=max(a-lo,hi-a)
    err=(1/lo**2-1/(1-lo)**2)*eps**3/6
    assert max(abs(rows[f"{x:.9f}"][3]) for x in (lo,hi)) <= err <sharp
    return {"affine_b_interval":[round(lo,9),round(hi,9)],"minimax_one_shot_slope":round(chord,11),
            "interior_equality_point":round(contact,11),"sharp_minimax_single_use_error_nat":round(sharp,12),
            "dimensionless_face_response":[round(k1,11),round(k2,11)],
            "positive_frozen_four_areas":table.round(9).tolist(),
            "uniform_two_use_error_bound_nat":round(err,12),
            "J_entropy_independent_shape_estimate_error_and_shared_word_bias":rows}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    out=calculate(read("inputs.json"))
    wire=json.dumps(out,indent=2)+"\n"
    dst=HERE/"results.json"
    if p.parse_args().check:
        assert json.loads(dst.read_bytes())==out
    else:
        dst.write_text(wire,encoding="utf8")
    print("1963 primary",hashlib.sha256(wire.encode()).hexdigest()[:12])
