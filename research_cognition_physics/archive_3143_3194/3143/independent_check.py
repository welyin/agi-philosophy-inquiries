"""Tree-level type II control, with massive-pole angular zeros and finite resolution."""
import argparse
import json
import math
from pathlib import Path


def invariants(x, cosine):
    return (x, -x*(1-cosine)/2, -x*(1+cosine)/2)


def relative_amplitude(x, cosine):
    return math.prod(math.gamma(1-z)/math.gamma(1+z) for z in invariants(x,cosine))


def pole_residue(level, cosine):
    y = -level*(1-cosine)/2
    zeros = math.prod((y+j)**2 for j in range(1,level))
    return y*(y+level)*zeros/(math.factorial(level)*math.factorial(level-1))


def contact(x, cosine):
    values = invariants(x,cosine)
    q = sum(v*v for v in values)
    reference_q = 3*0.25**2/2
    return math.prod(values)*q*(q-reference_q)


def calculate():
    data = {}
    for x, angle in ((.25,0.),(.5,0.),(.75,0.),(.75,.5)):
        value = relative_amplitude(x,angle)
        offset = contact(x,angle)
        data[str((x,angle))] = [round(v,10) for v in (value,value**2,offset,(value+offset)**2)]
    assert data[str((.25,0.))][2] == 0
    step=1e-5
    for level in (1,2,3):
        for mu in (0.,.5):
            half_jump = step*(relative_amplitude(level+step,mu)
                              - relative_amplitude(level-step,mu))/2
            assert math.isclose(half_jump,pole_residue(level,mu),abs_tol=2e-8)
    right_angle_slope=(relative_amplitude(2+step,0)-relative_amplitude(2-step,0))/(2*step)
    assert abs(right_angle_slope-.125) < 1e-8
    angular_width=.1
    averaged_residue_sq=(angular_width**4/5-2*angular_width**6/7+angular_width**8/9)/4
    points=10000
    angular_numeric=sum(pole_residue(2,-angular_width+2*angular_width*(j+.5)/points)**2
                        for j in range(points))/points
    assert abs(averaged_residue_sq-angular_numeric)<1e-11
    return {
        "input":"Ten-dimensional type II tree amplitude divided by supergravity, neutral external gravitons",
        "x_and_cosine_map_to_relative_amplitude_rate_contact_perturbed_rate": data,
        "second_level_residue_at_90_and_60deg":[pole_residue(2,0),pole_residue(2,.5)],
        "near_second_level_slope_at_right_angle":round(right_angle_slope,8),
        "uniform_abs_cosine_below_0p1_mean_squared_residue_at_level_2": round(averaged_residue_sq,12),
        "source":"https://arxiv.org/abs/hep-th/0310015",
    }


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calculate()
    path=Path(__file__).with_name("independent_results.json")
    if args.check:
        if result != json.loads(path.read_text(encoding="utf8")):
            raise SystemExit("3143 independent results differ")
        print("3143 independent type II relative amplitude, angular zero and contact test checked")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")

