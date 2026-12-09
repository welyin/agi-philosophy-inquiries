"""Finite receipt blocks with a fixed passive map onto two calibrated rotor levels."""
import argparse
import json
import math
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def integer_row(raw):
    # Retain the printed frequencies exactly, then normalize each four-entry row.
    assert raw[1] == raw[2]
    group = [raw[0],raw[1]+raw[2],raw[3]]
    scale = 10**max(-x.as_tuple().exponent for x in group)
    result = [int(x*scale) for x in group]
    assert abs(sum(raw)-1)<Decimal("1e-9")
    return result


def optimal_block(p,q,n):
    pden,qden=sum(p)**n,sum(q)**n
    diff = win_p = win_q = 0
    for a in range(n+1):
        for b in range(n-a+1):
            c=n-a-b
            multiplicity=math.comb(n,a)*math.comb(n-a,b)
            amass=multiplicity*p[0]**a*p[1]**b*p[2]**c
            bmass=multiplicity*q[0]**a*q[1]**b*q[2]**c
            numerator=amass*qden-bmass*pden
            if numerator>0:
                diff+=numerator
                win_p+=amass
                win_q+=bmass
            if n==3:
                assert (numerator>0)==(c>0 or a==3)
    return diff/(pden*qden),win_p/pden,win_q/qden


def hull(points):
    points=sorted(points)
    def half(sequence):
        out=[]
        for x,y in sequence:
            while len(out)>=2:
                a,b=out[-2]
                c,d=out[-1]
                if (c-a)*(y-b)-(d-b)*(x-a)>0:
                    break
                out.pop()
            out.append((x,y))
        return out[:-1]
    return half(points)+half(reversed(points))


def one_bit(p,q,max_length):
    # A mask selects 00, either unequal receipt, or 11 as enabling transitions.
    def mass(row,mask):
        return sum(x for k,x in enumerate(row) if mask & (1<<k))
    modes=[(mass(p,j),mass(q,j)) for j in range(8)]
    den_p,den_q=1,1
    vertices={(0,0):[]}
    answers=[]
    for n in range(1,max_length+1):
        paths={}
        for (a,b),path in vertices.items():
            for i,(ip,iq) in enumerate(modes):
                for j,(jp,jq) in enumerate(modes):
                    dest=(ip*(den_p-a)+jp*a,iq*(den_q-b)+jq*b)
                    if dest not in paths:
                        paths[dest]=path+[[i,j]]
        vertices={v:paths[v] for v in hull(paths)}
        den_p*=sum(p)
        den_q*=sum(q)
        best=max(vertices,key=lambda v:v[0]*den_q-v[1]*den_p)
        answers.append({"n":n,"TV":(best[0]*den_q-best[1]*den_p)/(den_p*den_q),
                        "vertices":len(vertices),"masks_by_tick":vertices[best]})
    return answers


def calculate(cfg):
    receipt=json.loads((ROOT/cfg["receipt_file"]).read_text(encoding="utf8"),parse_float=Decimal)
    table=receipt["all_starts"]["tables_in_00_01_10_11_order"]
    p,q=(integer_row(table[x]) for x in ("joint_at_0","joint_at_pi"))
    old=json.loads((ROOT/cfg["geometry_file"]).read_text(encoding="utf8"))
    cal=json.loads((ROOT/cfg["mechanical_calibration_file"]).read_text(encoding="utf8"))
    a,b=cal["two_arrangements"]
    d=a["total_and_top_torque_contrast_Nm"][1]
    e=b["total_and_top_torque_contrast_Nm"][1]
    assert math.isclose(d+e,a["total_and_top_torque_contrast_Nm"][0])
    u=cfg["source_torque_error_Nm"]
    ref=abs(a["A_m_s2"])
    f=cfg["reference_relative_error"]
    upper,lower=cal["known_source_B_over_A_unit_contrast_top_bottom"]
    gain=abs(old["B_even_minus_odd_m_s2"])
    gain_lo=ref*(1-f)*(upper-lower)*(d-e-2*u)/(d+e)
    gain_hi=ref*(1+f)*(upper-lower)*(d-e+2*u)/(d+e)
    bias=cfg["bias_per_window"]
    rows=[]
    for n in range(1,cfg["block_lengths"]+1):
        tv,pa,qa=optimal_block(p,q,n)
        first,second=(v[2]/sum(v) for v in (p,q))
        latch=(1-second)**n-(1-first)**n
        even_p,even_q=((v[0]+v[2])/sum(v) for v in (p,q))
        direct=0.5*((2*even_p-1)**n-(2*even_q-1)**n)
        rows.append({"n":n,"TV":tv,"actuate_probability_0":pa,"actuate_probability_pi":qa,
                     "nominal_magnitude":tv*gain,"min_magnitude":tv*gain_lo,
                     "max_magnitude":tv*gain_hi,"any11_min":latch*gain_lo,
                     "continued_quarter_turn_parity_at_nominal_gain":direct*gain})
    one=one_bit(p,q,cfg["one_bit_max_length"])
    for row in one:row["min_magnitude"]=row["TV"]*gain_lo
    first_cross=lambda seq,col,threshold:next(r["n"] for r in seq if r[col]>threshold)
    thresholds={"nominal_positive_mean_sign":first_cross(rows,"nominal_magnitude",2*bias),
                "calibration_robust_mean_sign":first_cross(rows,"min_magnitude",2*bias),
                "calibration_robust_separation_vs_zero":first_cross(rows,"min_magnitude",4*bias),
                "one_bit_robust_mean_sign":first_cross(one,"min_magnitude",2*bias),
                "simple_any_11_robust_mean_sign":first_cross(rows,"any11_min",2*bias)}
    assert list(thresholds.values())==[3,4,12,5,5]
    # A simultaneous additive half-width on a difference of two independent sample means.
    t=(rows[cfg["example_length"]-1]["min_magnitude"]-4*bias)/2
    N=math.floor((gain_hi/t)**2*math.log(2/cfg["sampling_alpha"]))+1
    return {"gain_nominal":gain,"gain_min":gain_lo,"gain_max":gain_hi,"optimum":rows,
            "one_bit":one,"first_block_length":thresholds,
            "finite_sampling_example":{"n":cfg["example_length"],"blocks_per_phase":N,
            "full_launches_both_phases":2*cfg["example_length"]*N,
            "half_width_of_differenced_field":gain_hi*math.sqrt(math.log(2/cfg["sampling_alpha"])/N)}}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    out=calculate(json.loads((ROOT/"inputs.json").read_text(encoding="utf8")))
    dest=ROOT/"results.json"
    if args.check:
        assert json.loads(dest.read_text(encoding="utf8"))==out
    else:
        with dest.open("x",encoding="utf8",newline="\n") as stream:
            stream.write(json.dumps(out,indent=2)+"\n")
    print("3839 full and one-bit receipt bounds verified")


if __name__=="__main__":
    main()
