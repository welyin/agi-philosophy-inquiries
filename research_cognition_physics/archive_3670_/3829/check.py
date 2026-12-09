"""Two-ion static spectrum, held-out thermometry and finite-error tests for repeated transfer."""
import argparse
from decimal import Decimal
import itertools
import re
import xml.etree.ElementTree as ET
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/name).read_text(encoding="utf8"))


def check_source_table(path, cfg):
    root = ET.parse(path).getroot()
    table = root.find(".//table-wrap[@id='Tab2']")
    assert table is not None and table.findtext("label") == "Table 2"
    rows = []
    for row in table.findall(".//tbody/tr"):
        values = []
        for cell in row.findall("td"):
            text = "".join(cell.itertext()).strip()
            match = re.fullmatch(r"([0-9.]+)\s*\((\d+)\)", text)
            if not match:
                raise ValueError(text)
            mean = Decimal(match[1])
            error = Decimal(match[2]).scaleb(mean.as_tuple().exponent)
            values.extend([float(mean), float(error)])
        rows.append(values)
    assert rows == cfg["table2"], "published table differs from local inputs"


def static_result(cfg):
    s, c = cfg["static"], cfg["constants"]
    a, b, g = s["alpha_V_mm2"], s["beta_V_mm4"], s["cubic_V_mm3"]
    z = -g/(4*b)
    a += s["added_alpha_V_mm2"]
    # Paper's signed compensated-field convention, expressed in V/m.
    field = -s["field_parameter_V_m"] + 2000*z*(a+z*g)
    centered_a = (a - 3*g*g/(8*b))*1e6
    b *= 1e12
    q, m, ke = c["electron_C"], 40*c["u_kg_approx"], c["Coulomb_Nm2_C2"]
    low, high = 0, 50e-6
    for _ in range(100):
        d = (low+high)/2
        if (centered_a*d + b*d**3/2)*d*d > ke*q:
            high = d
        else:
            low = d
    base = q*(2*centered_a+3*b*d*d)/m
    split = 4*ke*q*q/(m*d**3)
    plus, minus = math.sqrt(base+split), math.sqrt(base)
    ratio = cfg["separation_ratio_holdout"]
    return dict(resonance_field_V_m=field,equilibrium_um=1e6*d,
                mode_kHz=[minus/(2*math.pi*1000),plus/(2*math.pi*1000)],
                static_beat_half_period_us=1e6*math.pi/(plus-minus),
                signed_difference_field_V_m=s["comparison_E_V_m"]-field,
                normalized_squared_splitting_at_new_d=ratio**-3,
                perturbed_splitting_ratio=ratio**-3+3*.10*(ratio-1))


def vertices(rows, c):
    # Unknown fixed slope s in [0,1] and nonnegative offset b. For each row,
    # some true x,y in the enlarged intervals must satisfy y = s*x+b.
    halfplanes = [(-1,0,0),(1,0,1),(0,-1,0)]
    # Two thermometers on a single preparation share x and the same final y.
    intervals = {}
    for x, dx, y, dy in rows:
        lo, hi = intervals.get((x, dx), (-math.inf, math.inf))
        intervals[x, dx] = max(lo, y-c*dy), min(hi, y+c*dy)
    for (x, dx), (lo, hi) in intervals.items():
        if hi < lo - 1e-12:
            return []
        halfplanes.extend([(-(x+c*dx),-1,-lo),(x-c*dx,1,hi)])
    possible=[]
    for (p,q,r),(u,v,w) in itertools.combinations(halfplanes,2):
        det=p*v-q*u
        if abs(det)<1e-14:
            continue
        slope,offset = (v*r-q*w)/det,(p*w-r*u)/det
        if all(k*slope+l*offset<=m+1e-12 for k,l,m in halfplanes):
            possible.append((slope,offset))
    return possible


def min_factor(data):
    lo,hi=0.,1.
    while not vertices(data,hi):
        hi*=2
    for _ in range(48):
        c=(lo+hi)/2
        if vertices(data,c):
            hi=c
        else:
            lo=c
    return hi


def run(cfg):
    table=cfg["table2"]
    flop=[row[:4] for row in table]
    ratio=[row[:2]+row[4:] for row in table]
    anchors=[flop[k] for k in cfg["train_rows"]]
    (x0,_,y0,_),(x1,_,y1,_)=anchors
    slope=(y1-y0)/(x1-x0)
    intercept=y0-slope*x0
    hold=[k for k in range(len(flop)) if k not in cfg["train_rows"]]
    delta=[flop[k][2]-intercept-slope*flop[k][0] for k in hold]
    obs=cfg["repetition"]
    again=[*obs["after_first"],*obs["after_second"]]
    poly=vertices(anchors,1)
    x,dx,y,dy=again
    lower=min(b+s*(x-dx) for s,b in poly)
    upper=max(b+s*(x+dx) for s,b in poly)
    assert upper < y-dy and min_factor(anchors+[again])>1
    assert not vertices(flop,1) and vertices(flop,3)
    return dict(static_from_quartic=static_result(cfg),thermal=dict(
             calibration_slope=slope,calibration_offset=intercept,
             heldout_indices=hold,heldout_flop_obs_minus_prediction=delta,
             centered_prediction_for_second=intercept+slope*x,
             input_box_prediction_for_second=[lower,upper],
             data_box_for_second=[y-dy,y+dy],
             additional_second_pass_offset_central=y-(intercept+slope*x),
             minimum_error_multiplier_flop_11=min_factor(flop),
             minimum_error_multiplier_flop_anchors_and_second=min_factor(anchors+[again]),
             minimum_error_multiplier_flop_anchors_all_ratio=min_factor(anchors+ratio),
             minimum_error_multiplier_joint_all_single_readouts_and_second=min_factor(flop+ratio+[again])))


def tidy(value):
    if isinstance(value,dict):
        return {k:tidy(v) for k,v in value.items()}
    if isinstance(value,list):
        return [tidy(v) for v in value]
    return round(value,8) if isinstance(value,float) else value


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--source-xml", type=Path)
    args=parser.parse_args()
    cfg=read("inputs.json")
    if args.source_xml:
        check_source_table(args.source_xml,cfg)
    out=tidy(run(cfg))
    if args.check:
        assert out==read("results.json")
    else:
        with (HERE/"results.json").open("x",encoding="utf8",newline="\n") as fp:
            fp.write(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out))
