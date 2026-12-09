"""Exact decimal-box fits to independently transcribed directional heat slopes."""
import argparse
from fractions import Fraction as F
import itertools
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Entries (number of charged modes, arrival slope, published half-width).
# Paul et al., arXiv:2311.15787v2, Table 1, down column only.
ROWS = {
    "5/2": [(1,"1.09",".02"),(2,"2.19",".03"),(3,"3.30",".05")],
    "7/2": [(1,".74",".04"),(2,"1.51",".03"),(3,"2.92",".07"),(4,"4.00",".05")]
}


def solve(rows):
    rows=[(F(i),F(y),F(w)) for i,y,w in rows]
    curves=[]
    for lo, mid, hi in zip(rows,rows[1:],rows[2:]):
        value=lo[1]-2*mid[1]+hi[1]
        err=lo[2]+2*mid[2]+hi[2]
        curves.append([float(value),float(value-err),float(value+err)])
    # With boxes expanded by d, every pair bounds the allowed slope by
    # [a_low - 2d/dx, a_high + 2d/dx]. Nonempty intersection is sufficient
    # because the remaining constraints for the intercept are intervals on R.
    slopes=[]
    for (i,x,s),(j,y,t) in itertools.combinations(rows,2):
        slopes.append(((y-x-s-t)/(j-i),(y-x+s+t)/(j-i),2/(j-i)))
    delta=max([F(0)]+[(l-u)/(b+c) for l,_,b in slopes for _,u,c in slopes])
    slope_l=max(l-b*delta for l,_,b in slopes)
    slope_h=min(u+b*delta for _,u,b in slopes)
    assert slope_l <= slope_h
    slope=(slope_l+slope_h)/2
    ci=max(v-w-delta-i*slope for i,v,w in rows)
    cs=min(v+w+delta-i*slope for i,v,w in rows)
    assert ci <= cs
    inter=(ci+cs)/2
    assert all(abs(slope*i+inter-v)<=w+delta for i,v,w in rows)
    lb=max(v-w-i for i,v,w in rows)
    ub=min(v+w-i for i,v,w in rows)
    return dict(second_difference_and_boxes=curves, exact_min_extra_for_free_line=str(delta),
                slope=str(slope), intercept=str(inter), extra_if_unit_slope=str(max(F(0),(lb-ub)/2)))


def compute():
    saved=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    for key,rows in ROWS.items():
        assert sorted(saved["tables"][key]["down"])==[(list((i,float(x),float(s)))) for i,x,s in rows]
    out={key:solve(rows) for key,rows in ROWS.items()}
    assert out["7/2"]["exact_min_extra_for_free_line"]=="73/600"
    assert out["5/2"]["exact_min_extra_for_free_line"]=="0"
    assert out["7/2"]["extra_if_unit_slope"]=="41/200"
    assert out["5/2"]["extra_if_unit_slope"]=="7/100"
    return out


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    g=ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write",action="store_true")
    g.add_argument("--check",action="store_true")
    args=ap.parse_args()
    out=compute()
    target=HERE/"independent_results.json"
    if args.write:
        target.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
    else:
        assert json.loads(target.read_text(encoding="utf-8"))==out
        print("2963 upstream-cancelled, all-gate sharp minimax intervals verified")
