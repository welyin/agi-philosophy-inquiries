"""Finite pin-work identification on the two equal-ticket matchings of round 2595."""
import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
N = 6
A, B, TEST, GH, GV = 11.0, 10.0, 2.0, 1.0, 2.0


def matchings(remaining):
    if not remaining:
        yield []
        return
    r, j = min(remaining)
    for other in ((r, j-1), (r, j+1), (1-r, j)):
        if other in remaining:
            for rest in matchings(remaining-{(r, j), other}):
                yield [((r, j), other)] + rest


def catalogue():
    vertices = {(r,j) for r in (0,1) for j in range(N)}-{(1,1),(1,2)}
    records = {}
    for edges in matchings(vertices):
        horizontal = [(a[0], min(a[1],b[1])) for a,b in edges if a[0]==b[0]]
        word = "".join("1" if (0,i) in horizontal else "0" for i in range(N-1))
        direction = next("horizontal" if a[0]==b[0] else "rung"
                         for a,b in edges if (0,N-1) in (a,b))
        records[word] = {"edges":{frozenset(row) for row in edges},
                         "ticket":1+len(horizontal), "pin":direction}
    return records


def measured_pair(cosine, displacement):
    # Pin motion is along the bottom-row laboratory axis, all other pins fixed.
    pin0 = (A+B*cosine, B*math.sqrt(1-cosine*cosine))
    bottom = (A,0)
    upper_neighbour = (B*cosine,pin0[1])
    raw = []
    for step in (displacement,-displacement):
        pin = (pin0[0]+step,pin0[1])
        work_v = GV*(math.dist(pin,bottom)-math.dist(pin0,bottom))
        work_h = GH*(math.dist(pin,upper_neighbour)-math.dist(pin0,upper_neighbour))
        diff = work_v-work_h
        raw.append({"pin_step":step, "work_rung_minus_horizontal":diff,
                    "corrected_work":diff+GH*step})
    return raw


def fitted(splus, sminus, displacement):
    sum_work = splus+sminus
    sum_square = splus*splus+sminus*sminus
    stiffness = (B*sum_work+math.sqrt(B*B*sum_work**2+
                    2*displacement**2*sum_square))/(2*displacement**2)
    high = B+splus/stiffness
    low = B+sminus/stiffness
    cosine = (high*high-low*low)/(4*B*displacement)
    return stiffness, cosine


def intervals(w, error):
    wb = [(x-error,x+error) for x in w]
    sums = [sum(x[i] for x in wb) for i in (0,1)]
    squares = [(0 if lo<=0<=hi else min(lo*lo,hi*hi), max(lo*lo,hi*hi))
               for lo,hi in wb]
    gain = []
    for i,s in enumerate(sums):
        c = sum(bounds[i] for bounds in squares)
        gain.append((B*s+math.sqrt(B*B*s*s+2*TEST*TEST*c))/(2*TEST*TEST))
    lengths = []
    for bounds in wb:
        values = [B+x/g for x in bounds for g in gain]
        lengths.append([min(values),max(values)])
    lp,lm = lengths
    cs = [(lp[0]**2-lm[1]**2)/(4*B*TEST),
          (lp[1]**2-lm[0]**2)/(4*B*TEST)]
    diagonal = [math.sqrt(A*A+B*B+2*A*B*c) for c in cs]
    return {"gain":gain,"cosine":cs,"long_diagonal_of_one_cell":diagonal}


def rounded(obj):
    if isinstance(obj, dict):
        return {k:rounded(v) for k,v in obj.items()}
    if isinstance(obj, list):
        return [rounded(v) for v in obj]
    if isinstance(obj, float):
        return round(obj,10) or 0.0
    return obj


def calculate():
    states = catalogue()
    previous = json.loads((HERE.parent/"../archive_2561_2595/2595"/"results.json").read_text(encoding="utf-8"))
    for row in previous["rows"]:
        assert states[row["upper_occupation"]]["ticket"] == row["successful_step_heat_debit_Delta"]
    chain = ["01001","01000","01010"]
    assert [states[key]["pin"] for key in chain] == ["horizontal","rung","rung"]
    field_totals = []
    for key in chain:
        edges = states[key]["edges"]
        field_totals.append(sum(32 if len({u[0] for u in edge}) == 1 else 31 for edge in edges))
    flips = [len(states[a]["edges"]^states[b]["edges"]) for a,b in zip(chain,chain[1:])]
    assert flips == [4,4] and [v-field_totals[0] for v in field_totals] == [0,-2,0]
    twins = []
    for c in (.6,-.6):
        works = measured_pair(c, TEST)
        w = [v["corrected_work"] for v in works]
        g, estimated = fitted(*w, TEST)
        assert abs(g-GV)<1e-12 and abs(estimated-c)<1e-12
        height = B*math.sqrt(1-c*c)
        diag = [math.hypot(A+sign*B*c,height) for sign in (1,-1)]
        end = math.hypot((N-1)*A+B*c,height)
        assert abs(end-math.sqrt(((N-1)*A)**2+B*B+2*(N-1)*A*B*estimated))<1e-12
        record = {"c":c,"panel_area":(N-1)*A*height,"measurement":works,
                  "recovered_gain":g,"recovered_cosine":estimated,
                  "diagonal_plus_minus":diag,"lower_left_to_upper_right":end,
                  "displacement_one_independent_holdout":measured_pair(c,1.0)}
        if c>0:
            record["calibration_error_point01"] = intervals(w,.01)
        twins.append(record)
    return rounded({"operation_codes":chain,"field_energy_in_Delta_after_step":field_totals,
                    "first_then_second_flip_field_increment":[-2,2],
                    "changed_edges_per_flip":flips,"equal_ticket_pass":8191/131071,
                    "twins":twins})


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=(json.dumps(calculate(),ensure_ascii=False,indent=2,sort_keys=True)+"\n").encode("utf-8")
    path=HERE/"independent_results.json"
    if args.check:
        if path.read_bytes()!=data:
            raise SystemExit("stored results differ")
    else:
        path.write_bytes(data)
    print(hashlib.sha256(data).hexdigest()[:12])


if __name__=="__main__":
    main()
