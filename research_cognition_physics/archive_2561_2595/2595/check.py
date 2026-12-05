"""Time a charged daughter after a real heat-funded strain on the same finite ladder."""
import argparse
from fractions import Fraction
import hashlib
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("finite_walk", HERE.parent / "2593/check.py")
walk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(walk)
COLS = 6
HOLES = {(1, 1), (1, 2)}
TICKET_MAX = 16


def matchings(vertices):
    if not vertices:
        yield ()
        return
    u = min(vertices)
    row, col = u
    for v in ((1-row, col), (row, col-1), (row, col+1)):
        if v in vertices:
            for rest in matchings(vertices - {u, v}):
                yield ((u, v),) + rest


def row_fields(matching, row):
    field = [0] * (COLS-1)
    for a, b in matching:
        if a[0] == row == b[0]:
            x = min(a[1], b[1])
            field[x] = 1 if (x+row) % 2 == 0 else -1
    return tuple(field)


def charged_matrix4(field):
    size = len(field)+1
    matrix = [[0]*size for _ in range(size)]
    energy = 0
    h = lambda e: 1 + min(abs(e), 2)
    for x, e in enumerate(field):
        link = 2 * (h(e) + h(e-1))
        matrix[x][x+1] = matrix[x+1][x] = link
        energy += 2*(1-2*e)
        matrix[x+1][x+1] = energy
    return matrix


def affordable(cost):
    return Fraction(sum(1 << (TICKET_MAX-i) for i in range(cost,TICKET_MAX+1)),
                    (1 << (TICKET_MAX+1))-1)


def rounded(value):
    return round(float(value), 10)


def run():
    vertices = {(r,x) for r in (0,1) for x in range(COLS)} - HOLES
    rows, traces = [], []
    for m in matchings(vertices):
        upper, lower = row_fields(m, 0), row_fields(m, 1)
        ticket = 1 + sum(e*e for e in upper+lower)
        success = affordable(ticket)
        # For A, h(0)=1, h(+/-1)=2; the frozen matching survives each endpoint read.
        bits = tuple(map(abs,upper))
        neutral = walk.step_matrix(walk.matrix4(bits))
        traces.append(walk.sample(neutral, 0, 0, False))
        matrix = charged_matrix4(lower)
        assert max(sum(map(abs,row)) for row in matrix) <= 40
        unitary = walk.step_matrix(matrix)
        out = walk.sample(unitary, 0, COLS-1, True)
        back = walk.sample(unitary, COLS-1, 0, True)
        # All launches returning by the deadline, with the far-visit record.
        formed = sum(out[i] * sum(back[:walk.TICKS-i-1]) for i in range(walk.TICKS-1))
        echo = Fraction(formed,walk.SCALE**4)
        rows.append((bits,lower,ticket,success,echo))
    assert len(set(r[0] for r in rows)) == len(rows) >= 3
    gaps=[max(abs(a-b) for a,b in zip(t1,t2))
          for j,t1 in enumerate(traces) for t2 in traces[j+1:]]
    same_ticket = [(abs(r[4]-s[4]),r,s) for j,r in enumerate(rows) for s in rows[j+1:] if r[2]==s[2]]
    contrast,r,s = max(same_ticket,key=lambda t:t[0])
    assert contrast > Fraction(1,20)
    joint = sum(r[3]*r[4] for r in rows)/len(rows)
    accepted = sum(r[3] for r in rows)/len(rows)
    unweighted = sum(r[4] for r in rows)/len(rows)
    return {
        "columns":COLS,"hole_row_column_zero_based":sorted([list(z) for z in HOLES]),
        "number_of_lowest_energy_matchings":len(rows),"common_tick_hbar_over_J":0.5,
        "clock_deadline_ticks":walk.TICKS,"spring_step":[0,1],"beta_Delta":"ln(2)",
        "clamped_pitch_before_after_in_ell":[10,11],"physical_bottom_distance_before_after_in_ell":[50,55],
        "min_neutral_whole_trace_separation":rounded(min(gaps)/walk.SCALE**2),
        "rows":[{"upper_occupation":"".join(map(str,b)),"bottom_signed_field":list(f),
                 "successful_step_heat_debit_Delta":t,"step_success":rounded(a),"echo_given_step":rounded(y)}
                for b,f,t,a,y in rows],
        "same_measured_length_and_paid_ticket_pair":{"ticket_Delta":r[2],"upper_codes":["".join(map(str,r[0])),"".join(map(str,s[0]))],
                  "echo_probabilities":[rounded(r[4]),rounded(s[4])],"gap":rounded(contrast)},
        "uniform_frozen_initial_mixture":{"successful_heat_step_per_launch":rounded(accepted),
                 "both_heat_step_and_echo_per_launch":rounded(joint),
                 "echo_conditioned_on_actual_heat_step":rounded(joint/accepted),
                 "echo_if_every_input_was_forcibly_advanced":rounded(unweighted)}
    }


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    results=run()
    body=json.dumps(results,ensure_ascii=False,indent=2,sort_keys=True)+"\n"
    path=HERE/"results.json"
    if args.check:
        if json.loads(path.read_text(encoding="utf-8"))!=results:
            raise SystemExit("2595 reference data changed")
    else:
        path.write_text(body,encoding="utf-8")
    print("2595 primary", hashlib.sha256(body.encode()).hexdigest()[:12])
