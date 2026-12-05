"""Check the same charged siblings, charge-storage work, and a reversible one-step loan."""
import argparse
import hashlib
import json
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREV = json.loads((HERE / "../2245/inputs.json").read_bytes())
STOCK = json.loads((HERE / "../../archive_2198_2240/2225/inputs.json").read_bytes())
WTOP, HTOP = STOCK["work_top"], STOCK["radiation_top"]


def potential(x, alternative):
    x = F(x)
    odd = (3*x-x**3)/2 if abs(x) <= 1 else F(1 if x > 0 else -1)
    return 2*x*x - (odd if alternative else 0)


def voltage(x, alternative):
    odd_derivative = 3*(1-x*x)/2 if abs(x) <= 1 else F(0)
    return 4*x - (odd_derivative if alternative else 0)


def exchange(w, cell):
    if cell == 0 and w > 0:
        return w-1, 1
    if cell == 1 and w < WTOP:
        return w+1, 0
    return w, cell


def transaction(b, w, h, first, wiring, alternative):
    n, j = b, 0
    stages = []
    for q in (first, -first):
        early = q == wiring
        if early:
            if h+6 > HTOP:
                return None
            h += 6
        next_j = j + (2 if early else -1)
        field = potential(n+q, alternative) - potential(n, alternative)
        debit = (3 if early else 5) + next_j**2-j**2 + field
        assert debit.denominator == 1
        if not 0 <= w-debit <= WTOP:
            return None
        w, n, j = w-int(debit), n+q, next_j
        if not early:
            if h+8 > HTOP:
                return None
            h += 8
        stages.append((w,h,n,j))
    return stages


def rational(p):
    return {"exact":str(p),"decimal":float(format(float(p),".12g"))}


def run():
    for step in range(-40,41):
        x = F(step,13)
        assert voltage(x,True)-voltage(-x,True) == voltage(x,False)-voltage(-x,False)
    for w in range(WTOP+1):
        for cell in (0,1):
            wp, cp = exchange(w,cell)
            assert w+cell == wp+cp and exchange(wp,cp) == (w,cell)
    capacities = {}
    totals = [0,0]
    for b in (-1,0,1):
        for wiring in (1,-1):
            case = {}
            for s in (1,-1):
                accepted = [[],[]]
                for w in range(WTOP+1):
                    for h in range(HTOP+1):
                        results = [transaction(b,w,h,s,wiring,a) for a in (False,True)]
                        if wiring == 1 or b != 0:
                            assert bool(results[0]) == bool(results[1])
                        for a, stages in enumerate(results):
                            if stages is not None:
                                assert stages[-1] == (w-9,h+14,b,1)
                                if h == 0:
                                    accepted[a].append(w)
                        if wiring == 1:
                            totals[0] += 1
                            totals[1] += results[0] is not None
                for ws in accepted:
                    assert ws == list(range(ws[0],WTOP+1))
                case[str(s)] = [ws[0] for ws in accepted]
            capacities[f"background_{b}_wiring_{wiring}"] = case

    quarter_turn = [1,1j,-1,-1j]
    phase_checks = {}
    for phi in (0,1,2):
        rows = []
        for alt in (False,True):
            amplitudes = []
            for s in (1,-1):
                w1 = transaction(0,9,1,s,1,alt)[0][0]
                lent, bit = exchange(w1,0)
                amplitudes.append(quarter_turn[phi] if bit else 1)
                assert exchange(lent,bit) == (w1,0)
            a,b = amplitudes
            z = a.conjugate()*b
            rows.append({"root_X":int(z.real),"root_Y":int(z.imag),
                         "unchanged_Bell_projection":(1+z.real)/2})
        phase_checks[str(phi)] = rows
    assert [x["root_Y"] for x in phase_checks["1"]] == [1,-1]
    assert abs(phase_checks["1"][0]["unchanged_Bell_projection"]-.5) < 1e-14
    assert capacities["background_0_wiring_-1"]["-1"] == [9,10]
    def weights(top,ratio):
        xs = [F(*ratio)**i for i in range(top+1)]
        return [x/sum(xs) for x in xs]
    ws = weights(WTOP,STOCK["gibbs_ratio_work"])
    hs = weights(HTOP,STOCK["gibbs_ratio_radiation"])
    full = sum(ws[9:])*sum(hs[:HTOP-14+1])
    witness = ws[9]*sum(hs[:HTOP-14+1])
    alpha = witness/full
    root_ready = F(1,3)*F(1,2)
    total_error, margin = F(1,10), F(1,20)
    lower, upper = 2-total_error-margin, 2+margin
    assert lower+upper == 4-total_error and upper-lower == total_error+2*margin
    return {
        "center_charge_work_plus_minus_by_law_in_Delta":[
            [int(potential(q,alt)-potential(0,alt)) for q in (1,-1)] for alt in (False,True)],
        "illustration_total_error_point_one_margin_point_zero_five_in_Delta":{
            "individual_cost_min":rational(lower), "individual_cost_max":rational(upper)},
        "normal_cases_examined_and_complete":totals,
        "work_thresholds_reference_alternative_by_first_signed_charge":capacities,
        "half_pi_units_and_reference_then_alternative":phase_checks,
        "given_original_four_spin_and_j0":{
            "both_reach_B":rational(full),"w9_and_both_reach_B":rational(witness),
            "w9_given_both_reach_B":rational(alpha),
            "uncorrected_Bell_given_delivery_half_pi":rational(1-alpha/2),
            "w9_all_eight_leaf_sources_including_j0":rational(witness*root_ready),
            "both_reach_B_all_eight_leaf_sources_including_j0":rational(full*root_ready)},
        "wrong_law_inverse_Bell_on_w9_at_half_pi":0,
        "scope":"Exact joint energy and a separately calibrated conditional phase on the loan cell; nonselective occupation measurements do not implement the phase gate."
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    data = (json.dumps(run(),indent=2)+"\n").encode()
    path = HERE/"seed_work_results.json"
    if args.check:
        if json.loads(path.read_bytes()) != json.loads(data):
            raise SystemExit("2246 seed-work replay mismatch")
    else:
        path.write_bytes(data)
    print("2246 seed work",hashlib.sha256(data).hexdigest()[:12])
