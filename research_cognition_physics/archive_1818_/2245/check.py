"""Count actual Gauss-law transfers and the final contact on the same 33-level receiver."""
import argparse
import hashlib
import json
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_bytes())
OLD = json.loads((HERE / CFG["old_stocks_and_spectra"]).read_bytes())
LEVEL = OLD["matter_levels"]
WTOP, HTOP = OLD["work_top"], OLD["radiation_top"]
FIELD = CFG["field_energy_per_square"]
HEAT = F(*CFG["thermal_sine_squared"])
HIGH = {m + 3 for m in CFG["thermal_pair_low_levels"]}


def gibbs(top, ratio):
    weights = [F(*ratio)**n for n in range(top + 1)]
    return [p / sum(weights) for p in weights]


def trial(b, n, h, first_charge, wiring):
    """A refused local swap keeps its preceding emissions/transfers in the ledger."""
    w, receiver, e, j = n, h, b, 0
    matter = [LEVEL["A_parent"]] * 2
    at_b = [False, False]
    charges = (first_charge, -first_charge)
    def invariant():
        assert sum(q for q, there in zip(charges, at_b) if there) == e-b
        assert sum(q for q, there in zip(charges, at_b) if not there) == b-e
        assert e in CFG["edge_levels"] and 0 <= w <= WTOP and 0 <= receiver <= HTOP
        assert sum(matter) + w + receiver + j*j + FIELD*e*e == (
            2*LEVEL["A_parent"] + n + h + FIELD*b*b)

    invariant()
    for i, q in enumerate(charges):
        early = q == wiring
        if early:
            credit = LEVEL["A_parent"] - LEVEL["A_daughter"]
            if receiver + credit > HTOP:
                return False
            receiver += credit
            matter[i] = LEVEL["A_daughter"]
            invariant()
        new_j, new_e = j + (2 if early else -1), e + q
        end_level = LEVEL["B_daughter" if early else "B_parent"]
        debit = end_level - matter[i] + new_j**2 - j**2 + FIELD*(new_e**2 - e**2)
        if not 0 <= w-debit <= WTOP:
            return False
        w, j, e = w-debit, new_j, new_e
        matter[i], at_b[i] = end_level, True
        invariant()
        if not early:
            credit = LEVEL["B_parent"] - LEVEL["B_daughter"]
            if receiver + credit > HTOP:
                return False
            receiver += credit
            matter[i] = LEVEL["B_daughter"]
            invariant()
    assert (w, receiver, e, j) == (n-9, h+14, b, 1)
    assert all(at_b) and matter == [LEVEL["B_daughter"]] * 2
    # A separate, unread and thermally isolated control replays the true inverse.
    for i in (1, 0):
        q = charges[i]
        early = q == wiring
        if not early:
            receiver -= LEVEL["B_parent"] - LEVEL["B_daughter"]
            matter[i] = LEVEL["B_parent"]
            invariant()
        old_j, old_e = j - (2 if early else -1), e - q
        old_level = LEVEL["A_daughter" if early else "A_parent"]
        w -= old_level-matter[i] + old_j**2-j**2 + FIELD*(old_e**2-e**2)
        j, e, at_b[i], matter[i] = old_j, old_e, False, old_level
        invariant()
        if early:
            receiver -= LEVEL["A_parent"] - LEVEL["A_daughter"]
            matter[i] = LEVEL["A_parent"]
            invariant()
    assert (w, receiver, e, j) == (n, h, b, 0)
    return True


def branch_threshold(b, first_charge, wiring):
    first_debit = (7 if first_charge == wiring else 6) + FIELD*((b+first_charge)**2-b*b)
    return max(9, first_debit)


def report(x):
    return {"fraction": str(x), "value": float(format(float(x), ".12g"))}


def sorted_terminal():
    """Two named B electrodes. Both signs become public after the local sort."""
    branches = []
    for first in (1,-1):
        carriers = [first,-first]
        memory = int(first == -1)
        if memory:
            carriers.reverse()
        assert carriers == [1,-1]
        flux = [0,0]
        work = 2*FIELD
        for index,q in enumerate(carriers):
            flux[index] += q
            work -= FIELD*q*q
        assert work == 0 and sum(flux) == 0
        branches.append(tuple(flux))
        # If the same carriers remain available, retrieve both, reverse sort and clear M.
        for index,q in enumerate(carriers):
            work += FIELD*flux[index]**2
            flux[index] -= q
        if memory:
            carriers.reverse()
        memory ^= int(carriers[0] == -1)
        assert (carriers,memory,flux,work) == ([first,-first],0,[0,0],2*FIELD)
    assert branches[0] == branches[1]
    return {"polarized_end_receipts":list(branches[0]),"additional_work_in_short_edges":2*FIELD,
            "Bell_given_dual_qualification_sorted":1,"Bell_if_arrival_order_disclosed":0.5}


def ensemble(b, wiring, jobs):
    totals = {key:F() for key in ("delivery", "exact_unknown", "delivery_and_Bell",
                                   "delivery_and_heat_minus3", "delivery_heat_and_Bell")}
    for n, h, prob in jobs:
        hits = [trial(b, n, h, q, wiring) for q in (1, -1)]
        for q, hit in zip((1,-1), hits):
            assert hit == (h+14 <= HTOP and n >= branch_threshold(b,q,wiring))
        m = sum(hits)
        delivered, bell, both = F(m,2), F(m*m,4), F(m==2)
        hot = HEAT if h+14 in HIGH else F(0)
        for name, value in zip(totals, (delivered,both,bell,delivered*hot,bell*hot)):
            totals[name] += prob*value
    return {name:report(value) for name,value in totals.items()}


def run():
    nw = gibbs(WTOP, OLD["gibbs_ratio_work"])
    nh = gibbs(HTOP, OLD["gibbs_ratio_radiation"])
    jobs = [(n,h,p*r) for n,p in enumerate(nw) for h,r in enumerate(nh)]
    output = {}
    for b in CFG["prepared_backgrounds"]:
        for wiring in (1,-1):
            key = f"background_{b}_wiring_{wiring}"
            output[key] = {
                "first_positive_negative_thresholds":[branch_threshold(b,q,wiring) for q in (1,-1)],
                "Gibbs_given_material_and_j0":ensemble(b,wiring,jobs),
                "prepared_work_fixed_receiver_1":{str(n):ensemble(b,wiring,[(n,1,F(1))])
                                                  for n in CFG["probe_work_levels"]},
            }
    normal = [output[f"background_{b}_wiring_1"]["prepared_work_fixed_receiver_1"]["12"]
              for b in (1,-1)]
    assert [x["delivery_and_heat_minus3"]["fraction"] for x in normal] == ["3/8","3/4"]
    assert [x["delivery_heat_and_Bell"]["fraction"] for x in normal] == ["3/16","3/4"]
    holdout = {}
    weight = F(3,4)
    for b in (1,-1):
        def rate(wiring, name):
            return F(output[f"background_{b}_wiring_{wiring}"]
                     ["prepared_work_fixed_receiver_1"]["12"][name]["fraction"])
        def mix(name):
            return weight*rate(1,name) + (1-weight)*rate(-1,name)
        holdout[b] = (mix("delivery"), mix("delivery_and_heat_minus3"))
    assert holdout[-1][0] - holdout[1][0] == weight - F(1,2)
    assert holdout[-1][1] - holdout[1][1] == HEAT*(weight-F(1,2))
    output["mixture_three_quarters_normal_at_work12_receiver1"] = {
        str(b):[report(x) for x in values] for b,values in holdout.items()}
    assert HIGH == {m for m in range(30) if m % 6 >= 3}
    assert 2*LEVEL["A_parent"]-CFG["neutral_root_energy"] == 19
    assert 2*LEVEL["B_daughter"]-CFG["neutral_root_energy"] == 13
    eligible = sum(nh[:HTOP-14+1])
    output["receiver_after_delivery"] = {
        "eligible_initial_probability":report(eligible),
        "terminal_three_quantum_release_given_delivery":report(
            HEAT*sum(p for h,p in enumerate(nh[:HTOP-14+1]) if h+14 in HIGH)/eligible)}
    output["original_factor_material_and_j0"] = report(F(1,3)*F(1,2))
    output["signed_terminal_on_same_carriers"] = sorted_terminal()
    return output


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    data = (json.dumps(run(), indent=2, ensure_ascii=False) + "\n").encode()
    path = HERE / "results.json"
    if args.check:
        if json.loads(path.read_bytes()) != json.loads(data):
            raise SystemExit("2245 result mismatch")
    else:
        path.write_bytes(data)
    print("2245 charge and payment", hashlib.sha256(data).hexdigest()[:12])
