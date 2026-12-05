"""Select exchange tests reachable under one shared lineage record."""
import argparse
from fractions import Fraction
import hashlib
import itertools
import json
import math
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent


def row_rank(rows):
    """Incremental exact elimination, retaining one normalized row at each pivot."""
    pivots = {}
    for row in rows:
        v = list(map(Fraction, row))
        for j,generator in sorted(pivots.items()):
            factor = v[j]
            if factor:
                v = [a-factor*b for a,b in zip(v,generator)]
        j = next((i for i,x in enumerate(v) if x), None)
        if j is not None:
            pivots[j] = [x/v[j] for x in v]
    return len(pivots)


def contains(rows, target):
    return row_rank(rows) == row_rank([*rows,target])


def ancestry_return(inherited_frame, sign, window):
    """A mandatory new flip followed, if needed, by correction to even parity."""
    successes = 0
    for fresh in itertools.product((0,1),repeat=window):
        parity = inherited_frame ^ sign
        for b in fresh:
            parity ^= b
            if parity==0:
                successes += 1
                break
    return Fraction(successes,2**window)


def run():
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    old = runpy.run_path(str(HERE/cfg["original_converter"]))
    slots = old["catalogue"]()
    actual_sources = old["physical_inputs"]()
    previous = json.loads((HERE/cfg["previous_prediction"]).read_bytes())
    rows, shared_prob = {}, {}
    for word,(species,mode,flag) in slots.items():
        key = "".join(map(str,word))
        count = sum(x!=0 for x in word)
        kg = 2*sum(mode) if species=="KG" else 0
        heavy = int(species=="Dirac")
        rows[key] = [-int(x==shade) for x in word for shade in (1,2)] + [kg,heavy,heavy,flag]
        probability = sum(math.prod(float(state[1,j,j].real) for j in word)/2
                          for state in actual_sources)
        if 1 in word and 2 in word:
            exact = Fraction(0)
        elif count == 0:
            exact = Fraction(5,18)**3
        else:
            exact = Fraction(1,2)*Fraction(2,9)**count*Fraction(5,18)**(3-count)
        assert abs(probability-float(exact)) < 1e-12
        if exact:
            shared_prob[key] = exact
    shared = {w:rows[w] for w in shared_prob}
    assert len(shared)==15 and row_rank(shared.values())==row_rank(rows.values())==8
    target = cfg["holdout"]
    train = cfg["shared_protocol_training"]
    assert target not in train and all(w in shared for w in train)
    assert all(sum(k*rows[w][i] for w,k in train.items())==rows[target][i] for i in range(10))
    # Bright and dark site costs are independent. Bright singleton/pair inputs must
    # cancel all three bright costs. Dark inputs additionally cancel the receipt.
    dark = [[int(x=="2") for x in w]+[1] for w in shared
            if "2" in w and w!=target]
    bright = [[int(x=="1") for x in w] for w in shared if "1" in w and w!="111"]
    for family,smallest,goal in [(dark,4,[1,1,1,0]),(bright,2,[1,1,1])]:
        assert all(not contains(list(chosen),goal)
                   for chosen in itertools.combinations(family,smallest-1))
        assert any(contains(list(chosen),goal)
                   for chosen in itertools.combinations(family,smallest))
    assert train["111"]==1   # Only remaining occupied Dirac endpoint.
    costs = cfg["calibrated_costs_in_work_quanta"]
    work = {w:sum(a*b for a,b in zip(row,costs)) for w,row in rows.items()}
    predicted = sum(coeff*work[w] for w,coeff in train.items())
    assert predicted == work[target] == previous["selected_words"][target]["residual_in_work_quanta"]
    assert all(work[w]==previous["selected_words"][w]["residual_in_work_quanta"]
               for w in train if w in previous["selected_words"])
    pair = work["111"]-work["110"]-work["001"]
    assert pair==previous["pair_excess_in_work_quanta"]
    old_train = previous["holdout_linear_weights"]
    missing = sorted(set(old_train)-set(shared))
    assert missing == ["211","212"]
    read_error = (sum(map(abs,train.values()))+1)*cfg["single_word_absolute_work_error_in_quanta"]
    axial, diagonal = previous["cubic_excess_dirac_each_upper_in_quanta"]
    upper_change = 2*(diagonal-axial)  # Both heavy output legs are in the selected orbit.
    assert upper_change>2*read_error
    ret = 1-Fraction(1,2**cfg["symmetric_ancestry_return_window"])
    assert all(ancestry_return(frame,sign,cfg["symmetric_ancestry_return_window"])==ret
               for frame,sign in itertools.product((0,1),repeat=2))
    rare = min(shared_prob[w] for w in [*train,target])
    # Separate preparations at each height with independent trials, and unit additional
    # acceptance for an illustrative planning limit; no independence among ports assumed.
    n = math.ceil(math.log(cfg["miss_probability"]/(2*(len(train)+1)))/math.log1p(-float(rare*ret)))
    return {"catalogue":{"accessible_words_including_vacuum":len(shared),"full_rank":8,"restricted_rank":8,
                         "missing_previous_training":missing,"minimum_new_training_size":7},
            "shared_record":{"tests":{w:{"work_quanta":work[w],"source_probability":str(shared_prob[w])}
                                    for w in [*train,target]},"minimum_probability":str(rare),
                             "lineage_return_valid_fraction":str(ret),"qualified_rare_word_probability":str(rare*ret),
                             "trials_each_station_ideal_additional_acceptance":n},
            "held_out":{"pair_excess":pair,"nominal_work":predicted,"competitor_excess":upper_change,
                        "eight_work_differences_total_error_in_quanta":round(read_error,10)}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    result = run()
    wire = json.dumps(result,indent=2)+"\n"
    path = HERE/"results.json"
    if parser.parse_args().check:
        assert result==json.loads(path.read_bytes())
    else:
        path.write_text(wire,encoding="utf-8")
    print("1897 main",hashlib.sha256(wire.encode()).hexdigest()[:12])
