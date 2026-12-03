"""Reuse the same two returns and the same sites; check path probabilities and observables."""
import argparse
import hashlib
import itertools
import json
from collections import defaultdict
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent


def generation(rows, n):
    out = defaultdict(F)
    for state, weight in rows.items():
        for i, j in itertools.product(range(n), repeat=2):
            a = list(state)
            a[i], a[-2] = a[-2], a[i]
            a[j], a[-1] = a[-1], a[j]
            assert sum(a) == sum(state)
            out[tuple(a)] += weight / (n*n)
    assert sum(out.values()) == sum(rows.values())
    return out


def initial(n, hot, cold):
    ps = [hot]*n+[cold]*2
    table = {}
    for row in itertools.product((0, 1), repeat=n+2):
        weight = F(1)
        for bit,p in zip(row,ps):
            weight *= p if bit else 1-p
        table[row] = weight
    return table


def averages(rows,n):
    site_mean = sum(w*F(sum(row[:n]),n) for row,w in rows.items())
    first = sum(w*row[-2] for row,w in rows.items())
    second = sum(w*row[-1] for row,w in rows.items())
    return site_mean, first, second


def cycle(mean, n):
    x, first, second = mean
    r = F(1,n)
    after_first = (1-r)*x+r*first
    return ((1-r)*after_first+r*second, x, after_first)


def calculate():
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    previous = json.loads((HERE/cfg["previous"]).read_bytes())
    receipt = json.loads((HERE/cfg["source_event_results"]).read_bytes())["successor"]
    hot = F(previous["incoming_excitation_probabilities"]["H"])
    cold = F(previous["incoming_excitation_probabilities"]["B"])
    record = {}
    for n in previous["local_contact_sizes"]:
        rows = initial(n,hot,cold)
        mean = (hot,cold,cold)
        history = []
        for g in range(1,cfg["cycles_to_enumerate"]+1):
            rows = generation(rows,n)
            mean = cycle(mean,n)
            assert averages(rows,n) == mean and n*mean[0]+sum(mean[1:]) == n*hot+2*cold
            history.append(list(map(str,mean)))
            if g == 1:
                assert str(mean[-1]) == receipt[f"X{n}"]["second_output_given_two_authorized_contacts"]["exact"]
                conditioned = {row:w for row,w in rows.items() if row[-1]==1}
                following = generation(conditioned,n)
                joint = sum(w for row,w in following.items() if row[-1]==1)
                conditional = joint / sum(conditioned.values())
        # At equal temperatures there is no mean-heat signal. Compare two time records.
        p = F(cfg["same_temperature_holdout"])
        changed = F(0)
        for old_bit in (0,1):
            equilibrium = {row:w for row,w in initial(n,p,p).items() if row[-1]==old_bit}
            for _ in range(3):
                equilibrium = generation(equilibrium,n)
            changed += sum(w for row,w in equilibrium.items() if row[-1]!=old_bit)
        tag = (F(0),F(0),F(1))
        for _ in range(3):
            tag = cycle(tag,n)
        assert changed == (1-tag[-1])*2*p*(1-p)
        record[f"X{n}"] = {"site_mean_C1_C2_generations":history,
            "mean_energy_per_local_slot_after_mixing_if_aperiodic":str((n*hot+2*cold)/(n+2)),
            "next_second_excited_given_old_second_excited":str(conditional),
            "two_successive_second_excited_given_first_page_pair":str(joint),
            "prob_same_token_at_lag_3":str(tag[-1]),"energy_bit_changes_at_lag_3_in_equilibrium":str(changed)}
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    checking = parser.parse_args().check
    raw = (json.dumps(calculate(), indent=2)+"\n").encode()
    path = HERE/"results.json"
    if checking or path.exists():
        if path.read_bytes()!=raw:
            raise ValueError("Recursive material ledger changed")
    else:
        with path.open("xb") as out:
            out.write(raw)
    print("2392",hashlib.sha256(raw).hexdigest()[:12])
