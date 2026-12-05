"""Infer both exchange permutations from equal energy and spectator identity."""
import argparse
from collections import Counter, defaultdict
from decimal import Decimal, getcontext
from itertools import product
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
getcontext().prec = 48
D = Decimal


def close(x, y):
    assert abs(x - y) < D("1e-40")


def inspect():
    def other(number):
        source, = ROOT.parents[1].glob(f"archive_*/{number}/inputs.json")
        return json.loads(source.read_text(encoding="utf-8-sig"),
                          parse_float=Decimal, parse_int=Decimal)
    src = other(2781)
    setup = other(2787)
    assert setup["capture_trial"] == "held_reverse" and setup["low_reference_ratio"] == D(".5")
    c = src["null_speed"]
    old = next(row for row in src["trials"] if row["name"] == "held_reverse")
    rest = src["body_mass"]*c*c + src["clock_omega"]*src["incoming_action"]
    pin = src["incoming_momentum"]
    Ein = (rest**2 + c*c*pin**2).sqrt()
    Etot = Ein + old["packet_energy"] + src["receiver_rest_energy"]
    Ptot = pin + old["direction"]*old["packet_energy"]/c
    invariant = (Etot**2 - c*c*Ptot**2).sqrt()
    gamma = Etot / invariant
    speed = c*c*Ptot/Etot
    unit = D(".4")
    gap1, gap2 = other(2782)["gap"], other(2783)["rest_gap"]
    assert setup["money_unit"] == unit and setup["low_gap"] == gap1 and setup["reserve_ticks"] == 26
    accessory = other(2783)["accessory_one_excitation_rest_energy"]
    machine = invariant + accessory
    levels = [D(0), gap1, gap1+gap2]
    states = list(product(range(3), range(2), range(2)))

    def energy(s):
        return levels[s[0]] + s[1]*gap1 + s[2]*gap2

    max_energy = max(map(energy, states))

    def next_state(s, spectator):
        match = [s2 for s2 in states if s2[spectator] == s[spectator] and energy(s2) == energy(s)]
        assert len(match) in (1, 2)
        return next((s2 for s2 in match if s2 != s), s)

    beta = D(2).ln()/D(2)
    b = [(-beta*e).exp() for e in levels]
    b = [v/sum(b) for v in b]
    sD = b[2]/(b[1]+b[2])
    rows = []
    for initial_p in (D(3)/4, D(1)/10, D(1)/3, D(".45")):
        assert min(abs(initial_p-a) for a in setup["preparations"].values()) < D("1e-15")
        means = [D(0), D(0)]
        pairs = defaultdict(Decimal)
        rf = [D(0), D(0), D(0)]
        rc = [D(0), D(0), D(0)]
        initial = {}
        target = {}
        for state in states:
            r, i, j = state
            weight = b[r]*(initial_p if i else 1-initial_p)*(sD if j else 1-sD)
            inter = next_state(state, 2)
            final = next_state(inter, 1)
            assert next_state(next_state(final, 1), 2) == state
            q1 = (inter[1]-i)*gap1
            q2 = (final[2]-j)*gap2
            assert q1+q2 == levels[r]-levels[final[0]]
            wallet = max_energy - energy(state)
            assert wallet/unit == (wallet/unit).to_integral_value()
            assert wallet >= 0 and invariant - max_energy > 0
            low_allocation = levels[-1] + gap1
            core_wallet = low_allocation - levels[r] - gap1*i
            module_wallet = gap2*(1-j)
            close(wallet, core_wallet+module_wallet)
            for st in (state, inter, final):
                body = invariant-low_allocation + core_wallet+levels[st[0]]+gap1*st[1]
                module = accessory-gap2 + module_wallet + gap2*st[2]
                if st == state or st == inter:
                    close(body, invariant)
                    close(module, accessory)
                actual_rest = body + module
                close(actual_rest, machine)
                close(gamma * actual_rest, Etot+gamma*accessory)
                close(gamma * actual_rest * speed / c**2, Ptot+gamma*accessory*speed/c**2)
            means[0] += q1*weight
            means[1] += q2*weight
            pairs[q1, q2] += weight
            rc[inter[0]] += weight
            rf[final[0]] += weight
            initial[state] = weight
            target[final] = weight
        assert len(target) == 12
        close(sum(target.values()), D(1))
        close(means[1], means[0]*sD*gap2/gap1)
        close(rc[1], (b[0]+b[1])*initial_p)
        close(rc[2], b[2])
        close(pairs[gap1, 0], sum(v for (one, _), v in pairs.items() if one == gap1))
        close(pairs[-gap1, -gap2] / sum(v for (one, _), v in pairs.items() if one == -gap1), sD)
        second_excited = sum(v for st,v in target.items() if st[2])
        close(second_excited, b[2]+(1-initial_p)*sD*(1-b[2]))
        selected = sum(initial[st] for st in states if st[0] == 0 and st[1])
        close(selected, initial_p*b[0])
        assert all(next_state(next_state(st,2),1)[2]==0 for st in states if st[0]==0 and st[1])
        # Clausius identity for C+D against R, with W ignored on both sides.
        def entropy(values):
            return -sum(p*p.ln() for p in values if p > 0)
        m0, m1 = Counter(), Counter()
        for st in states:
            m0[st[1:]] += initial[st]
            m1[st[1:]] += target[st]
        I_after = entropy(m1.values()) + entropy(rf) - entropy(target.values())
        rel_after = sum(a*(a/z).ln() for a, z in zip(rf, b))
        residual = entropy(m1.values())-entropy(m0.values()) - beta*sum(means) - I_after - rel_after
        close(residual, D(0))
        rows.append({"p": float(initial_p), "Q1": float(means[0]), "Q2": float(means[1]),
                     "all_trials_D_excited":float(second_excited),"selected_D_ground_branch_weight":float(selected),
                     "post_lower_reference": list(map(float, rc)), "I_CD_R": float(I_after),
                     "relative_entropy_R": float(rel_after), "Clausius_residual": float(abs(residual))})
    return {"fusion_before_module": [float(Etot), float(Ptot), float(invariant), float(speed)],
            "joined_rest_energy":float(machine),"joined_lab_energy":float(Etot+gamma*accessory),
            "per_proper_window_lab": float(gamma/10), "upper_probe_excitation": float(sD),
            "energy_configurations":len(states), "reserve_grid_max":int(max_energy/unit), "rows":rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = inspect()
    path = ROOT / "independent_results.json"
    if args.write:
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    else:
        assert json.loads(path.read_text(encoding="utf-8")) == result
    print(json.dumps(result))
