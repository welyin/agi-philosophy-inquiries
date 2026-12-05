"""Three independent ports on the finite two-shell device. All energies use the slot gap."""

from fractions import Fraction as F
from hashlib import sha256
from itertools import product
from math import comb, exp, log
from pathlib import Path
import argparse
import json


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def midpoint_events():
    """Enumerate each old word, tagged load-source bit and fresh slot word once."""
    r, f = F(1, 4), F(9, 25)
    mass = [[F(0), F(0)] for _ in range(2)]
    slot_heat = [[F(0), F(0)] for _ in range(2)]
    balance_heat = [[F(0), F(0)] for _ in range(2)]
    # Common three bits undergo independent same-gap swaps with zero conditional mean.
    for s, count in enumerate((1, 3)):
        for word in product((0, 1), repeat=count):
            n = sum(word)
            old_weight = r**n * (1-r)**(count-n) / 2
            for b, prob in ((0, 1-f), (1, f)):
                flip = n == 0 and b != s
                end, b_final = (b, s) if flip else (s, b)
                fresh_count = (1, 3)[end]
                outgoing_material = [0] * fresh_count if flip else list(word)
                for fresh in product((0, 1), repeat=fresh_count):
                    new_n = sum(fresh)
                    p = old_weight * prob * r**new_n * (1-r)**(fresh_count-new_n)
                    received_slots = sum(a-c for a, c in zip(fresh, outgoing_material))
                    received_load = b-b_final
                    assert received_slots == new_n-n and received_load == end-s
                    mass[s][end] += p
                    slot_heat[s][end] += p * received_slots
                    balance_heat[s][end] += p * received_load
    assert sum(map(sum, mass)) == 1
    assert sum(map(sum, slot_heat)) == sum(map(sum, balance_heat)) == 0
    assert mass[0][1] == mass[1][0] == F(27,200)
    forward = slot_heat[0][1] / mass[0][1]
    reverse = slot_heat[1][0] / mass[1][0]
    stationary = (slot_heat[0][0]+slot_heat[1][1])/(mass[0][0]+mass[1][1])
    assert (forward, reverse, stationary) == (F(3,4), F(1,4), -F(27,146))
    return {"shape_joint_probabilities": [[str(x) for x in row] for row in mass],
            "conditional_slot_heat_forward_reverse_unchanged": list(map(str,(forward,reverse,stationary))),
            "conditional_load_heat_forward_reverse_unchanged_in_lambda": [1,-1,0]}


def sweep(start, end, steps, ticks, beta, r, midpoint):
    """Record heat on the two source ports and control work on the clamped load."""
    eq = lambda gap: 1 / (1 + exp(beta * (gap - midpoint)))
    prob = eq(start)
    initial_probability = prob
    mean_slots = r * (4 + 2 * prob)
    qty_load = qty_slots = actuator_work = 0.0
    prev = start
    for index in range(1, steps + 1):
        bias = start + (end - start) * index / steps
        actuator_work += prob * (bias - prev)
        f = 1 / (1 + exp(beta * bias))
        a, b = (1-r)*f, (1-r)**3*(1-f)
        assert abs(a / (a+b) - eq(bias)) < 1e-13
        for _ in range(ticks):
            to_six, to_four = (1-prob)*a, prob*b
            qty_load += bias*(to_six-to_four)
            # Three new empty slots refill on 4->6, one on 6->4. In no-move
            # cases all old excitations were returned to the fresh meters.
            meter_from_four = 3*r*a + (1-a)*r - r
            meter_from_six = r*b + (1-b)*3*r - 3*r
            deposited = (1-prob)*meter_from_four + prob*meter_from_six
            next_prob = prob + to_six - to_four
            next_slots = r*(4+2*next_prob)
            assert abs(deposited - (next_slots - mean_slots)) < 1e-14
            qty_slots += deposited
            prob, mean_slots = next_prob, next_slots
        prev = bias
    stored = end*prob-start*initial_probability+2*r*(prob-initial_probability)
    assert abs(qty_load + qty_slots + actuator_work - stored) < 2e-12
    tail = abs((end+2*r)*(eq(end)-prob))
    return {"p6_end":prob,"heat_load_bit":qty_load,"heat_slot_bits":qty_slots,
            "actuator_work":actuator_work,"total_heat":qty_load+qty_slots,
            "endpoint_completion_heat_bound":tail}


def rounded(record):
    return {key: round(value, 11) for key, value in record.items()}


def solve():
    data = read(HERE / "inputs.json")
    geom, old = (read(HERE / data[k]) for k in ("geometry", "finite_shape_protocol"))
    assert old["shape4_active_ports"] == data["shape4"]
    assert old["shape6_active_ports"] == data["shape6"]
    r = float(F(data["slot_occupation"]))
    beta = log((1-r)/r)
    z = 1/(1-r)
    midpoint = 2*log(z)/beta
    h = -r*log(r)-(1-r)*log(1-r)
    latent = 2*h/beta
    # On/off control of the physical pistons. The second solid stays in inventory.
    first = geom["old_total_area"]
    areas = geom["per_label_measured_six_area"]
    chosen = data["calibration_seam_zero_based"]
    gamma = -midpoint / (areas[chosen]-first)
    masks = {}
    for label, base in (("participating",first), ("all_exposed",2*first)):
        rows = []
        for area in areas:
            dx = area-base
            bias = -gamma*dx
            rows.append(rounded({"area_step":dx,"gamma_midpoint":-midpoint/dx,
                                "dpred_p6_at_same_gamma":1/(1+exp(beta*(bias-midpoint))),
                                "d_gamma_midpoint_d_kBT":-2*h/dx}))
        masks[label] = rows
    bracket = []
    half = data["half_sweep_span_in_slot_gaps"]
    hi, lo = midpoint+half, midpoint-half
    delta_p = (exp(beta*half)-1)/(exp(beta*half)+1)
    for n, k in data["meshes_and_ticks"]:
        fwd = sweep(hi,lo,n,k,beta,r,midpoint)
        rev = sweep(lo,hi,n,k,beta,r,midpoint)
        lower = (fwd["total_heat"]-fwd["endpoint_completion_heat_bound"])/delta_p
        upper = (-rev["total_heat"]+rev["endpoint_completion_heat_bound"])/delta_p
        assert lower <= latent <= upper
        bracket.append({"load_steps":n,"ticks_each":k,
                        "max_fresh_bits_per_sweep":7*n*k,
                        "forward":rounded(fwd),"reverse":rounded(rev),
                        "latent_heat_bounds_per_net_new_shape":[round(lower,10),round(upper,10)]})
    return {"midpoint_bias":round(midpoint,12),"one_calibrated_gamma":round(gamma,12),
            "force_and_area_holdouts":masks,"centered_window_probability_change":round(delta_p,12),
            "reversible_heat_per_net_new_shape":round(latent,12),
            "midpoint_signed_meter_events":midpoint_events(),"finite_time_protocols":bracket}


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--check", action="store_true")
    verify = args.parse_args().check
    payload = (json.dumps(solve(), ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    target = HERE / "results.json"
    if verify or target.exists():
        if target.read_bytes() != payload:
            raise SystemExit("2412 saved result differs")
    else:
        with target.open("xb") as out:
            out.write(payload)
    print("2412", sha256(payload).hexdigest()[:12])
