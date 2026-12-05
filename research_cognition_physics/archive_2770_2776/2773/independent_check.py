"""Two movable stores in succession and complete finite boundary moments."""
import argparse
import hashlib
import json
from fractions import Fraction as F
from pathlib import Path


def step(energy, mass, time):
    speed = energy/(mass+energy)
    moved = speed*time
    delay = time-moved
    # Integrate T^{00}, T^{0x}, T^{xx} while the loaded store coasts,
    # subtracting this empty store's stationary baseline.
    return moved, delay, (energy*time, energy*time, energy*speed*time)


def two_stores(energy, masses, times, length):
    periods = [step(energy, m, t) for m, t in zip(masses, times)]
    moves = [d[0] for d in periods]
    delay = sum(d[1] for d in periods)
    free_time = length - sum(moves)
    integrated = [energy*free_time+sum(d[2][k] for d in periods) for k in range(3)]
    e, j, s = integrated
    co, counter = e-2*j+s, e+2*j+s
    assert co == -energy*delay and counter == energy*(4*length+3*delay)
    displacement_moment = sum(m*x for m,x in zip(masses,moves))
    assert displacement_moment == energy*delay
    # Test an arbitrary admitted finite gate. Explicit end P term matters for a partial run.
    return delay, moves, displacement_moment, co, counter


def run():
    energy, length = F(2, 3), F(9)
    masses = [F(4), F(10)]
    t1 = [F(1), F(8, 5)]
    one = two_stores(energy, masses, t1, length)
    delay = one[0]
    b2 = energy/(masses[1]+energy)
    t2 = [F(0), delay/(1-b2)]
    two = two_stores(energy, masses, t2, length)
    assert one[0] == two[0] and one[3:] == two[3:] and one[1] != two[1]
    assert max(one[1]) >= energy*delay/sum(masses)

    # Identical initial/final static inventory profiles would violate the centroid ledger.
    minimal_unreported_tv = energy*delay/length
    assert minimal_unreported_tv > 0
    # Equality in the general TV bound on [0,D] by shifting just the required portion.
    transferred_energy = minimal_unreported_tv
    assert length*transferred_energy == energy*delay
    # A left-directed and a right-directed missing force pulse of net zero impulse
    # can still change the moment needed to infer a reset.
    impulse = F(1, 8)
    first, second = F(2), F(6)
    net_impulse = impulse-impulse
    missing_moment = first*impulse-second*impulse
    assert net_impulse == 0 and missing_moment != 0
    return {"round": 2773, "length": str(length), "incident_energy": str(energy),
            "delay_shared_by_distinct_internal_records": str(delay),
            "store_displacements_first_schedule": [str(v) for v in one[1]],
            "store_displacements_second_schedule": [str(v) for v in two[1]],
            "deduced_static_energy_centroid_numerator_change": str(one[2]),
            "co_and_counter_complete_integrals": [str(v) for v in one[3:]],
            "minimum_initial_final_rest_energy_total_variation": str(minimal_unreported_tv),
            "unrecorded_zero_impulse_nonzero_time_moment": str(missing_moment)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    raw = (json.dumps(run(), indent=2) + "\n").encode("utf8")
    path = Path(__file__).with_name("independent_results.json")
    if args.check:
        assert raw == path.read_bytes()
    else:
        path.write_bytes(raw)
    print("2773 independent", hashlib.sha256(raw).hexdigest()[:12])
