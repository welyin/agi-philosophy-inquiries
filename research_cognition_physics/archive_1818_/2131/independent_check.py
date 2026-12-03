"""Joint-clamped page tests and released relative momentum on both eight-tooth rings."""
import argparse
import cmath
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
L = 8


def normalized_sum(left, right):
    vector = [a+b for a,b in zip(left,right)]
    norm = math.sqrt(sum(abs(z)**2 for z in vector))
    return [z/norm for z in vector]


def states():
    copy, fresh, phased = [], [], []
    for d in range(L):
        angle = min(d,L-d) * math.pi/L
        c, s = math.cos(angle), math.sin(angle)
        copy.append([c,0,0,s])
        fresh.append([c*c,c*s,c*s,s*s])
        phase = cmath.exp(1j*(-1)**d*math.pi/16)
        phased.append([phase*z for z in copy[-1]])
    joint = [[1.,0,0,0], [], [.5]*4, [], [0,0,0,1.], [], [.5]*4, []]
    for d in (1,3,5,7):
        joint[d] = normalized_sum(joint[d-1],joint[(d+1)%L])
    return {"copied":copy, "two_fresh":fresh, "four_joint_pins":joint,
            "copied_alternating_phase":phased}


def released_momenta(vectors):
    # With uniform joint initial amplitudes, only (k,-k) survives.
    # Coherently reduce to relative momentum; also check the unreduced
    # two-ring Fourier sum for every pair of actual local momenta below.
    probabilities = []
    for ka in range(L):
        weighted = [cmath.exp(-2j*math.pi*ka*d/L)/L for d in range(L)]
        expected = sum(abs(sum(weighted[d]*vectors[d][r] for d in range(L)))**2
                       for r in range(4))
        for kb in range(L):
            physical = sum(abs(sum(vectors[(a-b)%L][r] *
                cmath.exp(-2j*math.pi*(ka*a+kb*b)/L)
                for a in range(L) for b in range(L))/L**2)**2 for r in range(4))
            assert abs(physical - (expected if (ka+kb)%L==0 else 0)) < 1e-12
        probabilities.append(expected)
    assert abs(sum(probabilities)-1) < 1e-12
    return probabilities


def run():
    base = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    arrivals = json.loads((HERE/base["preparation"]).read_text(encoding="utf8"))[
        "read_one_source_0_or_1"]
    assert base["ring_sites"] == L and base["relative_positions_for_test"]==[0,4]
    rows = {}
    models = states()
    for name, vectors in models.items():
        probs = released_momenta(vectors)
        energy = sum(p*2*(1-math.cos(2*math.pi*k/L)) for k,p in enumerate(probs))
        link = sum(abs(vectors[(d+1)%L][i]-vectors[d][i])**2
                   for d in range(L) for i in range(4))/L
        assert abs(link-energy) < 1e-12
        discord = sum(abs(vectors[2][i])**2 for i in (1,2))
        rows[name] = {"energy_per_hit":round(energy,10),
                      "all_ready_trials_energy": [round(h*energy,10) for h in arrivals],
                      "joint_discord_given_hit_d2":round(discord,10),
                      "relative_momentum_k4_given_hit":round(probs[4],10)}
    for d in range(L):
        for name in ("two_fresh","copied_alternating_phase"):
            for indices in ((2,3),(1,3)):
                assert abs(sum(abs(models["copied"][d][i])**2 -
                               abs(models[name][d][i])**2 for i in indices)) < 1e-12
    assert rows["copied_alternating_phase"]["energy_per_hit"]==rows["two_fresh"]["energy_per_hit"]
    assert abs(rows["two_fresh"]["energy_per_hit"]-2*math.sin(math.pi/8)**2)<1e-10
    assert abs(rows["four_joint_pins"]["energy_per_hit"]-(2-math.sqrt(3)))<1e-10
    joint_pin_error = 2*base["record_errors_on_accepted_hit"]
    disagreement_floor = .48
    angular_half_sum = math.acos(math.sqrt((1-disagreement_floor)/2))
    error_angle = math.asin(math.sqrt(joint_pin_error))
    floor = 2*(1-math.cos((angular_half_sum-error_angle)/2))
    drift = 16*base["pulse_duration_times_hopping_over_hbar"]
    conservative = base["measured_arrival_floor_on_source_zero"]*floor-drift
    return {"units":"energy in J_A+J_B; first page's bit convention may be reversed",
            "accepted_arrivals_sources_0_1":arrivals, "material_tests":rows,
            "illustrative_halfway_discord_floor":disagreement_floor,
            "per_bit_endpoint_error":base["record_errors_on_accepted_hit"],
            "imperfect_floor_per_hit":round(floor,10),
            "all_ready_source_zero_floor_including_drift":round(conservative,10)}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    payload=(json.dumps(run(), indent=2)+"\n").encode("utf8")
    path=HERE/"independent_results.json"
    if parser.parse_args().check:
        if payload!=path.read_bytes():
            raise ValueError("joint page or momentum receipt changed")
    else:
        path.write_bytes(payload)
    print(hashlib.sha256(payload).hexdigest()[:12])
