"""Finite number-shift references for the two RF flippers of one neutron."""
import argparse
import hashlib
import json
from math import ceil, cos, pi, sqrt
from pathlib import Path
import numpy as np


def capacity(levels):
    longest = ceil(levels/2)
    return cos(pi/(longest+1))


def ladder(size):
    chain = np.diag(np.ones(size-1), 1)
    w, v = np.linalg.eigh((chain+chain.T)/2)
    assert abs(w[-1]-cos(pi/(size+1))) < 1e-12
    return chain, v[:, -1]


def stationary_trial(length, f1, f2):
    # Guards permit both +/- 1 photon branch displacements without clipping.
    tag_gap = 2*(f2-f1)
    pump = [(2*j+1, 2*(length-1-j)+1) for j in range(length)]
    total = {a*f1+b*f2+j*tag_gap for j,(a,b) in enumerate(pump)}
    assert len(total) == 1
    shift, state = ladder(length)
    predicted = float(state @ shift @ state)
    assert predicted >= 0
    # Trace the two RF modes while retaining the physical tag.
    visibility_without_tag = 0.
    vis_by_tag = []
    for tag_read in range(length):
        theta = 2*pi*tag_read/length
        z = 0j
        for j,(a,b) in enumerate(pump):
            for k,(c,d) in enumerate(pump):
                if (a+1,b-1) == (c-1,d+1):
                    z += state[j]*state[k]*np.exp(1j*(k-j)*theta)
                    if tag_read == 0 and k == j:
                        visibility_without_tag += state[j]*state[k]
        assert abs(z-predicted*np.exp(1j*theta)) < 1e-12
        vis_by_tag.append(z)
    assert abs(sum(vis_by_tag)/length) < 1e-12
    return {"tag_levels":length, "pump_span_levels_each":2*length-1,
            "energy_of_pumps_plus_clock_in_h_Hz":total.pop(),
            "unread_tag_visibility":visibility_without_tag,
            "tagged_visibility":round(predicted,10),
            "tagged_fitted_witness_at_unit_other_contrast":round(2*sqrt(2)*predicted,10)}


def data():
    inputs = json.loads(Path(__file__).with_name("inputs.json").read_text(encoding="utf8"))
    f1,f2 = inputs["f1_Hz"],inputs["f2_Hz"]
    beat = 2*(f2-f1)
    witness = inputs["published_spin_energy_witness"]
    def bounds(s):
        target = s/(2*sqrt(2))
        span = next(d for d in range(1,65) if capacity(d) >= target)
        prod = next(d for d in range(1,65) if capacity(d)**2 >= target)
        joint = next(d for d in range(1,35) if cos(pi/(d+1)) >= target)
        return {"witness":round(s, 7), "minimum_visibility":round(target,10),
                "minimum_occupation_span_per_pump_correlated_allowed":span,
                "minimum_common_span_for_separable_pumps":prod,
                "minimum_number_of_joint_clock_steps":joint}
    # Full rectangular shifts in small independent Fock supports, no phase wrap.
    for a,b in ((4,5),(5,7),(8,9),(9,11)):
        shift_a = np.diag(np.ones(a-2),2)
        shift_b = np.diag(np.ones(b-2),-2)
        step = np.kron(shift_a, shift_b)
        maximum = np.linalg.eigvalsh((step+step.T)/2)[-1]
        assert abs(maximum-min(capacity(a),capacity(b))) < 1e-11
    assert abs(inputs["L1_m"]*f1/(f2-f1)-inputs["reported_focus_m"]) < 1e-12
    rows = [bounds(witness+n*inputs["published_count_fit_sd"]) for n in (-1,0,1)]
    assert rows[1]["minimum_occupation_span_per_pump_correlated_allowed"] == 9
    assert rows[1]["minimum_common_span_for_separable_pumps"] == 13
    return {"beat_Hz":beat, "gap_peV":round(beat*inputs["h_over_e_eV_s"]*1e12,8),
            "focus_m_from_balanced_settings":round(inputs["L1_m"]*f1/(f2-f1),8),
            "fit_based_resource_bounds":rows,
            "stationary_clock_tests":[stationary_trial(d,f1,f2) for d in (4,5,7)],
            "untagged_stationary_two_drive_contrast":0,
            "same_fit_witness_from_rounded_contrast":round(2*sqrt(2)*inputs["contrast_from_same_fit"],7)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    checking = parser.parse_args().check
    blob = (json.dumps(data(),indent=2)+"\n").encode()
    path = Path(__file__).with_name("results.json")
    if checking or path.exists():
        assert path.read_bytes() == blob
    else:
        with path.open("xb") as stream:
            stream.write(blob)
    print("2400",hashlib.sha256(blob).hexdigest()[:12])
