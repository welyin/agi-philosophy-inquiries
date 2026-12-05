"""Fixed-excitation purification and the difference between a new and an old partner."""
import argparse
import hashlib
import json
from fractions import Fraction as F
from math import asin, comb, pi, sqrt
from pathlib import Path


def data():
    hot, cold = F(2,5), F(1,4)
    ranks = []
    for k in range(41):
        output = comb(40,k)
        complement = comb(86,62-k)
        assert complement >= output
        assert comb(62,62-k) >= output
        ranks.append({"active_excitations": k,"required":output,"available":complement})
    assert sum(row["required"] for row in ranks)==2**40
    def moment(m):
        return (hot**m + (1-hot)**m)**12*(cold**m + (1-cold)**m)**28
    dephased = moment(2)
    replacement_old = moment(3)
    separable_maximum = (1-hot)**12*(1-cold)**28
    assert 0 < replacement_old < dephased < separable_maximum < 1
    theta_hot,theta_cold = (asin(sqrt(float(q))) for q in (hot,cold))
    assert (40+22+1,46-22)==(63,24)
    return {"occupied_total":63,"physical_slots":{"thermal":40,"work":2,"purifier":40,"spectators":46},
            "sector_ranks":ranks,
            "minimum_active_binary_purifier_slots_with_spectator_energy_chosen":40,
            "minimum_reserve_if_all_62_nonwork_quanta_must_fit_there_at_k_zero":62,
            "forward_contact_angles_rad":[round(theta_hot,12),round(theta_cold,12)],
            "fraction_of_complete_SWAP_duration":[round(2*q/pi,10) for q in (theta_hot,theta_cold)],
            "ideal_inverse_pass_probability":1,
            "correct_weights_dephased_inverse_pass_probability":float(f"{float(dephased):.12g}"),
            "any_separable_state_overlap_maximum":float(f"{float(separable_maximum):.12g}"),
            "old_partner_joint_projector_pass_after_replacement":float(f"{float(replacement_old):.12g}"),
            "number_only_all_old_labels_match_after_replacement":float(f"{float(dephased):.12g}")}


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--check",action="store_true")
    checked = args.parse_args().check
    result = (json.dumps(data(),indent=2)+"\n").encode()
    path = Path(__file__).with_name("independent_results.json")
    if path.exists() or checked:
        assert path.read_bytes()==result
    else:
        with path.open("xb") as f:
            f.write(result)
    print("2396 independent",hashlib.sha256(result).hexdigest()[:12])
