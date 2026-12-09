"""Closed-reference energetic comparison from the two original color bonds."""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def color_energy(k, marker, coupling, size=8):
    sites = np.arange(size)
    h = np.zeros((size,size), dtype=complex)
    coeff = np.full(size,-1+0j)
    coeff[0] += 1j*coupling*marker
    coeff[-1] *= np.exp(2j*np.pi*(-2)*k/12)
    h[(sites+1)%size, sites] = coeff
    h += h.conj().T
    return 3*sum(np.linalg.eigvalsh(h)[:2])


def run():
    interaction, tunneling = 0.001, 0.0001
    energies = [[color_energy(k,z,interaction) for z in (-1,1)] for k in (4,8)]
    assert np.allclose(energies[0], energies[1][::-1])
    same = min(2*e for e in energies[0])
    opposite = min(a+b for a,b in zip(*energies))
    gap = opposite-same
    assert gap > 2*tunneling
    # One of twelve choices outside the pair, or another allowed spin sector.
    previous = json.loads((HERE.parent/'3169/results.json').read_bytes())
    mobile = previous['mobile_onsite_reference']['8']
    bare_margin = previous['two_spin_sectors']['8,2']['gap_over_J']
    single_ring_margin = min(bare_margin - mobile['common_one_sided_error_over_J'],
                             -mobile['triplet_minus_singlet_interval_over_J'][1])
    perturbation_norm = 6*interaction + tunneling
    assert single_ring_margin > 2*perturbation_norm
    # Read the imaginary part of one winding with q=-2 on each ring separately.
    p_plus = (1+np.sin(-2*4*2*np.pi/12))/2
    agree = p_plus**2 + (1-p_plus)**2
    return {"current_coupling_over_J": interaction, "marker_tunneling_over_J": tunneling,
            "orientation_gap_fixed_marker_minimized_over_J":round(gap,10),
            "gap_lower_after_quantum_tunneling_over_J":round(gap-2*tunneling,10),
            "gap_upper_after_quantum_tunneling_over_J":round(gap+2*tunneling,10),
            "other_flux_or_spin_gap_lower_over_J":round(single_ring_margin-2*perturbation_norm,9),
            "same_vs_opposite_color_readout_agreement":[round(agree,10),round(1-agree,10)]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    result = run()
    if parser.parse_args().check:
        assert result == json.loads((HERE/"independent_results.json").read_bytes())
        print("3172 two local bond currents, finite marker and independent color correlation OK")
    else:
        print(json.dumps(result,indent=2))
