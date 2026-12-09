"""One photon in a parametrically coupled three-site ring, with a registered port phase."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


def run():
    common = np.ones(3)/math.sqrt(3)
    t0_ns = 170.
    t_flux_ns = 280.
    j_mhz = 1000/(3*t0_ns)
    delay = t0_ns*math.sqrt(3)
    phi = math.pi/2
    def eigenstates(flux):
        beta = (flux+2*math.pi*np.arange(3))/3
        vectors = np.exp(1j*np.outer(np.arange(3), beta))/math.sqrt(3)
        energies = 2*j_mhz*np.cos(beta)
        h = np.array([[0,1,np.exp(-1j*flux)],[1,0,1],[np.exp(1j*flux),1,0]])*j_mhz
        np.testing.assert_allclose(h@vectors, vectors*energies, atol=1e-12)
        return vectors, energies
    vec, energies = eigenstates(phi)
    projections = abs(common@vec)**2
    np.testing.assert_allclose(abs(vec)**2, np.ones((3,3))/3)
    assert abs(sum(projections)-1) < 1e-12
    phase_sum = np.outer(common, common)
    def triport_weight(projector):
        return (common@projector@common).real/np.trace(projector).real
    def occupancy(flux):
        modes, energy = eigenstates(flux)
        state = modes @ (np.exp(-2j*math.pi*energy*delay/(3*1000))*modes[0, :].conj())
        return abs(state)**2
    plus, minus = occupancy(phi), occupancy(-phi)
    np.testing.assert_allclose(plus, minus[[0,2,1]], atol=1e-13)
    linewidth_mhz = 1/(math.pi*2.)  # design: a single exponential coherence envelope, T2=2 us
    return {"hopping_inferred_from_zero_flux_MHz":j_mhz,
            "predicted_chiral_period_ns":delay, "published_chiral_period_ns":t_flux_ns,
            "published_minus_predicted_relative":t_flux_ns/delay-1,
            "earliest_ideal_directional_transfer_ns":delay/3,
            "nearest_chiral_gap_from_zero_flux_MHz":1000/delay,
            "illustrative_fwhm_MHz_if_T2_2us":linewidth_mhz,
            "plus_flux_energies_MHz":energies.tolist(),
            "powers_from_registered_equal_drive":projections.tolist(),
            "normalized_W_drive_weights_at_same_local_intensity":{
                "resolved_common":triport_weight(phase_sum),
                "unresolved_relative_pair":triport_weight(np.eye(3)-phase_sum),
                "three_coincident_independent_modes":triport_weight(np.eye(3))}}


def rounded(x):
    if isinstance(x,dict):
        return {k:rounded(v) for k,v in x.items()}
    if isinstance(x,list):
        return [rounded(v) for v in x]
    return float(format(0. if abs(x)<1e-12 else x,".10g"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    target = Path(__file__).with_name("independent_results.json")
    result = rounded(run())
    if p.parse_args().check:
        assert json.loads(target.read_text(encoding="utf-8")) == result
        print("3138 independent OK")
    else:
        target.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
