"""A finite six-link loop thermalized by four named adjacent-flux contacts."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FLUX = np.arange(-2, 3)
KT = 1.5


def equilibrium(energy):
    weight = np.exp(-energy/KT)
    return weight/weight.sum(), -KT*math.log(float(weight.sum()))


def selective_bath(energy):
    """Select one of four pairs, and swap its populations with a fresh thermal bit."""
    kernel = np.zeros((len(energy),len(energy)))
    for lo in range(len(energy)-1):
        local = np.eye(len(energy))
        prob, _ = equilibrium(energy[lo:lo+2])
        local[lo:lo+2,lo:lo+2] = np.tile(prob, (2,1))
        kernel += local/(len(energy)-1)
    return kernel


def ledger_for(paths, original, energy0, free0):
    edge = FLUX[:,None]+np.array(paths)
    # Both histories satisfy the same integer Gauss constraint per site and baseline flux cutoff.
    end_charge = np.roll(edge,1,axis=1)-edge
    assert np.all(end_charge == end_charge[0]) and end_charge[0].sum() == 0
    energy = 0.5*(edge**2).sum(axis=1)
    target, free = equilibrium(energy)
    shift = energy-energy0
    assert np.allclose(shift,.5*np.dot(paths,paths)+np.sum(paths)*FLUX)
    free_change = free-free0
    from_initial = -KT*math.log(float(original @ np.exp(-shift/KT)))
    assert abs(free_change-from_initial) < 1e-12
    kernel = selective_bath(energy)
    assert np.allclose(target@kernel,target)
    assert np.allclose(target[:,None]*kernel,(target[:,None]*kernel).T)
    examples = []
    for steps in (0,1,8,24,64):
        trans = np.linalg.matrix_power(kernel,steps)
        joint = original[:,None]*trans
        final = joint.sum(axis=0)
        heat = float((final-original)@energy)
        work = float((original-final)@shift)
        assert abs(work+heat-float((final-original)@energy0)) < 1e-11
        path_work = shift[:,None]-shift[None,:]
        assert abs(work-float((joint*path_work).sum())) < 1e-11
        examples.append(dict(contacts=steps,mean_source_net_work=round(work,9),
              heat_into_loop_before_unload=round(heat,9),
              remaining_field_energy_above_initial_after_unload=round(float((final-original)@energy0),9),
              probability_flux_returned=round(float(np.trace(joint)),9),
              distance_from_loaded_equilibrium=round(float(abs(final-target).sum()/2),9)))
    return dict(shift=shift.tolist(),free_work=round(free_change,10),
                frozen_mean_work=round(float(original@shift),9),finite_contacts=examples)


def run():
    energy0 = 3*FLUX**2
    original, free0 = equilibrium(energy0)
    directions = np.array([1,1,0,0,0,0]), np.array([0,0,0,1,1,0])
    orient = {}
    for first in (1,-1):
        for second in (1,-1):
            route = first*directions[0]+second*directions[1]
            orient[first,second] = ledger_for(route,original,energy0,free0)
    cross = sum(a*b*orient[a,b]["free_work"]/4 for a,b in orient)
    mgfs = [float(original @ np.exp(sign*4*FLUX/KT)) for sign in (1,-1)]
    predicted = -KT*math.log(mgfs[0]*mgfs[1])/4
    assert abs(cross-predicted) < 1e-9 and cross < 0
    assert all(row["frozen_mean_work"] == 2 for row in orient.values())
    return dict(KT=KT, unshifted_prob=[round(x,10) for x in original],
                same_orientation=orient[1,1],opposite_orientation=orient[1,-1],
                reversible_mixed_work=round(predicted,9),frozen_mixed_work=0,
                thermal_contact_largest_gap=13,interacting_branches=6)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    dest = HERE/"independent_results.json"
    raw = (json.dumps(run(), indent=2)+"\n").encode()
    if cli.parse_args().check:
        if dest.read_bytes() != raw:
            raise ValueError("finite-loop work or bath output changed")
    else:
        dest.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])
