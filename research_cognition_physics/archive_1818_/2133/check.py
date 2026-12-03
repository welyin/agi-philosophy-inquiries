"""Worst-sector energy certificate and finite common-temperature contacts."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def sector_costs(sites, ja, jb, temperature):
    angles = 2*np.pi*np.arange(sites)/sites
    bands = []
    for total in range(sites):
        energy = 2*ja*(1-np.cos(angles)) + 2*jb*(1-np.cos(angles[total]-angles))
        weights = np.exp(-(energy-energy.min())/temperature)
        weights /= weights.sum()
        costs = []
        for transfer in range(1,sites):
            after = np.roll(weights,transfer)
            delta = (after-weights) @ energy
            entropy_form = temperature*(after @ np.log(after/weights))
            assert abs(delta-entropy_form) < 2e-13
            reference = 2*(ja+jb)*(1-np.cos(angles[transfer]))
            costs.append(float(delta/reference))
        bands.append((energy, weights, costs))
    return bands


def actual_contact(energy, p):
    # One idle coin and one fair choice of an unordered pair of A's three levels.
    n = len(energy)
    trans = np.eye(n)
    for x in range(n):
        for y in range(x+1,n):
            jump = int(round(2*(energy[y]-energy[x])))   # one quantum costs K/2
            assert abs(jump/2-(energy[y]-energy[x])) < 1e-14
            assert abs(jump) in {0,3,6}
            fwd = (p if jump > 0 else 1-p)**abs(jump)/6
            rev = (1-p if jump > 0 else p)**abs(jump)/6
            trans[x,y] = fwd
            trans[x,x] -= fwd
            trans[y,x] = rev
            trans[y,y] -= rev
    return trans


def evaluate():
    c = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    heat = json.loads((HERE/c["heat_inventory"]).read_text(encoding="utf8"))
    temperature = c["thermal_energy_over_K"]
    gap = c["heat_bit_gap_over_K"]
    assert heat["temperature_over_K"] == temperature and heat["thermal_quantum_K"] == gap
    q = 1/(1+math.exp(gap/temperature))
    nsteps = c["number_contacts"]
    assert c["ring_sites"] == 3 and c["read_positions"] == [0,1]
    assert c["one_hopping_over_K"] == c["other_hopping_over_K"] == 0.5
    assert c["known_total_momentum"] is False and gap == 0.5
    bands = sector_costs(c["ring_sites"],c["one_hopping_over_K"],
                         c["other_hopping_over_K"],temperature)
    x = math.exp(-1.5/temperature)
    factors = [(1-x*x)/(1+2*x*x)] + [(1-x)/(2*(2+x))]*2
    err = (1-q**6/2)**nsteps
    for (energy,weights,ratios), analytic in zip(bands,factors):
        assert np.max(abs(np.array(ratios)-analytic)) < 2e-14
        trans = actual_contact(energy,q)
        db = weights[:,None]*trans
        assert np.allclose(db,db.T,rtol=0,atol=1e-14)
        assert trans.min() >= q**6/6-1e-14
        after = np.linalg.matrix_power(trans,nsteps)
        assert np.max(np.sum(abs(after-weights),axis=1))/2 < err+2e-13
    # The public amplitudes for d=0 and d=1 are orthogonal; d=2 is midway.
    angles = np.array([0,math.pi/2,math.pi/4])
    u = np.column_stack([np.cos(angles),np.sin(angles)])
    w = np.sum(abs(np.fft.fft(u,axis=0)/3)**2,axis=1)
    assert abs(w.sum()-1) < 1e-14
    cold = float(3*(w[1]+w[2]))
    assert abs(cold-(2/3)*(3-math.sqrt(2))) < 1e-14
    hits = []
    for energy,weights,ratios in bands:
        heat_gain = sum(w[k]*((np.roll(weights,k)-weights)@energy) for k in range(3))
        hits.append(float(heat_gain))
    assert abs(min(hits)-cold*min(factors)) < 1e-13
    def floor_for_angle(phi):
        return 2/3*((1-math.cos(phi))+2*(1-math.cos(phi/2)))
    eps = c["write_error_on_two_clamped_positions"]
    angle = math.acos(2*math.sqrt(eps*(1-eps)))
    safe = c["source_zero_arrival_floor"]*min(factors)*floor_for_angle(angle)
    safe -= 6*err + 16*c["optional_duration_Ktau_over_hbar"]
    assert safe > 0.006
    even = sector_costs(6,0.5,0.5,temperature)
    unequal = sector_costs(6,0.4,0.6,temperature)
    assert abs(min(even[3][2])) < 1e-14
    assert min(x for _,_,row in unequal for x in row) > 0
    return {"all_energy_units":"K","thermal_sector_coefficient":[round(v,11) for v in factors],
            "minimum_per_hit_for_ideal_pages_in_each_sector":[round(v,11) for v in hits],
            "cold_floor":round(cold,11),"finite_contact_rounds":nsteps,
            "heat_bits_sufficient":6*nsteps,"worst_sector_mixing_tv_bound":float(format(err,".7g")),
            "all_source_zero_floor_with_errors_downward":0.006,
            "explicit_model_lower_before_downward_rounding":round(safe,10),
            "six_site_equal_mass_dark_sector":3,
            "six_site_unequal_j_min_ratio":round(min(v for _,_,row in unequal for v in row),11)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    testing = parser.parse_args().check
    raw = json.dumps(evaluate(),indent=2)+"\n"
    path = HERE/"results.json"
    if testing:
        if path.read_text(encoding="utf8") != raw:
            raise ValueError("thermal sector energy or reachable inventory changed")
    else:
        path.write_text(raw,encoding="utf8")
    print(hashlib.sha256(raw.encode()).hexdigest()[:12])
