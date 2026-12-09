"""Charged hopping and dressed neutral splittings on the same pinned six-link ice loop."""
import argparse
from fractions import Fraction
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/"inputs.json").read_bytes())
SIZE = len(CFG["bond_amplitude_ratios"])
DIM = 1 << SIZE


def costs(bits, extra):
    walls = [((bits>>i) ^ (bits>>((i+1)%SIZE))) & 1 for i in range(SIZE)]
    triples = sum(walls[i] * walls[(i+1)%SIZE] * walls[(i+2)%SIZE] for i in range(SIZE))
    return Fraction(sum(walls),2) + extra * triples


def coefficient(energies):
    total = Fraction()
    for order in itertools.permutations(range(SIZE)):
        bits, weight = 0, Fraction(1)
        for edge in order[:-1]:
            bits ^= 1 << edge
            weight /= energies[bits]
        total += weight
    return total


def sample(energies, flips, coefficient_value):
    h = np.diag(np.asarray(energies,dtype=float))
    states = np.arange(DIM)
    for j, amplitude in enumerate(flips):
        h[states,states ^ (1<<j)] = -amplitude
    vals, vec = np.linalg.eigh(h)
    overlaps = vec[0,:2]**2 + vec[-1,:2]**2
    exact_gap = vals[1]-vals[0]
    predicted_gap = 2 * float(coefficient_value) * math.prod(flips)
    pulse_time = CFG["short_time_in_inverse_pair_gap"]
    prop = (vec * np.exp(-1j*vals*pulse_time)) @ vec.T
    hops = []
    for j in range(SIZE):
        start = (1<<((j-1)%SIZE)) | (1<<((j-2)%SIZE))
        stop = start ^ (1<<j)
        assert energies[start] == energies[stop] == 1
        estimate = abs(prop[stop,start])/pulse_time
        hops.append(float(estimate/flips[j]))
    # Resolve the two lowest lines, including exact admixture of all defect sectors.
    beat = math.pi/exact_gap
    transfer = abs(np.sum(vec[-1,:]*vec[0,:]*np.exp(-1j*(vals-vals[0])*beat)))**2
    spectral_amplitudes = vec[-1,:]*vec[0,:]
    assert spectral_amplitudes[0]*spectral_amplitudes[1]<0
    lower = max(0.,sum(abs(spectral_amplitudes[:2]))-sum(abs(spectral_amplitudes[2:])))**2
    assert 1 >= transfer-1e-12 and transfer >= lower-1e-10
    return {"leading_doublet_gap":predicted_gap,"exact_doublet_gap":exact_gap,
            "exact_over_leading":exact_gap/predicted_gap,
            "next_level_above_doublet":vals[2]-vals[1],
            "min_neutral_weight_of_doublet":float(min(overlaps)),
            "short_time_hop_amplitude_over_input":hops,
            "bare_flip_at_first_dressed_beat":float(transfer),
            "bare_flip_guaranteed_at_first_dressed_beat":float(lower)}


def run():
    result={}
    for cost in CFG["three_wall_costs_in_pair_gap"]:
        energies = [costs(i,Fraction(str(cost))) for i in range(DIM)]
        coeff = coefficient(energies)
        if cost == 0:
            assert coeff == 252
        data = {"coefficient_exact":str(coeff),"by_amplitude":{}}
        for scale in CFG["amplitude_scales_in_pair_gap"]:
            flips = scale*np.asarray(CFG["bond_amplitude_ratios"])
            data["by_amplitude"][str(scale)] = sample(energies,flips,coeff)
        result[str(cost)] = data
    return result


def verify(a,b):
    if isinstance(a,dict):
        assert a.keys() == b.keys()
        for k in a:
            verify(a[k],b[k])
    elif isinstance(a,str):
        assert a==b
    else:
        np.testing.assert_allclose(a,b,rtol=2e-7,atol=2e-10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    path = HERE/"results.json"
    result = run()
    if parser.parse_args().check:
        verify(result,json.loads(path.read_bytes()))
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print("3237: moving charged endpoints, virtual six-link exchange and held-out doublet energies verified")
