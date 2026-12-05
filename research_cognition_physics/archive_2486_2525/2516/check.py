"""Native pulse replay on all six physical qutrits, including off-code words."""

import argparse
from itertools import product
import hashlib
import json
from pathlib import Path
import numpy as np


HERE = Path(__file__).resolve().parent


class TwoTracks:
    def __init__(self, cfg):
        self.basis = list(product(cfg["levels"], repeat=6))
        self.index = {word:i for i,word in enumerate(self.basis)}
        self.moments = np.array([(sum(w), sum(v*x for v,x in zip(w,[0,1,2]*2)))
                                 for w in self.basis])
        plus, minus = cfg["positive_words"], cfg["negative_words"]
        self.code = [self.index[tuple(map(int,u+v))] for u in plus for v in minus]
        self.blank = self.index[(1,)*6]
        self.edges = [self.edges_for([0,1,2], *plus),
                      self.edges_for([3,4,5], *minus),
                      self.edges_for([0,1,3,4], cfg["source_initial"],cfg["source_active"])]
        self.plate = [np.array([w[i]==1 for w in self.basis]) for i in (0,3)]

    def edges_for(self, places, first, second):
        first, second = tuple(map(int,first)), tuple(map(int,second))
        left, right = [], []
        for i, word in enumerate(self.basis):
            if tuple(word[j] for j in places) != first:
                continue
            new = list(word)
            for site, n in zip(places,second):
                new[site] = n
            j = self.index[tuple(new)]
            assert np.array_equal(self.moments[i],self.moments[j])
            left.append(i)
            right.append(j)
        return np.array(left), np.array(right)

    def pulse(self, states, edge, t):
        a,b = self.edges[edge]
        out = states.copy()
        c,s = np.cos(t), -1j*np.sin(t)
        out[a] = c*states[a]+s*states[b]
        out[b] = c*states[b]+s*states[a]
        return out

    def hadamard(self, states, track):
        out = states.copy()
        out[self.plate[track]] *= 1j
        out = self.pulse(out,track,np.pi/4)
        out[self.plate[track]] *= 1j
        return out

    def cx(self, states, control, target):
        out = self.hadamard(states,target)
        for track in (control,target):
            out = self.pulse(out,track,np.pi/2)
        out = self.pulse(out,2,np.pi)
        for track in (control,target):
            out = self.pulse(out,track,np.pi/2)
        return self.hadamard(out,target)


def run(cfg):
    for source in ("prior_steering","prior_covariance"):
        assert json.loads((HERE/cfg[source]).read_text(encoding="utf-8-sig"))
    chip = TwoTracks(cfg)
    n = len(chip.basis)
    source = np.zeros(n,complex)
    source[chip.blank]=1
    ready = chip.pulse(source,2,np.pi/2)
    assert np.isclose(ready[chip.code[0]],-1j)
    code = np.zeros((n,4),complex)
    code[chip.code,np.arange(4)] = 1
    cz = chip.pulse(code,2,np.pi)
    target = code@np.diag([-1,1,1,1])
    np.testing.assert_allclose(cz,target,atol=1e-12)
    mid=chip.pulse(code,2,np.pi/2)
    seen=np.zeros_like(mid)
    seen[chip.blank]=mid[chip.blank]
    kraus = [chip.pulse(x,2,np.pi/2) for x in (seen,mid-seen)]
    f_return=sum(abs(np.vdot(target,x)/4)**2 for x in kraus)
    assert np.isclose(f_return,5/8)
    np.testing.assert_allclose(sum(abs(x)**2 for x in kraus),abs(cz)**2,atol=1e-12)
    moved = chip.cx(chip.cx(chip.cx(code,0,1),1,0),0,1)
    np.testing.assert_allclose(moved,code[:,[0,2,1,3]],atol=1e-12)
    lam=np.array(cfg["steering_eigenvalues"])
    d=len(lam)
    m=d+1
    analyzer=np.exp(2j*np.pi*np.outer(np.arange(m),np.arange(d))/m)/np.sqrt(m)
    conditional=[]
    for row in analyzer:
        vector=np.sqrt(lam)*row
        conditional.append(np.outer(vector,vector.conj()))
    np.testing.assert_allclose(sum(conditional),np.diag(lam),atol=1e-12)
    np.testing.assert_allclose([h.trace() for h in conditional], np.full(m,1/m),atol=1e-12)
    return {"round":2516, "full_six_cell_dimension":n,
            "coupled_background_pairs":[len(a) for a,b in chip.edges],
            "common_moments_of_code_and_blank":chip.moments[chip.blank].tolist(),
            "logical_00_phase_after_source_return":round(cz[chip.code[0],0].real),
            "code_return_probability_after_unread_midflag":1,
            "normalized_choi_fidelity_after_unread_midflag":round(f_return,12),
            "ideal_bitwise_swap_verified_for_all_input_columns":True,
            "example_d3_steering_outcome_rates":[round(x.trace().real,8) for x in conditional],
            "example_d3_data_aux_physical_cells":12}


if __name__=="__main__":
    args=argparse.ArgumentParser()
    args.add_argument("--check",action="store_true")
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf-8-sig"))
    blob=(json.dumps(run(cfg),sort_keys=True,indent=2)+"\n").encode()
    output=HERE/"results.json"
    if args.parse_args().check:
        if json.loads(output.read_bytes())!=json.loads(blob):
            raise SystemExit("2516 result mismatch")
    else:
        output.write_bytes(blob)
    print("2516 main",hashlib.sha256(blob).hexdigest()[:12])
