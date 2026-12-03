"""What can opposite paid unit windings identify about the energy on the measured ring?"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def compute():
    n = np.arange(-4,5)
    N = np.diag(n)
    shift = np.diag(np.ones(len(n)-1),-1)
    interior = np.eye(len(n))[:,1:-1]
    hopping = shift+shift.T
    kinetic = 3*N@N
    magnetic = 0.6*0.8*0.75/(4*5-0.8**2)
    # A visible flux energy plus a candidate translation-invariant term in the bulk.
    h = kinetic + magnetic*hopping
    def paid_changes(H):
        return [interior.T@(u.T@H@u-H)@interior for u in (shift,shift.T)]
    bare = paid_changes(kinetic)
    full = paid_changes(h)
    assert all(np.allclose(x,y) for x,y in zip(bare,full))
    assert np.allclose((full[0]+full[1])/2,3*np.eye(7))
    assert np.allclose((full[0]-full[1])/2,6*np.diag(n[1:-1]))
    # Each bank has 16 units, covers every integer n on the physical window.
    bank = np.diag(3*(16-n*n))
    assert all(np.allclose(x,-y) for x,y in zip(bare,paid_changes(bank)))
    # Hermitian flux-dependent contact: same symmetric cost, different signed cost.
    alternative = h + (N@hopping+hopping@N)/8
    alt = paid_changes(alternative)
    assert np.allclose(alt[0]+alt[1],full[0]+full[1])
    assert np.allclose(np.diag(alt[0]),np.diag(full[0]))
    state = np.zeros(7)
    state[3:5] = 1/np.sqrt(2)
    extra = state @ (alt[0]-full[0]) @ state
    assert np.isclose(extra,.25)
    # A shared edge can be isolated by polarizing the symmetric work of two cycles.
    weights = np.array([1.,2.,3.,4.,5.])
    z1 = np.array([1,1,1,0,0])
    z2 = np.array([0,0,-1,1,1])
    energy = lambda z: float(np.sum(weights*z*z))
    mixed = (energy(z1+z2)-energy(z1)-energy(z2))/2
    assert mixed == -weights[2]
    slots = np.flatnonzero(n[1:-1] >= 0)
    prices = [np.diag(block)[slots].astype(int).tolist() for block in bare]
    return {"paired_fluxes_n":n[1:-1][slots].tolist(),"electric_work_plus":prices[0],
            "electric_work_minus":prices[1],"symmetric_work":float((bare[0]+bare[1])[0,0]/2),
            "total_field_and_three_banks_change":0, "bulk_uniform_magnetic_example":round(magnetic,10),
            "added_contact_signed_work_in_adjacent_coherent_preparation":round(float(extra),9),
            "two_cycles_costs_and_cross":[energy(z1),energy(z2),energy(z1+z2),mixed]}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    wire=json.dumps(compute(),indent=2)+"\n"
    path=Path(__file__).with_name("independent_results.json")
    if parser.parse_args().check:
        assert json.loads(path.read_text(encoding="utf8"))==json.loads(wire)
    else:
        path.write_text(wire,encoding="utf8")
    print("1921 independent",hashlib.sha256(wire.encode()).hexdigest()[:12])
