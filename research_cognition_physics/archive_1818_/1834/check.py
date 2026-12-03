"""Resolve the two-port records into the old locked field and a finite energy bank."""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/"inputs.json").read_bytes())


def close(a,b):
    np.testing.assert_allclose(a,b,atol=4e-12,rtol=0)


def sine(length):
    return np.sqrt(2/(length+1))*np.sin(np.pi*np.arange(1,length+1)/(length+1))


def shell():
    start = CFG["first_flux"]
    count = CFG["prepared_levels"]+CFG["largest_winding"]
    ns = np.arange(start,start+count)
    old = runpy.run_path(str(HERE/CFG["old_field"]))
    ring = old["FluxLoop"](int(max(abs(ns)))+1)
    ids = [ring.indices[int(n),int(-n)%3] for n in ns]
    # A site in this basis includes the physical bank level B-E(n).
    energy = np.diag(ring.energy[np.ix_(ids,ids)]).real
    bank = CFG["total_energy"]-energy
    if np.min(bank)<0 or len(set(bank))!=count:
        raise ValueError("Registered bank cannot cover the declared nonnegative sector")
    shift = ring.locked[np.ix_(ids,ids)]
    # Two times of one registered local transport. Its reverse is available on
    # the image, and unused boundary states are fixed. No cyclic wraparound.
    exchange = np.eye(2*count)
    for j,i in zip(*shift.nonzero()):
        exchange[[i,count+j]] = exchange[[count+j,i]]
    close(exchange.T@exchange,np.eye(2*count))
    close(exchange[count:,:count],shift)
    total = np.diag(np.tile(energy+bank,2))
    close(exchange.T@total@exchange,total)
    return ns,energy,bank,exchange[count:,:count]


def pad(vector, size):
    return np.pad(vector,(0,size-len(vector)))


def rounded(value):
    return round(float(value),10)


def readout(weights, k, n, energy, bank, shift, source, receiver):
    wire = np.linalg.matrix_power(shift,k)
    c = float(Fraction(CFG["relative_half_trace"]))
    unitary = np.linalg.matrix_power(receiver["su"](c,receiver["Z"]),k)
    ck = np.trace(unitary).real/2
    arm0 = source[0]
    arm1 = unitary@source[1]
    bell = np.zeros((2,4,4),dtype=complex)
    overlap = 0.
    work = 0.
    inverse_work = 0.
    for prob,psi in weights:
        moved = wire@psi
        close(np.linalg.norm(moved),1)
        current = abs(moved)**2-abs(psi)**2
        close(n@current,k)
        close((bank+energy)@current,0.)
        close(wire.conj().T@moved,psi)
        work += prob*float(energy@current)
        inverse_work += prob*float(bank@current)
        overlap += prob*float(np.vdot(psi,moved).real)
        for b,sign in enumerate((1,-1)):
            # Tracing the actual final environment requires each joint
            # field-bank coordinate once, including the extra outgoing sites.
            for x,y in zip(psi,moved):
                mat = (x*arm0+sign*y*arm1)/np.sqrt(2)
                vec = mat.reshape(-1)/np.sqrt(2)
                bell[b] += prob*np.outer(vec,vec.conj())
    cuts = np.trace(bell,axis1=1,axis2=2).real
    fidelity = float(sum(np.linalg.eigvalsh(ch)[-1] for ch in bell))
    close(cuts,[(1+ck*overlap)/2,(1-ck*overlap)/2])
    close(fidelity,(1+max(abs(ck),abs(overlap)))/2)
    close(work,-inverse_work)
    return {"overlap":rounded(overlap),"counts":[rounded(v) for v in cuts],
            "best_bell_fidelity":rounded(fidelity),"field_energy_change_on_winding_arm":rounded(work),
            "bank_energy_change_on_winding_arm":rounded(inverse_work)}


def run():
    n,energy,bank,shift = shell()
    receiver = runpy.run_path(str(HERE/CFG["source_and_receiver"]))
    source = receiver["native_source"]()
    size = CFG["prepared_levels"]
    uniform = np.ones(size)/np.sqrt(size)
    best = sine(size)
    equiprob = [(1/size, np.eye(len(n))[:,j]) for j in range(size)]
    menus = {"uniform_coherent":[(1.,pad(uniform,len(n)))],
             "same_joint_energy_diagonal":equiprob,
             "one_winding_optimum":[(1.,pad(best,len(n)))]}
    result = {}
    for name,menu in menus.items():
        result[name] = [readout(menu,k,n,energy,bank,shift,source,receiver)
                        for k in range(1,CFG["largest_winding"]+1)]
    close(result["uniform_coherent"][0]["counts"],[.74,.26])
    close(result["uniform_coherent"][0]["best_bell_fidelity"],.9)
    assert abs(result["one_winding_optimum"][1]["overlap"]-7/12)<1e-9
    # The stored numbers were rounded for readability.
    one = result["one_winding_optimum"][0]["overlap"]
    assert abs(one-np.cos(np.pi/6))<1e-9
    for k in range(CFG["largest_winding"]):
        for side in ("field","bank"):
            key = side+"_energy_change_on_winding_arm"
            close(result["uniform_coherent"][k][key],result["same_joint_energy_diagonal"][k][key])
    grids = 0
    for length in range(1,24):
        for winding in range(1,length+2):
            compressed = np.diag(np.ones(max(0,length-winding)), -winding) if winding<length else np.zeros((length,length))
            bound = np.cos(np.pi/(int(np.ceil(length/winding))+1))
            close(np.linalg.eigvalsh((compressed+compressed.T)/2)[-1],bound)
            grids += 1
    floor = float(Fraction(CFG["bell_error_tolerance"]))
    min_sites = next(j for j in range(1,100) if (1+np.cos(np.pi/(j+1)))/2>=1-floor)
    return {"number_of_prepared_fluxes":size,"field_energies":energy.astype(int).tolist(),
            "bank_energies":bank.astype(int).tolist(),"spectral_checks":grids,"fixtures":result,
            "minimum_prepared_consecutive_fluxes_for_one_percent_at_c0p6":min_sites}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    result = run()
    file = HERE/"results.json"
    if args.check:
        if result != json.loads(file.read_bytes()):
            raise ValueError("Stored result differs")
        print("1834 PASS",hashlib.sha256(file.read_bytes()).hexdigest()[:12])
    else:
        file.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
