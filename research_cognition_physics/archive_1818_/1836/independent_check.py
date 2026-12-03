"""Use the old work store as a passive record, then as retained control."""

import argparse
import hashlib
import json
import math
import runpy
from collections import defaultdict
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
ARCH = ROOT/"archive_1353_1363"/"1357"
H = np.diag([0,1,1])
SIGMA = np.diag([1/4]*2+[1/10]*5)


def close(x,y):
    np.testing.assert_allclose(x,y,rtol=0,atol=3e-12)


def rounded(x):
    return round(float(x),10)


def field_records(frozen):
    old = json.loads((ARCH/"battery_results.json").read_bytes())
    states = {}
    for f in (False,True):
        entry = old[f"pulse_{f}_store_clock_frozen_{frozen}"][1]
        for port, data in enumerate(entry["joint_field_store_densities"]):
            joint = np.array(data["real"])+1j*np.array(data["imag"])
            # In each fine block use the SAME archived store.
            for b in (1,2):
                mask = np.array([2,1,1])==b
                states[(int(f),port,b)] = joint*np.outer(mask,mask)/2
    close(sum(np.trace(x) for x in states.values()),1)
    return states


def read_groups(states, access):
    out = defaultdict(lambda:np.zeros((3,3),complex))
    for key,rho in states.items():
        out[tuple(key[i] for i in access)] += rho
    return out


def conditional_ergotropy(groups):
    # h has one ground and two excited levels; return subnormalized answer.
    value = 0.
    for rho in groups.values():
        value += np.trace(H@rho).real-np.trace(rho).real+np.linalg.eigvalsh(rho)[-1]
    return value


def real_contact():
    field = runpy.run_path(str(ARCH/"check.py"))
    spin = runpy.run_path(str(ROOT/"archive_1234_1280"/"1237"/"check.py"))
    pairs = runpy.run_path(str(HERE.parent/"1823"/"check.py"))["embed_pairs"](spin)
    generator = np.zeros((21,21),complex)
    generator[2:7,7:9] = pairs[(4,5)]
    generator[2:7,14:16] = pairs[(0,1)]
    generator += generator.conj().T
    unitary = field["unitary"](generator,math.pi/(2*math.sqrt(2)))
    p6 = np.kron(np.eye(3),np.diag([0,0,1,1,1,1,1]))
    energies = np.kron(H,np.eye(7))+p6
    close(unitary@energies,energies@unitary)
    return unitary,p6


def records_after_contact(states, frozen, unitary, p6):
    grouped = read_groups(states,[2])
    h = math.sin(math.pi/(2*math.sqrt(2)))**2
    r = 1+2*h
    deltas = {2:-r/10, 1:r/8 if frozen else (1+h)/4}
    total = np.zeros((21,21),complex)
    ledger = {}
    for (b,),rho in grouped.items():
        old = np.kron(rho,SIGMA)
        new = unitary@old@unitary.conj().T
        total += new
        weight = np.trace(rho).real
        old_p = np.trace(p6@old).real/weight
        observed = np.trace(p6@new).real/weight
        close(old_p,.5)
        close(observed-old_p,deltas[b])
        ledger[str(b)] = rounded(observed)
    if frozen:
        close(total,np.kron(np.diag([5,2,2])/9,SIGMA))
    p = np.trace(total@p6).real
    close(p,.5 if frozen else .5+1/18)
    return {"six_given_old_store":ledger,"six_all":rounded(p),
            "tv_from_initial_bank_and_sector":rounded(
                sum(abs(deltas[b])*grouped[(b,)].trace().real for b in (1,2)))}


def loaded_gate(exc):
    # Pairs give a real energy-conserving completion also on the unused levels.
    u = np.eye(9)
    for w in (0,1):
        i,j = 3*exc+w, w+1
        u[[i,j]] = u[[j,i]]
    ham = np.kron(H,np.eye(3))+np.kron(np.eye(3),np.diag([0,1,2]))
    close(u@ham,ham@u)
    return u


def work_meter(states):
    rho_f = np.zeros((3,3),complex)
    rho_w = np.zeros((3,3),complex)
    bank = 0.
    for (f,o,b),rho in states.items():
        gate = np.eye(9) if b==2 else loaded_gate(1+o)
        actual = gate@np.kron(rho,np.diag([0,1,0]))@gate.conj().T
        actual = actual.reshape(3,3,3,3)
        rho_w += np.trace(actual,axis1=0,axis2=2)
        rho_f += np.trace(actual,axis1=1,axis2=3)
        bank += b*np.trace(rho).real
    close(rho_f,np.diag([1,0,0]))
    close(rho_w,np.diag([0,5/9,4/9]))
    close(bank,14/9)
    return {"work_meter_population_after": [0,"5/9","4/9"],
            "remaining_field_energy":"0","old_store_unchanged_mean":"14/9",
            "work_meter_entropy_nats":rounded(-sum(p*math.log(p) for p in (5/9,4/9)))}


def run():
    frozen = field_records(True)
    live = field_records(False)
    access = {"none":[], "fair_pulse_flag":[0], "old_port":[1], "old_store":[2],
              "flag_and_port":[0,1], "old_store_and_port":[1,2]}
    work = {k:conditional_ergotropy(read_groups(frozen,keys)) for k,keys in access.items()}
    close(list(work.values()),[0,1/6,2/9,2/9,7/18,4/9])
    work["none"] = 0.
    unitary, p6 = real_contact()
    return {"frozen_source_conditional_mean_work_in_kappa":{k:rounded(v) for k,v in work.items()},
            "frozen_source_unconditioned_contact":records_after_contact(frozen,True,unitary,p6),
            "running_source_unconditioned_contact":records_after_contact(live,False,unitary,p6),
            "finite_meter":work_meter(frozen)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    out=HERE/"independent_results.json"
    data=run()
    if args.check:
        if json.loads(out.read_bytes())!=data:
            raise SystemExit("Archive-resolved thermal ledger differs.")
    else:
        out.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
    print("1836 independent",hashlib.sha256(out.read_bytes()).hexdigest()[:12])
