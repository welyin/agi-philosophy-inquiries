"""Compile two addressed physical implementations; compare the complex isometries."""
import argparse
import hashlib
import json
import math
import runpy
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
I = np.eye(2)
X = np.array([[0,1],[1,0]])
Y = np.array([[0,-1j],[1j,0]])
Z = np.diag([1,-1])
H = np.array([[1,1],[1,-1]]) / math.sqrt(2)
SIGNS = np.array([[1,1],[1j,-1j]])/math.sqrt(2)


def kron(*parts):
    out = np.array([1])
    for part in parts:
        out = np.kron(out, part)
    return out


def same(a,b):
    np.testing.assert_allclose(a,b,atol=3e-13,rtol=0)


def controlled_x(control, target):
    gate = np.zeros((8,8))
    for i in range(8):
        row = i ^ (1 << (2-target)) if (i >> (2-control)) & 1 else i
        gate[row,i] = 1
    return gate


def neutral_program():
    # Actual neutral computational basis. Axes S, M, Q.
    m_to_s, q_to_s = controlled_x(1,0), controlled_x(2,0)
    v = kron(I,X@H,I) @ controlled_x(1,2)
    same(v @ kron(I,Y,Y) @ v.T, kron(I,Z,Z))
    same(v @ kron(I,I,Z) @ v.T, kron(I,X,Z))
    parity_to_s = m_to_s @ q_to_s
    cz_sq = kron(I,I,H) @ controlled_x(0,2) @ kron(I,I,H)
    shifted_flip = controlled_x(0,1) @ cz_sq
    gate = v.T @ parity_to_s @ shifted_flip @ parity_to_s @ v
    same(gate.T @ gate,np.eye(8))
    same(gate @ kron(I,Z,Z), kron(I,Z,Z) @ gate)
    return gate.reshape((2,)*6)


def physical_birth_return(cfg):
    prior = runpy.run_path(str(HERE/cfg["birth_crosscheck"]))
    seed = json.loads((HERE/cfg["birth_inputs"]).read_bytes())["seed"]
    pair_in_signs = prior["birth_in_sign_basis"](seed)
    j = (kron(SIGNS,SIGNS) @ pair_in_signs @ SIGNS.conj().T)
    birth = j.reshape(2,2,2)
    merge = j.conj().T.reshape(2,2,2)
    gate = neutral_program()
    for a,g,l in np.ndindex(2,2,2):
        d_pair = (j @ SIGNS[:,g]).reshape(2,2)
        r_pair = (j @ SIGNS[:,g^l]).reshape(2,2)
        state = np.einsum('s,ij,kl->sijkl', I[:,a], d_pair, r_pair)
        neutral_q = np.einsum('qkl,sijkl->sijq',merge,state)
        with_copy = np.einsum('jmt,sitq->sijmq',birth,neutral_q)
        acted = np.einsum('smqabc,aijbc->sijmq',gate,with_copy)
        uncopy = np.einsum('tjm,sijmq->sitq',merge,acted)
        output = np.einsum('klq,sitq->sitkl',birth,uncopy)
        expect = np.einsum('s,ij,kl->sijkl',I[:,l],d_pair,
                           (j @ SIGNS[:,g^a]).reshape(2,2))
        same(output,expect)
    e_n,e_c = (cfg["physics"][k] for k in ("energy_N","energy_C"))
    counts = [(4,0),(2,1),(2,2),(2,1),(4,0)]
    bank = [4*e_c - nc*e_c - nn*e_n for nc,nn in counts]
    assert bank == [0,3,2,3,0]
    return {"verified_columns_including_nonblank_relation":8,
            "work_inventory":bank,"live_N_plus_C_excluding_S":[c+n for c,n in counts],
            "matter_transitions":4,"neutral_gates":{"CNOT":8,"H":4,"X":2}}


def direct_sorter(cfg):
    previous = runpy.run_path(str(HERE/cfg["sort_crosscheck"]))
    old = json.loads((HERE/cfg["sort_inputs"]).read_bytes())
    fixed = previous["actual_sort"](old["seed"])
    same(fixed[[2,3],:],np.diag([1,-1]))
    # Physical signed sorting example in 1918; its two components are reused
    # here only for the condition that pulses are individually accessible.
    rows = []
    for phase in cfg["tested_exchange_phase_over_pi"]:
        zeta = math.pi*phase
        bare, assisted = np.zeros((8,8),complex), np.zeros((8,8),complex)
        for a,g,r in np.ndindex(2,2,2):
            incoming = 4*a+2*g+r
            current = a^g^r
            rout = r^current
            out = 4*(current^g^rout)+2*g+rout
            assert out == 4*(g^r)+2*g+(g^a)
            bare[out,incoming] = np.exp(1j*zeta*current)
            # Acting on the separately born exchange-even spectator with
            # the SAME controlled inverse pulse removes its exchange scalar.
            restored = np.exp(-1j*zeta*current)*(X if current else I)@H[:,0]
            same(bare[out,incoming]*restored,H[:,0])
            assisted[out,incoming] = bare[out,incoming]*np.vdot(H[:,0],restored)
        same(bare.conj().T @ bare,np.eye(8))
        same(assisted, np.abs(bare))
        bright = []
        for phi0 in cfg["test_input_phase_over_pi"]:
            phi = math.pi*phi0
            eigen = (I+X)/2
            probe = (I[:,0]+np.exp(1j*phi)*I[:,1])/math.sqrt(2)
            born = np.zeros((4,2))
            born[1,0] = born[2,1] = 1
            isometry = bare @ kron(probe[:,None],born)
            # Inverse-born R' is read in its unbiased neutral sign basis
            # by an original independent reader. The other pair is untouched.
            effect = isometry.conj().T @ kron(I,I,eigen) @ isometry
            value = (1+math.cos(phi-zeta))/2
            same(effect,value*I)
            bright.append(round(value,9))
        rows.append({"scalar_phase_over_pi":phase,"bright_probabilities":bright})
    return {"pulse_count_without_spectator":5,"ordinary_inverse_echo":1,
            "exchange_phase_test":rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    check = parser.parse_args().check
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    sys.dont_write_bytecode = True
    result = {"physical_birth_return":physical_birth_return(cfg),
              "open_sorter":direct_sorter(cfg)}
    wire = json.dumps(result,indent=2)+"\n"
    path = HERE/"results.json"
    if check:
        if path.read_text(encoding="utf-8") != wire:
            raise SystemExit("1955 stored results differ")
    else:
        with path.open("w",encoding="utf-8",newline="\n") as fp:
            fp.write(wire)
    print("1955 OK",hashlib.sha256(wire.encode()).hexdigest()[:12])


if __name__ == "__main__":
    main()
