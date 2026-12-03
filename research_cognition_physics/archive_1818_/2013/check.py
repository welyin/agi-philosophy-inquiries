"""A sequential same-link implementation of the two-copy collective colour channel."""
import argparse
from fractions import Fraction as F
import hashlib
from itertools import product
import json
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent


def close(x, y):
    np.testing.assert_allclose(x, y, atol=3e-13, rtol=0)


def basis_matrix(symmetric):
    vectors = []
    units = np.eye(9).reshape(3,3,9)
    for i in range(3):
        if symmetric:
            vectors.append(units[i,i])
        for j in range(i+1,3):
            vectors.append((units[i,j]+(1 if symmetric else -1)*units[j,i])/np.sqrt(2))
    return np.column_stack(vectors)


def colour_checks(old):
    screened, antisym = old["actual_samples"]()
    blocks = [basis_matrix(True), basis_matrix(False)]
    projectors = [block @ block.T for block in blocks]
    close(projectors[1], antisym)
    one = np.kron(np.eye(3), np.eye(3).reshape(9,1)/np.sqrt(3)).reshape(3,3,3,3)
    pieces = []
    for frame in blocks:
        d = frame.shape[1]
        coeff = frame.reshape(3,3,d)
        # old edge i,jbar + new packet k -> enlarged edge a,bbar + new high address l
        partial = np.einsum("ika,jlb->ablijk",coeff,coeff)*np.sqrt(3/d)
        pieces.append(partial.reshape(d*d,3,3,3,3))
    step = np.concatenate(pieces)
    operator = step.reshape(45*3,27)
    close(operator.T @ operator,np.eye(27))
    # H1 is a bypass, never an input port for the second isometry.
    joint = np.einsum("elabk,abhm->ehlmk",step,one).reshape(45,9,9)
    close(joint.reshape(405,9).T @ joint.reshape(405,9),np.eye(9))
    for x, y in product(range(9),repeat=2):
        actual = joint[:,:,x].T @ joint[:,:,y]
        expected = sum(p[y,x]*p/round(np.trace(p)) for p in projectors)
        close(actual, expected)
    kraus_vectors = joint.reshape(45,81)
    choi_values = np.linalg.eigvalsh(kraus_vectors @ kraus_vectors.T/9)
    close(choi_values, sorted([1/54]*36+[1/27]*9))
    stored = joint @ screened
    high = np.einsum("eia,eja->ij",stored,stored.conj())
    close(high,projectors[0]/6)
    close(sum(v.T.conj() @ w for v,w in zip(joint,stored)),screened)
    # Check independent low and high rotations on the second transition, in the actual irreps.
    for generator in old["generators"]():
        summed = np.kron(generator,np.eye(3))+np.kron(np.eye(3),generator)
        right_old = -np.kron(np.eye(3),np.kron(generator.T,np.eye(3)))
        left_old = np.kron(generator,np.eye(9))+np.kron(np.eye(9),generator)
        for frame, component in zip(blocks,pieces):
            d = frame.shape[1]
            restricted = frame.T @ summed @ frame
            matrix = component.reshape(3*d*d,27)
            left_new = np.kron(restricted,np.eye(3*d))
            right_new = np.kron(np.eye(d),np.kron(-restricted.T,np.eye(3)))+np.kron(np.eye(d*d),generator)
            close(left_new @ matrix,matrix @ left_old)
            close(right_new @ matrix,matrix @ right_old)
    return {"first_active_dimension":9,"second_step_input_output_dimensions":[27,135],
            "combined_kraus_rank":len(choi_values),"normalized_choi_spectrum":{"1/54":36,"1/27":9},
            "one_edge_colour_dimensions_vacuum_once_twice":[1,9,45],
            "low_sym_high_antisym":0,"low_antisym_high_antisym":1}


def energy_windows(n, costs, M, electric):
    receipts = {}
    for j0 in range(M+1):
        e, j = n,j0
        accepted = True
        trace = [[e,j,costs[0]]]
        for a,b in zip(costs,costs[1:]):
            # The old U(1) source code gives the same elementary difference
            # on a larger checking ladder. Apply the *combined* energy test below.
            _, high, e_next, wide_j = electric("C",(1,-1,e,8),24,lambda _:True)
            assert high == 1 and e_next == e+2
            new_j = j-(8-wide_j)-(b-a)
            if not 0 <= new_j <= M or abs(e_next)>M+1 or not -M<=e+1<=M:
                accepted = False
                break
            assert 4*(j+a)+e**2 == 4*(new_j+b+1)+e_next**2
            e, j = e_next, new_j
            trace.append([e,j,b])
        if accepted:
            receipts[str(j0)] = trace
    return receipts


def calculate(cfg):
    old = runpy.run_path(str(HERE/cfg["one_use"]))
    one_result = json.loads((HERE/cfg["one_use_results"]).read_bytes())
    compare = one_result["dimension_and_transport"]["conditional_antisym_independent"]
    assert compare == round(1/3,12)
    result = colour_checks(old)
    electric = runpy.run_path(str(HERE/cfg["electrical_transfer"]))["next_state"]
    top = json.loads((HERE/cfg["thermal_ladder"]).read_bytes())["battery_top"]
    clock = json.loads((HERE/cfg["low_station_clock"]).read_bytes())
    expected = F(2,3)*F(3,8)**2
    assert expected == F(3,32)
    receipts = energy_windows(cfg["initial_flux"],cfg["colour_level_energies_in_ladder_cells"],top,electric)
    assert set(receipts)=={"3","4"} and not energy_windows(0,[0,0,0],top,electric)
    probabilities = {}
    for name,r in [("static_clock",3**(1-clock["static_clock_ratio"])),("rational",F(1,3))]:
        rate = sum(r**int(j) for j in receipts)/sum(r**j for j in range(top+1))
        probabilities[name] = {k:(str(x) if isinstance(x,F) else round(float(x),12))
                               for k,x in (("charged_double_arrival",rate),
                                           ("both_ready_roots_sym_and_both_arrive",expected*rate))}
    return {"colour":result,"battery_levels_and_edge_records":receipts,
            "n_zero_success_levels_even_for_zero_colour_gap":[],
            "prepared_source_probability":str(expected),"probabilities":probabilities}


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    blob=(json.dumps(calculate(json.loads((HERE/"inputs.json").read_bytes())),indent=2)+"\n").encode()
    path=HERE/"results.json"
    if args.check:
        if path.read_bytes()!=blob:
            raise SystemExit("Two-use colour and electric receipts changed")
    else:
        path.write_bytes(blob)
    print("2013",hashlib.sha256(blob).hexdigest()[:12])
