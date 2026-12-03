"""Use the old coherent birth controls and measure both conserved-number exits."""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import runpy
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
INPUT = json.loads((HERE / "inputs.json").read_bytes())
I = np.eye(2)
X = I[::-1]
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1., -1.])
H = np.array([[1., 1.], [1., -1.]]) / np.sqrt(2)


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=4e-12, rtol=0)


def native_source():
    legacy = runpy.run_path(str(HERE / INPUT["old_coherent_source"]))
    read_path = (HERE / INPUT["old_readout"]).resolve()
    sys.path.insert(0, str(read_path.parent))
    try:
        copy = runpy.run_path(str(read_path))["CNOT"]
        ports = runpy.run_path(str(read_path.with_name("quantum_recursive_ports.py")))
    finally:
        sys.path.pop(0)
    gate = legacy["gate_matrix"]
    control = legacy["controlled"]
    dims = [2] * 4
    pulse = (np.eye(4) - 1j * np.kron(Y, X)) / np.sqrt(2)
    close(pulse @ np.kron(I, I[:, :1]), ports["ENCODE"])
    operation = np.kron(I, np.eye(8)[:, :1])
    for matrix, axes in [(pulse,[0,1]), (copy,[1,2]), (copy,[2,3]),
                         (control(pulse @ pulse),[2,0,1]), (Z,[2]), (copy,[2,3])]:
        operation = gate(matrix, axes, dims) @ operation
    # Old parent and child, path flag and uncomputed second reader.
    mapped = operation.reshape(2,2,2,2,2)[:,0,:,0,:]
    close(np.linalg.norm(mapped), np.sqrt(2))
    close(mapped[:,0], I/np.sqrt(2))
    close(mapped[:,1], I/np.sqrt(2))
    return mapped.transpose(1,0,2)


def su(cosine, axis):
    return cosine*I - 1j*np.sqrt(max(0., 1-cosine**2))*axis


def channel(arms, overlap, source):
    # Each column is the initial unknown; outputs are path, internal level, marker.
    marks = np.array([[1.,0.], [overlap,np.sqrt(max(0.,1-overlap**2))]])
    arrived = np.stack([np.einsum("ij,m->imj", u@s, m)
                        for u,s,m in zip(arms, source, marks)])
    full = np.einsum("ba,aimj->bimj", H, arrived)
    close(full.reshape(-1,2).conj().T @ full.reshape(-1,2), I)
    return [[full[b,:,m,:] for m in range(2)] for b in range(2)]


def receipt(c, r, source, arms, check_phase=True):
    instruments = channel(arms, r, source)
    result = []
    best = 0.
    for b, matrices in enumerate(instruments):
        effect = sum(k.conj().T @ k for k in matrices)
        sign = (-1)**b
        probability = (1+sign*r*c)/2
        close(effect, probability*I)
        choi = sum(np.outer(k.flatten(), k.flatten().conj())/2 for k in matrices)
        bound = float(np.linalg.eigvalsh(choi)[-1])
        # Candidate polar frames for the two unmarred outputs, skipping nulls.
        frames = [arms[0]+a*arms[1] for a in (1,-1)]
        frames = [m/np.sqrt(np.trace(m.conj().T@m).real/2)
                  for m in frames if np.linalg.norm(m)>1e-10]
        attained = max(sum(abs(np.trace(f.conj().T @ k)/2)**2 for k in matrices)
                       for f in frames)
        close(attained, bound)
        best += attained
        result.append(round(probability,10))
    close(best,(1+max(abs(c),r))/2)
    if check_phase:
        # A relative central sign is invisible to each one-arm channel and
        # reverses the two number-count readouts of the joint apparatus.
        reversed_ports = receipt(-c,r,source,[arms[0],-arms[1]],False)
        close(result,reversed_ports["port_probabilities"][::-1])
    return {"port_probabilities":result, "best_bell_fidelity":round(best,10)}


def run():
    source = native_source()
    axis = sum(float(Fraction(v))*g for v,g in zip(INPUT["relative_axis_xz"],[X,Z]))
    a = su(float(Fraction(INPUT["arm_a_rotation_cos"])),X)
    time = sum(INPUT["scheduled_edge_times"])
    fixtures = {}
    for item in INPUT["fixtures"]:
        c,r = (float(Fraction(item[k])) for k in ("relative_trace_half","marker_overlap"))
        fixtures[item["name"]] = receipt(c,r,source,[a,a@su(c,axis)])
    close(fixtures["partial_route_record"]["port_probabilities"],
          fixtures["coherent_comparator"]["port_probabilities"])
    for c in np.linspace(-1,1,13):
        for r in np.linspace(0,1,11):
            receipt(c,r,source,[a,a@su(c,axis)])
    # Basis changes common to the endpoints preserve effects and optimum fidelity
    # after adjusting the fidelity target/decoder frame.
    q,p = su(.3,Y),su(.7,Z)
    c,r = .6,.8
    close(receipt(c,r,source,[q@a@p,q@a@su(c,axis)@p])["best_bell_fidelity"],.9)
    # Number conservation also holds off the occupied sector. The vacuum and
    # one-particle blocks are explicitly orthogonal for every path/level rotation.
    one = np.kron(H,I) @ np.block([[a,0*I],[0*I,a@su(c,axis)]])
    extended = np.eye(5,dtype=complex)
    extended[1:,1:] = one
    charge = np.diag([0.,1.,1.,1.,1.])
    close(extended.conj().T @ charge @ extended,charge)
    return {"source_columns":2, "source_rail_weights":[.5,.5],
            "common_arrival_ticks":time, "unit_charge_at_detector":1,
            "contrast_grid":143, "fixtures":fixtures}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    results = run()
    saved = HERE/"results.json"
    if args.check:
        if results != json.loads(saved.read_bytes()):
            raise ValueError("Stored result differs")
        print("1833 PASS",hashlib.sha256(saved.read_bytes()).hexdigest()[:12])
    else:
        saved.write_text(json.dumps(results,indent=2)+"\n",encoding="utf8")
