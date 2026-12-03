"""Deadline, causal input cut, and two actual root preparations for one junction."""
import argparse
from fractions import Fraction
import hashlib
from itertools import product
import json
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_bytes())


def equal(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=3e-12)


def ratio(value):
    f = Fraction(float(np.real(value))).limit_denominator(10**6)
    equal(float(f), value)
    return str(f)


def page_joint(source, ports, fixed_root=False):
    """Trace all unused legitimate sign words, retaining the original tree phases."""
    y_basis = np.linalg.eigh(np.array([[0,-1j],[1j,0]]))[1]
    amplitudes = []
    for a, b in product(range(2), repeat=2):
        leaves = {}
        branch = 1.0 + 0j
        for label, sign in [("A",a),("B",b)]:
            leaf, _ = source["tree"](sign)
            prepared = source["prepared_leaf_pairs"](sign)[0]
            packet = source["block"](prepared, 1)
            equal(packet, np.eye(3)*packet[0,0])
            equal(np.linalg.norm(packet)**2, 3/8)
            branch *= packet[0,0] / abs(packet[0,0])
            branch *= int(sign==1) if fixed_root and label=="A" else y_basis[0,sign].conj()
            leaves.update({label+"."+address:(role,v) for address,role,v in leaf if role!=3})
        assert len(leaves)==20
        for p in ports:
            if p!="ready0":
                assert leaves[p][0]==0
        out_word = tuple(leaves[p][1] if p!="ready0" else 0 for p in ports)
        outside = tuple(leaves[p][1] for p in sorted(leaves) if p not in ports)
        idx = sum(x*2**i for i,x in enumerate(reversed(out_word)))
        amplitudes.append((idx,outside,branch))
    density = np.zeros((2**len(ports),)*2,complex)
    for i, outside, v in amplitudes:
        for j, other, w in amplitudes:
            if outside==other:
                density[i,j] += v*w.conjugate()
    equal(density.trace(),1)
    return density


def input_cut(donor, latch):
    """Reverse the scheduled carrier graph, starting at all visible joint outputs."""
    clock = CFG["clock"]
    schedule = [(clock["first_arrival"],CFG["first_input"],"x")]
    if donor:
        schedule.append((clock["second_arrival"],donor,"y"))
    parents = {"sign":["junction"],"cells":["junction"],"packets":["junction"],
               "return":["packets","isolated_partners"],"junction":["x","y","packets_in","paid_cells"]}
    for socket in ("x","y"):
        arrivals = [(time,p) for time,p,dest in schedule if dest==socket and time<=latch]
        parents[socket] = [max(arrivals)[1] if arrivals else "ready0"]
    pending = ["return","sign","cells"]
    visited = set()
    while pending:
        key = pending.pop()
        if key not in visited:
            visited.add(key)
            pending.extend(parents.get(key,[]))
    return sorted(k for k in visited if k.startswith(("A.","B.")))


def evaluate():
    source = runpy.run_path(str(HERE / CFG["original_tree"]))
    previous = runpy.run_path(str(HERE / CFG["predecessor"]))
    old_result = json.loads((HERE / CFG["reuse_results"]).read_bytes())
    previous["verify_cells"]()
    q, original_challenge, _, _ = previous["sources"]()
    equal(original_challenge, np.eye(9)*original_challenge[0,0])
    assert ratio(q**4)==old_result["preparation_and_double_reader_prefactor"]
    p = previous["P"]
    addr_swap = np.eye(3)[:,CFG["address_swap"]]
    turn = np.kron(addr_swap,addr_swap)
    rows = {}
    densities = {}
    for label,y,fixed in [("short","ready0",False),("long_same",CFG["equal_slot"],False),
                          ("long_opposite",CFG["opposite_slot"],False),
                          ("long_independent",CFG["independent_slot"],False),
                          ("long_opposite_prepared_plus",CFG["opposite_slot"],True)]:
        ports = [CFG["first_input"],y]
        rho = page_joint(source, ports, fixed)
        densities[label] = rho
        raw = {}
        effects = {}
        for s, proj in p.items():
            chord = 0.
            eff = np.zeros_like(proj)
            for idx, word in enumerate(product(range(2),repeat=2)):
                k = turn @ proj if list(word)==CFG["bad_word"] else proj
                weight = rho[idx,idx].real
                eff += weight*k.conj().T@k
                chord += weight*abs(np.vdot(original_challenge,k@original_challenge))**2
            equal(eff,proj)
            effects[s] = ratio(np.trace(eff)/9)
            norm = q**4*(np.trace(proj).real/9)**2
            raw[s] = [ratio(chord/norm),ratio(chord)]
        rows[label] = {"visible_memory_eigenvalues":[ratio(w) for w in np.linalg.eigvalsh(rho)],
                       "bad_01_weight":ratio(rho[1,1]),"sign_and_correct_meter":effects,
                       "conditional_partner_projection_and_raw_per_two_roots":raw}
    equal((densities["long_same"]+densities["long_opposite"])/2,np.eye(4)/4)
    equal(densities["long_independent"],np.eye(4)/4)
    equal(page_joint(source,[CFG["first_input"]]),np.eye(2)/2)
    equal((densities["short"]+densities["long_same"])/2,np.diag([.5,0,.25,.25]))
    assert [r["bad_01_weight"] for r in rows.values()]==["0","0","1/2","1/4","1"]
    assert [r["conditional_partner_projection_and_raw_per_two_roots"]["plus"][0]
            for r in rows.values()]==["1","1","5/9","7/9","1/9"]
    early,late = CFG["clock"]["short_latch"], CFG["clock"]["long_latch"]
    early_cuts = [input_cut(CFG[d],early) for d in ("equal_slot","opposite_slot","independent_slot")]
    assert all(c==[CFG["first_input"]] for c in early_cuts)
    long_cuts = {d:input_cut(CFG[d],late) for d in ("equal_slot","opposite_slot","independent_slot")}
    assert all(set(c)=={CFG["first_input"],CFG[d]} for d,c in long_cuts.items())
    return {"qualified_early_tree_pages":early_cuts[0],"qualified_late_tree_pages":long_cuts,
            "other_spectator_leaves_excluded_short":19,"ready_root_pair_eligibility":ratio(q**2),
            "two_roots_and_real_readers_prefactor":ratio(q**4),"tests":rows,
            "pooled_same_and_opposite_lambda_min":"1/4",
            "pooled_short_and_same_rank":int(np.linalg.matrix_rank((densities["short"]+densities["long_same"])/2))}


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    data=(json.dumps(evaluate(),indent=2)+"\n").encode()
    path=HERE/"results.json"
    if args.check:
        if data!=path.read_bytes():
            raise SystemExit("2019 scheduled material cone or return data changed")
    else:
        path.write_bytes(data)
    print("2019",hashlib.sha256(data).hexdigest()[:12])
