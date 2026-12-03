"""Paid birth, stationary response space and a separated-pair reversible-work test."""
import argparse
import hashlib
import importlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def load_encoder(config):
    seed_dir = HERE.parents[2] / "猜想" / "知行闭环的分化与物质生成猜想" / "闭环分化验证"
    sys.path.insert(0, str(seed_dir))
    try:
        encoder = importlib.import_module(Path(config["original_seed"]).stem).ENCODE
    finally:
        sys.path.pop(0)
    basis = np.array([[1, 1], [1j, -1j]]) / np.sqrt(2)
    for index in (0, 1):
        assert np.allclose(encoder @ basis[:, index],
                           np.kron(basis[:, index], basis[:, 1-index]))
    return encoder, basis


def paid_response(config, fluxes, encoder, basis):
    en, ec = config["energy_N"], config["energy_C"]
    unit, limit = config["rung_energy"], config["last_rung"]
    field = config.get("link_coefficient", 0)
    edge_states = sorted({e+j for e in fluxes for j in (-1, 0, 1)}) if field else [0]
    names = ["N0", "Nz", "C0", "Cz", "Nx", "Ny", "Cx", "Cy"]
    names += [f"w{n}" for n in range(1, limit+1)]
    names += [f"l{e}" for e in edge_states if e != 0]

    def unit_vector(name):
        row = np.zeros(len(names))
        if name not in ("w0", "l0"):
            row[names.index(name)] = 1.
        return row

    def role(name, sign):
        return unit_vector(name+"0") + sign*unit_vector(name+"z")

    # Compression of any additive child operator has zero logical off-diagonal.
    for pauli in (np.array([[0,1],[1,0]]), np.array([[0,-1j],[1j,0]]), np.diag([1,-1])):
        for op in (np.kron(pauli, np.eye(2)), np.kron(np.eye(2), pauli)):
            compressed = basis.conj().T @ encoder.conj().T @ op @ encoder @ basis
            assert abs(compressed[0,1]) < 1e-13
    rows = [unit_vector(name) for name in ("Nx", "Ny", "Cx", "Cy")]
    known = np.zeros(len(names))
    charge = unit_vector("Cz")
    hidden = unit_vector("C0")
    for name, energy in (("N0", en), ("C0", ec)):
        known += energy * unit_vector(name)
    for n in range(1, limit+1):
        known += unit*n*unit_vector(f"w{n}")
    for e in edge_states:
        known += field*e*e*unit_vector(f"l{e}")
        if abs(e) == 1:
            hidden -= 2*unit_vector(f"l{e}")
    blind_witness = []
    for n, e in itertools.product(range(limit+1), fluxes):
        for parent, left, right, cost in (("N","C","C",2*ec-en), ("C","C","N",en)):
            def output(s):
                end = e+s if field and parent=="N" else e
                amount = (cost + field*(end*end-e*e)) / unit
                assert float(amount).is_integer()
                return end, int(amount)
            # An arbitrary ancestor is admitted only when both branches can be paid.
            if n < max(output(s)[1] for s in (-1,1)):
                continue
            for s in (-1, 1):
                end, steps = output(s)
                row = (role(left,s)+role(right,-s)-role(parent,s)
                       + unit_vector(f"w{n-steps}")-unit_vector(f"w{n}")
                       + unit_vector(f"l{end}")-unit_vector(f"l{e}"))
                rows.append(row)
                if field and e==1 and s==-1 and parent=="N":
                    blind_witness.append(float(row @ hidden))
    matrix = np.array(rows)
    assert np.max(abs(matrix @ known)) == 0 and np.max(abs(matrix @ charge)) == 0
    rank = int(np.linalg.matrix_rank(matrix))
    assert len(names)-rank == (3 if field and fluxes==[0] else 2)
    if field and fluxes==[0]:
        assert np.max(abs(matrix @ hidden)) == 0
    if blind_witness:
        assert set(blind_witness)=={4.}
    return {"free_real_directions":len(names)-rank,"rank":rank,"variables":len(names),
            "rows":len(rows),"edge_states":edge_states,
            "extra_direction_defect_on_flux_1_to_0":4 if blind_witness else None}


def separated_pairs(config):
    xa, ob = config["source_positions"], config["probe_offsets"]
    r0, r1 = config["center_separations"]
    factor, budget = config["coupling_scale"], config["per_work_absolute_budget"]
    rows = []
    for g, k in config["gram_diagonal_candidates"]:
        def interaction(r, orient_a, orient_b):
            result = 0.
            for i, a in enumerate(xa):
                for j, off in enumerate(ob):
                    # All four actual C legs; their energies are two units each.
                    charge = (-1)**(i+j)*orient_a*orient_b
                    result -= factor*(4*g+k*charge)/abs(r+off-a)
            return result
        work, contrast = {}, 0.
        for p, q in itertools.product((-1,1), repeat=2):
            w = interaction(r1,p,q)-interaction(r0,p,q)
            work[f"{p},{q}"] = round(w,10)
            contrast += p*q*w
        assert abs(contrast+4*factor*k/15) < 1e-12
        rows.append({"rank":1+int(k!=0),"k":k,"signed_pair_interaction_work":work,
                     "signed_four_work_contrast":round(contrast,10)})
    assert abs(rows[0]["signed_four_work_contrast"]-rows[1]["signed_four_work_contrast"])>8*budget
    return {"pair_kernel_change":round(1/15,12),
            "four_work_max_error":4*budget,"models":rows}


def check_joint_output(encoder, basis, config, parent, e, n):
    """Keep the real material pair and its branch-dependent work and flux records."""
    en, ec, field = config["energy_N"], config["energy_C"], config["link_coefficient"]
    is_pair = parent == "N"
    parent_energy, two_body_energy = (en,2*ec) if is_pair else (ec,ec+en)
    unit = config["rung_energy"]
    channels = []
    for s in (1,-1):
        end = e+s if is_pair else e
        cost = int(round((two_body_energy-parent_energy+field*(end**2-e**2))/unit))
        channels.append((end,n-cost))
    labels = list(dict.fromkeys(channels))
    assert min(step for _,step in labels)>=0
    paid = np.zeros((4*len(labels),2), complex)
    for i, label in enumerate(channels):
        column = basis[:,i]
        row = 4*labels.index(label)
        paid[row:row+4,:] += np.outer(encoder @ column, column.conj())
    y = basis @ np.diag([1,-1]) @ basis.conj().T
    qout = np.kron(y,np.eye(2))
    if is_pair:
        qout += np.kron(np.eye(2),y)
    source_q = 0*y if is_pair else y
    out_energies = [two_body_energy+field*end**2+unit*r for end,r in labels]
    assert np.allclose(paid.conj().T@paid, np.eye(2))
    assert np.allclose(np.kron(np.diag(out_energies),np.eye(4))@paid,
                       paid*(parent_energy+field*e**2+unit*n))
    assert np.allclose(np.kron(np.eye(len(labels)),qout)@paid,paid@source_q)
    return {"parent":parent,"initial_flux":e,"initial_work_rung":n,
            "ordered_output_flux_rung_for_plus_minus":[list(v) for v in channels],
            "total_energy_inclusive":parent_energy+field*e**2+unit*n}


def main():
    config = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    encoder, basis = load_encoder(config)
    field = config["electric_model_from_1915"]
    return {"one_rung_control":paid_response(config["base_model"],[0],encoder,basis),
            "1915_empty_link_only":paid_response(field,[0],encoder,basis),
            "1915_background_link_control":paid_response(field,field["initial_fluxes"],encoder,basis),
            "joint_original_encoder": [check_joint_output(encoder,basis,field,parent,e,15)
                                       for parent,e in (("N",0),("N",1),("C",1))],
            "two_independent_neutral_births":separated_pairs(config["two_pairs"])}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    result=main()
    wire=json.dumps(result,ensure_ascii=False,sort_keys=True,indent=2)+"\n"
    path=HERE/"results.json"
    if parser.parse_args().check:
        if json.loads(path.read_text(encoding="utf-8"))!=result:
            raise SystemExit("Stored 1943 response differs")
    else:
        path.write_text(wire,encoding="utf-8")
    print("1943 paid birth and reciprocal probe",hashlib.sha256(wire.encode()).hexdigest()[:12])
