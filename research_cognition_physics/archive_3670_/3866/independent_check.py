"""Rank witness from permitted material configurations and a two-complex-mode construction."""
import argparse
from itertools import combinations, product
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def run(cfg):
    bonds = cfg["bonds"]
    coef = cfg["coefficient_Hz"]
    q = coef * np.square(bonds)
    b0 = cfg["gap_offset_Hz"]
    modes = np.zeros((4,len(bonds)))
    for k, group in enumerate(cfg["exclusive_groups_for_construction"]):
        for bond in group:
            modes[k,bonds.index(bond)] = math.sqrt(q[bonds.index(bond)])
    packed = modes[::2] + 1j*modes[1::2]
    patterns = [np.array(bits) for bits in product([0,1],repeat=len(bonds))
                if not any(a*b for a,b in zip(bits,bits[1:]))]
    assert len(patterns)==89
    real_errors=[]
    packed_errors=[]
    gaps={}
    for d in patterns:
        key = tuple(bond for bond,flag in zip(bonds,d) if flag)
        gaps[key]=b0+float(q@d)
        real_errors.append(abs(np.linalg.norm(modes@d)**2-q@d))
        packed_errors.append(abs(np.linalg.norm(packed@d)**2-q@d))
    assert max(real_errors)<2e-13 and max(packed_errors)<2e-13
    S=cfg["coexisting_witness"]
    Q=np.array([gaps[(i,)]-gaps[()] for i in S])
    gram=np.diag(Q)
    for (p,i),(r,j) in combinations(enumerate(S),2):
        gram[p,r]=gram[r,p]=(gaps[(i,j)]-gaps[(i,)]-gaps[(j,)]+gaps[()])/2
    assert np.array_equal(gram,np.diag([32,8,8,32]))
    eps=cfg["absolute_half_width_each_gap_Hz"]
    inv_trace=float(np.sum(1/Q))
    rho=2*eps*inv_trace
    pair=cfg["witness_switch_order"]
    disp=packed/math.sqrt(cfg["harmonic_frequency_Hz"])
    ai,aj=(disp[:,bonds.index(i)] for i in pair)
    commutator_angle=float(2*np.vdot(aj,ai).imag)
    assert abs(abs(commutator_angle)-0.16)<1e-12
    return {"allowed_material_states":len(patterns), "number_of_required_gap_readouts":1+len(S)+len(list(combinations(S,2))),
        "witness_gram_Hz":gram.tolist(),"gram_rank":int(np.linalg.matrix_rank(gram)),
        "max_abs_static_gap_error_real_four_modes_Hz":max(real_errors),
        "max_abs_static_gap_error_complex_two_modes_Hz":max(packed_errors),
        "real_rank_of_packed_complex_force_vectors":int(np.linalg.matrix_rank(np.vstack([packed.real,packed.imag]))),
        "min_number_of_fixed_real_quadrature_modes":4,"min_number_of_unrestricted_complex_oscillators":2,
        "normalized_Gram_smallest_eigenvalue_certified_lower":1-rho,
        "unscaled_Gram_smallest_eigenvalue_certified_lower_Hz":float(min(Q))*(1-rho),
        "strict_error_threshold_for_rank_witness_Hz":1/(2*inv_trace),
        "closed_displacement_order_phase_real_four_modes_rad":0.0,
        "closed_displacement_order_phase_packed_two_modes_rad":commutator_angle}


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=1e-10,abs_tol=2e-12)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    opt=parser.parse_args()
    out=run(json.loads((HERE/"independent_inputs.json").read_text(encoding="utf-8")))
    dest=HERE/"independent_results.json"
    if opt.check:
        assert same(out,json.loads(dest.read_text(encoding="utf-8")))
        print("3866: 89 allowed patterns, eleven-spectrum rank witness, two-complex-mode exception and phase verified.")
    else:
        dest.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
