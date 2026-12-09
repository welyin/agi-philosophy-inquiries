"""Equivariant cohomology count and exact tests of the cup-product factorization."""
import argparse
from collections import Counter
from itertools import combinations_with_replacement
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent


def det3(a,b,c):
    return sum(a[i]*(b[(i+1)%3]*c[(i+2)%3]-b[(i+2)%3]*c[(i+1)%3]) for i in range(3))


def cochain_check(c):
    # Independent sign/exactness test on a real 3-torus, NOT the Calabi-Yau.
    # With target-degrees 1, let dh, da, db stand for three gradient waves:
    # the zero-frequency part of dH ^ dA ^ dB vanishes identically, even
    # if H,A,B have a constant sum of Fourier phases (kH+kA+kB=0).
    # A non-exact constant closed 1-form is also permitted at kH=0.
    modes = c["modes_Q"]+c["modes_u"]
    h = c["primitive_closed_one_form_mode"]
    zero_momentum_coeffs = []
    constant_h_coeffs = []
    nonzero_local = []
    for a in modes:
        for b in modes:
            balancing = [-a[i]-b[i] for i in range(3)]
            zero_momentum_coeffs.append(det3(balancing,a,b))
            if all(a[i]+b[i]==0 for i in range(3)):
                constant_h_coeffs.append(det3(h,a,b))
            nonzero_local.append(abs(det3(h,a,b)))
    # Explicit conjugate Fourier modes ensure the constant-form test is nonempty.
    constant_h_coeffs.extend(det3(h,a,[-x for x in a]) for a in modes)
    assert max(map(abs,zero_momentum_coeffs+constant_h_coeffs))==0 and max(nonzero_local)>0
    return {"resonant_terms_tested":len(zero_momentum_coeffs),
            "constant_form_terms_tested":len(constant_h_coeffs),
            "maximum_resonant_integral_coefficient":0,
            "maximum_nonresonant_local_coefficient":max(nonzero_local)}


def run(c):
    coh = c["cohomology"]
    multiplicities = Counter({i:coh["regular_V_H1"] for i in range(12)})
    multiplicities.update(coh["extra_V_H1_characters"])
    eigen = list(multiplicities.elements())
    hspace = Counter(coh["H1_wedge2_V_dual_characters"])
    group_only = {}
    for h in hspace:
        group_only[h]=sum((a+b+h)%12==0 for a,b in combinations_with_replacement(eigen,2))
    ambient_upper = coh["H1_sum_divisor_line_bundles"]+coh["G_sequence_number_of_trivial_summands"]*coh["H2_structure_sheaf"]
    p = coh["map_4p8_dual_global_sections"]
    # Dual sequence: H1(K1*) receives coker P and maps into H1(G tensor L).
    nonlift_upper = p["target"]-p["rank_reported"]+coh["H1_G_tensor_L"]
    assert ambient_upper==0 and nonlift_upper==0
    w = c["contraction_units"]
    branches = {}
    for k in c["wilson"]:
        q,u,h=[(-k*w[name])%12 for name in ("Q_character_per_k","up_c_character_per_k","H_up_character_per_k")]
        assert (q+u+h)%12==coh["les_top_volume_character"]
        dimq,dimu=multiplicities[q],multiplicities[u]
        branches[str(k)]={"cohomology_char_Q_u_H":[q,u,h],
                          "dimensions":[dimq,dimu,hspace[h]],
                          "allowed_up_entries_by_characters":dimq*dimu*hspace[h],
                          "actual_classical_up_Yukawa_rank":0}
    # The two restrictions of an equivariant symmetric 10 x 10 pairing
    # can have full rank as abstract tensors, independently of the cup.
    a=c["checks"]["integer_sample_matrix"]
    determinant=det3(*a)
    assert determinant!=0 and det3(*list(zip(*a)))==determinant
    return {"cover_H1_V_dimension":len(eigen),
            "symmetry_allowed_symmetric_cover_entries_per_Higgs_character":group_only,
            "H1_G_dimension_upper":ambient_upper,
            "upper_bound_on_unlifted_Higgs_directions":nonlift_upper,
            "kernel_dimension_of_published_section_map":p["domain"]-p["rank_reported"],
            "branches":branches,"abstract_selection_only_example_determinant":determinant,
            "auxiliary_cochain_test":cochain_check(c["checks"])}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    result=run(json.loads((HERE/"inputs.json").read_text(encoding="utf-8")))
    serial=json.dumps(result,indent=2)+"\n"
    out=HERE/"results.json"
    if args.check:
        assert json.loads(serial)==json.loads(out.read_text(encoding="utf-8"))
        print("3163 OK")
    else:
        out.write_text(serial,encoding="utf-8")

