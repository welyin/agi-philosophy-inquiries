"""Fixed-charge yield, loss of a labelled successor and the independent face areas."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def entropy(probabilities):
    return -sum(p*math.log2(p) for p in probabilities if p)


def sectors(n,r):
    dimensions = [math.comb(n,k) for k in range(n+1)]
    probabilities = [d*r**k*(1-r)**(n-k) for k,d in enumerate(dimensions)]
    accessible = sum(p*math.log2(d) for p,d in zip(probabilities,dimensions))
    assert math.isclose(accessible, n*entropy([r,1-r])-entropy(probabilities),abs_tol=1e-12)
    # Independent enumeration of the relative words on the real addressed endpoints.
    if n<=8:
        members = [[] for _ in dimensions]
        for word in range(1<<n):
            k = word.bit_count()
            members[k].append((math.sqrt(1-r)**(n-k))*(-1j*math.sqrt(r))**k)
        for amps,d,p in zip(members,dimensions,probabilities):
            assert len(amps)==d and len(set(amps))==1
            assert abs(sum(abs(a)**2 for a in amps)-p)<1e-12
    return {"cut_bits":n*entropy([r,1-r]),"sector_uncertainty_bits":entropy(probabilities),
            "accessible_bits":accessible,
            "expected_integer_Bell_pairs":sum(p*(d.bit_length()-1) for p,d in zip(probabilities,dimensions)),
            "success_at_least_t_Bell_pairs":{
                str(t):sum(p for p,d in zip(probabilities,dimensions) if d>=2**t) for t in range(1,5)}}


def lost_material(r):
    c,s = math.sqrt(1-r),-1j*math.sqrt(r)
    branch = [[c,s],[s,c]]
    overlap = sum(b.conjugate()*d for b,d in zip(*branch))
    assert abs(overlap)<1e-14
    u = min(abs(c),abs(s))
    # Each surviving orientation/orthogonal lost record labels one Kraus block.
    initial = [1/math.sqrt(5), 2j/math.sqrt(5)]  # g labels orthogonal old partner states
    recovered_norm = 0.
    for t in (0,1):
        transfer = [branch[g][t] for g in (0,1)]
        inverse = [u/v for v in transfer]
        assert max(abs(x) for x in inverse)<=1+1e-13
        corrected = [amp*v*w for amp,v,w in zip(initial,transfer,inverse)]
        assert all(abs(a-u*b)<1e-13 for a,b in zip(corrected,initial))
        recovered_norm += sum(abs(x)**2 for x in corrected)
    assert abs(recovered_norm-2*u*u)<1e-13
    return {"lost_both_full_pair_overlap":abs(overlap),"one_missing_optimal_recovery":2*u*u,
            "both_missing_optimal_recovery":0,
            "lost_single_charge_distinguishability":abs(1-2*r)}


def calculate():
    here=Path(__file__).parent
    cfg=json.loads((here/"inputs.json").read_text(encoding="utf-8"))
    assert cfg["laboratory_phase_over_pi"]=="1/3"
    r=.25
    data={str(n):sectors(n,r) for n in [1,2,4,6,8,16]}
    areas=json.loads((here/cfg["mechanical_areas"]).read_text(encoding="utf-8"))
    four,six=data["4"]["accessible_bits"],data["6"]["accessible_bits"]
    base=areas["old_total_area"]
    six_areas=areas["per_label_measured_six_area"]
    error=areas["error_per_triangle_for_frozen_shape"]
    residual=[six-four*a/base for a in six_areas]
    certified_min=min(six-four*(a+6*error)/(base-4*error) for a in six_areas)
    assert certified_min>0.250
    return {"r":r,"batches":data,
            "area_holdout":{"six_to_four_accessible_ratio":six/four,
                    "largest_six_to_four_area_ratio":max(six_areas)/base,
                    "residuals_bits":residual,"equal_labels_mean_residual_bits":sum(residual)/4,
                    "min_residual_with_per_face_meter_error_bits":certified_min},
            "real_material_loss":lost_material(r),
            "two_batches_of_four_one_local_charge_reference_gain_bits":
                data["8"]["accessible_bits"]-2*four}


def tidy(obj):
    if isinstance(obj,dict):
        return {key:tidy(value) for key,value in obj.items()}
    if isinstance(obj,list):
        return [tidy(value) for value in obj]
    if isinstance(obj,float):
        return 0. if abs(obj)<1e-13 else round(obj,12)
    return obj


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    check=parser.parse_args().check
    result=tidy(calculate())
    text=json.dumps(result,indent=2,allow_nan=False)+"\n"
    path=Path(__file__).with_name("independent_results.json")
    if check:
        if result!=json.loads(path.read_text(encoding="utf-8")):
            raise SystemExit("mismatched independent results")
    else:
        path.write_text(text,encoding="utf-8")
    print(hashlib.sha256(text.encode()).hexdigest()[:12])
