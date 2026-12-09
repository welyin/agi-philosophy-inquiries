"""Rank bounds for an instantaneous quadrature-mediated spatial readout."""
import argparse
import json
import math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/name).read_text(encoding="utf8"))


def bounds(n, rank):
    assert 0 < rank <= n
    return {"column_rms_lower": math.sqrt(1-rank/n),
            "diagonal_calibrated_max_offdiag_lower": math.sqrt((n-rank)/(rank*(n-1)))}


def run(c):
    r = c["active_spatial_modes"] * c["quadratures_per_mode"]
    n = c["preparations"]
    e = c["three_edge_abs_error_all_entries"]
    diag = c["three_edge_acceptance_observed_diag"]
    off = c["three_edge_max_observed_off_diagonal"]
    conservative_off = (off+e)/(diag-e)
    angle = 2*np.pi*np.arange(3)/3
    basis = np.column_stack((np.cos(angle), np.sin(angle)))
    grams = basis @ basis.T
    assert np.linalg.matrix_rank(grams) == 2
    assert np.allclose(grams,np.eye(3)*1.5-np.ones((3,3))/2)
    base = np.array(c["base_single_edge_probabilities"])
    alternatives = base[:,None]+np.eye(3)*c["increment"]
    assert base.sum()<1 and np.all(alternatives.sum(axis=0)<=1)
    assert np.allclose((alternatives-base[:,None])/c["increment"],np.eye(3))
    # A singular equal-weight perturbation saturates the entrywise error 1/3.
    min_error = np.eye(3)-np.ones((3,3))/3
    assert np.linalg.matrix_rank(min_error)==2
    # For the worst single rank test, the complementary singular space is exact.
    projection = np.diag([1.]*r + [0.]*(n-r))
    assert np.isclose(np.linalg.norm(np.eye(n)-projection,"fro")/math.sqrt(n),
                      bounds(n,r)["column_rms_lower"])
    # Smooth nonlinear scalar response can agree at all four finite test points.
    def bump(offset):
        return math.exp(1-1/(1-offset**2)) if abs(offset)<1 else 0.
    def scalar_output(change):
        z = float(np.array([1.,2.,3.]) @ change / c["increment"])
        return base + c["increment"]*np.array([bump(4*(z-j)) for j in (1,2,3)])
    observed = np.stack([scalar_output(v-base)-base for v in alternatives.T],axis=1)
    assert np.allclose(observed/c["increment"],np.eye(3))
    assert math.isclose(c["increment"]*.4/2+.03, e)
    return {"nonlinear_scalar_secants_rank":int(np.linalg.matrix_rank(observed)),
            "three_edge":bounds(3,r), "all_35_edges":bounds(n,r),
            "min_3x3_entrywise_error_vs_identity":1/3,
            "three_edge_rank2_normalized_witness":[[1,-.5,-.5],[-.5,1,-.5],[-.5,-.5,1]],
            "error_robust_normalized_offdiag_upper":conservative_off,
            "design_would_rule_out_two_quadrature_only":conservative_off<0.5,
            "one_edge_or_vacuum_configurations_sufficient":n+1}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    result = run(read("local_inputs.json"))
    if args.check:
        assert result == read("local_results.json")
        print("3852 spatial-response rank, attainable three-edge bound and finite decision verified")
    else:
        print(json.dumps(result,indent=2))
