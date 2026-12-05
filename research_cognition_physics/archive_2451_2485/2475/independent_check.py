"""Passive linear routing and an imprinted phase with the actual 2472 branch pair."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy

import numpy as np

HERE = Path(__file__).resolve().parent


def archived_branch_pair():
    parent = HERE.parent
    cfg = json.loads((parent/"2472/inputs.json").read_bytes())
    source = json.loads((parent/"2471/record_moments.json").read_bytes())
    templates = runpy.run_path(str(parent/"2471/independent_check.py"))["DATA"]
    names = ("cevnspdf.txt", "brnpdf.txt", "delbrnpdf.txt", "bkgpdf.txt")
    timing = np.column_stack([templates[name][1] for name in names])
    slots, contrast = cfg["opportunities"], cfg["branch_contrast"]
    qr = np.array(source["moments"]["energy+F90+time"]["whitened_qr_backgrounds_signal_and_candidates"])[:,:4]
    beta = np.linalg.lstsq(qr[:,:3],qr[:,3],rcond=1e-12)[0]
    residual = qr[:,3] - qr[:,:3]@beta
    info = residual@residual
    closed_beta = beta+(1+beta)*info/(slots-info)
    mean = timing.sum(axis=1)
    step = timing[:,0]-timing[:,1:]@closed_beta
    mean = np.r_[mean, slots-mean.sum()]
    step = np.r_[step,-step.sum()]
    p, q = (mean+contrast*step)/slots, (mean-contrast*step)/slots
    assert min(min(p),min(q))>0 and np.allclose([sum(p),sum(q)],[1.,1.])
    return p, q, slots


def compensated_queries(angle, phase):
    pairs = math.ceil(angle/phase)
    mixing = math.asin(math.sin(angle/(2*pairs))/math.sin(phase/2))
    u = np.array([1.,0.])
    v = np.array([math.cos(mixing),math.sin(mixing)])
    forward = np.eye(2)+(np.exp(1j*phase)-1)*np.outer(u,u)
    inverse = np.eye(2)+(np.exp(-1j*phase)-1)*np.outer(v,v)
    product = inverse@forward
    np.testing.assert_allclose(np.linalg.det(product),1.,atol=2e-15)
    _, basis = np.linalg.eigh((product-product.conj().T)/(2j))
    psi = basis@np.ones(2)/math.sqrt(2)
    overlap = np.vdot(psi,np.linalg.matrix_power(product,pairs)@psi)
    np.testing.assert_allclose(overlap,math.cos(angle),atol=1e-13,rtol=0)
    return {"phase_rad":phase,"necessary_queries":math.ceil(2*angle/phase),
            "sufficient_queries_with_inverse_and_complex_mixers":2*pairs,
            "mixing_angle_rad":mixing,"overlap_real":overlap.real,"overlap_imaginary":overlap.imag}


def passive_checks():
    # A physical positive one-particle density for arbitrarily occupied extra
    # bosonic modes; the first two named rails are blank in every ancillary input.
    rng = np.random.default_rng(2475)
    largest_slack_example = 0.
    for j in range(36):
        raw = rng.normal(size=(6,6))+1j*rng.normal(size=(6,6))
        u, _ = np.linalg.qr(np.eye(6)+(j/400)*raw)
        rho = np.zeros((6,6),complex)
        a = raw[2:,:3]
        rho[2:,2:] = a@a.conj().T/np.trace(a@a.conj().T)*3
        common = (u@rho@u.conj().T).diagonal().real
        means = np.array([common+abs(u[:,s])**2 for s in range(2)])
        eps = max(0.,1-means[0,0],1-means[1,1],means[0,1],means[1,0])
        leaks = [1-abs(u[s,s])**2 for s in range(2)]
        assert max(leaks) <= 2*eps+1e-12
        delta = means[0,2:]-means[1,2:]
        bound = max(delta.clip(min=0).sum(), -delta.clip(max=0).sum())
        assert bound <= 2*eps+1e-12
        largest_slack_example = max(largest_slack_example, bound)
    return largest_slack_example


def run():
    p,q,L = archived_branch_pair()
    tv = abs(p-q).sum()/2
    c = math.fsum(np.sqrt(p*q))
    theta = math.acos(c)
    phi = 2*theta
    raw = (1+np.exp(1j*phi))/2
    np.testing.assert_allclose(raw,c*np.exp(1j*theta),rtol=0,atol=1e-14)
    archive = json.loads((HERE.parent/"2472/results.json").read_bytes())
    target = archive["designs"]["energy+F90+time"]["same_settings_time_record"]["balanced_pair_return"]
    usual = (1+c**L)/2
    assert abs(usual-target)<1e-8
    return {"opportunities":L,"same_physical_full_design_time_records":True,
            "one_event_total_variation":tv,"subset_attaining_tv_zero_based_including_return_10":np.flatnonzero(p>q).tolist(),
            "passive_label_error_lower_bound_if_exactly_one_routed":tv/2,
            "one_event_overlap":c,"required_angle_rad":theta,
            "minimum_one_query_phase_if_only_projective_branches":phi,
            "weak_phase_examples":[compensated_queries(theta,f) for f in (.001,.0022)],
            "uncorrected_source_phase_rad_after_all_events":L*theta,
            "real_positive_target_bell":usual,"uncorrected_single_positive_gate_bell":(1+np.real(raw**L))/2,
            "one_body_numerical_nontrivial_max_flux_difference":passive_checks()}


def tidy(v):
    if isinstance(v,dict):
        return {k:tidy(x) for k,x in v.items()}
    if isinstance(v,list):
        return [tidy(x) for x in v]
    return round(float(v),8) if isinstance(v,(float,np.floating)) else v


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    text=json.dumps(tidy(run()),indent=2)+"\n"
    output=HERE/"independent_results.json"
    if args.check:
        if output.read_text(encoding="utf8")!=text:
            raise SystemExit("2475 independent result differs")
    else:
        output.write_text(text,encoding="utf8")
    print("2475 independent OK",hashlib.sha256(text.encode()).hexdigest()[:12])
