"""Conjugate phase work from unpulsed occupations and a separate short-time readout."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np


HERE = Path(__file__).resolve().parent


def source_data(cfg, source_dir):
    data = json.loads((HERE / cfg["data_transcription"]).read_text(encoding="utf-8"))["measurements"]
    assert cfg["figure_4d_sha256"] == data["xlsx_sha256"]["fig4d"]
    if source_dir:
        path = Path(source_dir) / "fig4d.xlsx"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == cfg["figure_4d_sha256"]
        with ZipFile(path) as book:
            sheet = ElementTree.fromstring(book.read("xl/worksheets/sheet1.xml"))
        cells = {c.get("r"): float(c.findtext("{*}v")) for c in sheet.findall(".//{*}c")
                 if c.get("t") != "s" and c.findtext("{*}v") is not None}
        for key, cols in zip(cfg["preparation_traces"], ["ABC", "EFG"]):
            rows = [[cells[c + str(i)] for c in cols] for i in range(1, 400)
                    if all(c + str(i) in cells for c in cols)]
            assert rows == data[key]
    return data


def work_previsions(cfg, data):
    outputs = {}
    kappa_ms = data["kappa_per_ms"]
    for end in [cfg["main_window_ms"][1], *cfg["sensitivity_end_ms"]]:
        denom = 2 * math.pi * kappa_ms * end
        arms = {}
        for name in cfg["preparation_traces"]:
            rows = {row[0]: row[1:] for row in data[name]}
            first, last = rows[0], rows[end]
            value = (first[0] - last[0]) / denom
            width = (first[1] + last[1]) / denom
            arms[name] = {"density_0": first[0], "density_t": last[0], "work_per_site_h_kappa": value,
                          "one_reported_width": width, "box": [value-width, value+width]}
        first, second = arms.values()
        diff = first["work_per_site_h_kappa"] - second["work_per_site_h_kappa"]
        width = first["one_reported_width"] + second["one_reported_width"]
        outputs[str(end)] = {"preparations": arms, "paired_work_difference": diff,
                             "paired_one_width_box": [diff-width, diff+width]}
    return outputs


def model(n, roi):
    words = [d for d in range(1 << (n-1)) if not d & (d << 1)]
    lookup = {word: i for i, word in enumerate(words)}
    edges = []
    for edge in range(n-1):
        x = np.zeros((len(words), len(words)))
        for i, word in enumerate(words):
            toggled = word ^ (1 << edge)
            if toggled in lookup:
                x[i, lookup[toggled]] = 1
        edges.append(x)
    def occupation(word, site):
        return int(not word & ((1 << site) | ((1 << site) >> 1)))
    count = np.array([sum(occupation(w,i) for i in range(n)) for w in words])
    sensor = np.array([sum(occupation(w,i) for i in roi)/len(roi) for w in words])
    weights = np.array([int(i in roi) + int(i+1 in roi) for i in range(n-1)])
    return words, np.array(edges), count, sensor, weights


def group(h):
    eigenvalues, vectors = np.linalg.eigh(h)
    return lambda t, psi: vectors @ (np.exp(-1j*t*eigenvalues)*(vectors.conj().T @ psi))


def mean(state, operator):
    if operator.ndim == 1:
        return float(np.abs(state)**2 @ operator)
    return float(np.vdot(state, operator @ state).real)


def model_tests(cfg):
    roi = cfg["test_roi"]
    n = cfg["test_chain_sites"]
    words, edges, count, sensor, q = model(n, roi)
    k = edges.sum(axis=0) / 2
    hr = k + cfg["m_over_kappa"] * np.diag(count)
    evolve, analyze = group(hr), group(k)
    measure = np.tensordot(q, edges, axes=1)/(4*len(roi))
    angles = np.arcsin(q/2)
    local = np.exp(1j*np.array([sum(angles[j] for j in range(n-1) if w & 1 << j) for w in words]))
    global_phase = np.array([1j**w.bit_count() for w in words])
    rng = np.random.default_rng(3849)
    psi = rng.normal(size=len(words)) + 1j*rng.normal(size=len(words))
    psi /= np.linalg.norm(psi)
    theta = cfg["analyzer_theta"]
    def count_difference(p):
        return mean(analyze(theta, global_phase*p), sensor) - mean(analyze(theta, global_phase.conj()*p), sensor)
    # Test the finite-bias bound for ALL states by its spectral norm.
    u = np.column_stack([analyze(theta, col) for col in np.eye(len(words))])
    g = np.diag(global_phase)
    post = u.conj().T @ np.diag(sensor) @ u
    est = (g.conj().T @ post @ g - g @ post @ g.conj().T)/(4*theta)
    error = float(np.linalg.norm(est-measure, ord=2))
    assert error <= theta**2 and abs(count_difference(psi)/(4*theta)-mean(psi, est)) < 1e-12
    # Integrate prospective work using the post-kick energies directly.
    elapsed = 1.7
    nodes, weights = np.polynomial.legendre.leggauss(24)
    integrated = 0.
    for node, wt in zip(nodes, weights):
        vec = evolve((node+1)*elapsed/2, psi)
        integrated += wt*(mean(local*vec,hr)-mean(local.conj()*vec,hr))/(2*len(roi))
    endpoint = (mean(psi,sensor)-mean(evolve(elapsed,psi),sensor))/elapsed
    assert abs(integrated-endpoint) < 2e-13
    extended = sorted({j for i in roi for j in (i-1,i,i+1) if 0 <= j < n})
    q_ext = np.array([int(i in extended)+int(i+1 in extended) for i in range(n-1)])
    extended_energy = np.tensordot(q_ext,edges,axes=1)/4
    work_difference = mean(local*psi,hr)-mean(local.conj()*psi,hr)
    extended_read = mean(local*psi,extended_energy)-mean(local.conj()*psi,extended_energy)
    assert abs(extended_read-work_difference)<2e-13
    return {"sector_dimension": len(words), "all_state_short_analyzer_bias": error,
            "universal_analyzer_bias_bound": theta**2, "endpoint_direct": endpoint,
            "work_direct": integrated,"extended_roi_read": extended_read,"total_kick_energy_difference": work_difference}


def partner_test():
    x = np.array([[0, 1],[1, 0.]])
    n = np.diag([1.,0.])
    g = np.diag([1,1j])
    u = (np.eye(2)-1j*x)/math.sqrt(2)
    read = u.conj().T @ n @ u
    delta = g.conj().T @ read @ g - g @ read @ g.conj().T
    pi = np.diag([1,-1.])
    work = (pi @ x @ pi-x)/2
    bell = np.array([1.,0.,0.,1.])/math.sqrt(2)
    coherent = np.outer(bell,bell)
    classical = np.diag(np.diag(coherent))
    assert np.allclose(delta,x) and np.allclose(work,-x)
    out = {}
    for label,rho in [("original_partner",coherent),("dephased_record",classical)]:
        zz = float(np.trace(rho @ np.kron(pi,pi)).real)
        xx = float(np.trace(rho @ np.kron(delta,x)).real)
        out[label] = {"marginal_read": float(np.trace(rho @ np.kron(delta,np.eye(2))).real),
                      "joint_quadrature": xx, "joint_occupation": zz,
                      "two_basis_witness": abs(xx) + abs(zz),
                      "work_partner_correlator_h_kappa": float(np.trace(rho @ np.kron(work,x)).real)}
    assert abs(out["original_partner"]["joint_quadrature"]-1) < 1e-14
    assert abs(out["dephased_record"]["joint_quadrature"]) < 1e-14
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--source-dir", type=Path)
    args = parser.parse_args()
    cfg = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    data = source_data(cfg, args.source_dir)
    th = cfg["analyzer_theta"]
    eps = cfg["absolute_count_accuracy_per_arm"]
    leak = cfg["design_global_sector_leakage"]
    sys = cfg["systematic_readout_error_per_arm"]
    rig = cfg["two_preparation_work_readout"]
    groups, eps2, theta2 = rig["phase_groups"], rig["sampling_half_width"], rig["theta"]
    e2 = theta2**2+(eps2+rig["systematic_half_width"]+math.sqrt(rig["leakage"]))/(2*theta2)
    shots = math.ceil(math.log(2*groups/cfg["family_failure_probability"])/(2*eps2**2))
    out = {"finite_interval_work_per_roi_site": work_previsions(cfg,data),
           "finite_resources_design": {"analyzer_ms_if_same_kappa":th/(2*math.pi*data["kappa_per_ms"]),
              "shots_per_sign": math.ceil(math.log(4/cfg["family_failure_probability"])/(2*eps**2)),
              "per_site_kinetic_error_if_control_ideal": th**2+(eps+sys+math.sqrt(leak))/(2*th),
              "eight_group_shots_per_group": shots, "eight_group_total": groups*shots,
              "work_difference_error_per_original_site": 2 * rig["extended_roi_sites"]/rig["roi_sites"]*e2,
              "precision_analyzer_ms_if_same_kappa": theta2/(2*math.pi*data["kappa_per_ms"])},
           "direct_matrix_checks": model_tests(cfg), "thermal_marginal":partner_test()}
    # Store precision well below input errors; allow portable BLAS rounding.
    def rounded(v):
        if isinstance(v,dict): return {k:rounded(val) for k,val in v.items()}
        if isinstance(v,list): return [rounded(val) for val in v]
        if isinstance(v,float): return round(v,11)
        return v
    out = rounded(out)
    target = HERE/"results.json"
    if args.check:
        assert out == json.loads(target.read_text(encoding="utf-8"))
        print("3849 endpoint work, phase analyzer, leakage budget and original-partner contrast passed")
    else:
        target.write_text(json.dumps(out,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
