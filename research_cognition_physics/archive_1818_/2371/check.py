"""PROSPECT-I data, registered near/far ratios and a covariance-aware holdout."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import tarfile

import numpy as np


HERE = Path(__file__).resolve().parent
SOURCE_HASH = "d1864113ef517799dfa2192f978b0679e09c5e24748d678569e8463164bde1cc"
BASELINES = [1, 5, 10]
ENERGIES = np.arange(2, 11)
WINDOWS = [[0, 1, 2], [3, 4, 5], [6, 7, 8]]


def encode(item):
    return (json.dumps(item, ensure_ascii=False, indent=2) + "\n").encode()


def rounded(a):
    return np.round(a, 9).tolist()


def extract(path):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SOURCE_HASH:
        raise ValueError("Unexpected arXiv source bytes")
    members = {}
    with tarfile.open(path) as archive:
        def table(name):
            member = archive.extractfile("anc/" + name)
            raw = member.read()
            members[name] = hashlib.sha256(raw).hexdigest()
            return np.loadtxt(raw.splitlines(), delimiter=",")
        segments = table("1.1_Osc_SegmentMap.txt")
        efficiencies = table("1.5_Osc_RelativeEfficiencies.txt")
        groups = segments[:, 0].astype(int)
        data = np.zeros((10, 16))
        background = np.zeros_like(data)
        prediction = np.zeros_like(data)
        active = [[] for _ in range(10)]
        for name in sorted(n for n in archive.getnames() if "/1.4_Osc_Prompt" in n):
            sid = int(name.split("Prompt")[1].split(".")[0])
            rows = table(name.split("/")[-1])
            assert rows.shape == (16, 5)
            assert np.allclose(rows[:, 0], 1 + .4*np.arange(16))
            group = groups[sid] - 1
            assert int(segments[sid, 2]) == sid
            x, y = segments[sid, 3:].astype(int)
            eff = efficiencies[(efficiencies[:, 0]==x) & (efficiencies[:, 1]==y), 2]
            assert eff.size == 1
            if np.any(rows[:, 1]):
                assert eff[0] > 0
                active[group].append(sid)
            data[group] += rows[:, 1]
            background[group] += rows[:, 3]
        for group in range(10):
            prediction[group] = table(f"1.6_Osc_NullOscPred{group+1}.txt")[:, 1]
        cov = table("1.2_Osc_CovarianceMatrix.txt")
        assert cov.shape == (160, 160) and np.array_equal(cov, cov.T)
        selects = np.array(BASELINES) - 1
        ix = np.concatenate([16*g + ENERGIES for g in selects])
        selected = np.ix_(selects, ENERGIES)
        return {
            "round": 2371,
            "paper": "https://doi.org/10.1103/PhysRevD.103.032001",
            "release": "https://arxiv.org/abs/2006.11210v2",
            "source_url": "https://arxiv.org/src/2006.11210v2",
            "source_sha256": digest,
            "baseline_bins": BASELINES,
            "ratio_orientation": "(group 1 or 5 target window / its low window) divided by (group 10 target window / its low window)",
            "baseline_edges_m": [[6.65826,7.35108],[7.78471,7.96415],[8.52737,9.2501]],
            "active_segment_ids": [sorted(active[g]) for g in selects],
            "source_energy_bins_zero_based": ENERGIES.tolist(),
            "prompt_energy_window_edges_MeV": [[1.6,2.8],[2.8,4.0],[4.0,5.2]],
            "selected_background_subtracted_IBD": rounded(data[selected]),
            "selected_background_counts": rounded(background[selected]),
            "official_null_prediction": rounded(prediction[selected]),
            "ten_baseline_total_subtracted_by_energy": rounded(data.sum(axis=0)[ENERGIES]),
            "ten_baseline_total_prediction_by_energy": rounded(prediction.sum(axis=0)[ENERGIES]),
            "full_10_by_16_count_sum_crosscheck": rounded(data.sum()),
            "matching_submatrix_27_by_27_counts_squared": cov[np.ix_(ix, ix)].tolist(),
            "source_member_sha256": members,
        }


def evaluate(inp):
    m = np.array(inp["selected_background_subtracted_IBD"])
    b = np.array(inp["selected_background_counts"])
    pred = np.array(inp["official_null_prediction"])
    cov = np.array(inp["matching_submatrix_27_by_27_counts_squared"])
    assert m.shape == pred.shape == (3, 9) and cov.shape == (27, 27)
    assert np.min(m)>0 and np.min(pred)>0 and np.linalg.eigvalsh(cov)[0]>0
    # Reweight the detector-wide predicted shape to the measured shape in each
    # fine reconstructed-energy bin, as in the collaboration's Eq. (11-12).
    rate_ratio = np.array(inp["ten_baseline_total_subtracted_by_energy"])/inp["ten_baseline_total_prediction_by_energy"]
    mu = pred*rate_ratio
    sums = lambda rows: np.stack([rows[:, ids].sum(axis=1) for ids in WINDOWS], axis=1)
    m_sum, p_sum, mu_sum = sums(m), sums(pred), sums(mu)
    # Contrast order: near or middle versus the far baseline; reference energy
    # is the low window. The last contrast holds out both middle and high.
    pairs = [(0,1), (0,2), (1,1), (1,2)]
    contrasts = []
    output = []
    for g, w in pairs:
        coeff = np.zeros_like(m)
        coeff[g, WINDOWS[w]] = +1/3
        coeff[2, WINDOWS[w]] = -1/3
        coeff[g, WINDOWS[0]] = -1/3
        coeff[2, WINDOWS[0]] = +1/3
        def double_ratio(summed):
            return summed[g,w]*summed[2,0]/(summed[2,w]*summed[g,0])
        central = float(np.sum(coeff*np.log(m/pred)))
        contrasts.append(coeff)
        # Same value obtained dividing out a free common prompt-energy shape.
        assert np.isclose(central, np.sum(coeff*np.log(m/mu)))
        assert np.allclose(coeff.sum(axis=0), 0) and np.allclose(coeff.sum(axis=1), 0)
        output.append({
            "groups": [BASELINES[g],10], "window_over_low": ["low","middle","high"][w],
            "double_ratio_window_counts": rounded(double_ratio(m_sum)),
            "official_null_double_ratio": rounded(double_ratio(p_sum)),
            "official_common_shape_rescaled_null_double_ratio": rounded(double_ratio(mu_sum)),
            "window_data_vs_official": rounded(double_ratio(m_sum)/double_ratio(p_sum)),
            "fine_bin_geometric_ratio_data_vs_official": rounded(np.exp(central)),
        })
    contrasts = np.array(contrasts)
    y = np.sum(contrasts*np.log(m/pred), axis=(1,2))
    # Jacobian at the conditional no-oscillation mean. Projection onto
    # baseline-relative residuals leaves it invariant within every fine bin.
    jacobian = (contrasts/mu).reshape(4, 27)
    sigma = jacobian @ cov @ jacobian.T
    marginal = np.sqrt(np.diag(sigma))
    for i, entry in enumerate(output):
        entry["logratio_null_standard_error"] = rounded(marginal[i])
        entry["marginal_z_at_null"] = rounded(y[i]/marginal[i])
    w_cond = np.linalg.solve(sigma[:3,:3],sigma[3,:3])
    delta = y[3] - w_cond @ y[:3]
    conditional_sd = np.sqrt(sigma[3,3]-w_cond @ sigma[:3,3])
    chisq = y @ np.linalg.solve(sigma,y)
    chi3 = y[:3] @ np.linalg.solve(sigma[:3,:3],y[:3])
    assert np.isclose(chisq, chi3 + (delta/conditional_sd)**2)
    # Fix weights to the published null prediction before looking at M.
    # This observable is exactly linear in the collaboration's residuals.
    fixed_weights = (contrasts/pred).reshape(4, 27)
    linear_y = fixed_weights @ (m-mu).ravel()
    assert np.allclose(linear_y, fixed_weights @ m.ravel())
    linear_cov = fixed_weights @ cov @ fixed_weights.T
    linear_chi = linear_y @ np.linalg.solve(linear_cov, linear_y)
    linear_cond = np.linalg.solve(linear_cov[:3,:3], linear_cov[3,:3])
    linear_sd = np.sqrt(linear_cov[3,3]-linear_cond @ linear_cov[:3,3])
    return {
        "real_net_IBD_by_baseline_and_window": rounded(m_sum),
        "estimated_background_by_baseline_and_window": rounded(sums(b)),
        "PG4_null_counts_by_baseline_and_window": rounded(p_sum),
        "ratios": output, "joint_logratio_covariance_at_null": rounded(sigma),
        "joint_chi2_4df": rounded(chisq),
        "linear_gaussian_reference_p_4df": rounded(math.exp(-chisq/2)*(1+chisq/2)),
        "fixed_weights_direct_on_published_residuals": {
            "four_contrasts": rounded(linear_y),
            "four_standard_deviations": rounded(np.sqrt(np.diag(linear_cov))),
            "chi2_4df": rounded(linear_chi),
            "gaussian_reference_p": rounded(math.exp(-linear_chi/2)*(1+linear_chi/2)),
            "heldout_conditional_z": rounded((linear_y[3]-linear_cond@linear_y[:3])/linear_sd)},
        "heldout_middle_baseline_high_window": {
            "log_ratio_observed": rounded(y[3]), "conditional_null_mean": rounded(w_cond@y[:3]),
            "conditional_logratio_sd": rounded(conditional_sd),
            "conditional_z": rounded(delta/conditional_sd),
            "four_contrast_correlation": rounded(sigma/np.outer(marginal,marginal))}
    }


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, help="Verify table extraction against public arXiv tar.gz")
    parser.add_argument("--write-inputs", action="store_true", help="Create inputs.json from source (never overwrite)")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = HERE/"inputs.json"
    if args.source:
        derived = encode(extract(args.source))
        if args.write_inputs:
            with path.open("xb") as out:
                out.write(derived)
        elif path.read_bytes() != derived:
            raise SystemExit("Stored extraction differs from source")
    elif args.write_inputs:
        parser.error("--write-inputs requires --source")
    payload = encode(evaluate(json.loads(path.read_bytes())))
    result = HERE/"results.json"
    if args.check:
        if result.read_bytes()!=payload:
            raise SystemExit("Stored results differ")
    else:
        with result.open("xb") as out:
            out.write(payload)
    print(hashlib.sha256(payload).hexdigest()[:12])
