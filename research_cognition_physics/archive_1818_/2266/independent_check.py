"""Keep all six measured links in the stationary four-state jump model."""
import argparse
import json
import math
from pathlib import Path
import numpy as np


# Singh et al. (2019), Table I: for each pair forward then backward, in Hz.
# State order 00, 01, 10, 11. Rates are transcribed independently of check.py.
EDGES = ((0,1), (0,3), (0,2), (1,3), (2,3), (1,2))
RATES = {
    90: (643.97,131.22,13.79,4.14,51.80,39.41,40.50,42.88,167.04,53.46,24.86,30.34),
    50: (103.79,76.07,8.17,6.76,274.09,177.02,149.03,156.18,81.31,97.52,39.26,21.67),
    25: (72.49,97.75,1.34,2.69,37.41,27.15,24.17,38.31,54.66,143.84,41.31,19.68),
    -25: (90.89,81.84,1.64,2.21,36.21,27.64,25.86,39.85,67.40,113.97,25.13,31.66),
    -50: (100.68,71.96,9.66,8.79,371.43,286.57,205.39,252.13,77.67,87.42,21.08,35.98),
}


def analyse(bias, values):
    k = np.zeros((4,4))
    entropy = k.copy()
    for (i,j), (f,r) in zip(EDGES, np.array(values).reshape(-1,2)):
        k[i,j], k[j,i] = f,r
        entropy[i,j] = math.log(f/r)
        entropy[j,i] = -entropy[i,j]
    q = np.zeros_like(k)
    q[1,2], q[2,1] = 1,-1
    generator = k-np.diag(k.sum(axis=1))
    stationary = np.linalg.solve(np.vstack((generator.T[:3], np.ones(4))), [0,0,0,1])
    assert stationary.min()>0 and np.max(abs(stationary@generator))<1.e-10
    def statistics(obs):
        local = (k*obs).sum(axis=1)
        drift = stationary@local
        corrector = np.linalg.solve(np.vstack((generator[:3],stationary)),
                                    np.r_[drift-local[:3],0.0])
        jumps = obs + corrector[None,:]-corrector[:,None]
        return drift, float(stationary @ (k*jumps**2).sum(axis=1))
    heat, vs = statistics(entropy)
    charge, vq = statistics(q)
    cov = (statistics(entropy+q)[1]-vs-vq)/2
    best = cov/vq
    mean_slope = heat/charge
    residual = entropy-best*q
    residual_var = statistics(residual)[1]
    assert residual_var>0 and abs(residual_var-(vs-cov*cov/vq))<2.e-10
    # Independent numerical second derivative of the leading tilted eigenvalue.
    def eigen(theta):
        return max(np.linalg.eigvals(k*np.exp(theta*residual)-np.diag(k.sum(axis=1))).real)
    dt = .002
    tiltvar = (eigen(dt)+eigen(-dt)-2*eigen(0))/dt**2
    assert abs(tiltvar-residual_var)<2.e-6
    potential = np.array([0,entropy[0,1],entropy[0,2],entropy[0,1]+entropy[1,3]])
    chords = entropy-(potential[None,:]-potential[:,None])
    chord_edges = ((1,2),(2,3),(0,3))
    signs = [chords[i,j] for i,j in chord_edges]
    flow = stationary[:,None]*k-(stationary[:,None]*k).T
    assert abs(heat-sum(flow[i,j]*chords[i,j] for i,j in chord_edges))<1.e-10
    extra = flow[0,3]*chords[0,3]
    def rounded(t):
        return round(float(t),8)
    return {"bias_microvolt": bias, "signed_chord_affinities_central_outer_cotunnel":
                list(map(rounded,signs)), "electron_flux_per_s":rounded(charge),
            "all_edge_log_path_ratio_rate_per_s":rounded(heat),
            "cotunnel_chord_contribution_in_named_tree_per_s":rounded(extra),
            "mean_match_slope":rounded(mean_slope), "optimal_fluctuation_slope":rounded(best),
            "residual_variance_per_s_at_mean_match":rounded(statistics(entropy-mean_slope*q)[1]),
            "minimum_residual_variance_per_s":rounded(residual_var),
            "rms_residual_per_sqrt_s_at_optimum":rounded(math.sqrt(residual_var)),
            "effective_temperature_K_from_full_ME_mean_only":
                rounded(bias*1e-6*11604.51812/mean_slope)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    result = {"table_I": [analyse(bias, v) for bias,v in RATES.items()],
              "scope": "Stationary continuous-time Markov model of resolved double-dot charge. The variance is a prediction from published mean rates, not observed calorimetry or an uncertainty estimate."}
    path = Path(__file__).with_name("independent_results.json")
    if parser.parse_args().check:
        if json.loads(path.read_bytes()) != result:
            raise SystemExit("2266 independent full-network check changed")
    else:
        path.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print("2266 all six links, cycles and residual diffusion checked")
