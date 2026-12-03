"""GW170817: actual antenna geometry, published SNR summaries, and identifiable subspaces."""
import argparse
from datetime import datetime
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def rounded(value):
    a = np.asarray(value)
    if a.ndim == 0:
        return round(float(a), 7) or 0.0
    return [rounded(x) for x in a]


def unit(v):
    return v / np.linalg.norm(v)


def positive_normal(two_columns):
    n = unit(np.cross(*two_columns.T))
    return n if n[np.argmax(np.abs(n))] > 0 else -n


def response(ra, dec, utc, detectors):
    jd = 2440587.5 + utc.timestamp() / 86400
    days = jd - 2451545.0
    centuries = days / 36525
    gmst = (280.46061837 + 360.98564736629 * days +
            .000387933 * centuries**2 - centuries**3 / 38710000) % 360
    h = np.radians(ra - gmst)
    d = np.radians(dec)
    n = np.array([np.cos(d)*np.cos(h), np.cos(d)*np.sin(h), np.sin(d)])
    p = np.array([-np.sin(h), np.cos(h), 0.])
    q = np.cross(n, p)
    outer = np.outer
    modes = [outer(p,p)-outer(q,q), outer(p,q)+outer(q,p), outer(p,n)+outer(n,p),
             outer(q,n)+outer(n,q), outer(p,p)+outer(q,q), outer(n,n)]
    return gmst, np.einsum("sij,mij->sm", detectors, modes)


def scalar_minimax(snr, effect):
    """Smallest common additive tolerance for the scalar ray in SNR space."""
    pairs = list(combinations(range(len(snr)), 2))
    gaps = [abs(snr[i]*effect[j] - snr[j]*effect[i])/(effect[i]+effect[j])
            for i, j in pairs]
    i, j = pairs[int(np.argmax(gaps))]
    best = (snr[i]+snr[j])/(effect[i]+effect[j])
    assert np.isclose(np.max(np.abs(snr-best*effect)), max(gaps))
    return best, max(gaps), [i,j]


def plane_residual(snr, response_matrix):
    # Complex quadratures in the two-dimensional plane, phases unknown.
    normal = positive_normal(response_matrix)
    lengths = np.abs(normal) * snr
    return max(0., 2*max(lengths)-sum(lengths)), normal


def calculate():
    cfg = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    ra = 15*np.dot(cfg["swope_ra_hms"], [1,1/60,1/3600])
    dec = -np.dot(cfg["swope_dec_minus_dms"], [1,1/60,1/3600])
    snr = np.array(cfg["published_detection_snr_2017"])
    horizon = np.array(cfg["published_bns_horizons_mpc_2017"])
    utc = datetime.fromisoformat(cfg["utc"])
    u, v = (np.array(cfg[key]) for key in ("ecef_unit_x_arms","ecef_unit_y_arms"))
    for arm in (u, v):
        np.testing.assert_allclose(np.linalg.norm(arm, axis=1), 1, atol=2e-11, rtol=0)
    detectors = (np.einsum("si,sj->sij",u,u)-np.einsum("si,sj->sij",v,v))/2
    gmst, f = response(ra,dec,utc,detectors)
    np.testing.assert_allclose(f[:,4]+f[:,5], 0, atol=2e-11)
    t, v, b = f[:,:2], f[:,2:4], f[:,4]
    nt, nv = positive_normal(t), positive_normal(v)
    intersection = positive_normal(np.array([nt,nv]).T)
    weights = np.array([np.linalg.lstsq(mat,intersection,rcond=None)[0] for mat in (t,v)])
    for mat,w in zip((t,v),weights):
        np.testing.assert_allclose(mat@w, intersection, atol=2e-12)
    blind = np.r_[-np.linalg.lstsq(f[:,:4],b,rcond=None)[0],1.]
    assert np.linalg.norm(f[:,:5]@blind) < 1.e-12
    assert np.linalg.matrix_rank(f[:,[0,1,4]])==3
    assert np.linalg.matrix_rank(f[:,:5])==3
    effect = horizon*np.abs(b)
    a, delta, pair = scalar_minimax(snr,effect)
    abs_scales = snr/effect
    rel_delta = np.ptp(abs_scales)/(max(abs_scales)+min(abs_scales))
    plane_errors = [plane_residual(snr,horizon[:,None]*mat) for mat in (t,v)]
    # Nested spectral hypotheses can agree on any one unknown source vector.
    # Orthogonal target drive is unobserved in this conditional example.
    e = unit(np.array([.6,.8]))
    obs = t@e
    rank_one = np.outer(obs,e)
    assert np.linalg.matrix_rank(t)==2 and np.linalg.matrix_rank(rank_one)==1
    np.testing.assert_allclose(rank_one@e,obs,atol=1.e-12)
    # Vary the input sky hour angle to quantify this calculation's epoch sensitivity.
    scalar_gaps = []
    for dra in np.linspace(-.5,.5,101):
        _, varied = response(ra+dra,dec,utc,detectors)
        scalar_gaps.append(scalar_minimax(snr, horizon*np.abs(varied[:,4]))[1])
    bf = cfg["published_2019_log10_bayes_T_over_V_then_S"]
    gains = np.array(bf["optical_sky"])[:,0] - np.array(bf["free_sky"])[:,0]
    return {
        "round": 2329, "source_ra_dec_deg": rounded([ra,dec]),
        "gmst_deg_utc_as_ut1": rounded(gmst),
        "antenna_H_L_V_columns_plus_cross_vector_p_vector_q_breathing_longitudinal": rounded(f),
        "tensor_vector_unit_nulls_unweighted": rounded([nt,nv]),
        "tensor_vector_planes_nonzero_principal_angle_deg": rounded(np.degrees(np.arccos(abs(nt@nv)))),
        "scalar_unit_fraction_perpendicular_to_tensor_plane": rounded(abs(nt@unit(b))),
        "common_detector_vector_of_pure_tensor_and_pure_vector": rounded(intersection),
        "two_tensor_then_two_vector_coefficients_for_common_vector": rounded(weights),
        "tensor_breathing_matrix_determinant": rounded(np.linalg.det(f[:,[0,1,4]])),
        "mixed_null_coefficients_with_unit_breathing": rounded(blind),
        "five_mode_response_rank_and_nullity": [3,2],
        "scalar_expected_relative_snr_per_unit_amplitude": rounded(effect),
        "scalar_chebyshev_fit_scale_inverse_mpc": rounded(a),
        "scalar_best_predict_snr_H_L_V": rounded(a*effect),
        "scalar_minimum_worst_additive_residual_in_nominal_SNR": rounded(delta),
        "binding_station_pair": [cfg["stations"][i] for i in pair],
        "scalar_minimum_uniform_fractional_gain_shift_for_exact_amplitudes": rounded(rel_delta),
        "tensor_vector_minimum_phase_free_unit_normal_residual_in_nominal_SNR": rounded([p[0] for p in plane_errors]),
        "tensor_vector_normals_for_horizon_weighted_SNRs": rounded([p[1] for p in plane_errors]),
        "scalar_residual_range_101_hour_angles_within_half_degree": rounded([min(scalar_gaps),max(scalar_gaps)]),
        "increase_in_reported_log10_bayes_after_optical_localization_vector_then_scalar": rounded(gains),
        "raw_strain_refitted_here": False,
        "two_controlled_drives_established_by_event": False
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(calculate(),indent=2,allow_nan=False)+"\n").encode()
    out = HERE/"results.json"
    if args.check:
        if out.read_bytes() != data:
            raise SystemExit("2329 results mismatch")
    else:
        with out.open("xb") as stream:
            stream.write(data)
    print("2329",hashlib.sha256(data).hexdigest()[:12])
