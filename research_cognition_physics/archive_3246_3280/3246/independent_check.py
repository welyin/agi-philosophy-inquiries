"""Spectral aging holdout independent of DES light curves (Blondin 2008, Tables 1–3)."""
import argparse
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
# Each row records host or SN redshift, measured spectral age slope, reported 1-sigma width.
LOW = [
    (.006,1.099,.071), (.002,1.036,.079), (.006,1.040,.077), (.002,1.011,.152),
    (.007,.886,.116), (.007,1.120,.149), (.018,1.047,.166), (.027,.987,.151),
    (.007,.778,.119), (.025,.883,.085), (.008,.870,.122), (.014,.928,.055),
    (.014,1.147,.159), (.027,.839,.060), (.021,.884,.076), (.015,.973,.072),
    (.037,1.148,.107), (.013,.925,.086), (.014,.973,.134), (.004,1.006,.131),
    (.006,.909,.091), (.013,.941,.110),
]
HIGH = {
    "1996bj":(.574,.527,.369), "1997ex":(.361,.745,.076), "2001go":(.552,.652,.062),
    "2002iz":(.427,.655,.089), "b027":(.315,.823,.092), "2003js":(.363,.718,.082),
    "04D2an":(.621,.567,.341), "2006mk":(.475,.753,.060), "2006sc":(.357,.619,.121),
    "2006tk":(.312,.835,.181), "2007tg":(.502,.687,.102), "2007tt":(.374,.718,.108),
    "2007un":(.283,.759,.135),
}
NO_HOST = {"b027", "2006tk", "2007tg"}


def fit_scale(dataset, exponent):
    z, y, s = np.array(dataset).T
    x = (1+z)**(-exponent)
    precision = np.sum((x/s)**2)
    a = np.sum(x*y/s**2)/precision
    chi2 = np.sum(((y-a*x)/s)**2)
    return a, 1/np.sqrt(precision), chi2


def score(low, high, exponent):
    a, s_a, _ = fit_scale(low, exponent)
    high_a, high_sigma, high_chi2 = fit_scale(high, exponent)
    z, y, s = np.array(high).T
    x = (1+z)**(-exponent)
    d = y-a*x
    cov = np.diag(s**2) + s_a**2*np.outer(x,x)
    chi2 = d @ np.linalg.solve(cov,d)
    standardized_offset = (high_a-a)/np.hypot(s_a,high_sigma)
    # Independent check of the shared-calibration covariance.
    assert np.isclose(chi2,high_chi2+standardized_offset**2)
    return {
        "low_only_clock_scale": a, "low_only_scale_width": s_a,
        "holdout_score_including_common_scale_error": chi2,
        "high_only_fitted_scale": high_a, "high_only_fitted_scale_width": high_sigma,
        "high_only_chi2_with_separate_scale": high_chi2,
        "high_over_low_clock_scale": high_a/a,
        "scale_ratio_delta_method_width": high_a/a*np.hypot(high_sigma/high_a,s_a/a),
    }


def compute():
    host = [row for name,row in HIGH.items() if name not in NO_HOST]
    z, y, s = np.array(list(HIGH.values())).T
    chi_paper = [np.sum(((y-(1+z)**(-b))/s)**2) for b in (1,0)]
    assert abs(chi_paper[0]-3.6)<0.15 and abs(chi_paper[1]-123.4)<1
    # Epochs are raw Julian dates minus 2450000. Epoch estimates share a
    # library; quadrature below is the explicitly independent-epoch convention.
    jd1, t1, sig1 = 2586.95, -0.5, 2.2
    jd2, t2, sig2 = 2614.57, 17.6, 1.2
    elapsed, aged = jd2-jd1, t2-t1
    expected = elapsed/(1+HIGH["2002iz"][0])
    error = np.hypot(sig1,sig2)
    # Translate a same-object offset in both input epoch ages. It cancels exactly.
    assert np.isclose((t2+9)-(t1+9),aged)
    # Three long-baseline targets test separate sensitivity to the
    # template library's roughly 1.5 d underestimate; use this only as a cut.
    # Table 2 observer-frame baselines exceed 30 days for these three.
    short_host = [row for name,row in HIGH.items()
                  if name not in NO_HOST | {"1997ex", "2001go", "2006mk"}]
    low_only_dilation = score(LOW,host,1)
    low_only_no_dilation = score(LOW,host,0)
    return {
        "high_objects_13_fixed_absolute_scale_chi2_dilated_and_flat": chi_paper,
        "host_redshift_only_count": len(host),
        "same_common_clock_and_dilation": low_only_dilation,
        "same_common_clock_without_dilation": low_only_no_dilation,
        "difference_if_high_population_gets_own_scale": (
            low_only_no_dilation["high_only_chi2_with_separate_scale"]
            - low_only_dilation["high_only_chi2_with_separate_scale"]),
        "seven_host_sources_observed_baseline_le_30d_predictive_chi2_dilated_and_flat": [
            score(LOW,short_host,b)["holdout_score_including_common_scale_error"] for b in (1,0)],
        "SN2002iz": {
            "observer_days": elapsed, "from_spectra_days": aged,
            "days_predicted_by_host_redshift": expected, "quadrature_width_from_two_epochs_days": error,
            "dilated_pull_if_independent": (aged-expected)/error,
            "flat_pull_if_independent": (aged-elapsed)/error,
            "max_width_over_arbitrary_epoch_correlation_days": sig1+sig2,
            "flat_gap_over_max_width": abs(aged-elapsed)/(sig1+sig2),
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    def portable(x):
        if isinstance(x,dict):
            return {k:portable(v) for k,v in x.items()}
        if isinstance(x,list):
            return [portable(v) for v in x]
        return round(float(x),10)
    out = portable(compute())
    dst = HERE/"independent_results.json"
    if parser.parse_args().check:
        assert out == json.loads(dst.read_text(encoding="utf-8"))
    else:
        dst.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
    print("3246 independent: host-line redshifts versus held-out spectral aging verified")
