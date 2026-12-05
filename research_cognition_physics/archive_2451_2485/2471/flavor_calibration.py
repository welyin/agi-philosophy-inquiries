"""Two true Ar recoils calibrate prompt/delayed normalization and flavor coupling."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
M = 37215.0
M_PI = 139.57039
M_MU = 105.6583755
E_PI = (M_PI**2 - M_MU**2)/(2*M_PI)
E_MAX = M_MU/2
HBARC = 197.3269804


def kernels(kev):
    recoil = kev/1000
    endpoint = (recoil + math.sqrt(recoil**2 + 2*M*recoil))/(2*E_MAX)
    prompt = max(0., 1 - recoil/E_PI - M*recoil/(2*E_PI**2))
    def integral(n):
        def tail(j):
            return (1-endpoint**(j+1))/(j+1)
        return tail(n) - recoil/E_MAX*tail(n-1) - M*recoil/(2*E_MAX**2)*tail(n-2)
    if endpoint >= 1:
        return np.array([prompt, 0., 0.])
    i2, i3 = integral(2), integral(3)
    km, ke = 6*i2-4*i3, 12*(i2-i3)
    # Independent direct integral over incident energy and each full spectrum.
    nodes, weights = np.polynomial.legendre.leggauss(12)
    x = endpoint + .5*(1-endpoint)*(nodes+1)
    kernel = 1 - recoil/(E_MAX*x) - M*recoil/(2*(E_MAX*x)**2)
    numerical = [.5*(1-endpoint)*weights@(kernel*flux)
                 for flux in (2*x**2*(3-2*x), 12*x**2*(1-x))]
    assert np.allclose([km,ke], numerical, atol=1e-14, rtol=1e-13)
    return np.array([prompt, km, ke])


def charge_profile_counter(tags, rows):
    radii = np.array([.5, 2., 4., 6.])
    q = np.sqrt(2*M*np.asarray(tags)/1000)/HBARC
    forms = np.sinc(q[:,None]*radii[None,:]/math.pi)
    constraint = np.vstack([np.ones(4), forms[0], forms[2]])
    _, _, vh = np.linalg.svd(constraint, full_matrices=True)
    h = vh[-1]/np.max(abs(vh[-1]))
    if forms[1] @ h < 0:
        h = -h
    base = np.full(4, .25)
    plus, minus = base+.2*h, base-.2*h
    assert min(min(plus), min(minus)) > 0
    assert np.linalg.norm(constraint@(plus-minus)) < 2e-14
    f_mu, f_plus, f_minus = forms@base, forms@plus, forms@minus
    pred_plus = rows[:,0] + rows[:,1]*(f_plus/f_mu)**2
    pred_minus = rows[:,0] + rows[:,1]*(f_minus/f_mu)**2
    assert np.allclose(pred_plus[[0,2]], pred_minus[[0,2]], atol=1e-14, rtol=0)
    assert pred_plus[1]-pred_minus[1] > 1e-9
    du = 2*M/(1000*HBARC**2)
    second_derivative_bound = du**2*max(radii)**4/60
    same_ends_middle_gap_bound = (tags[1]-tags[0])*(tags[2]-tags[1])*second_derivative_bound
    assert abs(f_plus[1]-f_minus[1]) < same_ends_middle_gap_bound
    return dict(shell_radii_fm=radii.tolist(), plus_weights=plus.tolist(), minus_weights=minus.tolist(),
                common_muflavor_form=f_mu.tolist(), plus_delayed_ratio=pred_plus.tolist(),
                minus_delayed_ratio=pred_minus.tolist(), middle_absolute_ratio_difference=pred_plus[1]-pred_minus[1],
                upper_bound_on_middle_form_difference_R6=same_ends_middle_gap_bound)


def calculate():
    tags = [25.,30.,35.]
    spectra = np.array([kernels(t) for t in tags])
    rows = spectra[:,1:] / spectra[:,0:1]
    cal = rows[[0,2]]
    weights = np.linalg.solve(cal.T, rows[1])
    assert min(weights)>0 and np.allclose(weights@cal, rows[1])
    for a,b in ((1.,1.),(.83,1.2),(1.2,.5)):
        ratios = rows @ np.array([a,a*b])
        assert abs(weights @ ratios[[0,2]] - ratios[1]) < 1e-13
    totals = rows.sum(axis=1)
    f = rows[:,1]/totals
    gap, add = f[0]-f[2], f[0]+f[2]
    band = {}
    for eps in (.001, .01):
        band[str(eps)] = [1-2*eps/(gap+eps*add), 1+2*eps/(gap-eps*add)]
        corners = []
        for e1 in (-eps,eps):
            for e2 in (-eps,eps):
                a,ab = np.linalg.solve(cal, totals[[0,2]]*np.array([1+e1,1+e2]))
                corners.append(ab/a)
        assert np.allclose(band[str(eps)], [min(corners), max(corners)])
    target = .1*gap/(2+.1*add)
    return dict(true_recoil_keV=tags, prompt_energy_MeV=E_PI, delayed_endpoint_MeV=E_MAX,
                prompt_recoil_endpoint_keV=1000*2*E_PI**2/(M+2*E_PI),
                energy_ee_keV_central_quench=[t*(.246+.00078*t) for t in tags],
                kernels_prompt_antimu_e=spectra.tolist(), ratio_design_coefficients_a_ab=rows.tolist(),
                determinant_25_35=np.linalg.det(cal), design_condition_2_norm=np.linalg.cond(cal),
                ratios_null=totals.tolist(), normalized_e_fractions=f.tolist(),
                heldout_30_raw_ratio_weights=weights.tolist(),
                heldout_30_normalized_weights=(weights*totals[[0,2]]/totals[1]).tolist(),
                b_closed_bands_for_observed_null_and_each_relative_error=band,
                each_fractional_uncertainty_for_ten_percent_b=target,
                flavor_dependent_profiles=charge_profile_counter(tags, rows))


def rounded(obj):
    if isinstance(obj, dict):
        return {k:rounded(v) for k,v in obj.items()}
    if isinstance(obj, list):
        return [rounded(x) for x in obj]
    return round(float(obj), 11) if isinstance(obj,(float,np.floating)) else obj


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    rendered = json.dumps(rounded(calculate()), indent=2) + "\n"
    target = HERE/"flavor_results.json"
    if args.check:
        if target.read_text(encoding="utf8") != rendered:
            raise SystemExit("flavor calculation changed")
    else:
        target.write_text(rendered, encoding="utf8")
    print("2471 flavor OK", hashlib.sha256(rendered.encode()).hexdigest()[:12])
