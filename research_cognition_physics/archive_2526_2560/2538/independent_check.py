"""HyperCP printed Tables I–II; angular-channel rather than event-level reanalysis."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

# Momentum GeV/c, Px, Py, Pz (Table I), X, Y, statistical error of Y (Table II).
# No event list or joint covariance is inferred from the printed rows.
ROWS = [
    (139, -.0011, -.0264, -.0059, -.00037, .01191, .00041),
    (152, .0010, -.0325, -.0059, -.00046, .01447, .00038),
    (162, .0014, -.0340, -.0047, -.00038, .01557, .00035),
    (173, -.0006, -.0405, -.0072, -.00074, .01880, .00036),
    (191, -.0005, -.0467, -.0087, -.00123, .02109, .00040)]


def choi(h, r, angle):
    rho = np.diag([h, 1-h, 1-h, h]).astype(complex) / 2
    rho[0, 3] = r * np.exp(-1j * angle) / 2
    rho[3, 0] = rho[0, 3].conjugate()
    return rho


def calculate():
    measurements = []
    scale = .504  # The paper's pi*alpha_Lambda/4 at the time.
    for momentum, px, py, pz, x, y, sd_y in ROWS:
        beam = math.sqrt(px*px + py*py + pz*pz)
        measurements.append({
            "momentum_GeV_c": momentum, "parent_polarization_from_table_I": beam,
            "slope_x": x, "slope_y": y, "slope_y_stat_sd": sd_y,
            "transverse_length_in_original_calibration": math.hypot(x,y)/(scale*beam)})
    # Authors' directly normalized products rather than values fitted with
    # the unit-sphere identity alpha**2 + beta**2 + gamma**2 = 1.
    beta, gamma, old_alpha = -.037, .889, -.458
    r = math.hypot(beta, gamma)
    phase = math.atan2(beta, gamma)
    bell = np.array([1,0,0,np.exp(1j * phase)]) / math.sqrt(2)
    for h in [r, (r+1)/2, 1]:
        rho = choi(h, r, phase)
        assert abs(np.trace(rho)-1) < 1e-13
        assert np.linalg.eigvalsh(rho).min() >= -1e-13
        assert np.allclose(np.trace(rho.reshape(2,2,2,2),axis1=1,axis2=3), np.eye(2)/2)
        assert abs(np.vdot(bell, rho @ bell).real - (h+r)/2) < 1e-12
    y_error_budget = .00090
    required_upper_p = 8*(ROWS[-1][5] - y_error_budget)/math.pi
    conditional_lower = 4*(ROWS[-1][5] - y_error_budget)/(math.pi*.05)
    assert conditional_lower > .5
    return {"printed_momentum_bins":measurements,
            "based_on_published_unconstrained_product_central_values":{
                "transverse_length":r,
                "phase_corrected_F_directional_no_helicity_flip":(1+r)/2,
                "F_directional_permitting_hidden_flip":[r,(1+r)/2],
                "old_alpha_squared_plus_direct_length_squared":old_alpha**2 + r*r},
            "independent_polarimeter_design_at_191_GeV_c":{
                "proposed_total_absolute_slope_error":y_error_budget,
                "threshold_for_parent_upper_bound_using_y_only":required_upper_p,
                "proposed_independently_verified_parent_upper_bound":.05,
                "bound_on_best_directional_Bell_F_with_hidden_flips":conditional_lower},
            "reference":"https://lss.fnal.gov/archive/2004/pub/fermilab-pub-04-347-e.pdf"}


def tidy(x):
    if isinstance(x, float):
        return round(x, 11) or 0.0
    if isinstance(x, dict):
        return {k:tidy(v) for k,v in x.items()}
    if isinstance(x, list):
        return [tidy(v) for v in x]
    return x


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    raw=(json.dumps(tidy(calculate()),indent=2,sort_keys=True)+"\n").encode()
    dest=Path(__file__).with_name("independent_results.json")
    if args.check:
        if dest.read_bytes()!=raw:
            raise SystemExit("stored results differ")
    else:
        dest.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])
