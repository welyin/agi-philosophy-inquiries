"""Compare the magnetic moment with a macroscopic determination of alpha."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss


HERE = Path(__file__).resolve().parent


class MomentKernels:
    def __init__(self, order):
        nodes, weights = leggauss(order)
        self.t = (nodes + 1) / 2
        self.weights = weights / 2
        # x=1-t^2 smooths the limit of large virtual momentum.
        self.x = (1 - self.t**2)[:, None]
        self.one_minus_x = self.t[:, None]**2
        self.outer_weights = (2*self.t*self.weights)[:, None]
        # v=t^2/2 integrates the symmetric two halves of the loop parameter.
        self.v = self.t**2 / 2
        self.loop_weights = 2*self.t*self.weights
        self.q2 = self.x**2/self.one_minus_x

    def polarization(self, r, spin):
        v = self.v
        factor = (1-2*v)**2/4 if spin == "scalar" else 2*v*(1-v)
        return np.log1p(self.q2*v*(1-v)/r**2) @ (factor*self.loop_weights)

    def integrate_vertex(self, values):
        return float((self.outer_weights[:, 0]*self.one_minus_x[:, 0]) @ values)

    def cut(self, r, upper=None):
        if upper is not None and upper <= 2*r:
            return 0.0
        beta_max = 1 if upper is None else math.sqrt(1-(2*r/upper)**2)
        beta = beta_max*(1-self.t**2)
        denominator = (1-beta**2)*self.x**2 + 4*r**2*self.one_minus_x
        integrand = beta**4 * self.x**2*self.one_minus_x / (6*denominator)
        return float(self.outer_weights[:, 0] @ integrand @ (2*beta_max*self.t*self.weights))


def compute(data, order):
    grid = MomentKernels(order)
    hall = data["quantum_Hall"]
    impedance = 4e-7*math.pi*hall["old_SI_c"]
    inverse_alpha = 2*hall["RK_ohm"]/impedance
    u_inverse = 2*hall["u_RK_ohm"]/impedance
    coefficients = [sum(terms) for terms in data["ordinary_QED_coefficients"]]
    other = sum(data["hadronic_and_weak"])
    x = 1/(math.pi*inverse_alpha)
    measured = data["trap"]["anomaly"]
    dy_dx = sum(i*c*x**(i-1) for i,c in enumerate(coefficients, 1))
    sigma = math.hypot(dy_dx*x/inverse_alpha*u_inverse,
                       data["trap"]["u"],data["ordinary_theory_uncertainty_working_scale"])

    def prediction(inv, new_c2):
        z = 1/(math.pi*inv)
        return sum(c*z**i for i,c in enumerate(coefficients, 1)) + other + new_c2*z*z

    electron_vp = grid.polarization(1, "dirac")
    assert abs(grid.integrate_vertex(electron_vp)-(119/36-math.pi**2/3)) < 1e-11
    pairs = dict(data["mass_pairs"])
    pairs["optical_infimum_one_finite"] = [data["corner_optical_moment"]**(-.25)]
    relaxed = data["relaxed_charge_case"]
    pairs["optical_match_relaxed_charge"] = [relaxed["mass_ratio"]]*relaxed["copies"]
    rows = {}
    for name,masses in pairs.items():
        charge = relaxed["charge_ratio"] if name=="optical_match_relaxed_charge" else 1.
        total_vp = sum((charge**2*grid.polarization(r, "scalar") for r in masses),
                       np.zeros_like(electron_vp))
        c2 = grid.integrate_vertex(total_vp)
        by_cut = charge**2*sum(grid.cut(r) for r in masses)
        assert math.isclose(c2,by_cut,rel_tol=1e-8,abs_tol=2e-15)
        window = charge**2*sum(grid.cut(r,data["finite_timelike_window_upper_over_me"]) for r in masses)
        chain = grid.integrate_vertex(2*electron_vp*total_vp+total_vp**2)
        central = prediction(inverse_alpha,c2)
        low, high = 135.,139.
        assert prediction(low,c2)>measured>prediction(high,c2)
        for _ in range(60):
            midpoint = (low+high)/2
            if prediction(midpoint,c2)>measured:
                low = midpoint
            else:
                high = midpoint
        fitted = (low+high)/2
        rows[name] = {"mass_ratios_finite":masses,"charge_magnitude":charge,
                      "optical_charge_mass_fourth":sum((charge/r)**4 for r in masses),
                      "C2_scalar_VP":c2,"C2_from_physical_cut":by_cut,
                      "scalar_anomaly":c2*x*x,"finite_cut_anomaly":window*x*x,
                      "double_VP_extra_at_order3":chain*x**3,"predicted_anomaly":central,
                      "measurement_minus_prediction":measured-central,
                      "alpha_inverse_to_fit_trap":fitted,
                      "alpha_inverse_fit_minus_Hall":fitted-inverse_alpha}
    baseline = rows["ordinary"]["measurement_minus_prediction"]
    equal = rows["equal"]["scalar_anomaly"]
    corner = rows["optical_infimum_one_finite"]["scalar_anomaly"]
    assert 0 < corner < rows["equal_optics_distinct_masses"]["scalar_anomaly"] < equal
    return {"hall_inverse_alpha":inverse_alpha,"hall_u_inverse_alpha":u_inverse,
            "ordinary_joint_standard_uncertainty":sigma,
            "ordinary_residual_over_sigma":baseline/sigma,
            "equal_separation_in_ordinary_uncertainty_units":equal/sigma,
            "infimum_separation_in_ordinary_uncertainty_units":corner/sigma,
            "negative_addition_needed_at_3u_even_at_optical_infimum":
                max(0.,corner-baseline-3*sigma),
            "relative_cancellation_at_3u_even_at_infimum":1-(baseline+3*sigma)/corner,
            "rows":rows}


def close(a, b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=8e-8,abs_tol=3e-17)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    options = parser.parse_args()
    inputs = json.loads((HERE/"inputs.json").read_bytes())
    coarse, fine = (compute(inputs,n) for n in inputs["quadrature_orders"])
    assert close(coarse,fine), "quadrature failed to converge"
    dest = HERE/"results.json"
    if options.check:
        assert close(fine,json.loads(dest.read_bytes()))
    else:
        dest.write_text(json.dumps(fine,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print("3351: Hall calibration, trapped electron, two spectral kernels and optical family verified")
