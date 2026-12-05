"""A finite transverse force window for a moving, charge-reversed material dipole."""
import argparse
import hashlib
import json
import math
from fractions import Fraction as F
from pathlib import Path


def gamma(beta):
    return 1 / math.sqrt(1 - beta*beta)


def window(beta, half_width, offset_fraction=0.0):
    """a=c=1; offset is the shift divided by the actual half width."""
    scale = gamma(beta)*beta*half_width
    def edge(x):
        return x / math.sqrt(1 + (scale*x)**2)
    return (edge(1 + offset_fraction) + edge(1 - offset_fraction))/2


def direct_average(beta, s, v, half_width, offset):
    # Independent quadrature: scalar from a boosted Coulomb scalar; Maxwell
    # transverse E from the constant-velocity Lienard-Wiechert field.
    def force(time):
        scalar = (1 + (gamma(beta)*beta*time)**2)**-1.5
        electric = (1-beta*beta)/((beta*time)**2 + 1-beta*beta)**1.5
        return s*scalar + v*electric
    intervals = 256
    lo = half_width*(offset-1)
    hi = half_width*(offset+1)
    step = (hi-lo)/intervals
    total = force(lo) + force(hi)
    for i in range(1, intervals):
        total += (4 if i%2 else 2)*force(lo + i*step)
    return total/(3*intervals)


def show(value):
    return round(float(value), 11) + 0.0


def run():
    exact_rows = ((F(0),F(1)), (F(3,5),F(4,5)), (F(4,5),F(3,5)))
    models = {}
    for name, (sc, ve) in {
        "scalar_only":(F(1),F(0)), "vector_only":(F(0),F(1)),
        "mixed":(F(3,5),F(2,5)), "opposite_and_statically_cancelled":(F(1),F(-1))}.items():
        output = []
        for beta, inv_gamma in exact_rows:
            assert beta**2+inv_gamma**2 == 1
            ideal = sc*inv_gamma+ve
            b = float(beta)
            for half, off in ((1,0),(.55,.20),(1.43,-.09)):
                formula = (float(sc)+gamma(b)*float(ve))*window(b,half,off)
                direct = direct_average(b,float(sc),float(ve),half,off)
                assert abs(formula-direct) < 6e-10
            assert abs(direct_average(b,float(sc),float(ve),1,0)-ideal) < 1e-10
            output.append(ideal)
        assert output[2] == 2*output[1]-output[0]
        models[name] = list(map(show,output))
    uncertainty = {}
    for beta,inv_gamma in exact_rows[1:]:
        b = float(beta)
        low = gamma(b)*window(b,1.01,.01)
        high = gamma(b)*window(b,.99,0)
        # Extremal ratios occur at these corners by monotonicity in width and |offset|.
        for w in (.99,1,1.01):
            for off in (-.01,-.004,0,.007,.01):
                assert low-1e-14 <= gamma(b)*window(b,w,off) <= high+1e-14
        retarded = [gamma(b)*t-math.sqrt(1+(gamma(b)*b*t)**2) for t in (-1,1)]
        assert abs(retarded[0]+2/float(inv_gamma)) < 1e-13 and abs(retarded[1]) < 1e-13
        uncertainty[str(beta)] = {"true_to_ideal_force_range":list(map(show,(low,high))),
                                  "retarded_source_times_units_a_over_c":list(map(show,retarded)),
                                  "platform_kinetic_energy_per_rest_energy":show(gamma(b)-1)}
    return {"fixed_source":[{"energy":2,"charge_sign":1},{"energy":2,"charge_sign":-1}],
            "neutral_bank_receives":3, "original_parent_energy":7,
            "beta_in_order":[0,.6,.8], "properly_normalised_window_means":models,
            "clock_and_impact_geometry_each_combined_width_ratio_within_1pct_and_centre_within_1pct":
                uncertainty,
            "linear_holdout_from_static_and_first_velocity":[-1,2],
            "additive_measurement_error_coefficients_prediction_then_including_holdout":[3,4],
            "scope":"Classical, weak, retarded scalar and vector test forces. No claim of gravitation or existing high-speed material."}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    output = (json.dumps(run(),indent=2)+"\n").encode()
    path = Path(__file__).with_name("independent_results.json")
    if cli.parse_args().check:
        if json.loads(path.read_bytes()) != json.loads(output):
            raise SystemExit("2259 independent finite-window mismatch")
    else:
        path.write_bytes(output)
    print("2259 moving scalar and vector probes",hashlib.sha256(output).hexdigest()[:12])
