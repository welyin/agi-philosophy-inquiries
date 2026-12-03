"""One paid inter-shell transfer: thermal stability and a finite clock/calorimeter holdout."""
import argparse
from hashlib import sha256
from itertools import product
import json
from math import exp, isclose, log, log1p, sqrt
from pathlib import Path


HERE = Path(__file__).resolve().parent


def read(relative):
    return json.loads((HERE/relative).read_bytes())


def run():
    cfg = read("inputs.json")
    fixture = read(cfg["source_fixture"])
    old = read(cfg["static_endpoints"])
    transfer = read(cfg["source_protocol"])
    meters = read(cfg["old_meter_specification"])
    a, b = (fixture["radii"][k] for k in ("inner","outer"))
    initial, final = (old[k] for k in ("outer_placement","inner_placement"))
    m0, m1 = (s["intermediate_mass"] for s in (initial,final))
    x = lambda r,m: sqrt(1-2*m/r)
    n = lambda m: x(a,m)/x(b,m)
    ta0 = cfg["outer_initial_temperature"]/n(m0)
    tb0 = cfg["outer_initial_temperature"]
    qa, qb = (transfer["active_payment"][k] for k in ("inner_local","outer_local"))
    # The endpoints are the same old pair. Positive amounts here label the
    # opposite comparison to the old outward pulse, not a granted reverse port.
    assert abs(m0+x(b,m0)*qb-qb**2/(2*b)-m1)<1e-13
    assert abs(a*(x(a,m0)-x(a,m1))-qa)<1e-13
    ci, cf = (s["clock_sq"]["center"] for s in (initial,final))
    log_clock = .5*log(cf/ci)
    assert abs(log_clock - log(n(m1)/n(m0)))<1e-13
    chi = x(b,m0)*(1/(a-2*m0)-1/(b-2*m0))
    dq = meters["calorimeter_absolute_error_length"]
    dc = fixture["clock_budget"]["single_endpoint_squared_rate_error"]
    dcapa = cfg["relative_capacity_uncertainty"]
    initial_error = cfg["initial_log_temperature_matching_error"]
    rows = []
    for capacity in cfg["equal_local_capacity_candidates"]:
        def log_mismatch(inner_energy, outer_energy, ca, cb, clock, inner_T):
            return clock+log1p(inner_energy/(ca*inner_T))-log1p(-outer_energy/(cb*tb0))
        central = log_mismatch(qa,qb,capacity,capacity,log_clock,ta0)
        offsets = []
        # Outer T0 and the units relative to it are fixed. Initial mismatch
        # affects both the additive baseline offset and the initial inner T.
        for sa,sb,sqa,sqb,sci,scf,s0 in product((-1,1),repeat=7):
            base=s0*initial_error
            clock=.5*log((cf+scf*dc)/(ci+sci*dc))
            offsets.append(base+log_mismatch(qa+sqa*dq,qb+sqb*dq,
                capacity*(1+sa*dcapa),capacity*(1+sb*dcapa),clock,ta0*exp(base)))
        entropy_change = capacity*(log1p(qa/(capacity*ta0))+log1p(-qb/(capacity*tb0)))
        hessian = chi/tb0 - 2/(capacity*tb0**2)
        def endpoint_entropy(e):
            change_m = x(b,m0)*e-e*e/(2*b)
            inner_energy = 2*change_m/(x(a,m0)+x(a,m0+change_m))
            return capacity*(log1p(inner_energy/(capacity*ta0))+log1p(-e/(capacity*tb0)))
        step = 0.0001
        numerical_hessian = (endpoint_entropy(step)+endpoint_entropy(-step))/step**2
        assert isclose(numerical_hessian,hessian, rel_tol=1e-7)
        assert (hessian<0)==(min(offsets)>0)
        assert (entropy_change<0)==(hessian<0)
        rows.append({"local_capacity_each":capacity,"entropy_second_derivative":hessian,
            "finite_log_redshifted_temperature_ratio":central,
            "error_box_log_ratio": [min(offsets),max(offsets)],
            "conditional_additive_entropy_change":entropy_change})
    return {"old_paid_probability_per_prepared_pair":transfer["source_denominators"]["per_ready_44"],
            "old_paid_probability_per_raw_pair":transfer["source_denominators"]["per_raw_parent"],
            "intermediate_masses":[m0,m1],"local_transferred_energies_inner_outer":[qa,qb],
            "initial_temperatures_inner_outer":[ta0,tb0],"log_clock_change":log_clock,
            "minus_log_clock_slope_per_outer_energy":chi,"equal_capacity_threshold":2/(tb0*chi),
            "examples":rows}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    result=(json.dumps(run(),indent=2)+"\n").encode()
    path=HERE/"results.json"
    if parser.parse_args().check:
        if path.read_bytes()!=result:
            raise SystemExit("Shell thermal check differs")
    else:
        path.write_bytes(result)
    print("2301",sha256(result).hexdigest()[:12])
