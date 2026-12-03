"""One finite heat transfer, its KG stress trace and an independently readable boundary."""
import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import json
from math import ceil, log, log1p, sqrt, pi
from pathlib import Path


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE/path).read_text(encoding="utf-8"))


def conditional_stock(n, addresses):
    counts = Counter()
    for a in range(1, n):
        for h in range(n):
            word = tuple(x != h and (a & (x ^ h)).bit_count() % 2 == 0 for x in addresses)
            counts[word] += 1
    cold0 = counts[(False, False, False, False)]
    cold1 = counts[(False, False, False, True)]
    return cold0, cold1, Fraction(cold1, cold0+cold1), Fraction(cold0+cold1, n*(n-1))


def entropy(p):
    return -p*log(p) - (1-p)*log1p(-p)


def relative_entropy(p, q):
    return p*log(p/q) + (1-p)*log((1-p)/(1-q))


def mode(m, k, s):
    w = sqrt(m*m+(k/(1+s))**2)
    return 2*w, 2*k*k/((1+s)**3*w)


def released(m, k, inertia, duration, steps):
    dt = duration/steps
    s, velocity = 0.0, 0.0
    initial_energy, force0 = mode(m, k, s)
    for _ in range(steps):
        _, force = mode(m, k, s)
        half = velocity + dt*force/(2*inertia)
        s += dt*half
        energy, force = mode(m, k, s)
        velocity = half + dt*force/(2*inertia)
    mechanical = inertia*velocity**2/2
    assert abs(energy+mechanical-initial_energy)<3e-9
    r = duration**2/(2*inertia)
    assert 0 <= r*force0-log1p(s) <= (r*force0)**2
    return {"fractional_displacement":s, "log_volume":log1p(s), "wall_kinetic":mechanical,
            "field_energy_loss":initial_energy-energy,
            "velocity_in_s_per_natural_time":velocity, "initial_generalized_force":force0}


def calculate():
    c = read("inputs.json")
    stock = read(c["stock"])["known_stock"]
    n, paid = stock["N"], stock["K"]
    assert n == 128 and paid == 63
    addresses = c["cold_monitor_addresses"] + [c["cold_destination"]]
    assert addresses[0] ^ addresses[1] ^ addresses[2] == addresses[-1]
    cold0, cold1, pc, keep = conditional_stock(n, addresses)
    ph = Fraction(paid, n)
    plus, minus = ph*(1-pc), pc*(1-ph)
    assert pc == Fraction(3,65) and keep == Fraction(65,508)
    assert plus-minus == ph-pc
    m = c["rest_mass_KG"]
    q = next(row["q"] for row in read(c["geometry"])["rows"] if abs(row["q"]-.1)<1e-12)
    kx, ky = 1/(1+q), 1
    (ex, fx), (ey, fy) = (mode(m, k, 0) for k in (kx, ky))
    gap = ey-ex
    frozen = read(c["material"])
    assert abs(gap-frozen["delivered_line"]) < 1e-10
    assert all(abs(v-w) < 1e-10 for v,w in zip((ex,ey),frozen["native_energies"]))
    coeff = 1+4*m*m/(ex*ey)
    assert abs(fy-fx-coeff*gap) < 1e-14
    bc, bh = (log(float((1-p)/p))/gap for p in (pc,ph))
    assert abs(log(float(plus/minus)) - (bc-bh)*gap)<1e-13
    ph, pc = float(ph), float(pc)
    rates = {}
    for eta in c["connector_activation_fractions"]:
        heat = eta*gap*(ph-pc)
        post = pc+eta*(ph-pc)
        ds = entropy(post)-entropy(pc)
        rel = relative_entropy(post,pc)
        assert abs(ds-bc*heat+rel)<2e-15
        rates[str(eta)] = {"plus":float(plus)*eta,"minus":float(minus)*eta,
                "actual_unchanged":1-eta*float(plus+minus),"cold_energy_gain":heat,
                "hot_energy_gain":-heat,"cold_marginal_entropy_gain":ds,
                "cold_relative_entropy":rel,"cold_force_change_vector":[-eta*(ph-pc)*fx,eta*(ph-pc)*fy,0.0],
                "cold_initial_inertia_times_log_volume_acceleration_change":coeff*heat}
    inertia, duration = c["generalized_inertia_each_axis"], c["wall_free_evolution_time"]
    rad = duration**2/(2*inertia)
    a, b = (released(m,k,inertia,duration,1024) for k in (kx,ky))
    for coarse, k in zip((a,b), (kx,ky)):
        assert abs(coarse["log_volume"]-released(m,k,inertia,duration,2048)["log_volume"])<2e-10
    delta_log = b["log_volume"]-a["log_volume"]
    analytic_error = rad**2*max(fx,fy)**2
    qualified = c["finite_error_contract"]
    slab = qualified["strain_slab"]
    lipschitz = qualified["force_lipschitz_on_strain_slab_KG"]
    assert 3*mode(m,max(kx,ky),-slab)[1]/(1-slab) < lipschitz
    distortion = rad*qualified["unmodelled_force_vector_L1_per_history_KG"]/(1-rad*lipschitz)
    assert rad*max(fx,fy)+distortion < slab
    systematic = 2*distortion/(1-slab) + qualified["differential_log_volume_readout"]
    population_floor = ph-pc - 2*qualified["one_role_local_population_error"]
    assert abs(delta_log-rad*coeff*gap)<analytic_error
    assert population_floor*(rad*coeff*gap-analytic_error)-systematic > 0
    return {
        "preparation":{"address_word":addresses,"three_empty_and_target_low_high_counts":[cold0,cold1],
                       "cold_herald":str(keep),"hot_population":str(Fraction(paid,n)),
                       "cold_population":str(Fraction(cold1,cold0+cold1)), "mean_ready_cold_batches":float(1/keep),
                       "paid_rungs_per_two_complete_stocks":2*paid},
        "thermal":{"cold_beta":bc,"hot_beta":bh,"positive_probability":str(plus),"negative_probability":str(minus),
                   "up_over_down":float(plus/minus),"endpoint_entropy_per_force_slope_cold_hot":[bc/coeff,bh/coeff],
                   "entropy_slope_ratio":bc/bh,
                   "two_time_ratio_range_without_product_lower":ph/pc,
                   "two_time_ratio_range_without_product_upper":"unbounded"},
        "equation_of_state":{"low_high_energies":[ex,ey],"gap":gap,"low_high_dilation_forces":[fx,fy],
                             "force_per_absorbed_heat":coeff,"force_change_per_forward_event":fy-fx},
        "actual_gate":rates,
        "finite_radar":{"mode_x":a,"mode_y":b,"r":rad,
            "trace_identity_log_volume_prediction_per_forward":rad*coeff*gap,
            "numerical_per_forward":delta_log,"analytic_absolute_finite_time_error_per_forward":analytic_error,
            "qualified_other_absolute_error_on_comparison":systematic,
            "bounded_IID_example":{"range_width_per_trial":0.0073,"two_mean_sampling_halfwidth":0.000015,
                "failure_probability":0.01,
                "samples_per_arm":ceil(0.0073**2*log(2/0.01)/0.000015**2)},
            "full_exchange_mean_differential_log_volume":(ph-pc)*delta_log,
            "lower_bound_including_all_registered_errors":population_floor*(rad*coeff*gap-analytic_error)-systematic,
            "full_exchange_mean_differential_log_area_xy_xz_yz":
                [(ph-pc)*delta_log,-(ph-pc)*a["log_volume"],(ph-pc)*b["log_volume"]],
            "upper_physical_face_speed_in_c_units_with_baseline_periods_2pi":
                max(2*pi*(1+q)*a["velocity_in_s_per_natural_time"],2*pi*b["velocity_in_s_per_natural_time"])}
    }


def rounded(x):
    if isinstance(x,dict):
        return {k:rounded(v) for k,v in x.items()}
    if isinstance(x,list):
        return [rounded(v) for v in x]
    return float(f"{x:.11g}") if isinstance(x,float) else x


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    data = rounded(calculate())
    body = json.dumps(data,ensure_ascii=False,indent=2)+"\n"
    if ap.parse_args().check:
        assert data == read("results.json"), "stored results differ"
    else:
        (HERE/"results.json").write_text(body,encoding="utf-8")
    print("1882 verified", hashlib.sha256(body.encode()).hexdigest()[:12])
