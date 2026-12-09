"""Two independent binary timing systems; corrections are not reused as observations."""
import argparse
import itertools
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def span(items):
    return [min(items), max(items)]


def endpoints(pair):
    return [pair[0]-pair[1],pair[0]+pair[1]]


def response(period, frequency, fdot, mass, units):
    power = 4*math.pi**2 * units["moment_unit_kgm2"]*frequency*(-fdot)
    mass_loss = power/units["c_m_s"]**2
    drift = 2*period*mass_loss/(mass*units["solar_mass_kg"])
    return power, mass_loss, drift/units["one_fs_s"]


def run():
    d = load(HERE/"inputs.json")
    u, s, a, b = d["conventions"],d["solar"],d["double"],d["J1012"]
    old = load(HERE/s["archive_inputs"])
    fit = old["solar_fits"][s["fit"]]
    solar = span([(i-w-v)/p-r for i,w,v,p,r in itertools.product(old["solar_infall"],fit["wind"],
                fit["v"],old["photon_flux_scale"],old["pp_to_photon_flux"])])
    marg = load(HERE/s["archive_results"])["constant_common_drift_boxes"]["1_published_lunar_width"][s["fit"]]
    pa = a["period_days"]*u["day_s"]
    fa = a["spin_Hz"]
    fdot = a["spin_derivative_obs_Hz_s"] + fa*a["external_orbital_term_fs_s"]*u["one_fs_s"]/pa
    power, mdot, sa = response(pa,fa,fdot,a["total_mass_solar"],u)
    sa_box = [sa*i for i in a["I45_range"]]
    sa_mid = sum(sa_box)/2
    intrinsic, intrinsic_err = a["intrinsic_orbital_fs_s"]
    qa, e_lo, e_hi = a["GW_template_fs_s"]
    ra = intrinsic-qa
    ra_box = [ra-intrinsic_err-e_hi,ra+intrinsic_err+e_lo]
    independent_weight = span([r/score for r,score in itertools.product(ra_box,sa_box)])
    assert independent_weight[0]<0 and independent_weight[1]>1
    products = [rate*amp for rate,amp in itertools.product(solar,sa_box)]
    pb = b["period_days"]*u["day_s"]
    ps = b["spin_period_s"]
    def second_score(pdot,mc,q):
        return response(pb,1/ps,-pdot/ps**2,mc*(1+q),u)[2]
    sb = second_score(b["intrinsic_spin_Pdot"][0],b["companion_mass_solar"][0],b["mass_ratio"][0])
    sb_width = span([second_score(*v) for v in itertools.product(endpoints(b["intrinsic_spin_Pdot"]),
                    endpoints(b["companion_mass_solar"]),endpoints(b["mass_ratio"]))])
    qb = b["GW_template_fs_s"][0]
    rb, rb_error = b["published_excess_fs_s"]
    assert math.isclose(b["intrinsic_orbital_fs_s"][0]-qb,rb,abs_tol=1e-12)
    ratio = qb/qa
    contrast = rb-ratio*ra
    # Numerator is a subtraction of published excesses. Keep the template ratio per se fixed here.
    contrast_interval = [rb-rb_error-ratio*ra_box[1],rb+rb_error-ratio*ra_box[0]]
    rows = []
    for ib in b["I45_examples"]:
        denominator = ib*sb-ratio*sa_mid
        den_box = [ib*sb_width[0]-ratio*sa_box[1],ib*sb_width[1]-ratio*sa_box[0]]
        assert den_box[0]>0
        rows.append(dict(J1012_I45_hypothesis=ib,unit_response_fs_s=ib*sb,
                         gain_cancelled_response_fs_s=denominator,
                         conditional_spin_weight_center=contrast/denominator,
                         conditional_spin_weight_one_width_outer_box=span([x/y for x,y in itertools.product(
                             contrast_interval,den_box)]),
                         fixed_G_solar_transferred_J1012_fs_s=span([v*x*ib for v,x in itertools.product(
                             solar,sb_width)])))
    return dict(old_solar_marginal_weight_box=marg["photon_response_if_differential_residual_zero"],
                fixed_G_solar_weight_box=solar,
                A_intrinsic_frequency_derivative_Hz_s=fdot,
                A_spin_power_W_per_I45=power,A_mass_loss_magnitude_kg_s_per_I45=mdot,
                A_unit_spin_term_fs_s_per_I45=sa,A_unit_weight_term_fs_s_box=sa_box,
                A_prefit_solar_transfer_fs_s=span(products),A_intrinsic_minus_GW_fs_s=ra,
                A_intrinsic_minus_GW_marginal_box_fs_s=ra_box,A_spin_weight_from_binary_box=independent_weight,
                half_minimum_unit_shift_fs_s=sa_box[0]/2,
                J1012_unit_spin_term_fs_s_per_I45=sb,J1012_per_I45_input_box=sb_width,
                common_GW_template_ratio=ratio,cancelled_excess_fs_s=contrast,
                cancelled_excess_one_width_fs_s=contrast_interval,J1012_cases=rows)


def agree(v,w):
    if isinstance(v,dict):
        return v.keys()==w.keys() and all(agree(x,w[k]) for k,x in v.items())
    if isinstance(v,list):
        return len(v)==len(w) and all(agree(x,y) for x,y in zip(v,w))
    return math.isclose(v,w,rel_tol=1e-12,abs_tol=1e-30)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    result=run()
    if parser.parse_args().check:
        assert agree(result,load(HERE/"results.json"))
        print("3077 solar weight transfer, two spin losses and radiation cancellation checked")
    else:
        print(json.dumps(result,indent=2))
