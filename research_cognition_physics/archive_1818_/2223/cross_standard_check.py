"""An old-SI force comparison built solely from separately printed measurements."""
import argparse
from fractions import Fraction as F
import importlib.util
import itertools
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
# The physical units of the following mantissas are stated in cross_standard.md.
RECOIL = (F("4.5913592729"), F(".0000000057"))
RB_MASS = (F("86.909180520"), F(".000000015"))
COUNT = (F("6.02214076"), F(".00000012"))
WEIGH = (F("6.6260688"), F(".0000020"))
SI_MASS = (F("27.97697009"), F(".00000015"))
SCALE_ALLOWANCE = F("0.000000004")


def interval(item):
    value, width = item
    return value-width, value+width


def estimation(recoil, rb, count, weigh):
    # h/m (10^-9) * Ar_Rb * 10^-3 kg/mol / (NA * 10^23) -> h * 10^-34
    silicon_h = recoil*rb/count/10
    return silicon_h, silicon_h/weigh


def charge_extension(zlo,zhi):
    spec = importlib.util.spec_from_file_location("accepted2222",HERE.parent/"2222"/"check.py")
    archive = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(archive)
    corners = set()
    for signs in itertools.product((-1,1),repeat=2):
        corners.update(archive.corners(archive.boundaries(("Rb","Sr","KR"), signs, True)))
    charge = []
    silicon_eta = []
    for b,c in corners:
        for z,mu,abar,rb_sign in itertools.product((zlo,zhi),interval(SI_MASS),
                                                   (F("28.000040"),F("28.000047")),(-1,1)):
            rb_b,rb_z = archive.coords("Rb87",rb_sign)
            rb_factor = 1+b*rb_b+c*rb_z
            q_si = mu*(z*rb_factor-1)-b*abar-14*c
            charge.append(q_si)
            for signs in itertools.product((-1,1),repeat=2):
                factors = []
                for iso,sign in zip(("Si29","Si28"),signs):
                    A,Z,m,dm = archive.MASS[iso]
                    factors.append(1+(b*A+c*Z+q_si)/(F(m)+sign*F(dm)))
                assert all(v>0 for v in factors)
                silicon_eta.append(2*(factors[0]-factors[1])/sum(factors))
    assert max(charge)<F("0.001")
    return {"lambda_in_u_times_g_outer":[min(charge),max(charge)],
            "Si29_minus_Si28_eta_outer":[min(silicon_eta),max(silicon_eta)]}


def run():
    h,z = estimation(*(x[0] for x in (RECOIL,RB_MASS,COUNT,WEIGH)))
    central = z-1
    ratios = [estimation(*xs)[1]/(1+adjust) for xs in itertools.product(
                  interval(RECOIL),interval(RB_MASS),interval(COUNT),interval(WEIGH))
              for adjust in (-SCALE_ALLOWANCE,SCALE_ALLOWANCE)]
    lo,hi = min(ratios),max(ratios)
    fixed = F("0.001")/SI_MASS[0]
    missed = (1+fixed)/hi-1
    assert lo<1<hi<1+fixed and missed>F("0.00003")
    return {"xr_molar_recoil_h_units_of_1e_minus34":h,
            "si_over_rubidium_factor_minus_one":central,
            "rectangular_factor_minus_one_allowing_scale_update":[lo-1,hi-1],
            "fixed_family_only_predicted_fractional_excess":fixed,
            "unmodeled_multiplicative_shift_needed_at_least":missed,
            "family_only_lambda_u_times_g":[(lo-1)*max(interval(SI_MASS)),(hi-1)*max(interval(SI_MASS))],
            "family_plus_baryon_and_proton_count":charge_extension(lo,hi)}


def clean(value):
    if isinstance(value,dict):
        return {k:clean(v) for k,v in value.items()}
    if isinstance(value,list):
        return [clean(v) for v in value]
    return float(format(float(value),".12g"))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    results=clean(run())
    if parser.parse_args().check:
        assert json.loads((HERE/"cross_standard_results.json").read_bytes()) == results
        print("2223 cross-standard verified recoil, atom counting, rubidium gravity and three composition forces.")
    else:
        print(json.dumps(results,indent=2))
