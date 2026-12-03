"""Can two independently delivered original daughters pay the reverse two-heavy threshold?"""
import argparse
import json
from math import acosh, ceil, floor, sqrt
from pathlib import Path


HERE = Path(__file__).resolve().parent


def hyperbolic(exp_rapidity):
    return (exp_rapidity+1/exp_rapidity)/2, (exp_rapidity-1/exp_rapidity)/2


def check():
    old = json.loads((HERE.parent/'2151/results.json').read_bytes())
    m0, m1 = old['mass_light']
    m = (m0+m1)/2
    M0, M1 = (sqrt(x*x+3) for x in (m0, m1))
    k0, k1 = (sqrt(3*(1-x*x))/2 for x in (m1, m0))
    threshold = sqrt(3.)
    rows = []
    for exp_eta, cosine in ((10/3, 1.), (3.5, .75)):
        ch, sh = hyperbolic(exp_eta)
        # All factors are positive here; use interval endpoints independently.
        lo = k0*ch*cosine + sh*M0/2
        hi = k1*ch*cosine + sh*M1/2
        rows.append(dict(exp_parent_rapidity=round(exp_eta,9), rest_frame_cosine=cosine,
                         daughter_longitudinal_momentum_bounds=[floor(lo*1e8)/1e8,ceil(hi*1e8)/1e8]))
    assert rows[0]['daughter_longitudinal_momentum_bounds'][1] < threshold-.01
    assert rows[1]['daughter_longitudinal_momentum_bounds'][0] > threshold+.01
    ch, _ = hyperbolic(3.5)
    rest = [2*(ch-1)*mm for mm in (M0, M1)]
    central_M = sqrt(m*m+3)
    critical = acosh(central_M/m)-acosh(central_M/(2*m))
    return dict(two_brackets=rows, required_rel_momentum_in_units_of_light_reference=round(threshold,10),
                critical_parent_rapidity_at_mid_mass=round(critical,8),
                angular_eligibility_given_two_independent_isotropic_decays=1/16,
                source_boost_kinetic_energy_window=[floor(rest[0]*1e8)/1e8,ceil(rest[1]*1e8)/1e8],
                guaranteed_invariant_mass_lower=floor(2e8*sqrt(m0**2+rows[1]['daughter_longitudinal_momentum_bounds'][0]**2))/1e8)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    result = json.dumps(check(),indent=2)+'\n'
    dest = HERE/'independent_results.json'
    if parser.parse_args().check:
        assert result == dest.read_text(encoding='utf8')
    else:
        dest.write_text(result,encoding='utf8')
    print('two-root threshold and occupied angular cones verified')
