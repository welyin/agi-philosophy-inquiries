"""Cross-calibrate neutron states against a corner cube using the Airy equation."""
import argparse
import hashlib
import json
from decimal import Decimal, localcontext
from math import pi
from pathlib import Path


HERE = Path(__file__).resolve().parent


def airy_zeros(cfg):
    # y(x)=Ai(-x) obeys y''=-xy; coefficients avoid a scipy dependency.
    with localcontext() as ctx:
        ctx.prec = 65
        poly = [Decimal(cfg['Ai_zero_value']), Decimal(cfg['minus_Ai_prime_zero']), Decimal(0)]
        for k in range(205):
            poly.append(-poly[k]/((k+3)*(k+2)))
        def evaluate(x):
            acc = Decimal(0)
            for c in reversed(poly):
                acc = acc*x+c
            return acc
        def bisect(lo, hi):
            left, right = Decimal(lo), Decimal(hi)
            sign = evaluate(left) > 0
            assert sign != (evaluate(right) > 0)
            for _ in range(58):
                mid = (left+right)/2
                if (evaluate(mid) > 0) == sign:
                    left = mid
                else:
                    right = mid
            return float((left+right)/2)
        return [bisect(a,b) for a,b in [('2','3'),('4','4.5'),('5.2','5.8'),('6.5','7'),
                                         ('7.8','8.1'),('8.9','9.2'),('9.95','10.2'),
                                         ('10.9','11.2'),('11.9','12.1')]]


def evaluate():
    cfg=json.loads((HERE/'inputs.json').read_bytes())
    a=airy_zeros(cfg)
    g=cfg['corner_cube_g_m_s2']
    m=cfg['neutron_inertial_mass_kg']
    h=cfg['planck_J_s']
    hbar=h/(2*pi)
    force=m*g
    length=(hbar**2/(2*m*force))**(1/3)
    amplitude=cfg['illustrative_mirror_displacement_m']
    rates=[]
    gaps={}
    for lo, hi in ((1,6),(1,7),(2,9)):
        spacing=a[hi-1]-a[lo-1]
        hz=spacing*force*length/h
        dipole=2*length/spacing**2
        rate=m*(2*pi*hz)**2*amplitude*dipole/hbar
        assert abs(rate/(force*amplitude/hbar)-1)<1e-12
        rates.append(rate)
        gaps[f'{lo}-{hi}']={'frequency_Hz':round(hz,7),'position_matrix_element_um':round(dipole*1e6,8)}
    hz16=gaps['1-6']['frequency_Hz']
    line, width=cfg['2021_reported_16_Hz_and_width']
    repeat, rep_width=cfg['2023_repeat_16_g_and_width']
    high, _, high_plus=cfg['2023_high_pair_single_fitted_g_and_asymmetric_widths']
    assert max(rates)-min(rates)<1e-11
    return dict(length_scale_um=round(1e6*length,7), root_values=[round(x,10) for x in a],
                independently_predicted_lines=gaps, imposed_gravity_from_corner_cube_m_s2=g,
                first_measurement_residual_Hz=round(line-hz16,6),
                residual_in_reported_frequency_widths=round((line-hz16)/width,5),
                repeat16_minus_cube_in_reported_g_widths=round((repeat-g)/rep_width,5),
                common_high_pair_below_cube_in_upper_widths=round((g-high)/high_plus,5),
                predicted_angular_Rabi_rate_at_same_displacement_per_s=round(rates[0],7),
                illustrative_resonant_pi_pulse_time_ms=round(1000*pi/rates[0],6))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    raw=json.dumps(evaluate(),indent=2)+'\n'
    output=HERE/'results.json'
    if parser.parse_args().check:
        assert output.read_text(encoding='utf8')==raw
    else:
        output.write_text(raw,encoding='utf8')
    print(hashlib.sha256(raw.encode()).hexdigest()[:12])
