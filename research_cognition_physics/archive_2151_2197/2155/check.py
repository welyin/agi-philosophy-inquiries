"""One H:L^2: contact on an independently specified ultrastatic round three-sphere."""
import argparse
import hashlib
import json
import math
from fractions import Fraction as F
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT_SCALE = 10**22


def rat_pair(values):
    return tuple(F(str(z)) for z in values)


def sqrt_at(z):
    y = math.isqrt(z.numerator * ROOT_SCALE**2 // z.denominator)
    return F(y,ROOT_SCALE), F(y+1,ROOT_SCALE)


def outward(lo, hi, digits=10):
    unit = 10**digits
    return [math.floor(lo*unit)/unit,math.ceil(hi*unit)/unit]


def finite_window_bound(mass, xi, cfg):
    """Rational enclosures for detuning, coupling, finite Dyson remainder and probability."""
    a0,a1 = rat_pair(cfg['first_radius_bounds'])
    t0,t1 = rat_pair(cfg['pulse_time_bounds'])
    k0,k1 = rat_pair(cfg['flat_amplitude_bounds'])
    pi0,pi1 = rat_pair(cfg['pi_bounds'])
    m0,m1 = rat_pair(mass)
    att = F(cfg['attenuated_pulse'])
    xih = F(15,8)+4*xi
    vol0,vol1 = 2*pi0**2*a0**3, 2*pi1**2*a1**3
    oh0 = sqrt_at(m0**2+3+6*xih/a1**2)[0]
    oh1 = sqrt_at(m1**2+3+6*xih/a0**2)[1]
    gl = []
    gu = []
    for n in range(cfg['maximum_shell']+1):
        shift = n*(n+2)+6*xi
        w0 = sqrt_at(m0**2+shift/a1**2)[0]
        w1 = sqrt_at(m1**2+shift/a0**2)[1]
        gl.append((n+1)*k0/(4*w1*sqrt_at(vol1*oh1)[1]))
        gu.append((n+1)*k1/(4*w0*sqrt_at(vol0*oh0)[0]))
        if n == 1:
            # Use the squared gap and its positive denominator to keep the common mass correlated.
            num0 = 3*(1-m1**2)-F(3,4)/a0**2
            num1 = 3*(1-m0**2)-F(3,4)/a1**2
            det_abs = max(abs(num0),abs(num1))/(oh0+2*w0)
    z = det_abs*t1/2
    x = att*t1*sqrt_at(sum(g*g for g in gu))[1]
    assert z < 1 and x < 1
    tail = x**3/(6*(1-x*x/20))
    lower_amplitude = max(0, att*t0*gl[1]*(1-z*z/6) - tail)
    upper_amplitude = att*t1*gu[1]+tail
    return dict(coupling_norm_time_upper=outward(0,x)[1],
                maximum_abs_detuning=outward(0,det_abs)[1],odd_order_tail_upper=outward(0,tail)[1],
                all_parent_probability=outward(lower_amplitude**2,upper_amplitude**2))


def star(mass, xi, radius, kappa, cutoff, duration):
    inva2 = radius**-2
    volume = 2*math.pi**2*radius**3
    omega_h = math.sqrt(mass**2+3+6*(15/8+4*xi)*inva2)
    ns = np.arange(cutoff+1)
    omega = np.sqrt(mass**2+(ns*(ns+2)+6*xi)*inva2)
    links = (ns+1)*kappa/(4*omega*math.sqrt(volume*omega_h))
    h = np.diag([0.,*(2*omega-omega_h)])
    h[0,1:] = links
    h[1:,0] = links
    energy, vec = np.linalg.eigh(h)
    unitary = (vec * np.exp(-1j*duration*energy)) @ vec.T
    assert np.max(abs(unitary.T-unitary)) < 1e-13
    assert np.max(abs(unitary.conj().T @ unitary - np.eye(len(h)))) < 2e-12
    return omega_h,omega,links,unitary


def rnd(x):
    return round(float(x),12)


def run():
    cfg = json.loads((HERE/'inputs.json').read_bytes())
    old = json.loads((HERE.parent/'../archive_1855_1892/1867/results.json').read_bytes())
    previous = json.loads((HERE.parent/'2151/results.json').read_bytes())
    m = old['mass_benchmark']
    assert previous['mass_light'] == old['enclosed']['outer_mass']
    M2 = m*m+3
    gap = 3*(1-m*m)
    c = 15/8
    shells = cfg['resonance_shells']
    aa = [math.sqrt((4*n*(n+2)-6*c)/gap) for n in shells]
    x = [a**-2 for a in aa]
    weight = (x[2]-x[1])/(x[0]-x[1])
    kappa = cfg['flat_amplitude']
    out = {}
    for name, xi in [('first',0),('shifted',1)]:
        rows = []
        transformed = []
        for n,a in zip(shells,aa):
            V = 2*math.pi**2*a**3
            R = 6/a**2
            oh,omega,links,u = star(m,xi,a,kappa,cfg['maximum_shell'],cfg['pulse_duration'])
            assert abs(oh-2*omega[n]) < 1e-13
            d = (n+1)**2
            g2 = float(links[n]**2)
            y = 32*V*g2/d
            z = y**(-2/3)
            assert math.isclose(y,kappa**2/omega[n]**3,rel_tol=1e-13)
            from_flat = ((kappa*kappa/y)**(2/3)-M2/4)*2*a*a/3
            assert abs(from_flat - (c+4*xi)) < 1e-10
            p = abs(u[n+1,0])**2
            assert abs(p-abs(u[0,n+1])**2) < 1e-13
            rows.append(dict(n=n,radius=rnd(a),volume=rnd(V),scalar_curvature=rnd(R),multiplicity=d,
                             heavy_energy=rnd(oh),each_light_energy=rnd(omega[n]),
                             resonant_shell_strength=float(format(g2,'.12g')),normalized_rate_y=rnd(y),
                             y_to_minus_two_thirds=rnd(z),finite_selected_shell=rnd(p),
                             nearest_other_pair_energy_gap=rnd(min(2*(omega[n]-omega[n-1]),2*(omega[n+1]-omega[n]))),
                             finite_return_of_one_real_double_mode=rnd(p/d),
                             finite_other_shells=rnd(sum(abs(u[1:,0])**2)-p),finite_parent=rnd(abs(u[0,0])**2)))
            transformed.append(z)
        b = (transformed[0]-transformed[1])/(x[0]-x[1])
        intercept = transformed[0]-b*x[0]
        khat = (M2/(4*intercept))**.75
        xih = (2/3)*b*khat**(4/3)
        predicted_z = weight*transformed[0]+(1-weight)*transformed[1]
        assert abs(predicted_z-transformed[2]) < 5e-13
        assert abs(khat-kappa) < 1e-12 and abs(xih-(c+4*xi)) < 5e-12
        curv = [6*u for u in x]
        def modified_contact(r):
            t = (r-curv[2])/cfg['curvature_bump_halfwidth']
            bump = 0. if abs(t)>=1 else math.exp(1-1/(1-t*t))
            return kappa*(1+0.1*bump)
        assert [modified_contact(r)/kappa for r in (0.,*curv)] == [1.,1.,1.,1.1]
        for n,a in zip(shells,aa):
            r = 6/a**2
            # Even a known flat contact cannot fix a curvature-dependent vertex.
            old_oh2 = M2+c*r
            new_oh2 = M2+(c+4)*r
            alternate = kappa*(new_oh2/old_oh2)**0.75
            assert math.isclose(kappa**2/(old_oh2/4)**1.5,alternate**2/(new_oh2/4)**1.5)
        out[name] = dict(shells=rows,
                         two_radius_inverse=dict(flat_abs_amplitude=rnd(khat),xi_H=rnd(xih),xi_L=rnd((xih-c)/4)),
                         third_predicted_y=rnd(predicted_z**(-1.5)),
                         alternative_third_y=rnd(1.21*predicted_z**(-1.5)),
                         first_radius_finite_certificate=finite_window_bound(previous['mass_light'],xi,cfg))
    first = out['first']['first_radius_finite_certificate']['all_parent_probability']
    second = out['shifted']['first_radius_finite_certificate']['all_parent_probability']
    assert first[0] > second[1]
    mlow,mhigh = old['enclosed']['outer_mass']
    outward_a = []
    for n in shells:
        diff = 4*n*(n+2)-6*F(15,8)
        low = sqrt_at(diff/(3*(1-F(str(mlow))**2)))[0]
        high = sqrt_at(diff/(3*(1-F(str(mhigh))**2)))[1]
        outward_a.append(outward(low,high,9))
    return dict(old_mass_interval=[mlow,mhigh],nominal_flat_mass=rnd(m), resonance_radius_enclosures=outward_a,
                finite_all_parent_probability_gap_attenuated=rnd(first[0]-second[1]),
                first_two_to_third_x1_weight=rnd(weight),
                two_material_hypotheses=out)


if __name__ == '__main__':
    flags = argparse.ArgumentParser()
    flags.add_argument('--check',action='store_true')
    target = HERE/'results.json'
    data = (json.dumps(run(),ensure_ascii=False,indent=2)+'\n').encode()
    if flags.parse_args().check:
        assert data == target.read_bytes(), 'frozen result differs'
    else:
        target.write_bytes(data)
    print('2155 '+hashlib.sha256(data).hexdigest()[:12])
