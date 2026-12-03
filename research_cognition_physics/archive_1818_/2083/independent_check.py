"""Binding-energy relocation, two spherical probes and stresses on the probe cut."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def response_at(radius, energy, inner, outer):
    """Gamma in energy units; does not include a probe's own signal."""
    stored = -energy
    if radius < inner:
        return energy, energy, 0.
    if radius > outer:
        return 0., 0., 0.
    denom = outer**3-inner**3
    energy_inside=energy+stored*(radius**3-inner**3)/denom
    traction=stored*radius**3/denom
    return energy_inside+traction, energy_inside, traction


def radial_potential(radius,energy,inner,outer):
    # Angular average for each concentric shell is 1/max(R,r).
    # Units of U are G M_probe/c^2, with common length unit suppressed.
    nodes,weights=np.polynomial.legendre.leggauss(12)
    stored=-energy
    denom=outer**3-inner**3
    bounds=sorted(set([inner,max(inner,min(outer,radius)),outer]))
    gas_integral=0.
    for a,b in zip(bounds,bounds[1:]):
        r=(a+b)/2+(b-a)*nodes/2
        gas_integral+=(b-a)/2*np.dot(weights,6*stored*r*r/(denom*np.maximum(radius,r)))
    boundary=stored/denom*(inner**3/max(radius,inner)-outer**3/max(radius,outer))
    return -(energy/radius+gas_integral+boundary)


def result():
    old=json.loads((HERE.parent/'2077'/'results.json').read_bytes())
    row=old['passive_and_pulsed']
    energy=row['00']['energy_over_g']+row['11']['energy_over_g']-2*row['01']['energy_over_g']
    assert abs(energy+0.50966597014)<2e-11
    inner,outer=0.1,1.0
    samples={}
    for r in [0.05,0.5,0.8,1.5,3.0]:
        gamma, enc, tr=response_at(r,energy,inner,outer)
        dx=1e-6
        deriv=(radial_potential(r+dx,energy,inner,outer)-
               radial_potential(r-dx,energy,inner,outer))/(2*dx)
        assert abs(deriv*r*r-gamma)<2e-8
        samples[str(r)] = {'enclosed_change_over_g':round(enc,10),
                           'traction_term_over_g':round(tr,10),
                           'active_readout_over_g':round(gamma,10)}
    zero=outer/2**(1/3)
    assert abs(response_at(zero,energy,inner,outer)[0])<1e-12
    assert samples['0.8']['active_readout_over_g']*samples['0.8']['enclosed_change_over_g']<0
    return {'a':outer,'b':inner,'compensated_binding_change_over_g':round(energy,10),
            'zero_radius_over_a':round(zero,10),'radial_readers':samples,
            'compact_separate_battery_in_annulus':{'inner_over_g':round(energy,10),'outer_over_g':0.}}


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    data=json.dumps(result(),indent=2)
    path=HERE/'independent_results.json'
    if parser.parse_args().check:
        assert json.loads(path.read_bytes())==json.loads(data)
    else:
        path.write_text(data+'\n',encoding='utf8')
    print(hashlib.sha256(data.encode()).hexdigest()[:12])
