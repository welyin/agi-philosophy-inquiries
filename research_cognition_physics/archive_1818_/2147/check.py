"""Motion of the original neutral parent with no bare hopping and no remote order register."""
import argparse
import hashlib
import json
from math import cos, pi
from pathlib import Path
import numpy as np


HERE=Path(__file__).resolve().parent


def build(cfg, a, b, phase):
    size=cfg['periodic_cells']
    ep,ec,eb=cfg['onsite_parent_contact_and_link_pair']
    assert eb==cfg['field_unit_energy_K_over_J0']/2
    H=np.diag(np.tile([ep,ec,eb],size)).astype(complex)
    for x in range(size):
        p,c,l=3*x,3*x+1,3*x+2
        next_c=3*((x+1)%size)+1
        for i,j,v in ((p,c,cfg['onsite_birth_g']),(c,l,a),(l,next_c,b*np.exp(1j*phase))):
            H[j,i]=v
            H[i,j]=v.conjugate()
    return H


def symbol(cfg, a, b, k):
    g=cfg['onsite_birth_g']
    ep,ec,eb=cfg['onsite_parent_contact_and_link_pair']
    v=a+b*np.exp(1j*k)
    return np.array([[ep,g,0],[g,ec,v],[0,v.conjugate(),eb]],dtype=complex)


def experiment(cfg,h):
    E,V=np.linalg.eigh(h)
    state=V @ (np.exp(-1j*cfg['clock_duration_hbar_over_J0']*E)*V[0].conj())
    return E,state


def evaluate():
    cfg=json.loads((HERE/'inputs.json').read_bytes())
    M=cfg['periodic_cells']
    g=cfg['onsite_birth_g']
    ep,ec,eb=cfg['onsite_parent_contact_and_link_pair']
    mats=[cfg['assisted_single_material_hops'], cfg['competing_hops_same_zero_momentum_spectrum']]
    out=[]
    curves=[]
    for a,b in mats:
        E,state=experiment(cfg,build(cfg,a,b,0))
        ks=2*pi*np.arange(M)/M
        bands=np.array([np.linalg.eigvalsh(symbol(cfg,a,b,k)) for k in ks])
        assert np.allclose(np.sort(bands.flatten()),E)
        for k,levels in zip(ks,bands):
            gap= a*a+b*b+2*a*b*cos(k)
            assert np.max(abs((levels-ep)*((levels-ec)*(levels-eb)-gap)-g*g*(levels-eb)))<1e-10
        e=bands[0,0]
        dF=(e-ec)*(e-eb)-(a+b)**2+(e-ep)*(2*e-ec-eb)-g*g
        curvature=-2*a*b*(e-ep)/dF
        curves.append(curvature)
        assert abs((np.linalg.eigvalsh(symbol(cfg,a,b,0.001))[0]-e)*2.e6-curvature)<1e-6
        probs=abs(state)**2
        out.append(dict(a=a,b=b,zero_momentum_levels=[round(float(x),10) for x in bands[0]],
                        first_allowed_momentum_low_band_shift=round(float(bands[1,0]-e),10),
                        low_band_curvature_in_repeated_cell_family=round(float(curvature),10),
                        parent_probability_anywhere=round(float(sum(probs[::3])),11),
                        parent_probability_at_0=round(float(probs[0]),11),
                        parent_probability_at_1=round(float(probs[3]),11),
                        both_charged_at_same_site_probability=round(float(sum(probs[1::3])),11),
                        separated_pair_probability=round(float(sum(probs[2::3])),11)))
    a,b=mats[0]
    _,reference=experiment(cfg,build(cfg,a,b,0))
    phases=[]
    for sign in (1,-1):
        phase=sign*2*pi/M
        _,state=experiment(cfg,build(cfg,a,b,phase))
        d=np.repeat(np.exp(1j*phase*np.arange(M)),3)
        assert np.max(abs(state-d*reference))<2e-13
        phases.append(state)
    x=cfg['position_for_partner_comparison']
    i=3*x
    bell=abs(phases[0][i]+phases[1][i])**2/(4*abs(reference[i])**2)
    assert abs(bell-cos(2*pi*x/M)**2)<1e-12
    return dict(all_prepared_original_parents=out,
                curvature_ratio=round(float(curves[1]/curves[0]),10),
                same_all_position_and_internal_role_statistics_competitor=True,
                selected_station=x, conditional_original_Bell_fidelity=round(float(bell),10),
                unselected_joint_at_station_and_Bell=round(float(bell*abs(reference[i])**2),11))


if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--check',action='store_true')
    raw=json.dumps(evaluate(),indent=2)+'\n'
    file=HERE/'results.json'
    if args.parse_args().check:
        assert file.read_text(encoding='utf8')==raw
    else:
        file.write_text(raw,encoding='utf8')
    print(hashlib.sha256(raw.encode()).hexdigest()[:12])
