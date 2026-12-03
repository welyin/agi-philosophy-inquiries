"""Same physical link flux, charged matter orbit, and two calibrated pulse operators."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def free_hamiltonian(cfg):
    size=cfg['material_line_sites']
    f=cfg['field_unit_energy_K']/2
    strings=np.tri(size,dtype=int)
    for n, state in enumerate(strings,1):
        charges=np.diff(np.r_[0,state,0])
        assert abs(charges[0]) == 1 and charges[n] == -charges[0]
        assert np.count_nonzero(charges) == 2
        assert state @ state == n
    assert np.all(np.sum(abs(np.diff(strings,axis=0)),axis=1)==1)
    # Express all entries in the energy of one occupied link.
    X=np.diag(strings.sum(axis=1))
    B=np.diag([1]+[0]*(size-2)+[-1])
    S=np.diag(np.ones(size-1),-1)
    t=cfg['calibrated_t_over_f']
    H=-t*(S+S.T)+X
    return f,t,X,B,S,H


def finite_pulse(h, potential, modes, duration, strength):
    e, v=np.linalg.eigh(h+strength*potential)
    U=(v*np.exp(-1j*duration*e))@v.conj().T
    return abs(modes.conj().T@U@modes)**2


def evaluate():
    cfg=json.loads((HERE/'inputs.json').read_bytes())
    f,t,X,B,S,h=free_hamiltonian(cfg)
    eigen,v=np.linalg.eigh(h)
    x,b=v.T@X@v,v.T@B@v
    gaps=eigen[:,None]-eigen[None,:]
    off=~np.eye(len(eigen),dtype=bool)
    residual=2*t*t*b-(1-gaps**2)*x
    assert np.max(np.abs(residual[off]))<2e-13
    assert np.allclose(np.diag(b),np.diag(v.T@S@v)/t)
    phase=np.diag(np.exp(1j*np.r_[0.,np.cumsum(cfg['gauge_phase_steps_rad'])]))
    alt,v_alt=np.linalg.eigh(phase@h@phase.conj().T)
    assert np.allclose(eigen,alt) and np.allclose(abs(b),abs(v_alt.conj().T@B@v_alt))
    dt=cfg['pulse_duration_in_hbar_over_f']
    strength=cfg['distinct_site_energy_pulse_over_f']
    px=finite_pulse(h,X,v,dt,strength)
    pb=finite_pulse(h,B,v,dt,strength)
    pl=np.zeros_like(h)
    pr=np.zeros_like(h)
    pl[0,0]=pr[-1,-1]=1.
    separate=abs(v.T@pl@v)**2+abs(v.T@pr@v)**2
    rows=[]
    for i,j in cfg['transition_pairs_zero_based']:
        predicted=(1-gaps[j,i]**2)**2/(4*t**4)
        assert abs(abs(b[j,i]/x[j,i])**2-predicted)<1e-10
        rows.append(dict(pair=[i+1,j+1], gap_over_f=round(float(gaps[j,i]),10),
                         gap_predicted_short_pulse_probability_ratio=round(float(predicted),10),
                         end_versus_slope_exact_finite_pulse_ratio=round(float(pb[j,i]/px[j,i]),10),
                         P_end_at_stated_pulse=round(float(pb[j,i]),12),
                         P_slope_at_stated_pulse=round(float(px[j,i]),12),
                         two_marked_ends_short_pulse_coefficient=round(float(separate[j,i]),10),
                         coherent_ends_short_pulse_coefficient=round(float(b[j,i]**2),10)))
    return dict(energy_per_uncompensated_link=f,
                full_free_energy_levels_over_f=[round(float(n),10) for n in eigen],
                isolated_link_max_transfer=round(4*t**2/(4*t**2+1),10),
                source_materials=2, exact_relation_verified_on_ordered_off_diagonal_pairs=int(np.sum(off)),
                calibrated_transitions=rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    data=json.dumps(evaluate(),indent=2)+'\n'
    file=HERE/'results.json'
    if parser.parse_args().check:
        assert file.read_text(encoding='utf8')==data
    else:
        file.write_text(data,encoding='utf8')
    print(hashlib.sha256(data.encode()).hexdigest()[:12])
