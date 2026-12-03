"""Two-stop collision bath using the registered site S matrix on every open energy shell."""
import argparse
import hashlib
import json
from pathlib import Path
from runpy import run_path

import numpy as np


HERE = Path(__file__).resolve().parent


def population_kernel(order, beta, parent, engine):
    bits = engine['BITS']
    gap = parent['stop_gap']
    # T[incident tag, outgoing stop word, incoming stop word]; addressed occupations
    # at fixed incoming/outgoing tag determine the bit change uniquely.
    kernel = np.zeros((3,4,4))
    nodes,weights = np.polynomial.legendre.leggauss(order)
    # Smooth the square-root thresholds at both ends of every energy interval.
    theta = (1+nodes)*np.pi/2
    cuts = sorted({gap*sum(s)+edge for s in bits for edge in (0,4)})
    normal = beta/(-np.expm1(-4*beta))
    for lo,hi in zip(cuts[:-1],cuts[1:]):
        for t,wt in zip(theta,weights):
            energy = lo+(hi-lo)*(1-np.cos(t))/2
            weight = wt*(np.pi/4)*(hi-lo)*np.sin(t)
            ids,S = engine['exact'](energy,parent['exchange'],gap,parent['d'])
            n = len(ids)
            # Sum the rows over outgoing directions, average the two incident ones.
            trans = (abs(S.reshape(2,n,2,n))**2).sum(axis=(0,2))/2
            for i,(tag,s) in enumerate(ids):
                col = bits.index(s)
                inc = normal*np.exp(-beta*(energy-gap*sum(s)))*weight
                for j,(outtag,out) in enumerate(ids):
                    if trans[j,i]>1e-20:
                        assert all(s[k]+(tag==k+1)==out[k]+(outtag==k+1) for k in (0,1))
                    kernel[tag,bits.index(out),col] += inc*trans[j,i]
    np.testing.assert_allclose(kernel.sum(axis=1),1.,atol=2e-12,rtol=0)
    return kernel


def run():
    cfg = json.loads((HERE/'inputs.json').read_bytes())
    parent = json.loads((HERE/cfg['contact_parameters']).read_bytes())
    engine = run_path(str(HERE/cfg['scattering_source']))
    beta,gap = cfg['beta_times_J'],parent['stop_gap']
    assert cfg['kinetic_band']==[0,4] and cfg['direction_probabilities']==[.5,.5]
    assert parent['hopping']==1 and parent['exchange']==1 and parent['d']==2
    word = np.array(engine['BITS'])
    kernels = [population_kernel(n,beta,parent,engine) for n in cfg['quadrature_orders']]
    agreement = np.max(abs(kernels[1]-kernels[0]))
    assert agreement<2e-9
    cfg_probe = json.loads((HERE.parent/'2092'/'results.json').read_bytes())
    x,h,d = parent['read_center'],parent['exchange'],parent['d']
    pulse = np.array([engine['probe'](x,s,h,gap,d) for s in engine['BITS']])
    pointer = np.array([engine['pointer'](p) for p in pulse])
    np.testing.assert_allclose(pointer,cfg_probe['read_R_Xplus_Yplus'],atol=1e-10,rtol=0)
    assert abs(pulse[0,0])==1 and np.max(abs(pulse[1:,0]))<.999
    rows=[]
    for act in cfg['bath_tag_activities']:
        act = np.array(act)
        transition = np.einsum('t,tij->ij',act/act.sum(),kernels[-1])
        odds = act[1:]*np.exp(-beta*gap)
        pi = np.prod(odds**word,axis=1)/np.prod(1+odds)
        flux = transition*pi
        np.testing.assert_allclose(transition@pi,pi,atol=2e-12,rtol=0)
        np.testing.assert_allclose(flux,flux.T,atol=2e-12,rtol=0)
        assert np.all(transition[[1,2,3,3],[0,0,1,2]]>.001)
        init = np.array([1,0,0,0])
        times = []
        for k in cfg['cold_start_accepted_arrivals']:
            final = np.linalg.matrix_power(transition,k)@init
            times.append(dict(packets=k,tv_distance_from_stationarity=.5*np.sum(abs(final-pi)),
                              Xplus=float(final@pointer[:,1])))
        rows.append(dict(activities=act.tolist(),occupation_A_B=(pi@word).tolist(),
                         equilibrium_word_probabilities=pi.tolist(),
                         mean_stop_energy=float(pi@(gap*word.sum(axis=1))),
                         stop_entropy_nats=-sum(pi*np.log(pi)),
                         pointer_R_Xplus_Yplus=(pi@pointer).tolist(),
                         per_arrival_transition_out_rows_in_columns=transition.tolist(),
                         cold_start=times))
    first,last = [np.array(row['equilibrium_word_probabilities']) for row in rows]
    dn = (last-first)@word
    mu = np.log(cfg['bath_tag_activities'][1][1:])/beta
    dissipation = np.sum(first*np.log(first/last))
    np.testing.assert_allclose(beta*np.dot(mu,dn),dissipation,rtol=0,atol=2e-15)
    contrast = (first-last)@pointer
    err = 2*cfg_probe['per_setting_spectral_systematic_bound']
    assert contrast[1]>err and abs(contrast[0])<1e-14
    count = int(np.ceil(2*np.log(40)/(contrast[1]-err)**2))
    data = dict(word_order=[''.join(map(str,s)) for s in engine['BITS']],baths=rows,
        old_minus_new_pointer_contrast=contrast.tolist(),
        finite_band_Xplus_contrast_lower=contrast[1]-err,
        swap_total_entropy_produced_nats=dissipation,
        chemical_input_during_relaxation_J=mu@dn,
        samples_per_bath_for_positive_X_contrast_95pct=count,
        read_transmission_moduli=abs(pulse[:,0]).tolist())
    def clean(x):
        if isinstance(x,dict):
            return {k:clean(y) for k,y in x.items()}
        if isinstance(x,list):
            return [clean(y) for y in x]
        if isinstance(x,(int,str)):
            return x
        return 0. if abs(x)<1e-12 else float(f'{x:.9g}')
    return clean(data)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    target=HERE/'results.json'
    payload=(json.dumps(run(),indent=2)+'\n').encode()
    if parser.parse_args().check:
        if payload!=target.read_bytes():
            raise SystemExit('registered bath result differs')
    else:
        target.write_bytes(payload)
    print('2094 tagged arrival bath',hashlib.sha256(payload).hexdigest()[:12])
