"""An elastic two-packet echo with a bounded work store and actual port waveforms."""
import argparse
import hashlib
import json
from pathlib import Path
from runpy import run_path

import numpy as np


HERE = Path(__file__).resolve().parent


def outputs(e, initial, gap, attraction, weights):
    other = e + (2*initial-1)*gap
    assert np.all((other < 0) | (other > 4))
    gc = np.sign(other-2)/np.sqrt(other*(other-4))
    v = np.sqrt(e*(4-e))
    r = -weights[initial]/(weights[initial]+1j*v*(1/attraction+weights[1-initial]*gc))
    return np.stack((r, 1+r), axis=-1)


def check_echo(gamma):
    # Isometric compression of the two complete output waveforms to their span.
    packets = np.array([[1,0], [gamma,np.sqrt(1-abs(gamma)**2)]],complex)
    v = np.zeros((2,2,3,2,2),complex)  # stop, untouched partner, work ladder, two packets
    root = np.array([[1,2j],[3+1j,-2]],complex)/np.sqrt(19.)
    np.testing.assert_allclose(np.linalg.norm(root),1.)
    for s in range(2):
        after_flip = 1-s
        shifted = 1+s-after_flip
        assert shifted in (0,2) and s+1 == after_flip+shifted
        returned = shifted + after_flip-s
        assert returned == 1
        v[s,:,returned,:,:] = root[s,:,None,None]*np.outer(packets[s],packets[after_flip])
    pminus = None
    for sign in (1,-1):
        projection = (v + sign*v.swapaxes(-1,-2))/2
        if sign < 0:
            pminus = np.vdot(projection,projection).real
            projection[1] *= -1
        flat = projection.reshape(4,-1)
        p = np.vdot(flat,flat).real
        np.testing.assert_allclose(flat@flat.conj().T,p*np.outer(root.ravel(),root.conj().ravel()),atol=2e-15)
    np.testing.assert_allclose(pminus,(1-abs(gamma)**2)/2,atol=2e-15)


def run():
    c = json.loads((HERE/'inputs.json').read_text(encoding='utf8'))
    center = 2.
    width = .04
    assert c['hopping'] == 1
    np.testing.assert_allclose(c['read_band'],[center-width,center+width])
    weights = [c['ground_projection'],1-c['ground_projection']]
    gap, attraction = c['stop_gap'],c['attraction']
    cfg = dict(hop_J=1,stop_gap=gap,attraction_g=attraction,contact_ground_weight=weights[0])
    reference = run_path(str(HERE.parent/'2088'/'check.py'))['scattering']
    for initial in (0,1):
        for e in (center-width,center,center+width):
            reflected,transmitted = reference(e+initial*gap,cfg)
            np.testing.assert_allclose(outputs(e,initial,gap,attraction,weights),
                                       [reflected[0,0],transmitted[0,0]],atol=1e-14,rtol=0)

    n = 65536
    edge = np.linspace(-1.,1.,n+1)
    mid = (edge[:-1]+edge[1:])/2
    measure = np.diff((edge+np.sin(np.pi*edge)/np.pi)/2)
    e = center + width*mid
    g,h = [outputs(e,i,gap,attraction,weights) for i in (0,1)]
    for out in (g,h):
        np.testing.assert_allclose(np.sum(abs(out)**2,axis=1),1.,atol=1e-15,rtol=0)
    gamma = np.sum(measure * np.sum(g.conj()*h,axis=1))
    check_echo(gamma)
    # Uniform derivative control for both sets of scattering outputs.
    closest = gap-width-center  # nearest distance to either closed band edge
    product = closest*(4+closest)
    green_bound = 1/np.sqrt(product)
    green_prime = (2+closest+2*width)/product**1.5
    vmin = np.sqrt(4-width**2)
    lipschitz = []
    for i,a in enumerate(weights):
        b = weights[1-i]
        bprime = width/vmin*(1/attraction+b*green_bound)+2*b*green_prime
        denominator = a*a+vmin**2*(1/attraction-b*green_bound)**2
        lipschitz.append(np.sqrt(2)*a*bprime/denominator)
    error = sum(lipschitz)*width/n+1e-10
    rho = abs(gamma)
    count = json.loads((HERE/'results.json').read_bytes())['two_fresh_readers']['packets_per_reader']
    rows = []
    for m in (1,2,10,2*count):
        rows.append(dict(packets=m,optimal_equal_prior_full_output_success=(1+np.sqrt(1-rho**(2*m)))/2,
                         best_unread_Bell_fidelity=(1+rho**m)/2))
    delays = []
    for q in (0., .4, np.pi, 2*np.pi):
        exact = np.sinc(q/np.pi)+.5*(np.sinc(q/np.pi+1)+np.sinc(q/np.pi-1))
        # For full parity instruments use the expectation of the delay on EACH output.
        phase = np.exp(1j*q*mid)
        mean = [np.sum(measure*phase*np.sum(abs(out)**2,axis=1)) for out in (g,h)]
        coherence = (mean[0].conj()*mean[1]).real
        np.testing.assert_allclose(coherence,exact**2,atol=1e-9)
        delays.append(dict(time=q/width,dimensionless_delay=q,echo_Bell_fidelity=(1+exact**2)/2))

    # Temporal mode readout on symmetric, calibrated leads at distance ell.
    ell,clock = 20,2000.
    derivative = ell*(1/vmin-.5) + max(lipschitz)
    tail = ((np.pi/(2*width))**2+derivative**2)/clock**2
    result = dict(overlap_real=gamma.real,overlap_imag=gamma.imag,overlap_modulus=rho,
                  quadrature_absolute_error=error,output_derivative_bounds=lipschitz,
                  swap_minus=(1-rho**2)/2,repeated_unflipped=rows,
                  post_echo_offset=delays,detector_distance_sites=ell,
                  centered_detector_halfwindow=clock,single_packet_tail_bound=tail,
                  two_packet_union_bound=2*tail)
    def tidy(x):
        if isinstance(x,dict):
            return {k:tidy(v) for k,v in x.items()}
        if isinstance(x,list):
            return list(map(tidy,x))
        if isinstance(x,int):
            return x
        return float(f'{x:.10g}')
    return tidy(result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    target = HERE/'independent_results.json'
    payload = (json.dumps(run(),indent=2)+'\n').encode()
    if parser.parse_args().check:
        if payload != target.read_bytes():
            raise SystemExit('registered finite-waveform result differs')
    else:
        target.write_bytes(payload)
    print('2089 elastic two-packet echo',hashlib.sha256(payload).hexdigest()[:12])
