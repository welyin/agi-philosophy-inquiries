"""A heralded sign and a same-charge phase comparator for the 1848 matter arms."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy

import numpy as np

HERE=Path(__file__).resolve().parent


def run():
    repo=runpy.run_path(str(HERE.parent/'1900'/'check.py'))
    beam=repo['beam_matrix']
    l=2*math.acos(math.sqrt(3/5))
    amp=(3/5)**1.5
    common=np.exp(1.5j*l)
    def active_rtn(n,p,angle):
        b=beam(n,0)
        return (b.conj().T@np.diag(np.exp(1j*p*angle*np.arange(n+1)))@b)[0,0]
    dh=active_rtn(1,3,l)
    dk=active_rtn(3,1,l)
    np.testing.assert_allclose([dh,dk],[-amp*common,amp*common],atol=2e-14)
    # Encoded states are |D1,K2^3> then |D2,K1^3>. Only slot 2 goes through the gate.
    code=np.eye(8)[:,[3,4]]
    ideal=np.diag([dk,dh])
    bs=np.kron(beam(1,0),beam(3,0))
    start=code[:,0]
    prepared=code.conj().T@bs@start
    q=float(np.vdot(prepared,prepared).real)
    reference=prepared/math.sqrt(q)
    parity=np.diag([(-1)**(i+j) for i in range(2) for j in range(4)])
    def returned_parity(gate,state=reference):
        v=gate@state
        p=float(np.vdot(v,v).real)
        out=bs.conj().T@code@v
        return p,float(np.vdot(out,parity@out).real/p)
    success,real_sign=returned_parity(ideal)
    spoof=returned_parity(np.diag([1.,-1.])@ideal)
    np.testing.assert_allclose([q,success,real_sign,spoof[0],spoof[1]],
                               [1/8,27/125,1,27/125,-1],atol=2e-14)
    # Equal-attenuation bypass (neutral beam), licensed coherent switch, neutral + flag.
    z=np.diag([1.,-1.])
    rotation=(np.eye(2)+1j*z)/math.sqrt(2)
    y_reference=rotation@reference
    overlap=abs(np.vdot(reference,y_reference))**2
    assert abs(overlap-.5)<1e-14
    for theta in [0.13,math.pi/4,math.pi/2,-1.81]:
        g=np.diag([1,np.exp(1j*theta)])
        x=returned_parity(g)[1]
        y=returned_parity(g,y_reference)[1]
        np.testing.assert_allclose([x,y],[-math.cos(theta),-math.sin(theta)],atol=2e-14)
    for j in range(7):
        phases=np.exp(2j*np.pi*np.arange(8)*j/8)
        mark=np.fft.fft(phases)/8
        np.testing.assert_allclose(abs(mark),np.eye(8)[j],atol=2e-14)
    b_error=.0005
    select_error=.0005
    bandwidth=.001
    eps=abs(l)*3*bandwidth+2*b_error+select_error
    success_bounds=[(amp-eps)**2,(amp+eps)**2]
    conditional=min(1,2*eps/(amp-eps))
    return {'common_displacement':round(l,12),'real_amplitudes_after_reference_phase':[
                round((dh/common).real,12),round((dk/common).real,12)],
            'sign_gate_success':round(success,12),'local_reference_preparation':round(q,12),
            'sign_comparator_double_success_per_loaded_local_pair':round(q*success,12),
            'returned_parity_means_true_and_phase_spoof':[round(real_sign,10),round(spoof[1],10)],
            'Y_reference_preparation_including_extra_neutral_flag_per_loaded_local_pair':round(q*success/2,12),
            'reference_X_Y_overlap_square':round(overlap,10),
            'sample_spectral_offsets_D_and_each_K':[3*bandwidth,bandwidth],
            'sample_norm_errors_each_full_splitter_and_herald':[b_error,select_error],
            'success_stinespring_error':round(eps,11),
            'true_success_probability_interval':[round(v,11) for v in success_bounds],
            'worst_conditional_trace_distance_with_any_partner_upper':round(conditional,11)}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    opts=parser.parse_args()
    result=run()
    content=json.dumps(result,indent=2)+'\n'
    path=HERE/'independent_results.json'
    if opts.check:
        assert json.loads(path.read_bytes())==result
    else:
        path.write_text(content,encoding='utf8')
    print('1902 independent',hashlib.sha256(content.encode()).hexdigest()[:12])
