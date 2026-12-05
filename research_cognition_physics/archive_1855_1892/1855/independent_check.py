"""Two native quarter exchanges interrogate the six-leg material between pulses."""
import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
STAGE = HERE.parent


def near(left, right):
    np.testing.assert_allclose(left, right, atol=2e-10, rtol=0)


def number(x):
    return round(float(np.real(x)), 9) or 0.


def spectral(h, fn):
    vals, vec = np.linalg.eigh(h)
    return (vec * fn(vals)) @ vec.conj().T


def swap(i,j):
    full=np.eye(64,dtype=int).reshape((2,)*6+(64,))
    return np.swapaxes(full,i,j).reshape(64,64)


def exact_dark_shapes():
    ident=np.eye(64,dtype=int)
    # Q has numerator 4Q in the kinematical space. Take its singlet block.
    q4=(ident+swap(0,1))@(ident+swap(4,5))
    def singlet_trace(op):
        return int(sum((int(i).bit_count()==3)*z-(int(i).bit_count()==2)*z
                       for i,z in enumerate(np.diag(op))))
    result=[]
    for j in range(1,6):
        a=q4@(ident-swap(0,j))
        tr=Fraction(singlet_trace(a),8)
        tr2=Fraction(singlet_trace(a@a),64)
        result.append((tr,(tr*tr-tr2)/2))
    return result


def load_hardware():
    old=runpy.run_path(str(STAGE/'../archive_1818_1854/1835'/'check.py'))
    cfg,folder=old['IN'],old['HERE']
    spin=runpy.run_path(str(folder/cfg['spin_code']))
    ports=runpy.run_path(str(folder/cfg['pair_code']))
    W=ports['embed_pairs'](spin)
    a,b=[W[tuple(i)] for i in cfg['pairs_zero_based']]
    G=(a+b)@(a+b).conj().T/2
    bx=(3*G-G@G)/2
    by=(a-b)@(a-b).conj().T/2
    dark=np.eye(5)-bx-by
    sing=np.array([0.,1.,-1.,0.])/math.sqrt(2)
    pairs=np.kron(sing,sing).reshape([2]*4)
    four=spin['singlet_basis'](4)
    z0=four.conj().T@pairs.ravel()
    z1=four.conj().T@np.swapaxes(pairs,1,2).ravel()
    z1-=z0*np.vdot(z0,z1)
    frame=np.column_stack([z0,z1/np.linalg.norm(z1)])
    Q=dark@W[0,4]@frame
    V=Q@spectral(Q.conj().T@Q,lambda x:x**-.5)
    near(V.conj().T@V,np.eye(2))
    near(V@V.conj().T,dark)
    ref=runpy.run_path(str(STAGE/'../archive_1818_1854/1853'/'check.py'))
    m2,*_=ref['physical_basis']()
    strain=ref['INPUT']['length_strain_tests'][-1]
    near(strain,.1)
    ky=2*math.sqrt(1+m2)
    kx=2*math.sqrt((1+strain)**-2+m2)
    shell=runpy.run_path(str(folder/cfg['clock_shell_code']))
    corners=json.loads((folder/cfg['clock_shell_inputs']).read_bytes())['survey_vertices']
    s4,_,areas,_,_=shell['reconstruction'](np.asarray(corners,float)*[1+strain,1.,1.])
    near(np.mean(areas),1.5*s4)
    return W,ports['contact'],bx,by,V,frame,kx,ky,s4


def run():
    W,contact,bx,by,V,frame,kx,k,s4=load_hardware()
    exact=exact_dark_shapes()
    for j,(tr,det) in enumerate(exact,1):
        f=V.conj().T@W[0,j]@frame
        sq=f@f.conj().T
        near(np.trace(sq),float(tr))
        near(np.linalg.det(sq),float(det))
    y=np.array([[0,-1j],[1j,0]])
    identity=np.eye(2)
    beta=math.log(2.5)/k
    split=.35*k
    known=kx*bx+k*by
    f=V.conj().T@W[0,4]@frame
    inv=np.linalg.inv(f)
    preparations=[identity[:,0],identity[:,1],np.array([1.,1.])/math.sqrt(2),
                  np.array([1.,1j])/math.sqrt(2)]
    t=math.pi/(2*k)
    t2=math.pi/(2*split)
    def flight(h,duration):
        return spectral(h, lambda x:np.exp(-1j*duration*(x-k)))
    def response(w,a,U,phi):
        # Within the actual ready total-excitation sector: two lower states
        # carry one reservoir quantum and five upper states carry none.
        gate14=contact(w,math.pi/4)
        indices=[1,3,4,6,8,10,12]
        quarter=gate14[np.ix_(indices,indices)]
        z=np.r_[frame@a,np.zeros(5)]
        z=quarter@z
        z[2:]=np.exp(1j*phi)*U@z[2:]
        z=quarter.conj().T@z
        p=np.vdot(z[:2],z[:2]).real
        g=frame.conj().T@w.conj().T@U@w@frame
        direct=(1+np.linalg.norm(g@a)**2+2*np.real(np.exp(1j*phi)*np.vdot(a,g@a)))/4
        near(p,direct)
        return p
    def quadrature(w,a,U):
        a0=response(w,a,U,0)-response(w,a,U,math.pi)
        a1=response(w,a,U,-math.pi/2)-response(w,a,U,math.pi/2)
        return a0+1j*a1
    def reconstruct(expect):
        z0,z1,zplus,zi=expect
        off=zplus-(z0+z1)/2
        signed=(zi-(z0+z1)/2)/1j
        return np.array([[z0,off+signed],[off-signed,z1]])
    rows=[]
    read=preparations[-1]
    real_input_lines=[]
    for sign in [1,-1]:
        hd=k*identity+sign*split*y
        H=known+V@hd@V.conj().T
        U=flight(H,t)
        raw=reconstruct([quadrature(W[0,4],a,U) for a in preparations])
        D=frame.conj().T@W[0,4].conj().T
        known_phase=np.exp(-1j*t*(kx-k))*bx+by
        received=inv.conj().T@(raw-D@known_phase@D.conj().T)@inv
        near(received,flight(hd,t))
        sin_op=(received.conj().T-received)/(2j)
        fitted=k*identity+spectral(sin_op,lambda x:np.arcsin(np.clip(x,-1,1))/t)
        near(fitted,hd)
        actual_lines=[]
        for j in range(1,6):
            lower=frame.conj().T@W[0,j].conj().T@V
            high=(identity+sign*y)/2
            line=lower@high@lower.conj().T
            actual_lines.append(np.real(line))
        real_input_lines.append(actual_lines)
        U2=flight(known+V@fitted@V.conj().T,t2)
        U2_exact=flight(H,t2)
        probs=[response(W[0,5],read,U2,phase) for phase in [math.pi/2,-math.pi/2]]
        near(probs,[response(W[0,5],read,U2_exact,phase) for phase in [math.pi/2,-math.pi/2]])
        g=spectral(H,lambda x:np.exp(-beta*x))
        Z=2+np.trace(g).real
        six=np.trace(g).real/Z
        # The physical uniform-seam read is divided by the stretched S4.
        rows.append(dict(sign=int(sign),gibbs_P6=number(six),
                         gibbs_clock_area_over_S4=number(1+six/2),
                         heldout_four_given_ready=list(map(number,probs)),
                         heldout_area_over_S4_given_ready=[number((3-p)/2) for p in probs],
                         heldout_four_phase_contrast_per_all_thermal_trials=number((2/7)*(probs[0]-probs[1])),
                         max_h_error=number(np.linalg.norm(fitted-hd,2))))
    near(real_input_lines[0],real_input_lines[1])
    # Distinct stationary states with the same spectrum and all Gibbs
    # ratios on the contacted modes but different total dark-sector loading.
    rho_examples=[]
    z_contact=2+2*math.exp(-beta*kx)+math.exp(-beta*k)
    base_six=(z_contact-2)/z_contact
    for load in [.1,.5]:
        P6=load+(1-load)*base_six
        rho_examples.append(dict(dark_weight=load,P6=number(P6),mean_area_over_S4=number(1+P6/2)))
    return dict(star_trace_det=[[str(x),str(y)] for x,y in exact],
                singular_frames_by_partner=[[number(x) for x in np.linalg.svd(V.conj().T@W[0,j],compute_uv=False)] for j in range(1,6)],
                optimal_congruence_noise_amplification=number(np.linalg.norm(inv,2)**2),
                radar_four_area_at_strain_0p1=number(s4),x_pair_energy=number(kx),y_pair_energy=number(k),
                test_half_split_in_kappa=.35,short_t_times_kappa=number(t*k),holdout_t_times_kappa=number(t2*k),
                thermal_flag_probability="2/7",candidates=rows,stationary_nonGibbs_loadings=rho_examples,
                equal_line_centres_if_real_input=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    result=run()
    path=HERE/'independent_results.json'
    if args.check:
        if result!=json.loads(path.read_bytes()):
            raise ValueError('Independent material readout changed')
        print('1855 independent PASS',hashlib.sha256(path.read_bytes()).hexdigest()[:12])
    else:
        path.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
