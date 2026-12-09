"""Momentum-resolved finite Fock perturbation theory for two transverse rotor waves."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
H=np.array([1,-1,0,0])
PROBES=np.array([[1,1,-1,-1],[0,0,1,-1]],float).T/np.array([2,math.sqrt(2)])
IDENT=np.eye(4)
REP=np.vstack([IDENT,[IDENT[0]+IDENT[i] for i in range(1,4)]])
# Average counts per bond in the symmetric four-state ground state; neutral weights drop out.
COUNT=np.array([2]*4+[1]*3)
T=8.
CELL=np.array([[0,0,-.5,-.5],[0,0,-.5,-.5],[-.5,-.5,9.9,0],[-.5,-.5,0,9.9]])
ENERGY,FRAME=np.linalg.eigh(CELL)


def act(state,eta):
    """Apply a Hermitian site strain, retaining the complex plane-wave phases."""
    result={}
    for occupation,amplitude in state.items():
        for i,n in enumerate(occupation):
            if n:
                lower=occupation[:i]+(n-1,)+occupation[i+1:]
                result[lower]=result.get(lower,0)+amplitude*eta[i]*math.sqrt(n)
            raise_n=occupation[:i]+(n+1,)+occupation[i+1:]
            result[raise_n]=result.get(raise_n,0)+amplitude*eta[i].conjugate()*math.sqrt(n+1)
    return result


def difference(a,b,scale=1.):
    keys=a.keys()|b.keys()
    return {k:scale*(a.get(k,0)-b.get(k,0)) for k in keys}


def squared_norm(state):
    return sum(abs(a)**2 for a in state.values())


def modes(n,k,inertia):
    angles=2*math.pi*np.arange(1,n)/n
    d=np.exp(1j*angles)-1
    freq=np.sqrt(k/inertia)*abs(d)
    eta=d/np.sqrt(2*inertia*n*freq)
    return angles,d,freq,eta


def finite_fock(n,ell,h,inertia):
    c=math.cos(h/4);k=2+c
    momenta,d,w,eta=modes(n,k,inertia)
    q=ell-1
    line=w[q]
    vacuum=(0,)*len(w)
    incident=tuple(int(i==q) for i in range(len(w)))
    conversion=2*inertia*line/abs(d[q])**2
    phi=REP@H*h/4
    charge=REP@PROBES
    s=float(np.vdot(eta,eta).real)
    rows=[]
    for pol,a in enumerate(((c-1)/2,1-c)):
        amplitudes=FRAME.T@(np.array([a,-a,k,-k])*FRAME[:,0])
        assert abs(amplitudes[0])<1e-14
        def energy_shift(start):
            wave0=act(act({start:1.},eta),eta)
            eta1=eta*np.exp(1j*momenta)
            wave1=act(act({start:1.},eta1),eta1)
            outgoing=difference(wave0,wave1,.5)
            energy0=np.dot(start,w)
            value=0.
            for occupation,amp in outgoing.items():
                cost=np.dot(occupation,w)-energy0
                value-=abs(amp)**2*np.sum(amplitudes[1:]**2/(ENERGY[1:]-ENERGY[0]+cost))
            return n/2*value
        virtual=conversion*(energy_shift(incident)-energy_shift(vacuum))
        # Independent static twist vertex: the uniform strain turns W into W+e(d0-d1).
        one=difference(act({vacuum:1.},eta),act({vacuum:1.},eta*np.exp(1j*momenta)))
        static=0.
        for oc,amp in one.items():
            static-=abs(amp)**2*np.sum(amplitudes[1:]**2/(ENERGY[1:]-ENERGY[0]+np.dot(oc,w)))
        # Direct quartic matrix elements, with BOTH P,Q oscillators in the same vacuum.
        v0=(0,)*(2*len(w))
        iq=list(v0);iq[pol*len(w)+q]=1;iq=tuple(iq)
        quartic=0.
        for number,ch,bg in zip(COUNT,charge,phi):
            vertex=np.r_[ch[0]*eta,ch[1]*eta]
            def fourth(oc):
                return squared_norm(act(act({oc:1.},vertex),vertex))
            quartic-=conversion*n*T/3072*number*math.cos(bg)*(fourth(iq)-fourth(v0))
        debye=(T/8)*np.dot(COUNT*charge[:,pol]**2*np.cos(phi),
                            np.expm1(-s*np.sum(charge*charge,axis=1)/32))
        virtual_formula=0.
        for g,m in zip(ENERGY[1:]-ENERGY[0],amplitudes[1:]):
            virtual_formula-=m*m*np.sum(abs(eta)**2*abs(1-np.exp(1j*(momenta[q]-momenta)))**2
                                        *(g+w)/((g+w)**2-line**2))
        assert abs(virtual-virtual_formula)<2e-13
        expected=-(T/8)*s/32*np.dot(COUNT*np.cos(phi)*charge[:,pol]**2,np.sum(charge*charge,axis=1))
        assert abs(quartic-expected)<2e-13
        rows.append({'direct_quartic':quartic,'direct_full_cosine_first_order':float(debye),
                     'virtual_fock_bare_stiffness_shift':float(virtual),'static_twist_virtual_shift':float(static),
                     'signed_frequency_shift':float((quartic+virtual)/conversion)})
    return {'sites':n,'mode':ell,'wavenumber':float(momenta[q]),'bare_pole':float(line),
            'lowest_material_gap':float(ENERGY[1]-ENERGY[0]),'strain_variance_each_color':s,
            'P_Q':rows,'P_minus_Q_frequency_shift':rows[0]['signed_frequency_shift']-rows[1]['signed_frequency_shift']}


def sums(n,ell,h,inertia):
    c=math.cos(h/4);k=2+c
    momenta,d,w,eta=modes(n,k,inertia)
    q=2*math.pi*ell/n;wq=abs(2*math.sin(q/2))*math.sqrt(k/inertia)
    variance=float(np.sum(abs(eta)**2))
    direct=-variance*(1-c)/128
    x=abs(1-np.exp(1j*(q-momenta)))**2
    gap=ENERGY[1]-ENERGY[0]
    weight=3*(1-c)**2/4*100/101
    virtual=weight*np.sum(abs(eta)**2*x*(gap+w)/((gap+w)**2-wq**2))
    return float(direct+virtual)


def two_bond_intrawell(h,inertia,cut):
    # A periodic 2-site device only has the staggered spatial mode. Its opposite
    # strains make ALL FOUR configuration potentials identical for the even ring energy.
    c=math.cos(h/4);k=2+c
    w=2*math.sqrt(k/inertia)
    a=np.diag(np.sqrt(np.arange(1,cut+1)),1)
    x=(a+a.T)/math.sqrt(inertia*w)
    qvals,v=np.linalg.eigh(x)
    def cosine(b):
        return (v*np.cos(b*qvals))@v.T
    one=np.eye(cut)
    cp=cosine(1/8)[:cut,:cut]
    cp2=cosine(1/4)[:cut,:cut]
    cq=cosine(1/(4*math.sqrt(2)))[:cut,:cut]
    x2=(x@x)[:cut,:cut]
    kinetic=np.diag((np.arange(cut)+.5)*w)-k*x2
    def lowest(parp,parq):
        p=np.arange(parp,cut,2);q=np.arange(parq,cut,2)
        xp=np.ix_(p,p); xq=np.ix_(q,q)
        ip=one[xp];iq=one[xq]
        matrix=np.kron(kinetic[xp],iq)+np.kron(ip,kinetic[xq])
        matrix+=4*T*(4*c*np.kron(ip-cp[xp],iq)+4*(np.kron(ip,iq)-np.kron(cp[xp],cq[xq]))
                    +np.kron(ip-cp2[xp],iq)+2*c*np.kron(ip,iq-cq[xq]))
        return float(np.linalg.eigvalsh(matrix)[0])
    ground=lowest(0,0);ep=lowest(1,0);eq=lowest(0,1)
    return {'P_line':ep-ground,'Q_line':eq-ground,'P_minus_Q':ep-eq}


def run():
    rows=[]
    for h in (.08,math.pi/2):
        small=finite_fock(8,1,h,1e4)
        scaled=small['P_minus_Q_frequency_shift']*2*1e4*small['bare_pole']/(2*math.sin(math.pi/8))**2
        assert abs(scaled-sums(8,1,h,1e4))<1e-13
        two=two_bond_intrawell(h,1e4,16)
        coarse=two_bond_intrawell(h,1e4,10)
        assert max(abs(two[key]-coarse[key]) for key in two)<2e-12
        rows.append({'h':h,'eight_site_Fock':small,'two_bond_exactly_dark_staggered_intrawell':two,
                     'finite_fundamental_projected_stiffness_splits':[
                         {'sites':n,'on_shell':sums(n,1,h,1e4),'static':sums(n,0,h,1e4)}
                         for n in (8,32,128,512,4096)]})
    zero=finite_fock(8,1,0.,1e4)
    zero_direct=zero['P_Q'][0]['direct_full_cosine_first_order']-zero['P_Q'][1]['direct_full_cosine_first_order']
    return {'inertia':10000,'t':T,'species_P_Q_both_quantized':True,'exchange_levels':ENERGY.tolist(),
            'eight_site_zero_field_full_cosine_first_order_split':zero_direct,
            'source_tests':rows}


def close(a,b):
    if isinstance(a,dict):return a.keys()==b.keys() and all(close(v,b[k]) for k,v in a.items())
    if isinstance(a,list):return len(a)==len(b) and all(close(v,w) for v,w in zip(a,b))
    return math.isclose(a,b,abs_tol=1e-14,rel_tol=1e-9)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    result=run()
    target=HERE/'independent_results.json'
    if args.check:
        assert close(result,json.loads(target.read_text(encoding='utf-8')))
        print('3361 momentum-resolved Fock and twist checks passed')
    else:
        target.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
