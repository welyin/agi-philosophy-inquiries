"""Dipolar exchange through symmetric dimer ports and a quantized standing displacement."""
import argparse
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
import numpy as np

HERE=Path(__file__).resolve().parent
P=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
L=P["x_cells"]
ELL,D=P["park_to_high_center"],P["high_pair_spacing"]
ALPHA,BETA,DELTA=P["alpha"],P["beta"],P["detuning"]
R=math.hypot(ELL,D/2)
IDENT=np.eye(2,dtype=complex)
X=np.array([[0,1],[1,0]],complex)
Z=np.diag([1.,-1.])
B=P["c"]*X+math.sqrt(1-P["c"]**2)*Z
U=[1j*X,1j*B,X@B]
WAVE=np.cos(2*np.pi*P["mode_harmonic"]*np.arange(L)/L)


def ops(Q=0.,slope=False,dilation=1.):
    """Bond operators connect both high constituents with equal phases."""
    h=np.zeros((8*L,8*L),complex)
    jac=3*ELL/R**2
    for n,w in enumerate(WAVE):
        k=8*n
        low=slice(k,k+2)
        prev=8*((n-1)%L)
        for j in range(3):
            hi=slice(k+2+2*j,k+4+2*j)
            if j==0:
                if slope:
                    a,b=ALPHA*jac*w,-BETA*jac*w
                else:
                    a=ALPHA*(R/math.hypot(dilation*ELL-Q*w,dilation*D/2))**3
                    b=BETA*(R/math.hypot(dilation*ELL+Q*w,dilation*D/2))**3
                h[hi,low]+=a*IDENT
                h[hi,prev:prev+2]+=b*U[j]
            elif not slope:
                ky_or_kz=P["ky"] if j==1 else P["kz"]
                h[hi,low]+=(ALPHA*IDENT+BETA*np.exp(-1j*ky_or_kz)*U[j])/dilation**3
            if not slope:
                h[hi,hi]+=.5*DELTA*IDENT/dilation**3
    return h+h.conj().T


def modes(index):
    k=2*np.pi*index/L
    link=np.concatenate([ALPHA*IDENT+BETA*np.exp(-1j*x)*u
                         for x,u in zip([k,P["ky"],P["kz"]],U)])
    bloch=np.block([[0*IDENT,link.conj().T],[link,DELTA*np.eye(6)]])
    energy,spin=np.linalg.eigh(bloch)
    return energy,np.kron(np.exp(1j*k*np.arange(L))[:,None]/np.sqrt(L),spin)


def arm_forces(psi):
    # Longitudinal force on translating the whole high-x dimer at n, or a park at n.
    tx,ty=np.zeros(L),np.zeros(L)
    psi=psi.reshape(L,4,2)
    jac=3*ELL/R**2
    for n in range(L):
        tx[n]=2*ALPHA*jac*np.vdot(psi[n,1],psi[n,0]).real
        ty[n]=-2*BETA*jac*np.vdot(psi[n,1],U[0]@psi[(n-1)%L,0]).real
    high=-tx-ty
    park=tx+np.roll(ty,-1)
    return high,park


def vibration(nosc,frequency,xzp,amplitude,ini,final,mirror,initial_energy):
    a=np.diag(np.sqrt(np.arange(1,nosc)),1)
    x=xzp*(a+a.T)
    nodes,rotation=np.linalg.eigh(x)
    bare_osc=np.diag(frequency*np.arange(nosc))
    # Use oscillator coordinate eigenbasis; every geometry uses its full radial law.
    total=np.kron(rotation.T@bare_osc@rotation,np.eye(8*L)).astype(complex)
    for j,node in enumerate(nodes):
        sl=slice(j*8*L,(j+1)*8*L)
        total[sl,sl]+=ops(Q=node)
    e,v=np.linalg.eigh(total)
    initial=np.outer(rotation[0],ini).ravel()
    coefficients=v.conj().T@initial
    initial_total=np.vdot(initial,total@initial).real
    t=np.pi/(2*np.sqrt(2)*xzp*amplitude)
    out=[]
    for tm in [0.,t/2,t]:
        evolved=v@(np.exp(-1j*tm*e)*coefficients)
        by_fock=rotation@evolved.reshape(nosc,8*L)
        probs=(abs(by_fock)**2).sum(axis=1)
        mean_q=np.vdot(by_fock,x@by_fock).real
        assert abs(mean_q)<1e-9
        osc_gain=(frequency*np.arange(nosc))@probs
        matter=(by_fock.conj()*(by_fock@ops().T)).sum().real
        et=np.vdot(evolved,total@evolved).real
        assert abs(et-initial_total)<2e-10
        out.append(dict(time=tm,final_band_and_one_phonon=abs(np.vdot(final,by_fock[1]))**2,
                        mirror_band_and_one_phonon=abs(np.vdot(mirror,by_fock[1]))**2,
                        total_one_phonon_probability=probs[1],mean_displacement=mean_q,
                        phonon_energy_gain=osc_gain,bare_matter_change=matter-initial_energy,
                        interaction_energy=et-osc_gain-matter,top_fock_probability=probs[-1]))
    return dict(levels=nosc,xzp=xzp,initial_interaction_energy=initial_total-initial_energy,records=out)


def compute():
    h,dh=ops(),ops(slope=True)
    assert np.linalg.norm(ops(dilation=1.03)-h/1.03**3)<1e-12
    eps=1e-5
    fd=(ops(Q=eps)-ops(Q=-eps))/(2*eps)
    ei,vi=modes(P["initial_kx_index"])
    ef,vf=modes(P["final_kx_index"])
    i,j=P["initial_band_index_zero_based"],P["final_band_index_zero_based"]
    ini,final=vi[:,i],vf[:,j]
    assert np.linalg.norm(h@ini-ei[i]*ini)<1e-12
    amp=np.vdot(final,dh@ini)
    amp_fd=np.vdot(final,fd@ini)
    frequency=ei[i]-ef[j]
    rate=P["mode_zero_point_length"]*abs(amp)
    # This choice fixes a realizable relative phase: the + superposition has positive dE/dQ.
    psi=(ini+np.exp(1j*np.angle(amp))*final)/np.sqrt(2)
    high,park=arm_forces(psi)
    qforce=np.vdot(psi,-dh@psi).real
    assert abs(qforce-high@WAVE)<1e-12 and abs(sum(high+park))<1e-12
    other=[]
    for idx in [(P["initial_kx_index"]+s*P["mode_harmonic"])%L for s in [-1,1]]:
        en,vec=modes(idx)
        for band,energy in enumerate(en):
            if idx==P["final_kx_index"] and band==j:
                continue
            mat=abs(np.vdot(vec[:,band],dh@ini))
            if mat>1e-6:
                other.append(dict(kx_index=idx,band=band,detuning=ei[i]-energy-frequency,
                                  coupling=mat))
    near=min(other,key=lambda line:abs(line["detuning"]))
    mirror=modes(near["kx_index"])[1][:,near["band"]]
    oscillators=[vibration(n,frequency,P["mode_zero_point_length"],abs(amp),ini,final,mirror,ei[i])
                 for n in P["oscillator_levels"]]
    coarse,fine=[o["records"][-1] for o in oscillators]
    assert abs(coarse["final_band_and_one_phonon"]-fine["final_band_and_one_phonon"])<1e-6
    return dict(pair_C3=dict(alpha=ALPHA*R**3/np.sqrt(2),beta=BETA*R**3/np.sqrt(2),
                             internal=DELTA*D**3),log_length_slope=3*ELL/R**2,
                initial_energy=ei[i],final_energy=ef[j],mechanical_frequency=frequency,
                force_matrix_element_abs=abs(amp),finite_difference_amplitude_error=abs(amp-amp_fd),
                zero_point_matrix_element=rate,mode_mass=1/(2*frequency*P["mode_zero_point_length"]**2),
                nearest_other_direct_line=near,
                prepared_force=dict(high_x=high.tolist(),park_x=park.tolist(),mode_force=qforce,
                                    total_x=sum(high+park)),
                quantum_support=oscillators,
                heavier_support=vibration(5,frequency,P["mode_zero_point_length"]/3,
                                          abs(amp),ini,final,mirror,ei[i]))


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for u,v in zip(a,b):compare(u,v)
    else:
        assert math.isclose(a,b,rel_tol=3e-7,abs_tol=3e-9),(a,b)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    out=compute()
    dest=HERE/"results.json"
    if args.check:
        compare(out,json.loads(dest.read_text(encoding="utf-8")))
        print("3373 dimer geometry, endpoint loads and autonomous support checks passed")
    else:
        dest.write_text(json.dumps(out,allow_nan=False,indent=2)+"\n",encoding="utf-8")
