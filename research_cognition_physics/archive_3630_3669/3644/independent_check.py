"""Two real dimers, one reversible exchange contact, a finite total-parity preparation."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np


OUT=Path(__file__).with_name("independent_results.json")
X=np.array([[0.,1.],[1.,0.]])
Z=np.diag([1.,-1.])
Y=np.array([[0.,-1j],[1j,0.]])
I2,I4=np.eye(2),np.eye(4)
P=np.kron(Z,Z)
PA=np.kron(P,I4)
PAB=np.kron(P,P)
XA=np.kron(X,I2)
T=.4
G=.018
GAPS=.45*np.sqrt(np.array([2.,3.,5.,7.,11.,13.])/2)


def dimer(radius):
    j=.24/radius**3
    return np.real(1.*np.kron(Z,I2)+.7*np.kron(I2,Z)
                   -j*(2*np.kron(X,X)+np.kron(Y,Y)))


def thermal(h):
    e,v=np.linalg.eigh(h)
    p=np.exp(-(e-e[0])/T)
    return (v*(p/p.sum()))@v.conj().T


def prop(h,t):
    e,v=np.linalg.eigh(h)
    return (v*np.exp(-1j*t*e))@v.conj().T


def mean(rho,op):
    return np.trace(rho@op).real.item()


def averaged_state(rho,e,v,t,halfwidth):
    # A single destructive read at a uniformly distributed stop time.
    diff=e[:,None]-e[None,:]
    kernel=np.exp(-1j*t*diff)*np.sinc(halfwidth*diff/np.pi)
    return v@((v.conj().T@rho@v)*kernel)@v.conj().T


def prepare_spectators(n,sign,parity_mean):
    configs=np.array(list(itertools.product([0,1],repeat=n)),dtype=int)
    energy=configs@GAPS[:n]
    weights=np.exp(-energy/T)
    weights/=weights.sum()
    parity=(-1.)**configs.sum(axis=1)
    zeta=sign*np.dot(weights,parity)
    np.testing.assert_allclose(zeta,sign*np.prod(np.tanh(GAPS[:n]/(2*T))),atol=1e-14)
    select=(1+sign*parity*parity_mean)/2
    acceptance=np.dot(weights,select)
    bath_energy=np.dot(weights*select,energy)/acceptance
    return zeta,acceptance,bath_energy


def run():
    h0,h1=dimer(1.),dimer(.88)
    initial=np.kron(thermal(h0),thermal(h1))
    p=mean(initial,PAB)
    np.testing.assert_allclose(PAB@initial,initial@PAB,atol=2e-14)
    ramp=np.eye(4,dtype=complex)
    # Eight real holds of duration 1.8/8, with sharp, specified radius updates.
    radii=1.-.12*(np.arange(8)+.5)/8
    for r in radii:
        ramp=prop(dimer(r),1.8/8)@ramp
    ramp=np.kron(ramp,I4)
    ha0,ha,hb=np.kron(h0,I4),np.kron(h1,I4),np.kron(I4,h1)
    link=G*np.kron(XA,XA)
    h=ha+hb+link
    e,v=np.linalg.eigh(h)
    np.testing.assert_allclose(PAB@h,h@PAB,atol=1e-14)
    vals,vecs=np.linalg.eigh(h1)
    assert np.vdot(vecs[:,0],P@vecs[:,0])>.99
    assert np.vdot(vecs[:,1],P@vecs[:,1])<-.99
    matrix_element=abs(vecs[:,0].conj()@XA@vecs[:,1])
    t=np.pi/(2*G*matrix_element**2)

    def contact(zeta,halfwidth):
        rho=initial@(np.eye(16)+zeta*PAB)/(1+zeta*p)
        prepared=ramp@rho@ramp.conj().T
        work_comp=mean(prepared,ha)-mean(rho,ha0)
        assert abs(mean(prepared,link))<1e-14
        ending=averaged_state(prepared,e,v,t,halfwidth)
        exchanged=-mean(ending-prepared,hb)
        absorbed=mean(ending-prepared,ha)
        switch_work=-mean(ending,link)
        np.testing.assert_allclose(absorbed,exchanged+switch_work,atol=5e-13)
        np.testing.assert_allclose(mean(ending,ha+hb)-mean(rho,ha0+hb),
                                   work_comp+switch_work,atol=5e-13)
        return dict(heat_out_of_neighbor=exchanged,dimer_energy_during_contact=absorbed,
                    switch_work=switch_work,compression_work_dimer=work_comp,
                    target_even_before=(1+mean(prepared,PA))/2,
                    target_even_after=(1+mean(ending,PA))/2)
    halfwidth=2.
    plus,minus=contact(1.,halfwidth),contact(-1.,halfwidth)
    q0=contact(0.,halfwidth)["heat_out_of_neighbor"]
    q1=(1+p)*plus["heat_out_of_neighbor"]-q0
    boundary=-q0/q1
    rows=[]
    point_windows={}
    slope_bound=np.linalg.norm(link@hb-hb@link,ord=2)
    offsets=np.linspace(-halfwidth,halfwidth,801)
    for n in range(7):
        zeta,accept,bath=prepare_spectators(n,1,p)
        event=contact(zeta,halfwidth)
        np.testing.assert_allclose(event["heat_out_of_neighbor"],(q0+zeta*q1)/(1+zeta*p),
                                   atol=3e-14)
        rows.append(dict(n=n,zeta=zeta,acceptance=accept,initial_spectator_energy=bath,
                         point_time_heat_out_of_neighbor=contact(zeta,0)["heat_out_of_neighbor"],**event))
        if n in (0,1):
            rho=initial@(np.eye(16)+zeta*PAB)/(1+zeta*p)
            prepared=ramp@rho@ramp.conj().T
            points=[-mean(averaged_state(prepared,e,v,t+dt,0)-prepared,hb) for dt in offsets]
            margin=slope_bound*(offsets[1]-offsets[0])/2+1e-11
            point_windows[str(n)]=[min(points)-margin,max(points)+margin]
    assert plus["heat_out_of_neighbor"]<0<rows[-1]["heat_out_of_neighbor"]
    assert 0<boundary<1
    assert abs(rows[-1]["switch_work"])<rows[-1]["heat_out_of_neighbor"]/10
    later=averaged_state(ramp@initial@ramp.conj().T,e,v,2*t,halfwidth)
    recur=-mean(later-ramp@initial@ramp.conj().T,hb)
    detuned={}
    for added_splitting in [.013,.07]:
        neighbor=h1+added_splitting*np.kron(Z,I2)/2
        bath_op=np.kron(I4,neighbor)
        product=np.kron(thermal(h0),thermal(neighbor))
        parity=mean(product,PAB)
        zeta,_,_=prepare_spectators(1,1,parity)
        rho=product@(np.eye(16)+zeta*PAB)/(1+zeta*parity)
        before=ramp@rho@ramp.conj().T
        ed,vd=np.linalg.eigh(ha+bath_op+link)
        after=averaged_state(before,ed,vd,t,halfwidth)
        q=-mean(after-before,bath_op)
        w=-mean(after,link)
        np.testing.assert_allclose(mean(after-before,ha),q+w,atol=5e-14)
        bare_spacing=min(np.diff(np.linalg.eigvalsh(ha+bath_op)))
        detuned[str(added_splitting)]={
            "min_bare_two_dimer_level_spacing_at_contact":bare_spacing,
            "min_contact_level_spacing":min(np.diff(ed)),
            "neighbor_heat":q,"switch_work":w}
        assert bare_spacing>1e-6 and min(np.diff(ed))>1e-6 and q>abs(w)
    return dict(temperature=T,contact_strength=G,initial_target_radius=1.,
                neighbor_and_contact_radius=.88,ramp_radii=radii.tolist(),ramp_hold_time=1.8/8,
                opposite_parity_transition_energy=vals[1]-vals[0],
                single_end_matrix_element=matrix_element,contact_time=t,read_halfwidth=halfwidth,
                joint_parity_mean_no_filter=p,reservoir_spin_gaps=GAPS.tolist(),
                empty_spring_storage=.5*64*(1-.88)**2,q0=q0,q1=q1,
                all_stop_times_bound_over_4_time_units=point_windows,
                max_abs_neighbor_heat_time_derivative=slope_bound,
                single_spectator_gap_at_average_heat_zero=2*T*np.arctanh(boundary),
                zeta_at_zero_neighbor_heat=boundary,total_even_samples=rows,
                fixed_odd_no_spectators=minus,unconditioned_later_window_heat=recur,
                detuned_neighbor_same_timing_one_spectator=detuned)


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    else:
        np.testing.assert_allclose(a,b,rtol=3e-10,atol=2e-12)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result=run()
    if parser.parse_args().check:
        compare(result,json.loads(OUT.read_text(encoding="utf-8")))
        print("3644 independent check OK")
    else:
        OUT.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
