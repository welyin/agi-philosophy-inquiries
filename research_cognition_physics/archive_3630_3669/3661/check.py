"""Quantum material with one moving node, two weighted loadings and reversed order."""
import argparse
import json
import math
import os
from pathlib import Path

os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import numpy as np

HERE=Path(__file__).resolve().parent
P=json.loads((HERE/'inputs.json').read_text(encoding='utf8'))
ROOT=json.loads((HERE/P['archived_band']).read_text(encoding='utf8'))[-1]['root']
L=P['length']
M=P['rod_mass']
OMEGA=P['rod_frequency']
SPRING=M*OMEGA**2/2
ANGLE=ROOT['angle']
SLOPE=P['bridge_fractional_slope']
SITE=np.arange(L)
QS=2*np.pi/L


def f(k):
    return 2*(np.cos(ANGLE)*np.sin(k)-np.sin(ANGLE)*np.sin(3*k))


def material(m):
    h=np.diag(m*(-1.)**SITE).astype(complex)
    derivative=np.zeros_like(h)
    for r,j in [(1,math.cos(ANGLE)),(3,-math.sin(ANGLE))]:
        ends=(SITE+r)%L
        h[SITE,ends]=-1j*j
        h[ends,SITE]=1j*j
        slope=-SLOPE*((ends==0).astype(float)-(SITE==0).astype(float))/r
        derivative[SITE,ends]=-1j*j*slope
        derivative[ends,SITE]=1j*j*slope
    return h,derivative


def weight(h,profile):
    return h*(profile[:,None]+profile[None,:])/2


def packet(m,modes):
    vectors=[]
    for mode in modes:
        k=mode*QS
        e=math.hypot(f(k),m)
        spin=np.array([e+f(k),m])
        spin/=np.linalg.norm(spin)
        vectors.append(np.exp(1j*k*SITE)*(spin[0]+(-1.)**SITE*spin[1])/math.sqrt(L))
    return sum(vectors)/math.sqrt(len(modes))


def osc(n):
    a=np.diag(np.sqrt(np.arange(1,n)),1)
    coord=(a+a.T)/math.sqrt(2*M*OMEGA)
    q2=(a@a+(a@a).T+np.diag(2*np.arange(n)+1))/(2*M*OMEGA)
    energy=OMEGA*np.diag(np.arange(n)+.5)
    return coord,q2,energy


def action(ho,h,coord,dh):
    def apply(state):
        return ho@state + state@h.T + coord@state@dh.T
    bound=np.linalg.norm(ho,2)+np.linalg.norm(h,2)+np.linalg.norm(coord,2)*np.linalg.norm(dh,2)
    return apply,bound


def propagate(state,device,duration):
    apply,bound=device
    steps=max(1,math.ceil(abs(duration)*bound/2))
    scale=-1j*duration/steps
    for _ in range(steps):
        term=state
        total=state.copy()
        for order in range(1,25):
            term=scale/order*apply(term)
            total+=term
        state=total
    return state


def mean(state,op):
    return np.vdot(state,op(state))


def run_case(m,modes,index,levels,tension=None,finite=False):
    q=index*QS
    coord,q2,energy=osc(levels)
    h,dh=material(m)
    psi=packet(m,modes)
    state=np.zeros((levels,L),complex)
    state[0]=psi
    profile_f,profile_g=np.cos(q*SITE),np.sin(q*SITE)
    hf,hg=weight(h,profile_f),weight(h,profile_g)
    df,dg=weight(dh,profile_f),weight(dh,profile_g)
    optical_stress=np.vdot(psi,dg@psi).real
    of=(1+math.cos(q))/2
    blank_f=energy+(of-1)*SPRING*q2
    marker=np.exp(1j*QS*SITE)
    initial_mark=np.vdot(psi,marker*psi)
    # At real, centered oscillator preparation the <P> and <{P,Q}> mixed terms vanish.
    variance=1/(2*M*OMEGA)
    b=1j*(hf@hg-hg@hf+variance*(df@dg-dg@df))
    initial_derivative=1j*np.vdot(psi,b@(marker*psi)-marker*(b@psi))
    slot_rate=(initial_derivative/initial_mark).imag/QS
    ff=action(blank_f,hf,coord,df)
    lab_vals,lab_vec=np.linalg.eigh(coord)
    lab_phase=(lab_vec*np.exp(1j*QS*lab_vals))@lab_vec.T
    def lab_apply(s):
        out=s*marker
        out[:,0]=lab_phase@s[:,0]
        return out
    def lab_mark(s):
        return mean(s,lab_apply)
    def square(s,tau):
        gfun=action(-tau*math.sin(q)*coord,hg,coord,dg)[0]
        return 1j*(ff[0](gfun(s))-gfun(ff[0](s)))
    def lab_rate(tau):
        deriv=1j*mean(state,lambda s:square(lab_apply(s),tau)-lab_apply(square(s,tau)))
        return (deriv/lab_mark(state)).imag/QS
    intercept=lab_rate(0)
    slope=lab_rate(1)-intercept
    local_fit=(optical_stress/M-intercept)/(slope+math.sin(q)/M)
    if tension is None:
        tension=local_fit
    rod_rate=(optical_stress-tension*math.sin(q))/M
    gg=action(-tension*math.sin(q)*coord,hg,coord,dg)
    uniform=action(energy,h,coord,dh)[0]
    def b_full(s):
        return 1j*(ff[0](gg[0](s))-gg[0](ff[0](s)))
    dq=1j*(mean(state,lambda s:b_full(coord@s))-mean(state,lambda s:coord@b_full(s)))
    assert abs(dq-rod_rate)<2e-12
    ds=1j*mean(state,lambda s:b_full(s*marker)-b_full(s)*marker)
    assert abs(ds-initial_derivative)<3e-12
    result={'mass':m,'modes':modes,'gate_index':index,'prestress':tension,
            'slot_shift_coefficient':slot_rate,'node_shift_coefficient':rod_rate,
            'lab_shift_coefficient':lab_rate(tension),'matter_dG_dQ':optical_stress,
            'node_minus_lab':rod_rate-lab_rate(tension),'prestress_needed_for_this_pair':local_fit}
    if finite:
        measurements=[]
        e_start=mean(state,uniform).real
        for dt in P['pulse_durations']:
            st=state
            for device,duration in [(ff,dt),(gg,dt),(ff,-dt),(gg,-dt)]:
                st=propagate(st,device,duration)
            assert abs(np.linalg.norm(st)-1)<1e-11
            mark=mean(st,lambda s:s*marker)
            dpos=mean(st,lambda s:coord@s).real
            row={'duration':dt, 'node_shift':dpos,
                 'slot_shift':float(np.angle(mark/initial_mark)/QS),
                 'lab_charge_shift':float(np.angle(lab_mark(st)/lab_mark(state))/QS),
                 'end_momentum':mean(st,lambda s:1j*M*(energy@coord-coord@energy)@s).real,
                 'node_ground_loss':float(np.linalg.norm(st[1:])**2),
                 'work_after_restoration':mean(st,uniform).real-e_start,
                 'top_two_populations':float(np.linalg.norm(st[-2:])**2)}
            measurements.append(row)
        result['loop']=measurements
        bias=P['positive_lapse_bias']
        forward=[]
        for dt in P['pulse_durations']:
            contrast=np.zeros(5)
            for sf in (-1,1):
                hf_pos=action(bias*energy+sf*blank_f,bias*h+sf*hf,coord,bias*dh+sf*df)
                for sg in (-1,1):
                    hg_pos=action(bias*energy-sg*tension*math.sin(q)*coord,
                                  bias*h+sg*hg,coord,bias*dh+sg*dg)
                    orders=[]
                    for first,second in [(hf_pos,hg_pos),(hg_pos,hf_pos)]:
                        end=propagate(propagate(state,first,dt),second,dt)
                        assert abs(np.linalg.norm(end)-1)<2e-11
                        vals=[mean(end,lambda s:coord@s).real,
                              np.angle(lab_mark(end)/lab_mark(state))/QS,
                              mean(end,lambda s:1j*M*(energy@coord-coord@energy)@s).real,
                              mean(end,uniform).real-e_start,np.linalg.norm(end[1:])**2]
                        orders.append(np.array(vals))
                    contrast+=sf*sg*(orders[0]-orders[1])/4
                    if sf==sg==1:
                        example=[o.tolist() for o in orders]
            forward.append({'duration_each':dt,'weighted_order_difference':contrast.tolist(),
                            'raw_plus_plus_order_FG_then_GF':example})
        result['positive_lapse']=forward
    return result


def run():
    light,heavy=sorted(ROOT['masses'])
    first=P['calibration_modes']
    # Use a clamped-wave/length-gain measurement and loaded control derivative in the light arm.
    lower,upper=P['oscillator_cutoffs']
    tau=run_case(light,first,1,lower)['prestress']
    rows=[]
    worst=0
    for mass in (light,heavy):
        for modes,index in [(first,1),(P['heldout_modes'],1),(first,2)]:
            lo=run_case(mass,modes,index,lower,tau,True)
            hi=run_case(mass,modes,index,upper,tau,True)
            for a,b in zip(lo['loop'],hi['loop']):
                worst=max(worst,max(abs(a[k]-b[k]) for k in b if k!='top_two_populations'))
            for a,b in zip(lo['positive_lapse'],hi['positive_lapse']):
                for k in ('weighted_order_difference','raw_plus_plus_order_FG_then_GF'):
                    worst=max(worst,float(np.max(abs(np.array(a[k])-np.array(b[k])))))
            rows.append(hi)
    h,dh=material(light)
    dg=weight(dh,np.sin(QS*SITE))
    pairs=[]
    for start in (0,P['localized_pair_distance']):
        psi=np.zeros(L,complex)
        psi[start]=1/math.sqrt(2)
        psi[start+1]=1j/math.sqrt(2)
        force=np.vdot(psi,dg@psi).real
        pairs.append({'start':start,'energy':np.vdot(psi,h@psi).real,
                      'matter_dG_dQ':force,'node_rate':(force-tau*math.sin(QS))/M})
    assert worst<1e-8
    return {'tension_from_light':tau,'spring_each':SPRING,
            'individual_spring_rest_length_at_unit_spacing':1-tau/SPRING,
            'positive_lapse_readout_columns':['node_position','laboratory_charge_fringe_shift',
                                             'node_momentum','restored_work','excited_node_probability'],
            'cases':rows,'local_partner_arms':pairs,
            'cutoff_max_absolute_change':worst}


def same(a,b):
    if isinstance(a,dict):
        return isinstance(b,dict) and a.keys()==b.keys() and all(same(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return isinstance(b,list) and len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    if isinstance(a,str):
        return a==b
    return math.isclose(a,b,rel_tol=1e-8,abs_tol=3e-11)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    current=run()
    output=HERE/'results.json'
    if parser.parse_args().check:
        if not same(current,json.loads(output.read_text(encoding='utf8'))):
            raise SystemExit('3661 results mismatch')
        print('3661 checks passed')
    else:
        output.write_text(json.dumps(current,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
