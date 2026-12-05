"""Actual finite pulse readout of the two-wall string using the two material branches."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
GAMMA,EPS_OVER_B,C=1.,1.,1.
PITCH=1/8
T=.06
KICK_RATIO=.25
NOISE=1e-10
POSITION_RADIUS=1e-5
Y_STATIONS=(.317,.5)
X_TEST=(.5,.75)


def profile(m,n,x,y):
    b=n*n/(m*m+n*n)
    k=2*np.pi*m
    Y=np.cos(2*np.pi*n*y)
    F0=(2*b-b*Y)/4
    F1=(-1-b+Y)/4
    q=EPS_OVER_B*C*(F0*x*(1-x)/2+F1*(np.cos(k*x)-1)/k**2)
    return GAMMA*q,F0+F1*np.cos(k*x)


def weights(L,i,j,w):
    L[i,i]+=w
    L[j,j]+=w
    L[i,j]-=w
    L[j,i]-=w


def local_graph(m,n,y):
    shape=(9,3,3)
    index=np.arange(np.prod(shape)).reshape(shape)
    L=np.zeros((index.size,index.size))
    for i,j,k in np.ndindex(shape):
        v=index[i,j,k]
        U,_=profile(m,n,i*PITCH,y+(j-1)*PITCH)
        if i+1<shape[0]:
            weights(L,v,index[i+1,j,k],1.)
        if j+1<shape[1]:
            weights(L,v,index[i,j+1,k],np.exp(-2*U))
        if k+1<shape[2]:
            weights(L,v,index[i,j,k+1],np.exp(2*U))
    return L,index


def moment(t,p):
    return t**p*(1-(1-KICK_RATIO)**(p+1))/((p+1)*KICK_RATIO)


def estimate(spectrum,U,index,mass2,t):
    tau=KICK_RATIO*t
    w=np.sqrt(spectrum+mass2)
    signal=np.sinc(w*tau/(2*np.pi))*np.sin(w*(t-tau/2))/w
    response=(U*signal)@U.T
    src=index[:,1,1]
    return 6*np.stack([response[index[:,2,1],src],response[index[:,1,2],src]],
                      axis=1)/moment(t,3)


def stable_neighbour_response(A,index,t):
    """Integrate the rectangular kick by powers, without subtracting the large onsite amplitude."""
    src=index[:,1,1]
    targets=(index[:,2,1],index[:,1,2])
    power=np.eye(len(A))[:,src]
    columns=np.arange(len(src))
    response=np.zeros((len(src),2))
    for j in range(1,8):
        power=A@power
        factor=6*(-1)**j*moment(t,2*j+1)/(math.factorial(2*j+1)*moment(t,3))
        response+=factor*np.stack([power[dst,columns] for dst in targets],axis=1)
    return response


def error_bounds():
    # Maximum over TM120/TM210 and both independently centered material arrays.
    fzero,fone=.6,.7
    kmin=2*math.pi
    max_U=GAMMA*EPS_OVER_B*C*(fzero/8+2*fone/kmin**2)
    link_min=math.exp(-2*max_U)
    ax=4+4*(1+2*math.exp(2*max_U))
    # Spectral Taylor remainder through A²; Richardson cancels that term.
    one= ax**2 * moment(T,5)/(20*moment(T,3))
    rho=ax**3 * (moment(T,7)/moment(T,3))/840 * (1+4/16)/3
    detector=NOISE*(4*6/moment(T/2,3)+6/moment(T,3))/3
    w_error=rho+detector
    assert w_error<link_min
    # Each tap represents its registered location to the quoted aperture.
    max_x=fzero/2+fone/kmin
    max_y=(.8*math.pi)/8+2*math.pi/kmin**2
    position=(max_x+max_y)*POSITION_RADIUS
    u_error=w_error/(2*(link_min-w_error))+position
    return dict(max_abs_gamma_q=max_U,A_norm2_upper=ax,single_time_bias_upper=one,
                extrapolated_bias_upper=rho,raw_noise_to_link_upper=detector,
                total_link_error_upper=w_error,geometry_position_error_upper=position,
                total_gamma_q_error_upper=u_error)


def centered_neg_second(values,i,skip):
    return (2*values[i]-values[i-skip]-values[i+skip])/(PITCH*skip)**2


def run():
    parent=json.loads((HERE.parent/'2661'/'inputs.json').read_text(encoding='utf8'))
    assert parent['gear_gain']==GAMMA and parent['onsite_squared_frequencies']==[1,4]
    bound=error_bounds()
    rows=[]
    for m,n in ((1,2),(2,1)):
        k=2*np.pi*m
        filters=[np.sinc(k*PITCH*h/(2*np.pi))**2 for h in (1,2)]
        a=(1-filters[1])/(filters[0]-filters[1])
        curb=4*bound['total_gamma_q_error_upper']*(abs(a)/PITCH**2+
              abs(1-a)/(2*PITCH)**2)/(GAMMA*EPS_OVER_B*C)
        for yy in Y_STATIONS:
            L,index=local_graph(m,n,yy)
            ev,evectors=np.linalg.eigh(L)
            raw={}
            per={}
            force=profile(m,n,np.array(X_TEST),yy)[1]
            for mass2 in (1,4):
                assert ev[-1]+mass2<=bound['A_norm2_upper']
                A=L+mass2*np.eye(len(L))
                big=stable_neighbour_response(A,index,T)
                small=stable_neighbour_response(A,index,T/2)
                for time,stable in ((T,big),(T/2,small)):
                    spectral=estimate(ev,evectors,index,mass2,time)
                    assert np.max(abs(spectral-stable))<2e-10
                    trunc=6*bound['A_norm2_upper']**8*moment(time,17)/(math.factorial(17)*moment(time,3))
                    assert trunc<1e-18
                est=(4*small-big)/3
                u=(np.log(est[:,1])-np.log(est[:,0]))/4
                truth=profile(m,n,np.arange(9)*PITCH,yy)[0]
                truew=np.stack((np.exp(-2*truth),np.exp(2*truth)),axis=1)
                assert np.max(abs(est-truew))<bound['extrapolated_bias_upper']
                assert np.max(abs(u-truth))<bound['total_gamma_q_error_upper']
                inferred=[]
                for x in X_TEST:
                    i=round(x/PITCH)
                    vals=[centered_neg_second(u,i,h)/(GAMMA*EPS_OVER_B*C) for h in (1,2)]
                    inferred.append(a*vals[0]+(1-a)*vals[1])
                inferred=np.array(inferred)
                assert max(abs(inferred-force))<curb
                raw[mass2]=big
                per[str(mass2)]={'gamma_q_at_two_pads':u[[4,6]].tolist(),
                    'curvature_load_at_two_pads':inferred.tolist(),
                    'signed_face_difference':inferred[1]-inferred[0],
                    'largest_link_bias_without_readout_noise':np.max(abs(est-truew))}
            # Separate finite-time mass-dependent residue. By Taylor, the next
            # two branch remainders and the two actual raw datum errors bound it.
            i=4
            w0=math.exp(-2*profile(m,n,X_TEST[0],yy)[0])
            diff=raw[4][i,0]-raw[1][i,0]
            pred=-3*w0*moment(T,5)/(10*moment(T,3))
            diff_error=2*bound['A_norm2_upper']**3*moment(T,7)/(840*moment(T,3))
            diff_error+=12*NOISE/moment(T,3)
            diff_error+=3*bound['total_link_error_upper']*moment(T,5)/(10*moment(T,3))
            assert abs(diff-pred)<diff_error and abs(pred)>diff_error
            assert abs(force[1]-force[0])>2*curb
            rows.append({'mode':f'TM{m}{n}0','y':yy,'two_scale_coeff_a':a,
                'actual_separate_ports':per,'direct_wall_load':force.tolist(),
                'direct_wall_signed_face_difference':float(force[1]-force[0]),
                'one_face_curvature_error_upper':curb,
                'two_face_error_upper':2*curb,'raw_single_time_heavy_minus_light_y':diff,
                'predicted_raw_mass_difference':pred,'raw_mass_difference_error_upper':diff_error})
    return {'round':2662,'model':'probes are the two distinct mass eigenbranches of round 2661; only nearest y/z bonds are read',
            'gamma':GAMMA,'epsilon_over_B':EPS_OVER_B,'C':C,'side_L':1,'pitch':PITCH,
            'weight_formula':'w_y=exp(-2 gamma q), w_z=exp(2 gamma q)',
            'normalized_impulse_length_fraction':KICK_RATIO,'read_time':T,
            'raw_displacement_absolute_error':NOISE,'each_position_radius':POSITION_RADIUS,
            'analytic_bounds':bound,'rows':rows}


def rounded(x):
    if isinstance(x,dict):
        return {k:rounded(v) for k,v in x.items()}
    if isinstance(x,list):
        return [rounded(v) for v in x]
    if isinstance(x,(float,np.floating)):
        return float(format(x,'.6g'))
    return x


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    result=rounded(run())
    blob=(json.dumps(result,indent=2,allow_nan=False)+'\n').encode('utf8')
    target=HERE/'probe_readout_results.json'
    if p.parse_args().check:
        assert json.loads(target.read_text(encoding='utf8'))==result
    else:
        target.write_bytes(blob)
    print('2662 probe PASS',hashlib.sha256(blob).hexdigest()[:12])
    print(result['analytic_bounds'])
    for row in result['rows']:
        print(row['mode'],row['y'],row['direct_wall_signed_face_difference'],
              row['two_face_error_upper'],row['raw_single_time_heavy_minus_light_y'],
              row['raw_mass_difference_error_upper'])
