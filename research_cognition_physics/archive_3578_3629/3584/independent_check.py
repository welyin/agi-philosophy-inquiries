"""Compact solenoidal force stencils in the finite triangular elastic material."""
import json
import math
from pathlib import Path
import sys
import numpy as np


A=1.4184479707712998
B=.003542563811300586
S=1.1256551158214805
M=100.
AXES=np.array([[1.,0.],[.5,math.sqrt(3)/2],[-.5,math.sqrt(3)/2]])
R=48
WIDTH=8.
TIMES=[260.,300.,340.,380.,420.,460.,500.,540.]


def spectrum(phase):
    cos=np.cos(phase)
    w=np.sin(phase)@AXES
    d=4*A*np.einsum('...j,ji,jl->...il',1-cos,AXES,AXES)
    d+=4*B*w[...,None]*w[...,None,:]
    d/=M
    mid=(d[...,0,0]+d[...,1,1])/2
    half=(d[...,0,0]-d[...,1,1])/2
    split=np.hypot(half,d[...,0,1])
    good=split>1e-13
    p=np.zeros_like(d)
    p[...,0,0]=.5+.5*np.divide(half,split,out=np.zeros_like(half),where=good)
    p[...,1,1]=1-p[...,0,0]
    p[...,0,1]=p[...,1,0]=.5*np.divide(d[...,0,1],split,out=np.zeros_like(half),where=good)
    return w,p,np.sqrt(np.maximum(mid-split,0)),np.sqrt(mid+split),cos


def directional(q,theta):
    angle=math.radians(theta)
    n=np.array([math.cos(angle),math.sin(angle)])
    w,p,_,_,_=spectrum(q*(AXES@n))
    rot=np.array([-w[1],w[0]])/np.linalg.norm(w)
    return float(np.linalg.norm(p@rot))


def sampled_arrivals(wt,wl,weight_t,weight_l):
    # Integer times, exact sinusoidal recurrence. Only check times after the complete pulse.
    modes=np.stack([wt,wl])
    coeff=np.stack([weight_t,weight_l])
    coeff=np.divide(coeff,modes,out=np.zeros_like(coeff),where=modes>1e-12)
    p0=np.zeros_like(modes)
    p1=np.sin(modes)
    c2=2*np.cos(modes)
    curve=[]
    for t in range(1,541):
        if t>=WIDTH/2:
            curve.append((t,float(np.sum(p1*coeff)/wt.size)))
        p0,p1=p1,c2*p1-p0
    peak=max(curve,key=lambda row:abs(row[1]))
    first=[]
    for threshold in [1e-7,1e-6,1e-5,1e-4]:
        first.append([threshold,*next(row for row in curve if abs(row[1])>=threshold)])
    return dict(integer_time_first_crossings=first,largest_sample_through_540=peak)


def experiment(n):
    k=2*math.pi*np.fft.fftfreq(n)
    h,j=np.meshgrid(k,k,indexing='ij')
    w,p,wt,wl,cos=spectrum(np.stack([h,j,j-h],axis=-1))
    normal=np.stack([-w[...,1],w[...,0]],axis=-1)
    assert np.max(abs(np.sum(normal*w,axis=-1)))<1e-13
    zphase=np.sin(R*h)
    spectral=[]
    sample=[]
    for steps in [0,3,6,12]:
        envelope=((1+2*cos.sum(axis=-1))/7)**steps
        f=normal*envelope[...,None]
        fL=np.einsum('...ij,...j->...i',p,f)
        fT=f-fL
        lshape=np.sinc(wl*WIDTH/(2*math.pi))
        tshape=np.sinc(wt*WIDTH/(2*math.pi))
        el=float(np.mean(np.sum(fL**2,axis=-1)*lshape**2)/(2*M))
        et=float(np.mean(np.sum(fT**2,axis=-1)*tshape**2)/(2*M))
        spectral.append([steps,el/(el+et),el+et])
        if steps!=6:
            continue
        radial=w*envelope[...,None]
        radial_l=np.einsum('...ij,...j->...i',p,radial)
        radial_t=radial-radial_l
        arrivals=sampled_arrivals(wt,wl,zphase*fT[...,1]*tshape/M,zphase*fL[...,1]*lshape/M)
        # + and - lobes have Fourier amplitude -i sin. The receiver at +R uses sin(Rh).
        for time in TIMES:
            fl=(time/M)*np.sinc(wl*time/math.pi)*lshape
            ft=(time/M)*np.sinc(wt*time/math.pi)*tshape
            ly=float(np.mean(zphase*fL[...,1]*fl))
            ty=float(np.mean(zphase*fT[...,1]*ft))
            null=float(np.mean(zphase*(fT[...,0]*ft+fL[...,0]*fl)))
            defect=.01*float(np.mean(zphase*(radial_t[...,0]*ft+radial_l[...,0]*fl)))
            assert abs(null)<1e-13
            # Reciprocal test: unit y point kick at +R, read the distributed conjugate curl.
            y=np.array([0.,1.])
            p_y=p@y
            reverse=float(np.mean(zphase*(np.sum((y-p_y)*f,axis=-1)*ft+np.sum(p_y*f,axis=-1)*fl)))
            assert abs(reverse-(ly+ty))<1e-13
            sample.append([time,ly+ty,ly,ty,defect])
    return dict(longitudinal_work_fraction_and_total=spectral,
                delay_vertical_total_L_T_horizontal_one_percent_radial=sample,**arrivals)


def compute():
    trial=experiment(256)
    large=experiment(384)
    near=np.asarray(trial['delay_vertical_total_L_T_horizontal_one_percent_radial'])
    far=np.asarray(large['delay_vertical_total_L_T_horizontal_one_percent_radial'])
    diff=float(np.max(abs(near[:,1:]-far[:,1:])))
    # The individual L/T projectors have long-ranged kernels; only total and actual pickup need agree.
    physical=float(np.max(abs(near[:,[1,4]]-far[:,[1,4]])))
    assert physical<2e-12
    assert [r[1] for r in trial['integer_time_first_crossings']]==[r[1] for r in large['integer_time_first_crossings']]
    coeff=A/(64*(1.5*A+9*B))
    drows=[[q,directional(q,15),directional(q,0)] for q in [.03,.3,.65,1.3]]
    assert abs(drows[0][1]/.03**2-coeff)<3e-6 and max(abs(row[2]) for row in drows)<1e-12
    return dict(sampled_boxes=[256,384],distance_rows=R, pulse_width=WIDTH,smoothing_steps=6,
                spacing=S,mass=M,coefficient_at_sin6theta_one=coeff,
                directional_q_longitudinal_amplitude_at_15_and_0_degrees=drows,
                second_box_physical_difference=physical,second_box_all_difference=diff,
                centre_time_L=R/math.sqrt((2.25*A+9*B)/M),
                centre_time_T=R/math.sqrt(.75*A/M),**large)


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:compare(a[k],b[k])
    elif isinstance(a,(tuple,list)):
        assert len(a)==len(b)
        for x,y in zip(a,b):compare(x,y)
    else:
        assert math.isclose(a,b,rel_tol=3e-7,abs_tol=2e-13),(a,b)


if __name__=='__main__':
    result=compute()
    dest=Path(__file__).with_name('independent_results.json')
    if sys.argv[1:]==['--check']:
        compare(result,json.loads(dest.read_text(encoding='utf8')))
        print('3584 independent OK')
    elif not sys.argv[1:]:
        dest.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    else:
        raise SystemExit('use --check or no argument')
