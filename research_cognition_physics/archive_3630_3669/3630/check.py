"""Axial bond spectroscopy predicts oblique propagation and work on a shearing frame."""
import argparse
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def invert(c,r):
    zero,pi,difference=r
    total=(zero-pi)/2
    return np.array([(zero+pi)/2-c,(total+difference)/2,(total-difference)/2])


def from_axis(cfg,s):
    h=cfg["onsite_conversion"]
    rows={r[0]:r for r in cfg["axial_model_readings"]}
    b=[invert(h,rows[e][1:4])[i] for i,e in enumerate((0,s,-s))]
    db=[0,invert(0,rows[s][4:7])[1],-invert(0,rows[-s][4:7])[2]]
    return np.array(b),np.array(db)


def element(b,x,y):
    phase=np.exp(1j*x)
    e=np.exp(1j*y)
    return phase*(b[0]+b[1]*e+b[2]*e.conj())


def matrix(f,m):
    return np.array([[m,np.conj(f)],[f,-m]],complex)


def band(cfg,s,x,y,hinge=False):
    b,db=from_axis(cfg,s)
    h=cfg["onsite_conversion"]
    extra=cfg["hinge_gain"] if hinge else 0
    lengths=np.hypot(1+np.array([s,-s]),1)
    m=cfg["mass_detuning"]+extra*(lengths[0]-lengths[1])
    dm=extra*((1+s)/lengths[0]+(1-s)/lengths[1])
    f=h+element(b,x,y)
    df=element(db,x,y)
    fx=1j*(f-h)
    fy=1j*np.exp(1j*x)*(b[1]*np.exp(1j*y)-b[2]*np.exp(-1j*y))
    E=np.sqrt(m*m+abs(f)**2)
    velocity=np.real(f.conj()*np.array([fx,fy]))/E
    lab=np.array([velocity[0]+s*velocity[1],velocity[1]])
    force=-(np.real(f.conj()*df)+m*dm)/E
    return matrix(f,m),matrix(df,dm),dict(gap=2*E,upper_force=force,
                 upper_material_velocity=velocity.tolist(),upper_lab_velocity=lab.tolist(),
                 upper_A_population=(1+m/E)/2)


def cyclic(cfg,k,hinge):
    s=cfg["shear"]
    h0,_,before=band(cfg,0,*k,hinge)
    h,dh,after=band(cfg,s,*k,hinge)
    e0,v0=np.linalg.eigh(h0)
    es,vs=np.linalg.eigh(h)
    initial=v0[:,0]
    axis=band(cfg,0,0,np.pi/2)[2]
    hold=np.pi/axis["gap"]
    state=vs@(np.exp(-1j*es*hold)*(vs.conj().T@initial))
    def avg(vec,op):
        return np.vdot(vec,op@vec).real
    w1=avg(initial,h-h0)
    w2=avg(state,h0-h)
    p=abs(np.vdot(v0[:,1],state))**2
    np.testing.assert_allclose(w1+w2,(e0[1]-e0[0])*p,atol=2e-14)
    return dict(initial_band=before,sheared_band=after,hold=hold,
                opening_work=w1,closing_work=w2,return_work=w1+w2,
                upper_band_after_return=p,force_just_before_return=-avg(state,dh),
                A_population_after_return=abs(state[0])**2)


def finite_cycle(cfg,k,steps):
    # Extra controlled-family input for the intervening positions only:
    # each radial gain is quadratic in the axial extension on this interval.
    h=cfg["onsite_conversion"]
    raw=cfg["axial_model_readings"]
    e=np.array([row[0] for row in raw])
    raw_b=np.array([invert(h,row[1:4]) for row in raw])
    coeff=np.polynomial.polynomial.polyfit(e,raw_b,2)
    for row in raw:
        np.testing.assert_allclose(coeff[1]+2*row[0]*coeff[2],invert(0,row[4:7]),atol=2e-13)
    def op(s):
        args=np.array([0,s,-s])
        bonds=coeff[0]+coeff[1]*args+coeff[2]*args**2
        return matrix(h+element(bonds,*k),cfg["mass_detuning"])
    def propagate(state,ham,time):
        levels,vec=np.linalg.eigh(ham)
        return vec@(np.exp(-1j*time*levels)*(vec.conj().T@state))
    base=op(0)
    peak=op(cfg["shear"])
    axis=band(cfg,0,0,np.pi/2)[2]
    hold=np.pi/axis["gap"]
    levels,v=np.linalg.eigh(base)
    state=v[:,0]
    previous=base
    work=0
    for up in (True,False):
        for i in range(steps):
            moment=(i+.5)/steps
            x=(1-np.cos(np.pi*moment))/2
            ham=op(cfg["shear"]*(x if up else 1-x))
            work+=np.vdot(state,(ham-previous)@state).real
            state=propagate(state,ham,cfg["smooth_ramp_time"]/steps)
            previous=ham
        end=peak if up else base
        work+=np.vdot(state,(end-previous)@state).real
        previous=end
        if up:
            state=propagate(state,peak,hold)
            opening=work
    p=abs(np.vdot(v[:,1],state))**2
    np.testing.assert_allclose(work,(levels[1]-levels[0])*p,atol=1e-12)
    return dict(opening_work=opening,closing_work=work-opening,net_work=work,
                return_excitation=p)


def packet(cfg):
    n=cfg["side"]
    s=cfg["shear"]
    h=cfg["onsite_conversion"]
    m=cfg["mass_detuning"]
    b,_=from_axis(cfg,s)
    coords=np.arange(n)
    centers=np.array(cfg["packet_center"])
    ks=2*np.pi*np.fft.fftfreq(n)
    x,y=np.meshgrid(ks,ks,indexing="ij")
    target=2*np.pi*np.array(cfg["oblique_mode"])/n
    d=np.array([np.angle(np.exp(1j*(x-target[0]))),np.angle(np.exp(1j*(y-target[1])))])
    width=2*np.pi*cfg["packet_width_in_mode_numbers"]/n
    amp=np.exp(-np.sum(d*d,axis=0)/(4*width**2))*np.exp(-1j*(centers[0]*x+centers[1]*y))
    amp/=np.linalg.norm(amp)
    f=h+element(b,x,y)
    E=np.sqrt(m*m+abs(f)**2)
    time=cfg["flight_time"]
    # Genuine A/B conversion from initially pure species A or B.
    co=np.cos(E*time)
    si=-1j*np.sin(E*time)/E
    rows=[]
    for A,B in ((co+m*si,f*si),(f.conj()*si,co-m*si)):
        a=np.fft.ifft2(amp*A,norm="ortho")
        bfield=np.fft.ifft2(amp*B,norm="ortho")
        prob=abs(a)**2+abs(bfield)**2
        np.testing.assert_allclose(prob.sum(),1)
        # Window at the head and tail of the same packet, in material coordinates.
        dx=coords[:,None]-centers[0]
        dy=coords[None,:]-centers[1]
        direction=dx+(s+1)*dy
        rows.append(dict(final_A_probability=np.sum(abs(a)**2),lab_centroid_shift=[
                         np.sum(prob*(dx+s*dy)),np.sum(prob*dy)],
                         lower_oblique_receiver=prob[direction<=-4].sum(),
                         upper_oblique_receiver=prob[direction>=4].sum(),
                         probability_on_outer_row_or_column=prob[(abs(dx)>=n/2-1)|(abs(dy)>=n/2-1)].sum()))
    return rows


def compute(cfg):
    k=2*np.pi*np.array(cfg["oblique_mode"])/cfg["side"]
    s=cfg["shear"]
    b,db=from_axis(cfg,s)
    # Directly reassemble the three oriented bonds in finite real space.
    r=int(cfg["side"])
    rng=np.random.default_rng(3630)
    wave=rng.normal(size=(r,r))+1j*rng.normal(size=(r,r))
    direct=cfg["onsite_conversion"]*wave.copy()
    for coeff,dy in zip(b,(0,1,-1)):
        direct+=coeff*np.roll(wave,(-1,-dy),axis=(0,1))
    ks=2*np.pi*np.fft.fftfreq(r)
    x,y=np.meshgrid(ks,ks,indexing="ij")
    transformed=(cfg["onsite_conversion"]+element(b,x,y))*np.fft.fft2(wave)
    np.testing.assert_allclose(np.fft.ifft2(transformed),direct,atol=1e-13)
    slow=finite_cycle(cfg,k,512)
    fine=finite_cycle(cfg,k,1024)
    delta=abs(slow["net_work"]-fine["net_work"])
    assert delta<2e-8
    return dict(shear_bonds=b.tolist(),shear_slopes=db.tolist(),oblique_k=k.tolist(),
                central=cyclic(cfg,k,False),differential_hinge=cyclic(cfg,k,True),
                finite_ramp=fine,ramp_step_doubling_change=delta,
                finite_packet_initial_A_then_B=packet(cfg))


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list) and a and isinstance(a[0],dict):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    else:
        np.testing.assert_allclose(a,b,atol=2e-10,rtol=1e-9)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    result=compute(json.loads((HERE/"inputs.json").read_bytes()))
    out=HERE/"results.json"
    if p.parse_args().check:
        compare(result,json.loads(out.read_bytes()))
        print("3630 OK")
    else:
        out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
