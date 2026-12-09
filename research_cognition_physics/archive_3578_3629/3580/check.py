"""Six physical bond projections and mechanical energy transport of the 3578 material."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
P=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
SOURCE=json.loads((HERE/P["parent_results"]).read_text(encoding="utf8"))
A,B,SPACING=(SOURCE[k] for k in ("A","B","selected_spacing_in_s"))
M=P["release_mass_per_node"]
DIR=np.array([[1.,0.],[.5,math.sqrt(3)/2],[-.5,math.sqrt(3)/2]])
AXIAL=np.array([[1,0],[0,1],[-1,1]])


def stiffness(k):
    phase=SPACING*DIR@k
    bulk=np.sin(phase)@DIR
    return 4*A*(DIR.T@(np.maximum(0,1-np.cos(phase))[:,None]*DIR))+4*B*np.outer(bulk,bulk)


def directional(theta,ka):
    theta=math.radians(theta)
    unit=np.array([math.cos(theta),math.sin(theta)])
    k=ka/SPACING*unit
    w2,vec=np.linalg.eigh(stiffness(k)/M)
    frequencies=np.sqrt(w2)
    result=[]
    for band in range(2):
        v=vec[:,band]
        group=[]
        for step in np.eye(2)*.00001:
            group.append(float(v@(stiffness(k+step)-stiffness(k-step))@v/(.00004*M*frequencies[band])))
        result.append(dict(omega=frequencies[band],longitudinal_weight=float((v@unit)**2),group=group,
                           group_angle_degrees=math.degrees(math.atan2(group[1],group[0]))))
    return result


def row_spectrum(k,band):
    if band=="T":
        return np.sqrt(4*A/M)*abs(np.sin(k/2))
    return np.sqrt((12*A*np.sin(k/2)**2+12*B*np.sin(k)**2)/M)


def packet(band,smooth=False):
    n,transverse=P["periodic_shape"]
    width=P["source_supported_halfwidth_rows"]
    count=P["smoothed_pulse_box_count"] if smooth else 1
    width_time=P["smoothed_pulse_box_width"] if smooth else P["pulse_duration"]
    tau=count*width_time
    k0=P["carrier_row_phase"]
    first,last=P["receiver_first_row"],P["receiver_last_row"]
    j=(np.arange(n)+n//2)%n-n//2
    kick=np.zeros(n)
    inside=abs(j)<width
    kick[inside]=P["integrated_peak_force"]*np.cos(k0*j[inside])*np.cos(np.pi*j[inside]/(2*width))**2
    k=2*np.pi*np.fft.fftfreq(n)
    freq=row_spectrum(k,band)
    row_normal=np.array([math.sqrt(3)/2,-.5])
    polarization=row_normal if band=="L" else DIR[1]
    for testk in (.2,k0,2.):
        cart_k=testk*row_normal/(math.sqrt(3)*SPACING/2)
        assert np.linalg.norm(stiffness(cart_k)@polarization/M-row_spectrum(testk,band)**2*polarization)<1e-13
    dirs=np.vstack((DIR,-DIR))
    row_steps=np.r_[AXIAL[:,0],-AXIAL[:,0]]
    proj=dirs@polarization
    amp=np.fft.fft(kick)*np.sinc(freq*width_time/(2*np.pi))**count/M
    input_energy=M/(2*n)*np.vdot(amp,amp).real
    input_impulse=float(kick.sum())

    def measure(t,only_energy=False):
        # t is measured after the applied finite constant force has switched off.
        center=t+tau/2
        v=np.fft.ifft(amp*np.cos(freq*center)).real
        u=np.fft.ifft(amp*center*np.sinc(freq*center/np.pi)).real
        stretch=np.stack([w*(np.roll(u,-int(d))-u) for w,d in zip(proj,row_steps)])
        total=stretch.sum(axis=0)
        energy=.5*(M*v*v+A*np.sum(stretch**2,axis=0)+B*total**2)
        region=float(energy[first:last+1].sum())
        if only_energy:
            return region
        tensions=A*stretch+B*total
        def face(right):
            left=(right-1)%n
            right=right%n
            f=power=0.
            for idx in np.flatnonzero(row_steps==1):
                old=tensions[idx,left]
                new=tensions[(idx+3)%6,right]
                f-=proj[idx]*(old+new)
                power-=proj[idx]*(new*v[left]+old*v[right])
            return f,power
        near=face(first)
        far=face(last+1)
        assert abs(energy.sum()-input_energy)<5e-16 and abs(M*v.sum()-input_impulse)<1e-13
        return dict(time=t,receiver_energy=region,receiver_momentum=float(M*v[first:last+1].sum()),
                    near_face_force=near[0],near_face_power=near[1],
                    net_force=near[0]-far[0],net_power=near[1]-far[1])

    vg=float((row_spectrum(k0+1e-5,band)-row_spectrum(k0-1e-5,band))/2e-5)
    prediction=(first-.5)/vg-tau/2
    times=np.arange(0.,800.,1.)
    energy_samples=[measure(t,True) for t in times]
    arrivals=[]
    for frac in P["arrival_fractions_of_rightgoing_energy"]:
        target=frac*input_energy/2
        idx=next(i for i,x in enumerate(energy_samples) if x>=target)
        lo,hi=times[idx-1],times[idx]
        for _ in range(35):
            mid=(lo+hi)/2
            if measure(mid,True)>=target:
                hi=mid
            else:
                lo=mid
        arrivals.append(dict(fraction=frac,time=(lo+hi)/2))
    snapshots=[]
    for t in P["snapshot_times_after_pulse"]:
        row=measure(t)
        lo,hi=measure(t-.001),measure(t+.001)
        assert abs((hi["receiver_energy"]-lo["receiver_energy"])/.002-row["net_power"])<3e-13
        assert abs((hi["receiver_momentum"]-lo["receiver_momentum"])/.002-row["net_force"])<3e-10
        row["fraction_of_rightgoing_energy"]=2*row["receiver_energy"]/input_energy
        snapshots.append(row)
    at_end=measure(0)
    end_displacement=np.fft.ifft(amp*(tau/2)*np.sinc(freq*tau/(2*np.pi))).real
    work=input_energy
    if not smooth:
        work=float(kick@end_displacement/tau)
        assert abs(work-input_energy)<4e-16
    if smooth:
        return dict(duration=tau,box_convolutions=count,injected_work_whole=work*transverse,
                    measured_arrival=arrivals)
    return dict(mass=M,polarization=polarization.tolist(),injected_energy_per_tangent_cell=input_energy,
                external_impulse_per_tangent_cell=input_impulse,opposite_writer_impulse_whole=-transverse*input_impulse,
                injected_work_whole=work*transverse,initial_receiver_energy=at_end["receiver_energy"],
                carrier_frequency=float(row_spectrum(k0,band)),group_rows_per_time=vg,
                group_time_prediction=prediction,measured_arrival=arrivals,snapshots=snapshots)


def calculate():
    amp=math.sqrt(math.e)*SPACING*math.exp(-SPACING**2/2)
    dark_gap=(1+math.sqrt(1+24*amp**2))/2
    return dict(A=A,B=B,spacing=SPACING,sound_T=SPACING*math.sqrt(3*A/(4*M)),
                sound_L=SPACING*math.sqrt((9*A/4+9*B)/M),
                isolated_partner_dark_gap=dark_gap,
                smoothed_force_fourier_envelope_above_dark_gap=(2/(dark_gap*P["smoothed_pulse_box_width"]))**P["smoothed_pulse_box_count"],
                directional_at_ka_1p3={str(a):directional(a,P["wavevector_times_spacing"])
                                        for a in P["bulk_angles_degrees"]},
                packets={b:packet(b) for b in ("T","L")},
                smoothed_packets={b:packet(b,True) for b in ("T","L")})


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
        assert math.isclose(a,b,rel_tol=5e-8,abs_tol=3e-11),(a,b)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    path=HERE/"results.json"
    result=calculate()
    if parser.parse_args().check:
        compare(result,json.loads(path.read_text(encoding="utf8")))
        print("3580 tensor spectrum, finite force pulse, six-bond energy and momentum flux verified")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
