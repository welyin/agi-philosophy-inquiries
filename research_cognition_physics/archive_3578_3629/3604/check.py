"""Full ring code and recoil-resolved one-photon/standing-wave/echo cross-check."""
import argparse
import json
from pathlib import Path
import numpy as np


HERE=Path(__file__).resolve().parent
CFG=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
OLD=json.loads((HERE/CFG["reference"]).read_text(encoding="utf-8"))
FIELD=json.loads((HERE/CFG["field_reference"]).read_text(encoding="utf-8"))


def square(ab,angles):
    h=np.zeros((4,4),complex)
    for i,(t,angle) in enumerate(zip([*ab,*ab],angles)):
        j=(i+1)%4
        h[j,i]=-t*np.exp(1j*angle)
        h[i,j]=h[j,i].conjugate()
    return h


def calc():
    gamma=np.array(FIELD["gamma"])
    electric=np.array(FIELD["electric_coefficients"])
    shape=np.array(OLD["cells"])
    volume=int(shape.prod())
    q=OLD["charge"]
    k=np.stack(np.meshgrid(*[2*np.pi*np.fft.fftfreq(i) for i in shape],indexing="ij"),axis=-1).reshape(-1,3)[1:]
    cov=np.zeros(3)
    power_sums=np.zeros((2,2))
    area_energy=0.
    for start in range(0,len(k),8192):
        wave=k[start:start+8192]
        sines=np.sin(wave/2)
        b=2*gamma*sines
        w=np.linalg.norm(b,axis=1)
        n=b/w[:,None]
        cov+=np.sum(electric*(1-n*n)/(2*volume*w[:,None]),axis=0)
        area=np.column_stack([sines[:,1]*np.sqrt(electric[0]),-sines[:,0]*np.sqrt(electric[1]),0*w])
        area-=n*np.sum(n*area,axis=1)[:,None]
        weight=4*np.sum(area**2,axis=1)/(2*volume*w)
        time=CFG["exposure_time"]
        rect=np.sinc(w*time/(2*np.pi))
        echo=np.sin(w*time/4)*np.sinc(w*time/(4*np.pi))
        for j,window in enumerate([rect,echo]):
            full=weight*window**2
            power_sums[j,0]+=full.sum()
            power_sums[j,1]+=full[w<=CFG["frequency_bin_upper"]].sum()
        area_energy+=np.dot(w,weight)
    ab=CFG["ring_hop"]*np.exp(-.5*q*q*cov[:2])
    bias=CFG["bias"]
    v=np.angle(ab[0]*np.exp(1j*bias/4)+ab[1]*np.exp(-1j*bias/4))
    current=np.prod(ab)*np.sin(bias/2)/(2*abs(ab[0]*np.exp(1j*bias/4)+ab[1]*np.exp(-1j*bias/4)))
    states={}
    for tag in [1,-1]:
        state=np.array([1.,np.exp(1j*tag*v),1.,np.exp(1j*tag*v)])/2
        angles=np.full(4,tag*bias/4)
        h=square(ab,angles)
        assert np.linalg.norm(h@state-np.linalg.eigvalsh(h)[0]*state)<1e-12
        currents=[]
        for j in range(4):
            step=np.eye(4)[j]*1e-5
            deriv=(square(ab,angles+step)-square(ab,angles-step))/(2*np.sin(1e-5))
            currents.append(np.vdot(state,deriv@state).real)
        assert np.allclose(currents,tag*current,atol=5e-12)
        states[tag]=state
    modes=[]
    for order in CFG["echo_angles"]:
        kval=2*np.pi*order/shape[0]
        s=np.sin(kval/2)
        w=2*gamma[0]*s
        # Exact vacuum expectation of the standing-wave force as an edge Hamiltonian derivative.
        angle_per_Q=np.array([0,1,0,1])*q*s*np.sqrt(2*electric[1]/volume)
        eps=.02
        slopes=[]
        for tag in [1,-1]:
            angles=np.full(4,tag*bias/4)
            hp=square(ab,angles+eps*angle_per_Q)
            hm=square(ab,angles-eps*angle_per_Q)
            slopes.append(-np.vdot(states[tag],(hp-hm)@states[tag]).real/(2*eps))
        signal=(slopes[0]-slopes[1])/2
        photon=q*q*current**2*4*s*s*electric[1]/(2*volume*w)
        assert np.isclose(signal**2/(4*w),photon,rtol=3e-7,atol=0.)
        classical=4*current*np.sin(q*CFG["standing_h"]*s)
        z=w*CFG["exposure_time"]/4
        modes.append(dict(winding=int(order),frequency=w,mean_quadrature_force=sum(slopes)/2,
                          tagged_quadrature_force=signal,odd_work_correlated_with_tag=classical,
                          traveling_mode_prob_per_area_squared=photon,volume_times_probability_coefficient=volume*photon,
                          echo_over_noecho_power=np.tan(z)**2))
    bare=OLD["elastic_scale"]*gamma**2*np.exp(.5*q*q*cov)
    hun=2*(CFG["ring_hop"]+sum(bare))
    area=CFG["common_exchange_gain"]*CFG["exposure_time"]
    rem=np.sinh(area*hun)-area*hun
    windows=[]
    for i,name in enumerate(["constant_sign","echo"]):
        outputs=[]
        for j,band in enumerate(["all","low_bin"]):
            a=area*abs(q*current)*np.sqrt(power_sums[i,j])
            low=max(0,a-rem)
            outputs.append(dict(band=band,leading_amplitude=a,first_joint_probability=a*a,
                                joint_lower=low**2,joint_upper=(a+rem)**2,
                                conditional_fidelity_lower=max(0,1-(rem/low)**2) if low else 0))
        windows.append(dict(protocol=name,bands=outputs))
    assert windows[0]["bands"][1]["joint_lower"]>windows[1]["bands"][1]["joint_upper"]
    return dict(phase_on_odd_corners=v,signed_current=current,ring_edge_amplitudes=ab.tolist(),
                ground_sector_odd_overlap=abs(np.vdot(states[1],states[-1]))**2,
                initial_center_force_is_localized=True,unfiltered_energy_in_same_band_per_area_squared=q*q*current**2*area_energy,
                modes=modes,operator_norm_upper=hun,odd_gate_remainder=rem,windows=windows)


def clean(v):
    if isinstance(v,dict):
        return {k:clean(x) for k,x in v.items()}
    if isinstance(v,list):
        return [clean(x) for x in v]
    if isinstance(v,(float,np.floating)):
        return float("%.12g"%v) if abs(v)>1e-20 else 0.
    return v


def match(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(match(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(match(x,y) for x,y in zip(a,b))
    if isinstance(a,(str,bool)):
        return a==b
    return abs(a-b)<5e-9*max(abs(a),abs(b),1e-12)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    opts=parser.parse_args()
    result=clean(calc())
    file=HERE/"results.json"
    if opts.check:
        assert match(result,json.loads(file.read_text(encoding="utf-8")))
        print("3604 check passed")
    else:
        file.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
