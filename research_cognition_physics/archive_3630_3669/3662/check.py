"""Two axial TT modes, reciprocal material loads and their static exchange."""
import argparse
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
BASE = json.loads((HERE/CONFIG["parent"]).read_text(encoding="utf-8"))


def differences(n):
    eye = np.eye(n)
    right = np.roll(eye,-1,axis=0)-eye
    left = eye-np.roll(eye,1,axis=0)
    return (right+left)/2, (right-left)/2


def actual_lines(k,n,b,lapse):
    # Ordinary density gives transverse area a=-2*phi at zero axial strain.
    z = np.arange(n)
    phi = lapse*np.cos(2*k*z)
    area = -2*phi
    root_a = np.exp((phi-b*area)/2)
    dmean, dalt = differences(n)
    weight = np.exp(phi+b*area)
    stiffness = dmean.T@(weight[:,None]*dmean)+dalt.T@(weight[:,None]*dalt)
    eig, vec = np.linalg.eigh(root_a[:,None]*stiffness*root_a[None,:])
    frequencies=[]
    for template in [np.cos(k*z),np.sin(k*z)]:
        idx = np.argmax(abs(template@(root_a[:,None]*vec)))
        frequencies.append(float(np.sqrt(eig[idx])))
    return frequencies


def static_cross(r1,s1,r2,s2,area,prefactor):
    # Densities below are integrated over a transverse slice.
    n=len(r1)
    q=2*np.sin(np.pi*np.fft.fftfreq(n))
    inv=np.zeros(n)
    inv[1:]=1/q[1:]**2
    def mix(a,b):
        return np.sum(np.fft.fft(a).conj()*np.fft.fft(b)*inv).real/(n*area)
    return -prefactor*(mix(r1,r2)+mix(r1,s2)+mix(s1,r2))


def number_profiles(k,n,b,odd):
    # Empty-subtracted <1|K,V|1>-<0|K,V|0> of each local element.
    z=np.arange(n)
    f=(np.sin(k*z) if odd else np.cos(k*z))*np.sqrt(2/n)
    w=2*np.sin(k/2)
    dmean,dalt=differences(n)
    kinetic=w*f**2/2
    potential=((dmean@f)**2+(dalt@f)**2)/(2*w)
    assert abs(sum(kinetic+potential)-w)<2e-14
    return kinetic+potential,2*b*(kinetic-potential)


def real_continuity(n):
    z=np.arange(n)
    p=.7*np.cos(4*np.pi*z/n)+.21*np.sin(10*np.pi*z/n+.4)
    x=.33*np.cos(6*np.pi*z/n+.6)+.48*np.sin(2*np.pi*z/n)
    edge=np.roll(x,-1)-x
    back=np.roll(edge,1)
    pdot=edge-back
    edot=np.roll(p,-1)-p
    flux=-edge*(p+np.roll(p,-1))/2
    stress=(p**2+edge*back)/2
    rhodot=p*pdot+(edge*edot+back*np.roll(edot,1))/2
    jdot=-(edot*(p+np.roll(p,-1))+edge*(pdot+np.roll(pdot,-1)))/2
    assert np.max(abs(rhodot+flux-np.roll(flux,1)))<1e-13
    assert np.max(abs(jdot+np.roll(stress,-1)-stress))<1e-13


def calculate():
    u,v,g=BASE["u"],BASE["v"],BASE["coupling"]
    assert abs(u*v-1)<1e-12
    nx,ny,n=CONFIG["box"]
    area=nx*ny
    vol=area*n
    pref=u*g*g/2
    real_continuity(n)
    tab={}
    for index in CONFIG["z_mode_numbers"]:
        k=2*np.pi*index/n
        w=2*np.sin(k/2)
        qhat=2*np.sin(k)
        rho=w*(1-np.cos(k))/2
        transverse_per_gain=w*(1+np.cos(k))
        phi=-pref*CONFIG["ordinary_dust_cosine_density"]/qhat**2
        ds=CONFIG["finite_difference_lapse"]
        det={}
        profiles={}
        for b in CONFIG["area_gains"]:
            sig=b*transverse_per_gain
            high=actual_lines(k,n,b,ds)
            low=actual_lines(k,n,b,-ds)
            derivative=((high[0]-high[1])-(low[0]-low[1]))/(2*ds)
            assert abs(derivative-(rho+sig))<1e-7
            full=actual_lines(k,n,b,phi)
            profiles[b]=[number_profiles(k,n,b,odd) for odd in (False,True)]
            rc,sc=profiles[b][0]
            rs,ss=profiles[b][1]
            cos=np.cos(2*k*np.arange(n))
            assert abs(cos@(rc-rs)-rho)<1e-13
            assert abs(cos@(sc-ss)-sig)<1e-13
            det[str(b)]=dict(uniform_position_variance_ratio=np.exp(-b*CONFIG["area_stroke"]),
                             dust_split_slope=rho+sig,split_actual=full[0]-full[1],
                             split_linear=phi*(rho+sig),area_handle_initial_force_difference=sig/2,
                             handle_initial_acceleration_difference=sig/(2*CONFIG["handle_mass"]))
        matrix={}
        for a,b in ((1.,1.),(-1.,-1.),(0.,0.),(1.,-1.)):
            ra,sa=map(np.subtract,*profiles[a])
            rb,sb=map(np.subtract,*profiles[b])
            measured=static_cross(ra,sa,rb,sb,area,pref)/2
            pred=-pref*(rho*rho+rho*(a+b)*transverse_per_gain)/(vol*qhat**2)
            assert abs(measured-pred)<1e-14
            matrix[f"{a:g},{b:g}"]=dict(exchange_element=pred,
                                         initial_signed_imbalance_rate=2*pred)
        tab[str(index)]=dict(wave_frequency=w,transfer_hat=qhat,density_vertex=rho,
                             lapse_from_dust=phi,
                             transverse_trace_contrast=u*g*2*rho/(vol*qhat**2),
                             traveling_energy=w,traveling_flux=w*np.cos(k/2),
                             traveling_axial_stress=w*np.cos(k/2)**2,
                             apparatus=det,two_label_exchange=matrix)
    return tab


def stable(x):
    if isinstance(x,dict):
        return {k:stable(v) for k,v in x.items()}
    if isinstance(x,(np.floating,float)):
        return float(f"{x:.9g}")
    return x


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    out=stable(calculate())
    dest=HERE/"results.json"
    if args.check:
        def compare(a,b):
            if isinstance(a,dict):
                assert a.keys()==b.keys()
                for key in a:
                    compare(a[key],b[key])
            else:
                np.testing.assert_allclose(a,b,rtol=2e-7,atol=5e-13)
        compare(out,json.loads(dest.read_text(encoding="utf-8")))
        print("3662 OK")
    else:
        dest.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")

