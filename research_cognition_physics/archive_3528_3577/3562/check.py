"""One set of material constants, hydrodynamic modes, and vector Maxwell poles."""
import argparse
import json
import math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
HBAR = 1.054571817e-34
KB = 1.380649e-23
U = 1.66053906660e-27


def optical_boundary(ell, x, index, pol):
    """Outgoing external Riccati derivative; regular internal solution."""
    z=index*x
    p0,p1=np.sin(z),np.sin(z)/z-np.cos(z)
    r=1/x-1j
    for l in range(2,ell+1):
        p0,p1=p1,(2*l-1)/z*p1-p0
        r=(2*l-1)/x-1/r
    dp=p0-ell*p1/z
    h=1/r-ell/x
    c=index if pol=="TE" else 1/index
    det=c*dp-h*p1
    dh=ell*(ell+1)/x**2-1-h*h
    deriv=(c*index*(ell*(ell+1)/z**2-1)-dh)*p1-h*index*dp
    return det,deriv


def pole(ell,index,pol,q):
    """Seed with the Airy zeros; complex Newton solution is the reported pole."""
    airy=[2.3381074105,4.0879494441,5.5205598281][q-1]
    nu=ell+.5
    x=complex((nu+airy*(nu/2)**(1/3)+.3*airy**2/(2**(2/3)*nu**(1/3))
               -index/math.sqrt(index**2-1))/index,-.003)
    for _ in range(18):
        val,der=optical_boundary(ell,x,index,pol)
        dx=val/der
        x-=dx
        if abs(dx)<1.e-10:
            break
    assert abs(optical_boundary(ell,x,index,pol)[0])<3.e-10 and x.imag<0
    return x


def optical(radius,lam,index,q):
    goal=2*math.pi*radius/lam
    nu=index*goal
    airy=[2.3381074105,4.0879494441,5.5205598281][q-1]
    ell0=round(nu-.5-airy*(nu/2)**(1/3)+index/math.sqrt(index**2-1))
    ell=min(range(ell0-2,ell0+3),key=lambda l:abs(pole(l,index,"TE",q).real-goal))
    te,tm=pole(ell,index,"TE",q),pole(ell,index,"TM",q)
    delta=abs(te.real-tm.real)
    fsrs=[(pole(ell+1,index,p,q).real-pole(ell-1,index,p,q).real)/2 for p in ["TE","TM"]]
    fsr=sum(fsrs)/2
    return dict(l=ell,x_TE=[te.real,te.imag],x_TM=[tm.real,tm.imag],
                FSR_to_split=fsr/delta,TE_finesse=fsrs[0]/(-2*te.imag),
                TM_finesse=fsrs[1]/(-2*tm.imag),
                FSR_radius_nm=1000*fsr*lam/(2*math.pi))


def fit_index_at_fixed_ell(ell, ratio, lam):
    # Use measured splitting only. This angular identification can be tested
    # independently against the camera radius and the two radiative widths.
    def pair(n):
        te=pole(ell,n,"TE",2)
        tm=pole(ell,n,"TM",2)
        # Central difference at fixed radial index for the observed TE comb.
        fsr=(pole(ell+1,n,"TE",2).real-pole(ell-1,n,"TE",2).real)/2
        return fsr/abs(te.real-tm.real),te,tm,fsr
    lo,hi=1.027,1.032
    for _ in range(24):
        n=(lo+hi)/2
        draft,te,tm,fsr=pair(n)
        if draft>ratio:
            lo=n
        else:
            hi=n
    return dict(ell=ell, target_ratio=ratio, fitted_index=n,
                resonant_radius_um=te.real*lam/(2*math.pi),
                predicted_TE_finesse=fsr/(-2*te.imag),
                predicted_TM_finesse=fsr/(-2*tm.imag))


def compute(d):
    rho=d["rho_kg_m3"]
    sigma=d["sigma_N_m"]
    r,dr=np.array(d["mechanical_radius_um"])*1.e-6
    atom=d["m_He4_u"]*U
    c=d["sound_m_s"]
    temp=d["reference_temperature_K"]
    base=sigma/(rho*r**3)
    modes={}
    for l in d["measured_l"]+[9]:
        a=l*(l-1)*(l+2)
        f=math.sqrt(a*base)/(2*math.pi)
        width=math.pi**2*HBAR*a**(1/3)/(60*rho*r)*(KB*temp/(HBAR*c))**4
        modes[str(l)]=dict(f_Hz=f,width_Hz=width,omega_R_over_c=2*math.pi*f*r/c)
    f4=modes["4"]["f_Hz"]
    g4=modes["4"]["width_Hz"]
    fobs,ferr=d["measured_l4_frequency_Hz"]
    gobs,gerr=d["measured_l4_width_Hz"]
    eps=d["published_frequency_envelope"]
    # omega_l^2/(l (l-1)(l+2)) = capillary coefficient + Omega^2/h_l
    h2=4.
    upper=max(d["measured_l"])
    hmax=(upper-1)*(upper+2)
    rmax=((1+eps)/(1-eps))**2
    s=(rmax-1)/(1/h2-rmax/hmax)
    radial=d["optical_radius_um"]
    spectra={str(q):optical(radial[0],d["wavelength_um"],d["index"],q) for q in (1,2,3)}
    sens=[optical(radial[0]+sign*radial[1],d["wavelength_um"],d["index"],2)["FSR_to_split"]
          for sign in (-1,1)]
    return dict(modes=modes,liquid=dict(atom_count=4*math.pi*r**3*rho/(3*atom),
                         drop_mass_kg=4*math.pi*r**3*rho/3,laplace_Pa=2*sigma/r,
                         bulk_modulus_Pa=rho*c*c,drop_compression=2*sigma/(r*rho*c*c)),
                l4=dict(relative_f_difference=fobs/f4-1,effective_surf_N_m=rho*r**3*(2*math.pi*fobs)**2/72,
                        sigma_radius_box_f_Hz=[math.sqrt(72*(sigma+v*d["independent_drop_sigma_error_N_m"])/
                                     (rho*(r-v*dr)**3))/(2*math.pi) for v in (-1,1)],
                        T_from_width_K=temp*(gobs/g4)**.25,
                        bare_frequency_ratio_f4_to_f2=3.,Q_measured=fobs/gobs),
                trap_bound=dict(Omega2_over_actual_capillary_base_max=s,
                                max_l2_fraction=s/(h2+s),trial_pure_trap_f14_over_f2=math.sqrt(upper/2),
                                free_f14_over_f2=modes[str(upper)]["f_Hz"]/modes["2"]["f_Hz"]),
                optical_by_q=spectra,q2_radius_sensitivity=sens,
                optical_split_calibration=[fit_index_at_fixed_ell(spectra["2"]["l"],ratio,d["wavelength_um"])
                           for ratio in (6.5,6.6,6.7)])


def rounded(obj):
    if isinstance(obj,dict):
        return {k:rounded(v) for k,v in obj.items()}
    if isinstance(obj,list):
        return [rounded(v) for v in obj]
    if isinstance(obj,(float,np.floating)):
        return float(f"{float(obj):.10g}")
    return obj


def compare(a,b):
    if isinstance(a,dict):
        assert set(a)==set(b)
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    else:
        np.testing.assert_allclose(a,b,rtol=2.e-8,atol=1.e-13)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    out=rounded(compute(json.loads((HERE/"inputs.json").read_text(encoding="utf-8-sig"))))
    path=HERE/"results.json"
    if args.check:
        compare(out,json.loads(path.read_text(encoding="utf-8")))
        print("3562 OK")
    else:
        path.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
