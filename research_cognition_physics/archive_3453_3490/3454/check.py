"""One number-constrained pump: material source, real-space release and echo."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


class Band:
    def __init__(self,angle):
        self.weights={1:2*math.cos(angle),3:-2*math.sin(angle)}

    def f(self,k):
        return sum(w*np.sin(r*k) for r,w in self.weights.items())

    def velocity(self,k):
        return sum(r*w*np.cos(r*k) for r,w in self.weights.items())

    def curvature(self,k):
        return -sum(r*r*w*np.sin(r*k) for r,w in self.weights.items())


def induced_profile(cfg,band,pump,m_source,mesh):
    lx,lz=cfg["period_x"],cfg["period_z"]
    q=2*np.pi/lx
    k=np.pi*((np.arange(mesh)+.5)/mesh-.5)
    xm=band.f(k-q/2)[:,None,None]
    xp=band.f(k+q/2)[:,None,None]
    yy=band.f(k)[None,:,None]**2
    kernels=[]
    for iz in range(lz//2+1):
        h=2*np.pi*iz/lz
        zm=band.f(k-h/2)[None,None,:]
        zp=band.f(k+h/2)[None,None,:]
        em=np.sqrt(xm*xm+yy+zm*zm)
        ep=np.sqrt(xp*xp+yy+zp*zp)
        # Two occupied massless tastes. Stable difference of lengths at the node.
        sea=np.mean(((xp-xm)**2+(zp-zm)**2-(ep-em)**2)/(ep+em))
        kernels.append(sea+4*pump["pump_gradient"]*(np.sin(q/2)**2+np.sin(h/2)**2))
    assert min(kernels)>0
    source=m_source*cfg["sheet_excitation_fraction"]
    y=np.fft.irfft(-source/np.array(kernels),n=lz)
    phi=y/2
    stiffness=pump["total_massless_gradient"]
    samples=[]
    c=band.velocity(0.)
    for z in cfg["probe_depths"]:
        gradient=(phi[z+1]-phi[z-1])/2
        continuum=-source*np.cosh(q*(lz/2-z))/(4*stiffness*q*np.sinh(q*lz/2))
        baseline=2*cfg["echo_distance"]/c
        rows=[]
        for p in cfg["finite_carriers"]:
            f,v,curv=band.f(p),band.velocity(p),band.curvature(p)
            rows.append({"ky":p,"group_speed":v,"fixed_grating_echo_shift":-2*cfg["echo_distance"]*phi[z]/v,
                         "fixed_local_frequency_echo_shift":-2*cfg["echo_distance"]*phi[z]/v*(1-f*curv/v**2),
                         "ray_curvature_over_slow_acceleration_times_c2":2*c*c/v**2})
        samples.append({"z":z,"rate_shift":phi[z],"continuum_rate_shift":continuum,
                        "rate_depth_derivative":gradient,"slow_depth_acceleration":-c*c*gradient,
                        "transverse_ray_initial_acceleration":-2*c*c*gradient,
                        "soft_proper_echo_time_shift":-baseline*phi[z],"carriers":rows})
    return phi,{"mesh":mesh,"kernel_first_over_q2":kernels[0]/q**2,"source_rate_shift":phi[0],"probes":samples}


def pressure_control(cfg,band,mass):
    k=cfg["matched_axis_momentum"]
    target=band.f(k)/math.sqrt(3)
    left,right=0.,k
    for _ in range(48):
        middle=(left+right)/2
        if band.f(middle)>target:
            right=middle
        else:
            left=middle
    diagonal=(left+right)/2
    rows=[]
    for label,p in [("axis",np.array([k,0.,0.])),("diagonal",np.ones(3)*diagonal)]:
        f=band.f(p)
        f2=float(f@f)
        e=math.sqrt(mass*mass+f2)
        charge=e+f2/e
        pressure=float(p@(f*band.velocity(p)))/e
        def particle(N):
            return N*math.sqrt(mass**2+N*N*f2)
        step=.00002
        derivative=(particle(math.exp(step))-particle(math.exp(-step)))/(2*step)
        assert abs(derivative-charge)<2.e-8
        rows.append({"direction":label,"p":p.tolist(),"energy":e,"pump_log_derivative":charge,
                     "energy_plus_quasimomentum_pressure":e+pressure,"difference":charge-e-pressure})
    assert abs(rows[0]["energy"]-rows[1]["energy"])<1.e-12
    return rows


def packet_test(cfg,band,profile,masses):
    pcfg=cfg["quantum_packet"]
    n=pcfg["width"]
    z0=pcfg["depth"]
    t=pcfg["time"]
    x=np.arange(n)-n//2
    jx,jz=np.meshgrid(x,x,indexing="ij")
    py=np.arange(2)[:,None,None]
    parity=(-1.)**(jx+jz+py)
    sz=(-1.)**(jx+py)
    sy=(-1.)**jx
    env=np.exp(-(jx**2+jz**2)/(4*pcfg["density_sigma"]**2))
    phi=profile[(z0+jz)%cfg["period_z"]]*np.cos(2*np.pi*jx/cfg["period_x"])
    boundary=(abs(jx)>n//2-5)|(abs(jz)>n//2-5)
    k=2*np.pi*np.fft.fftfreq(n)
    f2=band.f(k)**2
    c=band.velocity(0.)
    g=(profile[z0+1]-profile[z0-1])/2
    rows=[]
    for m,ky in [(mass,0.) for mass in masses]+[(0.,pcfg["massless_ky"])]:
        fy=band.f(ky)
        def spatial(w):
            out=fy*sy*w[::-1]
            for r,b in band.weights.items():
                out=out+b/(2j)*(np.roll(w,-r,axis=1)-np.roll(w,r,axis=1)
                             +sz*(np.roll(w,-r,axis=2)-np.roll(w,r,axis=2)))
            return out
        seed=(parity>0)*env if m else np.stack((env,sy*env))
        # Positive band of the original pi-flux Hamiltonian. H0^2 is scalar.
        e=np.sqrt(m*m+fy*fy+f2[:,None]+f2[None,:])
        scaled=np.fft.ifft2(np.fft.fft2(seed,axes=(1,2))/e,axes=(1,2))
        initial=(seed+spatial(scaled)+m*parity*scaled)/2
        initial/=np.sqrt(np.sum(abs(initial)**2))
        maxband=math.sqrt(3*sum(abs(v) for v in band.weights.values())**2+m*m)
        radius=1.04*maxband
        degree=math.ceil(1.7*radius*t+30)
        angles=np.pi*(np.arange(4*degree)+.5)/(4*degree)
        coeff=2*np.mean(np.exp(-1j*t*radius*np.cos(angles))*np.cos(np.arange(degree+1)[:,None]*angles),axis=1)
        coeff[0]/=2
        centers=[]
        leaks=[]
        for sign in (1,-1):
            N=np.sqrt(1+sign*2*phi)
            def scaled_h(w):
                return (N*spatial(N*w)+m*N*parity*w)/radius
            a,b=initial,scaled_h(initial)
            final=coeff[0]*a+coeff[1]*b
            for coef in coeff[2:]:
                a,b=b,2*scaled_h(b)-a
                final+=coef*b
            density=np.sum(abs(final)**2,axis=0)
            assert abs(np.sum(density)-1)<2.e-10
            centers.append(float(np.sum(jz*density)))
            leaks.append(float(np.sum(density[boundary])))
        measured=(centers[0]-centers[1])/2
        expect=-(2 if m==0 else 1)*c*c*g*t*t/2
        assert max(leaks)<.0001 and measured*expect>0
        rows.append({"mass":m,"ky":ky,"signed_quantum_centroid_shift":measured,"point_ray_shift":expect,
                     "quantum_over_point_prediction":measured/expect,"max_boundary_probability":max(leaks),
                     "chebyshev_degree":degree})
    return rows


def calculate(cfg):
    mat=json.loads((HERE/cfg["band"]).read_text(encoding="utf8"))[-1]["root"]
    pump=json.loads((HERE/cfg["pump"]).read_text(encoding="utf8"))
    band=Band(mat["angle"])
    masses=mat["masses"]
    rows=[]
    for mesh in cfg["static_meshes"]:
        profile,data=induced_profile(cfg,band,pump,max(masses),mesh)
        rows.append(data)
    assert max(abs(a["rate_shift"]/b["rate_shift"]-1) for a,b in zip(rows[0]["probes"],rows[1]["probes"]))<.003
    q=2*np.pi/cfg["period_x"]
    massive_cost=pump["integration"][-1]["filled_two_mass_bulk_second"]
    soft_cost=pump["total_massless_gradient"]*q*q
    return {"kappa_y":pump["total_massless_gradient"],"soft_velocity":band.velocity(0.),
            "source_excitation_energy":2*max(masses),"static_profiles":rows,
            "gapped_sea_contamination":{"tested_spatial_q":q,"target_gradient_cost":soft_cost,
              "filled_two_mass_uniform_cost":massive_cost,"full_fraction_screening_length":
              math.sqrt(pump["total_massless_gradient"]/massive_cost),
              "fraction_for_one_percent_of_gradient_cost":.01*soft_cost/massive_cost},
            "equal_energy_orientation_control":pressure_control(cfg,band,min(masses)),
            "source_reversal_packet_release":packet_test(cfg,band,profile,masses)}


def matches(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(matches(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(matches(u,v) for u,v in zip(a,b))
    if isinstance(a,str):
        return a==b
    return math.isclose(a,b,rel_tol=1.e-7,abs_tol=1.e-10)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    data=calculate(cfg)
    out=HERE/"results.json"
    if parser.parse_args().check:
        assert matches(data,json.loads(out.read_text(encoding="utf8")))
        print("3454 induced pump field, finite lattice source, microscopic release and echo verified")
    else:
        out.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
