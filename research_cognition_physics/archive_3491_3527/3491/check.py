"""Induced quadratic gauge kernels at exponentially small physical mass."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
P=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
H=json.loads((HERE/P["original_handles"]).read_text(encoding="utf-8"))
OLD=json.loads((HERE/P["original_kernel"]).read_text(encoding="utf-8"))[-1]
A,B=H["first_signed_harmonic"],H["third_signed_harmonic"]
MASSES=H["masses"]
C=A+3*B
SIGNS=np.array([1.,-1.,0.])
GAMMA={name:(dev["gamma_1"],dev["gamma_3"]) for name,dev in H["devices"].items()}


def weights(r,n):
    t,w=np.polynomial.legendre.leggauss(n)
    v=(t+1)/2
    vl=v[None,:,None]
    vr=v[None,None,:]
    start=math.log(r*MASSES[0]*P["radial_low_over_light_mass"])
    end=math.log(math.pi/2)
    panels=math.ceil((end-start)/P["maximum_log_radius_panel_width"])
    edges=np.linspace(start,end,panels+1)
    dt=(edges[1]-edges[0])/2
    radial_order=P["radial_gauss_orders"][P["quadrature_coarse_fine_angular_orders"].index(n)]
    z,wr=np.polynomial.legendre.leggauss(radial_order)
    p=np.exp((edges[:-1,None]+dt*(1+z)).reshape(-1,1,1))
    measure=(2/math.pi)**3 * (dt*np.tile(wr,panels)[:,None,None]) * w[None,:,None]*w[None,None,:]/4
    return p,measure,(1.,vl,vr)


def sea(r,n,u,gamma):
    # Partition the positive cube into three pyramids. Divide each f and E by
    # p=max(kx,ky,kz); p^2 dp/E^3 then becomes d(log p)/(E/p)^3.
    p,measure,directions=weights(r,n)
    lengths=np.exp(SIGNS*u)
    aa=A*np.exp(-gamma[0]*(lengths-1))
    bb=B*np.exp(-gamma[1]*(lengths-1))
    eps=np.zeros(3,dtype=np.result_type(u,float))
    mag=np.zeros(3,dtype=np.result_type(u,float))
    for normal in range(3):
        scaled=[]
        current=[]
        for j in range(3):
            k=p*directions[(j-normal)%3]
            scaled.append((aa[j]*np.sin(k)+bb[j]*np.sin(3*k))/p)
            current.append(aa[j]*np.cos(k)+3*bb[j]*np.cos(3*k))
        kinetic=sum(f*f for f in scaled)
        for m in MASSES:
            w=(r*m/p)**2+kinetic
            integration=measure/(4*w*np.sqrt(w))
            for i in range(3):
                j,l=(i+1)%3,(i+2)%3
                eps[i]+=np.sum(integration*current[i]**2*(1-scaled[i]**2/w))
                mag[i]+=np.sum(integration*(current[j]*current[l])**2*
                               (1-5*(scaled[j]*scaled[l]/w)**2))
    return np.stack((eps,mag))


def density_fixed_q(r,n):
    # Exact static longitudinal number-density bubble, per registered q^2.
    k=(np.arange(n)+.5)*math.pi/(2*n)
    q=P["fixed_density_q"]
    def f(z):
        return A*np.sin(z)+B*np.sin(3*z)
    yp,zp=np.ix_(f(k)**2,f(k)**2)
    transverse=yp+zp
    fm,fp=f(k-q/2)[:,None,None],f(k+q/2)[:,None,None]
    ans=0.
    for m in MASSES:
        perp=(r*m)**2+transverse
        em,ep=np.sqrt(fm*fm+perp),np.sqrt(fp*fp+perp)
        dot=(fm*fp+perp)/(em*ep)
        ans+=np.mean((1-dot)/(em+ep))/q**2
    return float(ans)


def profile(r,n):
    base=sea(r,n,0.,[0,0])
    assert np.max(abs(base-base[:,:1]))<4.e-12
    eps,mag=base[:,0]
    ratio=mag/(C*C*eps)
    scale=P["fraction_of_mass_for_frequency_and_cq"]*r*MASSES[0]
    dim=1<<math.ceil(math.log2(2*math.pi*C/scale))
    row={"r":r,"light_and_heavy_insertion_energies":(r*np.array(MASSES)).tolist(),
         "epsilon":float(eps),"M":float(mag),"zero_strain_squared_speed_ratio":float(ratio),
         "unit_charge_coulomb_kernel_strength":float(1/eps),
         "window_example":{"even_L":dim,"actual_cq_over_light_mass":2*math.pi*C/(dim*r*MASSES[0]),
                           "probe_frequency":scale,"minimum_one_period_time":2*math.pi/scale,
                           "half_filled_particle_count":2*dim**3},"handles":{}}
    for label,gamma in GAMMA.items():
        h=1.e-18
        slopes=sea(r,n,1j*h,gamma).imag/(h*base)
        e,b=slopes[:,0]
        assert max(abs(slopes[:,2]))<3.e-12
        assert max(abs(slopes[:,1]+slopes[:,0]))<3.e-12
        v=-2*(A*gamma[0]+3*B*gamma[1])/C
        held={"relative_squared_speed_log_slopes_x_Ey_x_Ez_z_Ex":
              [float(e-v),float(-b-v),float(-b-e)],
              "lab_absolute_derivative_epsilon_x":float(eps*(2+e)),
              "lab_absolute_derivative_M_normal_x":float(mag*(b-2))}
        if r in (1.,.0001,1.e-16) and n==P["quadrature_coarse_fine_angular_orders"][-1]:
            u=P["finite_strain"]
            ef,mf=sea(r,n,u,gamma)
            scale_f=np.exp(SIGNS*u)
            vel=A*np.exp(-gamma[0]*(scale_f-1))+3*B*np.exp(-gamma[1]*(scale_f-1))
            held["finite_strain_x_Ey_x_Ez_squared_speed_ratio"]=[
                float(mf[2]/(ef[1]*vel[0]**2)),float(mf[1]/(ef[2]*vel[0]**2))]
        row["handles"][label]=held
    return row


def run():
    rows=[]
    coeff=4/(3*math.pi**2*C)
    for r in P["internal_mass_factors"]:
        coarse,fine=[profile(r,n) for n in P["quadrature_coarse_fine_angular_orders"]]
        discrepancies=[abs(coarse[k]-fine[k]) for k in ("epsilon","M","zero_strain_squared_speed_ratio")]
        for key in GAMMA:
            field="relative_squared_speed_log_slopes_x_Ey_x_Ez_z_Ex"
            discrepancies.extend(abs(x-y) for x,y in zip(coarse["handles"][key][field],fine["handles"][key][field]))
        fine["max_quadrature_repeat_difference"]=max(discrepancies)
        fine["epsilon_minus_leading_log"]=fine["epsilon"]-coeff*math.log(1/r)
        fine["M_minus_c2_epsilon"]=fine["M"]-C*C*fine["epsilon"]
        fine["ratio_error_per_unit_charge_response"]=fine["M_minus_c2_epsilon"]/(C*C)
        fine["fixed_q_density_response_two_meshes"]=[density_fixed_q(r,n) for n in P["density_quarter_meshes"]]
        assert max(discrepancies)<2.e-5
        if r==1.:
            assert abs(fine["epsilon"]-OLD["bare_eps_mag_ac_c2"][0])<2.e-9
            assert abs(fine["M"]-OLD["bare_eps_mag_ac_c2"][1])<2.e-9
            for k in GAMMA:
                assert abs(fine["handles"][k]["relative_squared_speed_log_slopes_x_Ey_x_Ez_z_Ex"][0]
                           -OLD["handles"][k]["relative_squared_speed_log_slopes"]["x_Ey"])<2.e-8
        rows.append(fine)
    measured=(rows[-1]["epsilon"]-rows[-2]["epsilon"])/math.log(rows[-2]["r"]/rows[-1]["r"])
    assert abs(measured-coeff)<1.e-9
    return {"two_mass_log_coefficient_epsilon":coeff,"last_two_masses_log_slope":measured,
            "massless_fixed_q_density_response_two_meshes":[density_fixed_q(0,n) for n in P["density_quarter_meshes"]],
            "rows":rows}


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    if isinstance(a,int):
        return a==b
    if isinstance(a,float):
        return math.isclose(a,b,rel_tol=2.e-9,abs_tol=2.e-10)
    return a==b


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    computed=run()
    file=HERE/"results.json"
    if cli.parse_args().check:
        assert close(computed,json.loads(file.read_text(encoding="utf-8")))
        print("3491 small-gap sea response and working windows verified")
    else:
        file.write_text(json.dumps(computed,indent=2)+"\n",encoding="utf-8")
