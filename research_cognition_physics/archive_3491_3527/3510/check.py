"""Eight co-located ports: full sea, finite transverse source and independent refilling."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
P = json.loads((ROOT/"inputs.json").read_text("utf8"))


def integration(order):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    points, total = [], []
    ends = P["quadrature_panels"]
    for left,right in zip(ends,ends[1:]):
        points.extend((left+right)/2 + nodes*(right-left)/2)
        total.extend(weights*(right-left)/(2*np.pi))
    k,w=np.array(points),np.array(total)
    return (k[:,None,None],k[None,:,None],k[None,None,:],
            w[:,None,None]*w[None,:,None]*w[None,None,:])


def common(x,y,z,m,j):
    b=j*j
    e=np.sqrt(m*m+4*b*(np.sin(x/2)**2+np.sin(y/2)**2+np.sin(z/2)**2))
    cy=np.cos(y)
    strength=4*b*(1-b*(np.sin(y)/e)**2)
    contact=4*b*(1-cy)/e
    return e,strength,contact


def finite_source(x,y,z,m,j,q):
    b=j*j
    ep,_,_=common(x+q/2,y,z,m,j)
    em,_,_=common(x-q/2,y,z,m,j)
    dot=(ep*ep+em*em-4*b*np.sin(q/2)**2)/2
    strength=2*b*(1+(dot-2*b*np.sin(y)**2)/(ep*em))
    return ep+em,strength


def component(grid,m,j,keep_waves):
    x,y,z,w=grid
    e,s,contact=common(x,y,z,m,j)
    b=j*j
    ele=s/(4*e**3)
    chi=b*b/e**3-b**3*np.cos(x)*np.sin(y)**2/e**5
    diff=b**3*2*np.sin(x/2)**2*np.sin(y)**2/e**5
    independent=b*b/e**3-5*b**4*(np.sin(x)*np.sin(y))**2/e**7
    avg=lambda r:float(np.sum(w*r))
    eps,mag=avg(ele),avg(chi)
    assert np.isclose(mag-b*eps,avg(diff),rtol=1e-10,atol=1e-12)
    ward=avg(contact-s/e)
    vax=(math.sqrt(m*m+4*b)-m)/2
    vmax=(math.sqrt(m*m+12*b)-m)/(2*math.sqrt(3))
    row=dict(m=m, electric=eps, magnetic=mag, strict_difference=avg(diff),
             second_magnetic_formula_error=avg(independent)-mag, ward=ward,
             speed_ratio=math.sqrt(mag/eps)/j, maximum_axis_group_speed=vax,
             maximum_total_group_speed=vmax,
             electric_at_optical_frequency=avg(ele/(1-(P["optical_frequency"]/(2*e))**2)))
    terms={}
    if keep_waves:
        for length in P["wavelengths"]:
            q=2*np.pi/length
            gap,sq=finite_source(x,y,z,m,j,q)
            stat=avg(s/e-2*sq/gap)
            terms[length]=(stat,2*w*sq/gap,gap*gap)
    return row,terms


def wave(terms,q,smallest_mass,j):
    st=sum(t[0] for t in terms)
    def kernel(freq):
        return st-freq**2*sum(np.sum(n/(g-freq**2)) for _,n,g in terms)
    lo,hi=0.,(2-1e-6)*smallest_mass
    assert kernel(lo)>0>kernel(hi)
    for _ in range(45):
        mid=(lo+hi)/2
        if kernel(mid)>0:
            lo=mid
        else:
            hi=mid
    freq=(lo+hi)/2
    return dict(q=q,omega=freq, static_curvature=st, M_at_q=st/(2*np.sin(q/2))**2,
                spatial_mean_static_stripe_work_per_peak_A_squared=st/4,
                omega_over_Jq=freq/(j*q), forced_kernel_at_matter_line=kernel(j*q))


def gamma_basis():
    x=np.array([[0,1],[1,0]])
    y=np.array([[0,-1j],[1j,0]])
    z=np.diag([1,-1])
    eye=np.eye(2)
    def kron(t):
        return np.kron(np.kron(t[0],t[1]),t[2])
    gam=[kron([z]*i+[pauli]+[eye]*(2-i)) for i in range(3) for pauli in (x,y)]
    gam.append(kron([z]*3))
    for i,g in enumerate(gam):
        for k,h in enumerate(gam):
            assert np.allclose(g@h+h@g,2*(i==k)*np.eye(8))
    return gam


def refilled(box,m,j,amp,gam):
    nx,ny,nz=box
    eye=np.eye(nx)
    trans=np.roll(eye,-1,axis=0)
    px=(trans-trans.T)/(2j)
    cx=(trans+trans.T)/2
    stripe=amp*np.cos(np.arange(nx)*2*np.pi/nx)
    hx=j*(np.kron(px,gam[0])+np.kron(eye-cx,gam[3]))+m*np.kron(eye,gam[6])
    energy=0.
    for y in np.arange(ny)*2*np.pi/ny:
        hy=j*(np.kron(np.diag(np.sin(y+stripe)),gam[1])
              +np.kron(np.diag(1-np.cos(y+stripe)),gam[4]))
        for z in np.arange(nz)*2*np.pi/nz:
            hz=j*np.kron(eye,np.sin(z)*gam[2]+(1-np.cos(z))*gam[5])
            ev=np.linalg.eigvalsh(hx+hy+hz)
            assert ev[4*nx-1]<0<ev[4*nx]
            energy+=sum(ev[:4*nx])
    return energy/(nx*ny*nz)


def finite_box(box,m,j,gam):
    x,y,z=np.meshgrid(*(np.arange(n)*2*np.pi/n for n in box),indexing="ij")
    q=2*np.pi/box[0]
    _,_,ct=common(x,y,z,m,j)
    gap,s=finite_source(x+q/2,y,z,m,j,q)
    direct=float(np.mean(ct-2*s/gap))/(2*np.sin(q/2))**2
    e0=refilled(box,m,j,0,gam)
    a,b=P["stripe_amplitudes"]
    estimates=[4*(refilled(box,m,j,h,gam)-e0)/(h*2*np.sin(q/2))**2 for h in (a,b)]
    ext=(a*a*estimates[1]-b*b*estimates[0])/(a*a-b*b)
    # Nonlinear response in the very light J=4 closed box converges more slowly.
    if abs(ext-direct)>5e-6:
        h=b/2
        fine=4*(refilled(box,m,j,h,gam)-e0)/(h*2*np.sin(q/2))**2
        ext=(4*fine-estimates[1])/3
        estimates.append(fine)
    assert abs(ext-direct)<5e-6
    return dict(m=m, exact_bubble=direct,finite_amplitude=estimates, extrapolation=ext)


def run():
    coarse,fine=P["quadrature_orders"]
    gc,gf=integration(coarse),integration(fine)
    gam=gamma_basis()
    report={}
    for j in P["hoppings"]:
        rows=[]
        waves={n:[] for n in P["wavelengths"]}
        boxes=[]
        for m in P["masses"]:
            row,terms=component(gf,m,j,True)
            cr,_=component(gc,m,j,False)
            row["coarse_to_fine"]=[row[key]-cr[key] for key in ("electric","magnetic","speed_ratio")]
            rows.append(row)
            for n in waves:
                waves[n].append(terms[n])
            boxes.append(finite_box(P["real_space_box"],m,j,gam))
        e=sum(r["electric"] for r in rows)
        mag=sum(r["magnetic"] for r in rows)
        cg=math.sqrt(mag/e)
        distance=P["trip_target_cells"]
        report[str(j)]=dict(masses=rows,summed_electric=e,summed_magnetic=mag,field_speed=cg,
                           field_over_J=cg/j, passive_extra_electric_for_soft_match=mag/j**2-e,
                           exact_centroid_time_bound_arbitrary_one_particle=distance/j,
                           necessary_matter_axis_ballistic_time=distance/max(r["maximum_axis_group_speed"] for r in rows),
                           continuum_field_flight_time=distance/cg,
                           wave_roots={str(n):wave(t,2*np.pi/n,min(P["masses"]),j) for n,t in waves.items()},
                           filled_box=boxes)
    j1,j2=P["hoppings"]
    a,b=(report[str(j)] for j in (j1,j2))
    f1,f2=(r["summed_magnetic"]-j**2*r["summed_electric"] for r,j in ((a,j1),(b,j2)))
    bare_e=(f2-f1)/(j2**2-j1**2)
    bare_m=j1**2*bare_e-f1
    assert bare_e>0>bare_m
    return dict(hoppings=report,common_constant_fixture=dict(electric=bare_e,magnetic=bare_m))


def close(a,b):
    if isinstance(a,dict):return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=2e-8,abs_tol=3e-7)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=run()
    target=ROOT/"results.json"
    if args.check:
        assert close(result,json.loads(target.read_text("utf8"))),"3510 results mismatch"
        print("3510 positive mismatch, finite waves and refilled sea checked")
    else:
        target.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
