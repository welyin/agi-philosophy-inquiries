"""Free chassis supporting a magnetic metric-graph ring and a closed axial branch."""
import argparse
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
import numpy as np


HERE=Path(__file__).resolve().parent
CFG=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
M=CFG["mass"]
Q=CFG["charge"]
R=CFG["ring_radius"]
IC=CFG["chassis_inertia"]
IP=M*R**2
IT=IC+IP
GAMMA=Q*R**2/2
L=2*math.pi*R*math.sqrt(IC/IT)


def parameters(ell,field):
    return (2*math.pi*(IP*ell+IC*GAMMA*field)/IT,(ell-GAMMA*field)**2/(2*IT))


def roots(alpha,b,count):
    if abs(math.sin(alpha))<1e-8:
        raise ValueError("This bracketing routine is for the non-nodal flux sectors in the protocol")
    poles=sorted(n*math.pi/length for length in (L,b) for n in range(1,count+2))
    edges=[0.]+poles[:count]
    def flux(k):
        return 2*(math.cos(alpha)-math.cos(k*L))/math.sin(k*L)-math.cos(k*b)/math.sin(k*b)
    result=[]
    for left,right in zip(edges,edges[1:]):
        lo=left+2e-11
        hi=right-2e-11
        assert flux(lo)<0<flux(hi)
        for _ in range(65):
            mid=(lo+hi)/2
            if flux(mid)<0:
                lo=mid
            else:
                hi=mid
        result.append((lo+hi)/2)
    return result


def level(ell,field,b,index,quad=48):
    alpha,base=parameters(ell,field)
    k=roots(alpha,b,index+1)[-1]
    nodes,weight=np.polynomial.legendre.leggauss(quad)
    y,z=(nodes+1)*L/2,(nodes+1)*b/2
    wr,ws=weight*L/2,weight*b/2
    twist=np.exp(-1j*alpha)
    ring=(np.sin(k*(L-y))+twist*np.sin(k*y))/math.sin(k*L)
    dr=k*(-np.cos(k*(L-y))+twist*np.cos(k*y))/math.sin(k*L)
    stub=np.sin(k*(b-z))/math.sin(k*b)
    ds=-k*np.cos(k*(b-z))/math.sin(k*b)
    norm=wr@abs(ring)**2+ws@stub**2
    prob=abs(ring)**2/norm
    current_density=(ring.conj()*dr).imag/(M*norm)
    j=float((wr@current_density)/L)
    assert np.max(abs(current_density-j))<2e-12
    force=k*k/(2*M*norm*math.sin(k*b)**2)
    omega=(ell-GAMMA*field-2*math.pi*IP*j)/IT
    frame=IC*omega
    matter=ell-GAMMA*field-frame
    moment=Q*matter/(2*M)
    energy=base+k*k/(2*M)
    assert abs((wr@abs(dr)**2+ws@ds**2)/(2*M*norm)-(energy-base))<4e-12
    def energies(e,f,length):
        phase,offset=parameters(e,f)
        radial=roots(phase,length,index+1)[-1]
        return offset+radial**2/(2*M)
    step=2e-5
    def derivative(ep,em):
        return (ep-em)/(2*step)
    check_mu=-derivative(energies(ell,field+step,b),energies(ell,field-step,b))
    check_force=-derivative(energies(ell,field,b+step),energies(ell,field,b-step))
    assert abs(check_mu-moment)<1e-8 and abs(check_force-force)<1e-8
    eta=CFG["phase_kick_area"]
    dg=(2*math.pi/L)*np.cos(2*math.pi*y/L)
    delta_j=eta*(wr@(prob*dg))/(M*L)
    recoil=-2*math.pi*IC*IP/IT*delta_j
    on_work=eta*wr@(current_density*dg)+eta**2/(2*M)*(wr@(prob*dg**2))
    post_kinetic=(wr@abs(dr+1j*eta*dg*ring)**2+ws@ds**2)/(2*M*norm)
    assert abs(post_kinetic-(energy-base)-on_work)<5e-13
    return {"k":k,"energy":energy,"relative_energy":energy-base,"probability_in_stub":float(ws@stub**2/norm),
            "ring_probability_current":j,"frame_L":frame,"matter_L":matter,"orbital_moment":moment,
            "wall_force":float(force),"partial_stub_log_slope":float(-b*force/(energy-base)),
            "kick_frame_impulse":float(recoil),"kick_moment_change":float(-Q*recoil/(2*M)),
            "kick_work":float(on_work)}


def finite_edges(ell,field,b,n):
    alpha,base=parameters(ell,field)
    ns=round(b*n/L)
    dofs=n+ns-1
    weight=np.zeros(dofs)
    h=np.zeros((dofs,dofs),complex)
    def add_edge(i,j,length,angle):
        scale=1/(2*M*length)
        weight[i]+=length/2
        h[i,i]+=scale
        if j is not None:
            weight[j]+=length/2
            h[j,j]+=scale
            off=-scale*np.exp(-1j*angle)
            h[i,j]+=off
            h[j,i]+=off.conjugate()
    for i in range(n):
        add_edge(i,(i+1)%n,L/n,alpha/n)
    chain=[0]+list(range(n,dofs))+[None]
    for i,j in zip(chain,chain[1:]):
        add_edge(i,j,b/ns,0.)
    e,u=np.linalg.eigh(h/np.sqrt(np.outer(weight,weight)))
    rows=[]
    for index in range(CFG["number_of_levels"]):
        psi=u[:,index]/np.sqrt(weight)
        cap_force=abs(psi[chain[-2]])**2/(2*M*(b/ns)**2)
        ring=psi[:n]
        jlink=np.imag(ring.conj()*np.roll(ring,-1)*np.exp(-1j*alpha/n))/(M*(L/n))
        assert np.ptp(jlink)<2e-9
        rows.append({"energy":float(e[index]+base),"cap_force":float(cap_force),"current":float(np.mean(jlink))})
    return rows


def calculate():
    b=CFG["stub_length_for_forward_reference"]
    ell=CFG["reference_sector"]
    count=CFG["number_of_levels"]
    first=level(ell,0.,b,0)
    alpha,base=parameters(ell,0.)
    k0=math.sqrt(2*M*(first["energy"]-base))
    cot=2*(math.cos(alpha)-math.cos(k0*L))/math.sin(k0*L)
    fitted=math.atan2(1,cot)/k0
    lower,upper=CFG["allowed_stub_length_range"]
    assert lower<fitted<upper and k0*upper<math.pi
    assert abs(fitted-b)<2e-13
    reference=[level(ell,0.,fitted,j) for j in range(count)]
    blind=[]
    for field in CFG["blind_fields"]:
        rows=[level(CFG["blind_sector"],field,fitted,j) for j in range(count)]
        blind.append({"field":field,"rows":rows})
    for j,(ref,hold) in enumerate(zip(reference,blind[0]["rows"])):
        assert abs(ref["relative_energy"]-hold["relative_energy"])<2e-12
        assert abs(ref["wall_force"]-hold["wall_force"])<2e-12
        assert abs(ref["orbital_moment"]-hold["orbital_moment"]-1/6)<2e-12
        assert abs(hold["orbital_moment"]+blind[1]["rows"][j]["orbital_moment"])<2e-12
    convergence=[]
    for n in (24,48,96,192):
        rows=finite_edges(0,CFG["blind_fields"][-1],fitted,n)
        exact=blind[-1]["rows"]
        worst=max(abs(row[a]-full[c]) for row,full in zip(rows,exact) for a,c in
                  (("energy","energy"),("cap_force","wall_force"),("current","ring_probability_current")))
        if convergence:
            assert worst<.4*convergence[-1]["maximum_absolute_difference"]
        convergence.append({"ring_cells":n,"rows":rows,"maximum_absolute_difference":worst})
    return {"effective_ring_length":L,"reference_energy_used":first["energy"],"inferred_stub_length":fitted,
            "zero_field_sector":reference,"blind":blind,
            "independent_real_space_mesh_at_third_field":convergence,
            "increased_stub_length": [level(ell,0.,CFG["second_stub_length"],j) for j in range(count)]}


def same(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for name in a:
            same(a[name],b[name])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for u,v in zip(a,b):
            same(u,v)
    else:
        assert math.isclose(a,b,rel_tol=2e-9,abs_tol=2e-11),(a,b)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    out=calculate()
    target=HERE/"results.json"
    if args.check:
        same(out,json.loads(target.read_text(encoding="utf-8")))
        print("3522 verified: normalized branch storage, cap force, rotor impulse and finite-field transfer")
    else:
        target.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf-8")
