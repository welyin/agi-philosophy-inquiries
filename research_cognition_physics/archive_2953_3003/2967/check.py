"""Three site ring. The two calorimeters are commutators of actual lead energies."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
C=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
TL=C["lead_hopping"]
TEMP=C["base_temperature"]
OUT=[4,6]
I=np.eye(7)


def bond(i,j,h):
    m=np.zeros((7,7),complex)
    m[i,j]=h
    m[j,i]=h.conjugate() if hasattr(h,"conjugate") else h
    return m


def adj(m):
    return m.conj().swapaxes(-1,-2)


def model(phi,mu):
    ring=bond(0,1,-C["hinged_hopping"])+bond(1,2,-C["arm_hopping"])
    ring+=bond(0,2,-C["arm_hopping"]*np.exp(-1j*phi))
    ring[2,2]=C["apex_onsite"]
    derivative=bond(0,1,-C["hinged_hopping"]*C["hinged_logarithmic_derivative"])
    H=ring.copy()
    stored=ring-mu*np.diag([1,1,1,0,0,0,0])
    q_ops=[]
    n_ops=[]
    for dot,first,second in [(0,3,4),(1,5,6)]:
        v=bond(dot,first,-C["contact_hopping"])
        h=bond(first,second,-TL)
        number=I[:,[first,second]]@I[[first,second],:]
        grand_h=h-mu*number
        q_ops.append(1j*(v@grand_h-grand_h@v))
        n_ops.append(1j*(v@number-number@v))
        H+=v+h
        stored+=v
    return H,derivative,stored,q_ops,n_ops


def mesh(order,omega):
    edge=2*TL
    limits=np.unique(np.r_[np.linspace(-edge,edge,17),-edge+omega,edge-omega])
    x,w=np.polynomial.legendre.leggauss(order)
    e=[]
    weights=[]
    for lo,hi in zip(limits,limits[1:]):
        mid,rad=(lo+hi)/2,(hi-lo)/2
        e.extend(mid+rad*np.sin(math.pi*x/2))
        weights.extend(w*rad*np.cos(math.pi*x/2)/4)  # includes dE/(2pi)
    return np.array(e),np.array(weights)


def green(H,E):
    # Self-energy of the semi-infinite leads beyond each second cell. Off-band causal root.
    edge=2*TL
    root=np.sqrt(abs(edge**2-E**2))
    sig=(E-np.where(abs(E)<=edge,1j*root,np.sign(E)*root))/2
    inv=E[:,None,None]*I-H
    for i in OUT:
        inv[:,i,i]-=sig
    return np.linalg.inv(inv), -2*sig.imag


def trace_op(rho,op):
    return np.einsum("eij,ji->e",rho,op)


def snapshot(phi,mu,bias,omega,order):
    H,D,K,Q,N=model(phi,mu)
    E,w=mesh(order,omega)
    G,gamma=green(H,E)
    F=np.stack([1/(1+np.exp((E-mu)/(TEMP*(1+sign*bias/2)))) for sign in [1,-1]],axis=-1)
    incoming=np.sqrt(gamma)[:,None,None]*G[:,:,OUT]
    rho=(incoming*F[:,None,:])@adj(incoming)
    force=-float(np.real(w@trace_op(rho,D)))
    q0=np.array([float(np.real(w@trace_op(rho,op))) for op in Q])
    n0=np.array([float(np.real(w@trace_op(rho,op))) for op in N])
    assert abs(sum(q0))+abs(sum(n0))<1e-11
    S=np.eye(2)-1j*gamma[:,None,None]*G[:,OUT,:][:,:,OUT]
    assert np.max(abs(S@adj(S)-np.eye(2)))<2e-12
    trans=abs(S[:,1,0])**2
    assert abs(q0[1]-w@((E-mu)*trans*(F[:,0]-F[:,1])))<2e-11
    dS=-1j*gamma[:,None,None]*(G@D@G)[:,OUT,:][:,:,OUT]
    incoming_coeff= np.imag(np.diagonal(adj(S)@dS,axis1=1,axis2=2))
    outgoing_coeff= np.imag(np.diagonal(dS@adj(S),axis1=1,axis2=2))
    f=1/(1+np.exp((E-mu)/TEMP))
    kernel=(E-mu)*f*(1-f)/TEMP
    lf=float(w@(kernel*(incoming_coeff[:,0]-incoming_coeff[:,1])/2))
    lp=float(w@(kernel*(outgoing_coeff[:,0]-outgoing_coeff[:,1])/2))
    kt=float(w@((E-mu)*kernel*trans))
    if not omega:
        return {"force":force,"R_heat":q0[1],"R_number":n0[1],"force_bias_slope":lf,
                "heat_velocity_DC":lp,"heat_bias_slope":kt}
    # First variation at finite frequency including both energy sidebands for each incident ket.
    gp=green(H,E+omega)[0]
    gm=green(H,E-omega)[0]
    dr=gp@D@rho+rho@D@adj(gm)
    qs=np.array([w@trace_op(dr,op) for op in Q])
    nr=np.array([w@trace_op(dr,op) for op in N])
    stored_variation=w@trace_op(dr,K)-force  # + <partial_x H> in the stored energy
    density_change=w@trace_op(dr,np.diag([1,1,1,0,0,0,0]))
    residue=sum(qs)-1j*omega*stored_variation-1j*omega*force
    assert abs(residue)<2e-9 and abs(sum(nr)-1j*omega*density_change)<2e-9
    def pair(z): return [float(z.real),float(z.imag)]
    return {"heat_into_L_per_x":pair(qs[0]),"heat_into_R_per_x":pair(qs[1]),
            "directed_heat_per_velocity":pair((qs[1]-qs[0])/(-2j*omega)),
            "stored_heat_per_x":pair(stored_variation),
            "force_per_x":pair(-w@trace_op(dr,D)-w@trace_op(rho,-D)),
            "baseline_force":force,"baseline_heat_into_R":q0[1],"energy_balance_residual":abs(residue)}


def compute(order):
    out={}
    for g,mu in zip(C["flux_rad_over_pi"],C["mu_values"]):
        group={}
        for sign in [1,-1]:
            phi=math.pi*g*sign
            zero=snapshot(phi,mu,0,0,order)
            eps=C["finite_temperature_difference_over_T"]
            plus=snapshot(phi,mu,eps,0,order)
            minus=snapshot(phi,mu,-eps,0,order)
            group[str(sign)]={"steady":zero,
                "finite_bias_central_force_slope":(plus["force"]-minus["force"])/(2*eps),
                "positive_bias_force":plus["force"],"negative_bias_force":minus["force"],
                "heat_into_R_bias_plus":plus["R_heat"],"heat_into_R_bias_minus":minus["R_heat"],
                "number_into_R_bias_plus":plus["R_number"],
                "moving":{str(om):{str(b):snapshot(phi,mu,b,om,order) for b in [0,eps]}
                          for om in C["drive_angular_frequencies"]}}
        for sign in [1,-1]:
            a=group[str(sign)]["steady"]; b=group[str(-sign)]["steady"]
            assert abs(a["force_bias_slope"]-b["heat_velocity_DC"])<1e-12
            assert abs(a["heat_bias_slope"]-b["heat_bias_slope"])<2e-12
            assert a["force_bias_slope"]*b["force_bias_slope"]<0
        out[str(g)]={"chemical_potential":mu,"directions":group}
    return out


def compare(a,b,atol):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: compare(a[k],b[k],atol)
    else: np.testing.assert_allclose(a,b,atol=atol,rtol=1e-9)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    grp=parser.add_mutually_exclusive_group(required=True)
    grp.add_argument("--write",action="store_true")
    grp.add_argument("--check",action="store_true")
    args=parser.parse_args()
    out=compute(40)
    compare(out,compute(28),4e-9)
    path=HERE/"results.json"
    if args.write: path.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
    else:
        compare(out,json.loads(path.read_text(encoding="utf-8")),2e-10)
        print("2967 force, two finite-frequency reservoir heat currents and full storage verified")
