"""Remote mechanical force and interferometric reception in a finite scalar ring."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


class Ring:
    def __init__(self,n,m,a,smeared):
        self.n,self.m,self.a=n,m,a
        self.D=np.roll(np.eye(n),-1,axis=0)-np.eye(n)
        self.routing=(np.eye(n)+np.roll(np.eye(n),1,axis=0))/2 if smeared else np.eye(n)
        self.T,self.V=self.forms(np.zeros(n))
        ev,self.O=np.linalg.eigh(self.V)
        self.w=np.sqrt(ev)
        self.K=(self.O*self.w)@self.O.T
        self.cov=np.block([[np.linalg.inv(self.K)/2,np.zeros((n,n))],
                           [np.zeros((n,n)),self.K/2]])

    def forms(self,r):
        u=np.exp(self.routing@r)
        d=(u+np.roll(u,1))/2
        return 1/d,np.diag(self.m**2*d)+self.D.T@np.diag(1/u)@self.D/self.a**2

    def port(self,j):
        z=self.routing[:,j]
        d=(z+np.roll(z,1))/2
        return np.diag(-d),np.diag(self.m**2*d)-self.D.T@np.diag(z)@self.D/self.a**2

    def step(self,r,t):
        invmass,V=self.forms(r)
        root=np.sqrt(invmass)
        W2,o=np.linalg.eigh(root[:,None]*V*root[None,:])
        w=np.sqrt(W2)
        C=(o*np.cos(w*t))@o.T
        S=(o*(np.sin(w*t)/w))@o.T
        Y=(o*(-w*np.sin(w*t)))@o.T
        A=C*root[:,None]/root[None,:]
        return np.block([[A,S*np.outer(root,root)],[Y/np.outer(root,root),A.T]])

    def stress(self,V,j):
        G,D=self.port(j)
        return -(np.sum(D*V[:self.n,:self.n])+np.sum(G*V[self.n:,self.n:]))/2

    def energy(self,V):
        return (np.sum(self.V*V[:self.n,:self.n])+self.T@np.diag(V[self.n:,self.n:]))/2

    def pulse(self,c,sign,N):
        T=c["pulse_duration"]
        dt=T/N
        M=np.eye(2*self.n)
        for i in range(N):
            r=np.zeros(self.n)
            r[c["source_link"]]=sign*c["peak_strain"]*np.sin(np.pi*(i+.5)/N)**2
            M=self.step(r,dt)@M
        return M

    def causal_linear(self,c,j,t):
        def pair(l):
            g,d=self.port(l)
            g=self.O.T@g@self.O
            d=self.O.T@d@self.O
            scale=np.sqrt(np.outer(self.w,self.w))
            return (d/scale-g*scale)/2
        weights=pair(c["source_link"])*pair(j)
        gaps=np.add.outer(self.w,self.w)
        u,a=np.polynomial.legendre.leggauss(48)
        T=c["pulse_duration"]
        t0=T*(1+u)/2
        envelope=c["peak_strain"]*np.sin(np.pi*t0/T)**2
        smearing=np.sinc(gaps*c["window_width"]/(2*np.pi))
        return float(sum(weight*value*np.sum(weights*smearing*np.sin(gaps*(t-ti)))
                         for weight,value,ti in zip(a*T/2,envelope,t0)))

    def receiver(self,c,M,j,t):
        N=self.n
        duration=c["window_width"]
        coast=t-duration/2-c["pulse_duration"]
        entrance=self.step(np.zeros(N),coast)@M
        baseline=entrance@self.cov@entrance.T
        r=np.zeros(N)
        r[j]=c["receiver_path_strain"]
        energies=[]
        A,B=entrance[:N,:N],entrance[:N,N:]
        C,D=entrance[N:,:N],entrance[N:,N:]
        Kin=(D@self.K-1j*C)@np.linalg.inv(A+1j*B@self.K)
        # Track each Gaussian phase from the split, including any zero point phase.
        final=[]
        for sign in (1,-1):
            Tpot,Vpot=self.forms(sign*r)
            E=(Tpot@np.diag(baseline[N:,N:])+np.sum(Vpot*baseline[:N,:N]))/2
            nseg=max(1,math.ceil(4*E*duration/(math.pi/2)))
            angles=[0.]
            for k in range(1,nseg+1):
                step=self.step(sign*r,duration*k/nseg)
                F=step[:N,:N]+1j*step[:N,N:]@Kin
                angles.append(np.angle(np.linalg.slogdet(F)[0]))
            G=(step[N:,N:]@Kin-1j*step[N:,:N])@np.linalg.inv(F)
            final.append((np.unwrap(angles)[-1],np.linalg.slogdet(F)[1],G))
            Q=step@entrance
            energies.append(self.energy(Q@self.cov@Q.T))
        (ap,lp,gp),(am,lm,gm)=final
        mat=gm.conj()+gp
        real,val=np.linalg.eigh(mat.real)
        assert min(real)>0
        whitened=(val.T@mat.imag@val)/np.sqrt(np.outer(real,real))
        phase=ap-am+sum(np.arctan(np.linalg.eigvalsh(whitened)))
        logmag=(np.linalg.slogdet(2*Kin.real)[1]-lp-lm-np.linalg.slogdet(mat)[1])/2
        overlap=np.exp(logmag-1j*phase/2)
        assert abs(overlap)<=1+1e-11
        # Initial |+y> from an actual quarter period of free -gap*sigma_x/2.
        # <phi_minus|phi_plus>=overlap, hence <sigma_x>=Im(overlap).
        return dict(overlap_real=float(overlap.real),overlap_imag=float(overlap.imag),
                    energy=float(c["receiver_tunnel_gap"]*(1-overlap.imag)/2),
                    switching_work_field=float(sum(energies)/2-self.energy(baseline)))

    def run(self,c,N):
        mats=[self.pulse(c,sign,N) for sign in (1,-1)]
        work=[self.energy(M@self.cov@M.T)-self.energy(self.cov) for M in mats]
        nw,wt=np.polynomial.legendre.leggauss(16)
        rows=[]
        for j in c["receiver_links"]:
            for t in c["window_centers"]:
                radii=[]
                for M in mats:
                    C=M@self.cov@M.T-self.cov
                    est=0.
                    for x,y in zip(nw,wt):
                        B=self.step(np.zeros(self.n),t+x*c["window_width"]/2-c["pulse_duration"])
                        est+=y*self.stress(B@C@B.T,j)/2
                    radii.append(est)
                rec=[self.receiver(c,M,j,t) for M in mats]
                blank=self.receiver(c,self.step(np.zeros(self.n),c["pulse_duration"]),j,t)
                rows.append(dict(link=j,window_center=t,positive_and_negative_force=radii,
                    odd_force=(radii[0]-radii[1])/2,linear_forecast=self.causal_linear(c,j,t),
                    receiver_by_source=rec,empty_receiver=blank,
                    receiver_odd_energy=(rec[0]["energy"]-rec[1]["energy"])/2))
        return dict(source_work=work,rows=rows)


def compute(c):
    ref=json.loads((HERE/c["parent"]).read_bytes())
    output={}
    for smear in (False,True):
        ring=Ring(2*ref["base_cells"],ref["mass"],ref["cell_length"],smear)
        coarse,fine=[ring.run(c,N) for N in c["source_meshes"]]
        delta=max(abs(a["odd_force"]-b["odd_force"]) for a,b in zip(coarse["rows"],fine["rows"]))
        assert delta<5e-6
        fine["force_mesh_difference"]=delta
        output["nearest_neighbor_crank" if smear else "direct"]=fine
    contrast=[a["odd_force"]-b["odd_force"] for a,b in zip(output["direct"]["rows"],
                   output["nearest_neighbor_crank"]["rows"])]
    assert max(map(abs,contrast))>2*c["proposed_force_error_each_odd_window"]
    per_energy=c["receiver_tunnel_gap"]*c["window_width"]*c["residual_tunnel_during_contact"]+c["receiver_energy_other_errors"]
    Econtrast=[a["receiver_odd_energy"]-b["receiver_odd_energy"] for a,b in zip(
        output["direct"]["rows"], output["nearest_neighbor_crank"]["rows"])]
    assert abs(Econtrast[2])>2*per_energy
    return dict(material=output,force_difference_between_actuators=contrast,
                energy_difference_between_actuators=Econtrast,conditional_energy_halfwidth_each_model=per_energy)


def check(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            check(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            check(x,y)
    else:
        np.testing.assert_allclose(a,b,rtol=1e-8,atol=3e-10)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    opts=ap.add_mutually_exclusive_group(required=True)
    opts.add_argument("--check",action="store_true")
    opts.add_argument("--write",action="store_true")
    args=ap.parse_args()
    res=compute(json.loads((HERE/"inputs.json").read_bytes()))
    out=HERE/"results.json"
    if args.write:
        with out.open("w",encoding="utf8") as f:
            json.dump(res,f,indent=2,allow_nan=False)
            f.write("\n")
    else:
        check(res,json.loads(out.read_bytes()))
        print("3032: local retarded stress, alternate transmission and receiver energy verified")
