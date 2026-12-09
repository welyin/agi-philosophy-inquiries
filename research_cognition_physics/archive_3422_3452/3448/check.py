"""Response of the full paired sea, end-clocked mechanical rods and source."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


class Bands:
    def __init__(self, momenta, perpendicular, angle, cfg):
        self.k = momenta
        self.perp = perpendicular
        self.coeff = {1: 2*math.cos(angle), 3: -2*math.sin(angle)}
        self.chi = cfg["chi"]
        self.rod = cfg["bare_rod_modulus_per_site_replica"]
        self.f = self.band(self.k)

    def band(self,k):
        return sum(c*np.sin(r*k) for r,c in self.coeff.items())

    def inv_coupling(self, x, strain=0):
        f2 = self.f**2*math.exp(-2*self.chi*strain)
        return sum(np.mean(1/np.sqrt(p*p+f2+x)) for p in self.perp)

    def gap_squared(self,g,strain=0):
        if self.inv_coupling(0,strain) <= 1/g:
            return 0.
        lo,hi = 0.,(4*g)**2
        for _ in range(46):
            mid = (lo+hi)/2
            if self.inv_coupling(mid,strain)>1/g:
                lo = mid
            else:
                hi = mid
        return (lo+hi)/2

    def uniform(self,g,x):
        A=B=C=P=kappa=0.
        contact_q2=inter_q2=gap_q2=0.
        v = sum(r*c*np.cos(r*self.k) for r,c in self.coeff.items())
        weighted_f = sum((4*r*r-1)*c*np.sin(r*self.k) for r,c in self.coeff.items())
        for p in self.perp:
            e = np.sqrt(p*p+self.f**2+x)
            A += np.mean(e**-3)
            B += np.mean(self.f**2/e**3)
            C += np.mean(self.f**4/e**3)
            P += np.mean(self.f**2/e)
            kappa += .5*np.mean(v*v*(1-self.f**2/e**2)/e)
            contact_q2 -= self.chi*np.mean(self.f*weighted_f/e)/12
            inter_q2 += self.chi*np.mean(self.f**2*v*v*(1-self.f**2/e**2)/e**3)/2
            gap_q2 += math.sqrt(x)*np.mean((self.f*v)**2/e**5)/2
        pressure = 2*self.chi*P
        x_s = 2*self.chi*B/A
        frozen = self.chi**2*(2*C-4*P)
        relaxed = frozen - 2*self.chi**2*B**2/A
        def e_min(strain):
            xx = self.gap_squared(g,strain)
            f2 = self.f**2*math.exp(-2*self.chi*strain)
            return xx/g-2*sum(np.mean(np.sqrt(p*p+f2+xx)) for p in self.perp)
        step = .0001
        left,center,right = [e_min(s) for s in (-step,0,step)]
        measured = [(right-left)/(2*step),(right-2*center+left)/step**2,
                    (self.gap_squared(g,step)-self.gap_squared(g,-step))/(2*step)]
        assert np.allclose(measured,[pressure,relaxed,x_s],atol=3.e-6)
        mixed_q2 = pressure/8 + contact_q2 + inter_q2 + x_s*gap_q2/(2*math.sqrt(x))
        return {"g":g,"x":x,"sea_first_derivative":pressure,"spring_natural_strain":pressure/self.rod,
                "frozen_sea_modulus":frozen,"relaxed_sea_modulus":relaxed,
                "total_relaxed_modulus":self.rod+relaxed,"x_s":x_s,
                "relaxed_strain_source_derivative":-x_s/g,"clock_gradient":kappa,
                "analytic_relaxed_mixed_q2":mixed_q2,
                "energy_difference_derivatives":measured}

    def hessian(self,q,g,x,preload):
        # Order is site rate, bond-centered engineering strain, real onsite gap, exchange source.
        # The perpendicular momentum and band mass have the same value at both ends.
        h = np.zeros((4,4))
        d = math.sqrt(x)
        h[1,1],h[2,2] = self.rod,2/g
        h[0,1],h[0,2] = -preload*math.cos(q/2),2*d/g
        h[0,3],h[2,3],h[3,3] = -x/g,-2*d/g,2*x/g
        fp,fm = self.band(self.k+q/2),self.band(self.k-q/2)
        terms = [(r,c*np.sin(r*self.k),np.sinc(r*q/(2*np.pi))/np.sinc(q/(2*np.pi)))
                 for r,c in self.coeff.items()]
        vs = -self.chi*sum(fr*window for r,fr,window in terms)
        z_nn = sum(fr*(math.cos(r*q)-1)/2 for r,fr,window in terms)
        z_ns = -self.chi*sum(fr*window*math.cos(r*q/2) for r,fr,window in terms)
        z_ss = self.chi**2*sum(fr*window**2 for r,fr,window in terms)
        def dot(v,w):
            return sum(a*b for a,b in zip(v,w))
        for p in self.perp:
            e = np.sqrt(p*p+self.f**2+x)
            ep,em = np.sqrt(p*p+fp*fp+x),np.sqrt(p*p+fm*fm+x)
            hp,hm = (p,fp,d),(p,fm,d)
            uv = [(p,(fp+fm)/2,d),(0,vs,0),(0,0,1)]
            h[0,0] -= 2*np.mean(self.f*z_nn/e)
            h[0,1] -= 2*np.mean(self.f*z_ns/e)
            h[1,1] -= 2*np.mean(self.f*z_ss/e)
            h[0,2] -= 2*np.mean(d/e)
            norm = ep*em
            u0 = 1+dot(hp,hm)/norm
            for i,v in enumerate(uv):
                for j in range(i,len(uv)):
                    w = uv[j]
                    inter = dot(v,w)*u0 - (dot(hp,v)*dot(hm,w)+dot(hm,v)*dot(hp,w))/norm
                    h[i,j] -= 2*np.mean(inter/(ep+em))
        return h+np.triu(h,1).T


def remove_gap(h):
    ids = [0,1,3]
    return h[np.ix_(ids,ids)]-np.outer(h[ids,2],h[2,ids])/h[2,2]


def full_box(cfg, material):
    length = cfg["finite_chain_length"]
    sites = np.arange(length)
    q = 2*np.pi/length
    angle = material["angle"]
    d0 = cfg["finite_chain_gap"]
    # Exact momentum sums for +/- q/2 vertices use shifted midpoints. Contacts use unshifted k.
    # Average the actual energy Hessian over periodic and antiperiodic boundary samples to use
    # a grid closed under the half-step needed in the compact projector formula.
    half_k = np.pi*np.arange(2*length)/length
    both = Bands(half_k,[float(m) for m in material["masses"]],angle,cfg)
    g = 1/both.inv_coupling(d0*d0)
    preload = both.uniform(g,d0*d0)["sea_first_derivative"]
    gx,gz = np.array([[0.,1],[1.,0]]),np.diag([1.,-1.])
    gz_nambu = np.kron(gx,gz)
    mass_nambu = np.kron(gz,gz)
    gap_nambu = np.kron(np.eye(2),gx)
    csite,cbond = np.cos(q*sites),np.cos(q*(sites+.5))

    def energy(amplitudes):
        phi,strain,delta,eta = amplitudes
        rate = 1+phi*csite
        s = strain*cbond
        gap = d0+delta*csite
        val = np.mean(rate*gap**2/(g*(1+eta*csite))
                      +(rate+np.roll(rate,-1))/2*(both.rod*s*s/2-preload*s))
        for sign in (1,-1):
            hop = np.zeros((length,length),complex)
            for r,coef in both.coeff.items():
                to = (sites+r)%length
                ss = sum(np.roll(s,-j) for j in range(r))/r
                hop[sites,to] += coef/(2j)*np.exp(-both.chi*ss)*np.where(sites+r<length,1,sign)
            hop += hop.conj().T.copy()
            sq = np.repeat(np.sqrt(rate),4)
            for m in material["masses"]:
                h = np.kron(hop,gz_nambu)+np.kron(np.eye(length),m*mass_nambu)+np.kron(np.diag(gap),gap_nambu)
                val -= np.mean(abs(np.linalg.eigvalsh(sq[:,None]*h*sq[None,:])))
        return val
    step = cfg["finite_energy_step"]
    knobs = np.eye(4)*step
    exact = np.zeros((4,4))
    for i,a in enumerate(knobs):
        for j,b in enumerate(knobs[:i+1]):
            exact[i,j] = exact[j,i] = (energy(a+b)-energy(a-b)-energy(-a+b)+energy(-a-b))/(2*step**2)
    traces = both.hessian(q,g,d0*d0,preload)
    err = float(np.max(abs(exact-traces)))
    assert err<4.e-6,(err,exact,traces)
    return {"length":length,"common_gap":d0,"coupling":g,"mean_of_two_boundary_twists":True,
            "projector_hessian":traces.tolist(),"direct_real_space_hessian":exact.tolist(),"max_error":err}


def bulk(cfg, material, mesh):
    k = np.pi*((np.arange(mesh)+.5)/mesh-.5)
    a = material["angle"]
    t = 2*(np.cos(a)*np.sin(k)-np.sin(a)*np.sin(3*k))
    perp = [np.sqrt(m*m+t[:,None]**2+t[None,:]**2)[None,:,:] for m in material["masses"]]
    bands = Bands(k[:,None,None],perp,a,cfg)
    gc = 1/bands.inv_coupling(0)
    g = cfg["g_over_gc"]*gc
    x = bands.gap_squared(g)
    ref = bands.uniform(g,x)
    preload = ref["sea_first_derivative"]
    modes = []
    for length in cfg["wave_lengths"]:
        q = 2*np.pi/length
        full = bands.hessian(q,g,x,preload)
        h = remove_gap(full)
        assert full[2,2]>0 and np.linalg.eigvalsh(h[:2,:2])[0]>0
        phi,s = np.linalg.solve(h[:2,:2],-h[:2,2])
        bad = h[:2,:2].copy()
        bad[1,0] = bad[0,1] = bad[0,1]+preload*math.cos(q/2)
        assert np.linalg.det(bad)<0
        modes.append({"length":length,"q":q,"gap_relaxed_rate_kernel_per_q2":h[0,0]/q**2,
                      "mixed_rate_strain_per_q2":h[0,1]/q**2,"rod_modulus":h[1,1],
                      "rate_source":h[0,2],"rod_source":h[1,2],"rate_per_source":phi,
                      "strain_per_source":s,"strain_over_rate":s/phi,
                      "clock_phase":cfg["source_relative_amplitude"]*cfg["clock_hold_time"]*phi,
                      "released_bond_length_change":cfg["source_relative_amplitude"]*s,
                      "clamped_bond_incremental_stress_per_source":h[1,2]-h[0,1]*h[0,2]/h[0,0],
                      "omitted_preload_determinant":float(np.linalg.det(bad))})
    # Richardson extrapolation of the two longest wavelengths only, not an interval bound.
    b=(4*modes[-1]["mixed_rate_strain_per_q2"]-modes[-2]["mixed_rate_strain_per_q2"])/3
    assert abs(b-ref["analytic_relaxed_mixed_q2"])<2.e-6
    rod_limit=(ref["x_s"]/g-ref["analytic_relaxed_mixed_q2"]*x/(g*ref["clock_gradient"]))/ref["total_relaxed_modulus"]
    assert abs(modes[-1]["strain_per_source"]-rod_limit)<.001
    return {"mesh":mesh,"uniform":ref,"modes":modes,"extrapolated_mixed_q2_coefficient":b,
            "long_wave_strain_per_source":rod_limit}


def matches(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(matches(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(matches(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=1.e-7,abs_tol=2.e-7)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    assert cfg["site_clock_rod_weights"]==[.5,.5]
    material=json.loads((HERE/cfg["material"]).read_text(encoding="utf8"))[-1]["root"]
    rows=[bulk(cfg,material,mesh) for mesh in cfg["integration_grids"]]
    assert abs(rows[0]["long_wave_strain_per_source"]-rows[-1]["long_wave_strain_per_source"])<1.e-5
    data={"uniform_and_periodic_response":rows,"finite_box":full_box(cfg,material)}
    target=HERE/"results.json"
    if parser.parse_args().check:
        assert matches(data,json.loads(target.read_text(encoding="utf8")))
        print("3448 paired-sea rate, strain, source and finite-box Hessian verified")
    else:
        target.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
