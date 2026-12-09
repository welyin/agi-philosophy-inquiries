"""Two neutral voltage ports as a finite-band predictor of loaded dipole work."""
import argparse
import cmath
import itertools
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent


def read(p):
    return json.loads((HERE/p).read_text(encoding="utf8"))


def dot(a,b):
    return sum(x*y for x,y in zip(a,b))


def vdot(a,b):
    return sum(complex(x).conjugate()*y for x,y in zip(a,b))


def mv(a,b):
    return [dot(row,b) for row in a]


def mul(a,b):
    return [[dot(row,col) for col in zip(*b)] for row in a]


def cross(a,b):
    return [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]


def unit(a):
    return [x/math.sqrt(dot(a,a)) for x in a]


def inv2(m):
    a,b=m[0]
    c,d=m[1]
    det=a*d-b*c
    return [[d/det,-b/det],[-c/det,a/det]]


def root2(m):
    a,b=m[0]
    _,d=m[1]
    s=math.sqrt((a*d-abs(b)**2).real)
    denom=math.sqrt((a+d).real+2*s)
    return [[(a+s)/denom,b/denom],[b.conjugate()/denom,(d+s)/denom]]


def project_weights(Q,a,b):
    p,r=Q[0]
    _,s=Q[1]
    mid=(p+s).real/2
    split=math.hypot((p-s).real/2,abs(r))
    if split<1e-11:
        return [(mid,vdot(a,b))]
    traceless=[[p-mid,r],[r.conjugate(),s-mid]]
    plus=(vdot(a,b)+vdot(a,mv(traceless,b))/split)/2
    return [(mid+split,plus),(mid-split,vdot(a,b)-plus)]


def spectra(P,D,x):
    z=P["isotropic_z"]
    n,f0=D["cells_per_axis"],D["f0_Hz"]*1e-6
    sites=P["source_and_monitors"]
    pairs=((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))
    diag=z+x*x/(2*z)
    A=[[diag,x,0],[x,diag,0],[0,0,z]]
    shells={}
    static=[f0*A[sites[i]["axis"]][sites[j]["axis"]]/n**3 for i,j in pairs]
    high_y=set()
    for idx in itertools.product(range(n),repeat=3):
        if not any(idx):
            continue
        k=[2*math.pi*i/n for i in idx]
        d=[2*math.sin(i/2) for i in k]
        # Local three-outgoing-edge shear is real in the vertex basis. Its
        # off-diagonal elements acquire these phases in the link-centre basis.
        Ak=[[v*cmath.exp(.5j*(k[j]-k[i])) for j,v in enumerate(row)] for i,row in enumerate(A)]
        invxy=inv2([row[:2] for row in Ak[:2]])
        invA=[[*row,0] for row in invxy]+[[0,0,1/z]]
        axis=unit(d)
        e1=unit(cross(axis,(0,1,0) if abs(axis[0])>.8 else (1,0,0)))
        T=[e1,cross(axis,e1)]
        basis_A=mul(T,Ak)
        B=mul(basis_A,list(zip(*T)))
        sqrtB=root2(B)
        invsqrtB=inv2(sqrtB)
        curls=[cross(d,e) for e in T]
        M=[[sum((1+D["lambda"]*v*v)*ai*bi/z for v,ai,bi in zip(d,a,b)) for b in curls] for a in curls]
        dyn=mul(mul(sqrtB,M),sqrtB)
        ports=[mv(invsqrtB,[row[s["axis"]] for row in basis_A]) for s in sites]
        phases=[dot(k,s["r"])+k[s["axis"]]/2 for s in sites]
        for col,(i,j) in enumerate(pairs):
            phase=cmath.exp(1j*(phases[i]-phases[j]))
            static[col]+=f0*d[sites[i]["axis"]]*d[sites[j]["axis"]]*phase.real/(n**3*dot(d,mv(invA,d)).real)
            for mu,weight in project_weights(dyn,ports[i],ports[j]):
                f=round(f0*math.sqrt(mu)*1e-3,10)
                if f>P["cutoff_GHz"]:
                    high_y.add(idx[1])
                row=shells.setdefault(f,[0.]*6)
                row[col]+=f0*(weight*phase).real/n**3
    for j,(i,s) in enumerate(pairs):
        same=sites[i]["r"]==sites[s]["r"]
        direct=f0*A[sites[i]["axis"]][sites[s]["axis"]] if same else 0
        assert math.isclose(direct-sum(a[j] for a in shells.values()),static[j],abs_tol=1e-8)
    return shells,static,sorted(high_y)


def calculate(P):
    D=read(P["network"])
    old=read(P["prior_static"])
    f0=D["f0_Hz"]*1e-9
    cutoff=P["cutoff_GHz"]
    h,kb=D["Planck_Js"],D["Boltzmann_J_per_K"]
    q=read("../3705/inputs.json")["charge_quantum_C"]
    volts=h*D["f0_Hz"]/q
    by_x=[]
    for x in P["x_positions"]:
        shells,static,high_y=spectra(P,D,x)
        high=[k for k in shells if k>cutoff]
        low=[k for k in shells if k<=cutoff]
        # Independently auditable tabular spectrum. Each row is already weighted
        # in MHz, before division by the laboratory-dependent thermal factor.
        band={f"{f:g}": [round(v,10) for v in shells[f]] for f in sorted(shells)} if x==0 else None
        if band is not None:
            assert len(band)==len(shells)
        thermal=[]
        for T in D["temperatures_K"]:
            beta=h*1e9/(kb*T)
            def weight(f):
                return 2*f0/f*math.tanh(beta*f/2)
            def variance(f,i):
                return shells[f][i]/(1000*f0)/weight(f)
            Vhigh=[sum(variance(f,j) for f in high) for j in range(6)]
            Vd=max(0,Vhigh[1]+Vhigh[2]-2*Vhigh[5])
            varscale=volts**2*1e12
            thermal.append({"T_K":T,
                "high_band_integrated_AA_BB_CC_AB_AC_BC_microvolt2":[v*varscale for v in Vhigh],
                "largest_high_band_difference_port_RMS_microV_for_0p1MHz_model_free_tail":
                    .1*math.sqrt(varscale)/(1000*f0*weight(cutoff)*math.sqrt(Vhigh[0])),
                "high_band_tail_J_AB_bound_MHz_from_same_band_A_B_self_variances":
                    1000*f0*weight(cutoff)*math.sqrt(Vhigh[0]*Vhigh[1]),
                "high_band_tail_J_AB_minus_AC_bound_MHz_from_A_and_difference_self_variances":
                    1000*f0*weight(cutoff)*math.sqrt(Vhigh[0]*Vd)})
        delay=25e-3 # ns; orders the monitor after the actual single hop
        signed_d={f:line[3]-line[4] for f,line in shells.items()}
        Jd=static[3]-static[4]
        delayed=Jd+sum(math.cos(2*math.pi*f*delay)*v for f,v in signed_d.items())
        jitter=.1e-3 # ns
        time_error=2*math.pi*jitter*sum(f*abs(v) for f,v in signed_d.items())
        row={"x":x,"largest_frequency_GHz":max(shells),"high_band_k_y_indices":high_y,
             "first_omitted_frequency_GHz":min(high),"last_included_frequency_GHz":max(low),
             "band_only_J_AB_J_AC_MHz":[-sum(shells[f][j] for f in low) for j in [3,4]],
             "direct_static_J_AB_J_AC_MHz":[static[3],static[4]],
             "J_AB_minus_AC_from_band_MHz":-sum(signed_d[f] for f in low),
             "J_AB_minus_AC_from_direct_static_MHz":Jd,
             "thermal":thermal,"single_charge_25ps_voltage_difference_equivalent_MHz":delayed,
             "single_charge_0p1ps_timing_error_equivalent_MHz":time_error}
        if band is not None:
            row["all_weighted_voltage_shells_MHz_AA_BB_CC_AB_AC_BC"]=band
        assert all(y in (0,D["cells_per_axis"]//2) for y in high_y)
        assert abs(row["J_AB_minus_AC_from_band_MHz"]-Jd)<1e-9
        by_x.append(row)
    # Compare a separately optimized, pinned four-charge result known from 3760.
    old_rows=old["materials"]["nominal"]["rows_work_over_h_MHz_and_force_aN"]
    old_cross=old_rows["both"][0]-old_rows["ab"][0]-old_rows["cd"][0]+old_rows["empty"][0]
    assert abs(by_x[1]["direct_static_J_AB_J_AC_MHz"][0]-old_cross)<1e-8
    delta=by_x[-1]["J_AB_minus_AC_from_band_MHz"]-by_x[0]["J_AB_minus_AC_from_band_MHz"]
    eps=P["two_probe_signed_spectral_moment_halfwidth_MHz"]
    distance=(by_x[-1]["x"]-by_x[0]["x"])*D["length_unit_m"]
    return {"voltage_unit_microV":volts*1e6,"rows":by_x,
            "finite_strain_difference_interaction_excursion_MHz":delta,
            "excursion_error_from_two_direct_difference_spectra_MHz":2*eps,
            "negative_secant_force_aN":-h*1e6*delta/distance*1e18,
            "secant_force_spectral_error_aN":h*1e6*2*eps/distance*1e18,
            "invisible_contact_extra_J_AB_minus_AC_MHz":D["f0_Hz"]*P["hidden_charge_contact_kappa"]*1e-6,
            "corresponding_single_charge_delayed_voltage_shift_microV":volts*P["hidden_charge_contact_kappa"]*1e6}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    def digits(v):
        if isinstance(v,float):
            return float(format(v,".10g"))
        if isinstance(v,list):
            return [digits(x) for x in v]
        if isinstance(v,dict):
            return {k:digits(x) for k,x in v.items()}
        return v
    answer=digits(calculate(read("inputs.json")))
    path=HERE/"results.json"
    if p.parse_args().check:
        if json.loads(path.read_text(encoding="utf-8"))!=answer:
            raise SystemExit("3762 results differ")
        print("3762: neutral cross spectra, constrained static response, band null and directed strain checked")
    else:
        path.write_text(json.dumps(answer,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
