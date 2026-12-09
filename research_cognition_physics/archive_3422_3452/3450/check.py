"""Balanced thin sheets in a paired insulator: exterior clock and phase-sound echoes."""
import argparse
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent


def setup(mesh, material, cfg, constructor, g):
    k = np.pi*((np.arange(mesh)+.5)/mesh-.5)
    angle = material["angle"]
    f = 2*(np.cos(angle)*np.sin(k)-np.sin(angle)*np.sin(3*k))
    perp = [np.sqrt(m*m+f[:,None]**2+f[None,:]**2)[None,:,:] for m in material["masses"]]
    bands = constructor(k[:,None,None],perp,angle,cfg)
    x = bands.gap_squared(g)
    return bands,x


def sheet(cfg,bands,g,x):
    length = cfg["period"]
    plus,minus = cfg["source_positions"]
    assert plus==0 and minus==length//2 and length%4==0
    uniform = bands.uniform(g,x)
    preload = uniform["sea_first_derivative"]
    kappa = uniform["clock_gradient"]
    # The origin of a bond Fourier mode is j+1/2; inverse-transform to the physical bond.
    fourier = np.zeros((2,3,length//2+1),dtype=complex)
    minimum_amplitude = float("inf")
    minimum_stability = float("inf")
    for n in range(1,length//2,2):
        q = 2*np.pi*n/length
        h = bands.hessian(q,g,x,preload)
        minimum_amplitude = min(minimum_amplitude,h[2,2])
        balance = np.zeros((2,3),float)
        active = [0,2]
        balance[0,active] = np.linalg.solve(h[np.ix_(active,active)],-h[active,3])
        balance[1,:] = np.linalg.solve(h[:3,:3],-h[:3,3])
        min_eig = np.linalg.eigvalsh(h[:3,:3])[0]
        minimum_stability = min(minimum_stability,min_eig)
        fourier[:,:,n] = 2*balance
        fourier[:,1,n] *= np.exp(.5j*q)
    assert minimum_stability>0 and minimum_amplitude>0
    profiles = np.fft.irfft(fourier,n=length,axis=2)
    sample_sites = [plus,1,4,16,32,64]+cfg["detectors"]
    result = {"uniform_gap":math.sqrt(x),"kappa":kappa,"minimum_sampled_hessian_eigenvalue":minimum_stability}
    for label,profile in zip(("clamped","released"),profiles):
        rate,strain,gap = profile
        assert np.max(abs(rate+np.roll(rate,length//2)))<1.e-10
        rows = [{"z":z,"rate":rate[z],"local_gap":gap[z],"bond_strain":strain[z]} for z in sample_sites]
        exterior = np.arange(cfg["detectors"][0],cfg["detectors"][-1]+1)
        poisson = x/(g*kappa)*(length/8-exterior/2)
        max_diff = np.max(abs(rate[exterior]-poisson))
        assert max_diff<.0003
        result[label] = {"profile_per_source":rows,"max_rate_minus_poisson_on_path":max_diff,
                         "max_abs_local_gap_on_path":np.max(abs(gap[exterior])),
                         "max_abs_bond_strain_on_path":np.max(abs(strain[exterior])),
                         "integrals_per_source":[]}
        a,b,c = cfg["detectors"]
        for left,right in [(a,b),(a,c),(c,a)]:
            indices=np.arange(min(left,right),max(left,right)+1)
            differential=rate[left]-rate[indices]
            integral=np.sum(differential)-(differential[0]+differential[-1])/2
            # Exact local acoustic travel integral for an imposed piecewise-linear lapse.
            # Beyond its linear part this is a propagation test, not a nonlinear sea solution.
            optical=[]
            for sign in (1,-1):
                delta=sign*cfg["source_amplitude"]*rate[indices]
                increments=np.diff(delta)
                assert np.min(abs(increments))>0
                optical.append((1+sign*cfg["source_amplitude"]*rate[left])
                               *np.sum(np.log1p(increments/(1+delta[:-1]))/increments)-abs(right-left))
            assert abs((optical[0]-optical[1])/(2*cfg["source_amplitude"]*integral)-1)<1.e-5
            result[label]["integrals_per_source"].append({"emitter":left,"mirror":right,
                "station_minus_path_integral":integral,
                "acoustic_optical_length_shifts_if_profile_exactly_imposed":optical})
    return result


def phase_wave(cfg,bands,g,x):
    d=math.sqrt(x)
    v=sum(r*c*np.cos(r*bands.k) for r,c in bands.coeff.items())
    e0=[np.sqrt(p*p+bands.f**2+x) for p in bands.perp]
    susceptibility=2*x*sum(np.mean(e**-3) for e in e0)
    stiffness=x/2*sum(np.mean(v*v/e**3) for e in e0)
    speed=math.sqrt(4*stiffness/susceptibility)
    # Check the compressibility with the original +/- normal-band levels and a common chemical potential.
    raw=[np.sqrt(p*p+bands.f**2) for p in bands.perp]
    def number_deviation(mu):
        return sum(np.mean(sum((mu-sign*e)/np.sqrt((sign*e-mu)**2+x) for sign in (-1,1))) for e in raw)
    number_check=number_deviation(.0001)/.0001
    assert abs(number_check/susceptibility-1)<2.e-6
    def pole(k):
        fp,fm=bands.band(bands.k+k/2),bands.band(bands.k-k/2)
        parts=[]
        for p in bands.perp:
            ep,em=np.sqrt(p*p+fp**2+x),np.sqrt(p*p+fm**2+x)
            summ=ep+em
            weight=(1+(p*p+fp*fm+x)/(ep*em))*summ
            parts.append((weight,summ**2))
        def inverse(omega2):
            return 1/g-sum(np.mean(w/(s2-omega2)) for w,s2 in parts)
        hi=min(np.min(s2) for _,s2 in parts)*.8
        lo=0.
        assert inverse(lo)>0 and inverse(hi)<0
        for _ in range(40):
            mid=(hi+lo)/2
            if inverse(mid)>0:
                lo=mid
            else:
                hi=mid
        return math.sqrt((hi+lo)/2)
    def group(k,step):
        omega=pole(k)
        low,high=pole(k-step),pole(k+step)
        vg=(high-low)/(2*step)
        curvature=(high+low-2*omega)/step**2
        return omega,vg,1-omega*curvature/vg**2
    small_k=.012
    soft_quotient=pole(small_k)/small_k
    assert abs(soft_quotient/speed-1)<1.e-5
    rows=[]
    for k in cfg["local_clock_carrier_momenta"]:
        omega,vg,corr=group(k,.0006)
        o2,v2,c2=group(k,.0012)
        assert abs(corr-c2)<4.e-5 and abs(vg-v2)<2.e-5
        nodes,weights=np.polynomial.legendre.leggauss(cfg["band_nodes"])
        weights*=np.cos(np.pi*nodes/2)**2
        weights/=np.sum(weights)
        samples=[group(k+t*cfg["band_half_width"],.0006) for t in nodes]
        mean_slowness=sum(w/s[1] for w,s in zip(weights,samples))
        delay_weight=sum(w*s[2]/s[1] for w,s in zip(weights,samples))
        rows.append({"k":k,"omega":omega,"group_speed":vg,"group_delay_dispersion_factor":corr,
                     "monochromatic_round_trip_phase_factor":2*omega/vg,
                     "monochromatic_round_trip_time_factor":2*corr/vg,
                     "weighted_round_trip_time_factor":2*delay_weight,
                     "weighted_flat_slowness":mean_slowness,
                     "sampled_group_speed_range":[min(s[1] for s in samples),max(s[1] for s in samples)]})
    return {"gap":d,"compressibility":susceptibility,"chemical_potential_check":number_check,
            "phase_stiffness":stiffness,"soft_speed":speed,
            "soft_pole_check":{"k":small_k,"omega_over_k":soft_quotient},"carriers":rows}


def compute(cfg):
    material=json.loads((HERE/cfg["material"]).read_text(encoding="utf8"))[-1]["root"]
    rod=json.loads((HERE/cfg["rod_inputs"]).read_text(encoding="utf8"))
    g=json.loads((HERE/cfg["calibration"]).read_text(encoding="utf8"))["uniform_and_periodic_response"][-1]["uniform"]["g"]
    bands_type=runpy.run_path(str((HERE/cfg["rod_kernel"]).resolve()))["Bands"]
    checks=[]
    for mesh in cfg["static_meshes"]:
        bands,x=setup(mesh,material,rod,bands_type,g)
        checks.append({"mesh":mesh,"sheet_response":sheet(cfg,bands,g,x)})
    bands,x=setup(cfg["wave_mesh"],material,rod,bands_type,g)
    wave=phase_wave(cfg,bands,g,x)
    wave["pair_continuum_lower_bound"]=2*math.sqrt(min(material["masses"])**2+x)
    for carrier in wave["carriers"]:
        carrier["echo_predictions"]=[]
        for segment in checks[-1]["sheet_response"]["released"]["integrals_per_source"]:
            a,b=segment["emitter"],segment["mirror"]
            d=abs(b-a)
            integ=cfg["source_amplitude"]*segment["station_minus_path_integral"]
            carrier["echo_predictions"].append({"emitter":a,"mirror":b,
                "flat_round_trip_time":2*d/carrier["group_speed"],
                "proper_time_shift":integ*carrier["monochromatic_round_trip_time_factor"],
                "weighted_packet_time_shift":integ*carrier["weighted_round_trip_time_factor"],
                "round_trip_phase_shift":integ*carrier["monochromatic_round_trip_phase_factor"],
                "soft_time_shift":2*integ/wave["soft_speed"]})
    first,last=[c["sheet_response"]["released"]["integrals_per_source"][1]["station_minus_path_integral"]
                for c in (checks[0],checks[-1])]
    assert abs(first/last-1)<.0005
    return {"coupling":g,"sheet_quadratures":checks,"phase_wave":wave}


def matches(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(matches(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(matches(u,v) for u,v in zip(a,b))
    return math.isclose(a,b,rel_tol=3.e-6,abs_tol=1.e-6)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    data=compute(cfg)
    path=HERE/"results.json"
    if parser.parse_args().check:
        assert matches(data,json.loads(path.read_text(encoding="utf8")))
        print("3450 original paired sound, exterior profiles and terminal-clock echo verified")
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
