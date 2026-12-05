"""Four affine aperture areas. Compute the matter moments separately from the optical rule."""
import argparse
import hashlib
import json
import math
from fractions import Fraction as F
from pathlib import Path


HERE = Path(__file__).resolve().parent
SCREENS = tuple(map(F, ["12.4","12.9","13.4","13.9"]))
H = SCREENS[1]-SCREENS[0]


def read(path):
    return json.loads((HERE/path).read_bytes())


def area3(a):
    s0,s1,s2,s3 = a
    return (s0-2*s1+s2, s1-2*s2+s3)


def tent(t,b):
    return max(0,H-abs(t-b))


def plane_area(t):
    # Arbitrary constant offset and slope in both calibrated transverse columns.
    v=t-SCREENS[0]
    return (1+v/10)*(2-v/9) - (F(1,5)+v/13)*(F(1,8)+v/17)


def optical_area(s,loc,width,total_strength,aperture):
    """Independent exact Jacobi propagation for one resolved isotropic positive slab."""
    start,stop = loc-width/2,loc+width/2
    if s<=start:
        return aperture
    w=math.sqrt(total_strength/width)
    dt=min(s,stop)-start
    d=math.cos(w*dt)
    dp=-w*math.sin(w*dt)
    return aperture*(d+max(0,s-stop)*dp)**2


def inputs():
    c=read("../../archive_1855_1892/1870/inputs.json")
    mass=F(str(read("../../archive_1818_1854/1845/inputs.json")["receiver_rest_mass"]))
    clock=read("../../archive_1855_1892/1870/results.json")["optics"]
    heat=read("../1961/results.json")
    e=F(str(heat["spectroscopy"]["KG_local_gaps_A_B"][1]))/2
    return (mass,e,F(str(c["emitter_position"])),F(str(c["receiver_separation_from_emitter"])),
            F(str(clock["G_per_KG"])),F(str(c["aperture_area"])),c["event_readout"])


def branch(m,e,x0,d,te,g,ap):
    hold=x0+d
    # Capture at (te+d,hold); straight free worldline, v=p/E.
    v=e/(m+e)
    hit=(hold-v*(te+d))/(1-v)
    assert (m+e)-e==m and m*(hit-hold)==e*(x0-te)
    # Four points with a finite width, zero skew required only for the centroid.
    spread=F(3,100)
    measures=[(hit-spread, F(2,3)*m),(hit+2*spread,F(1,3)*m),
              (hold-spread,F(-2,3)*m),(hold+2*spread,F(-1,3)*m)]
    assert all(SCREENS[1]<s<SCREENS[2] for s,w in measures)
    weights=[sum(tent(s,b)*w for s,w in measures) for b in SCREENS[1:3]]
    moment=sum(s*w for s,w in measures)
    assert sum(w for s,w in measures)==0 and weights==[-moment,moment]
    # Solve A''=-8pi G I_T with deliberately unequal initial offsets and slopes.
    hinge=lambda s: 9.73-2.14*float(s)-8*math.pi*float(g)*sum(float(w*max(0,s-t)) for t,w in measures)
    second=area3([hinge(s) for s in SCREENS])
    assert all(abs(x+8*math.pi*float(g*w))<2e-13 for x,w in zip(second,weights))
    sig=second[0]-second[1]
    # Finite width positive convergence, same mass, different arrival.
    a=float(ap)
    strength=4*math.pi*float(g*m/ap)
    area_perturbations=[optical_area(float(s),float(hit),.08,strength,a)
                        -optical_area(float(s),float(hold),.08,strength,a) for s in SCREENS]
    s0,s1=area3(area_perturbations)
    # Flat refractive counterexample, parallel incoming rays, one physical thin lens.
    def lens(s,center):
        return a*(1-strength*float(max(0,s-center)))**2
    l0,l1=area3([lens(s,hit)-lens(s,hold) for s in SCREENS])
    return {"right_arrival":float(hit),"net_unweighted_right":0.0,
            "net_lambda_moment":float(moment),"source_tents":[float(w) for w in weights],
            "first_order_area_second_differences":list(second),"four_area_signal":sig,
            "positive_slab_exact_four_area":s0-s1,"positive_slab_abs_residual":abs(s0-s1-sig),
            "optically_active_flat_lens_four_area":l0-l1}


def run():
    m,e,x0,d,g,ap,err=inputs()
    first,second=area3([plane_area(s) for s in SCREENS])
    assert first==second and first!=0
    # A separated conditional population in the same physical no-coherence input.
    a,pa,pb=F(1,4),F(2,7),F(1,4)
    pages=[[F(0) for _ in range(3)] for _ in range(2)]
    for l in (0,1):
        for bit_a in (0,1):
            for bit_b in (0,1):
                weight=(a if l==0 else 1-a)*(pa if bit_a else 1-pa)*(pb if bit_b else 1-pb)
                swap=(l,bit_a,bit_b) in [(1,1,0),(0,0,1)]
                y=int((1-l if swap else l)==0)
                after=1-bit_b if swap else bit_b
                for j,n in enumerate([1,after,bit_b]):
                    pages[y][j]+=n*weight
    p=[f/n for n,f,i in pages]
    j=[(f-i)/n for n,f,i in pages]
    final,net=p[1]-p[0],j[1]-j[0]
    assert final==F(559,2911) and net==F(1483,2911)
    rows=[branch(m,e,x0,d,t,g,ap) for t in [F(0),F(1)]]
    for row in rows:
        sig=row["four_area_signal"]
        row.update(final_page_contrast=sig*float(final),net_page_contrast=sig*float(net),
                   unconditioned_net=sig*float(F(13,112)))
    shift_q=err["null_momentum_error"]
    eps_t=err["lambda_error"]
    source_budget=8*math.pi*float(g)*(4*(float(m)+shift_q)*eps_t+2*float(H)*shift_q+.001)
    eps_a=.001
    integral_abs_tent=1.5*float(H)**2
    shear_theta_budget=2*(1+eps_a)*float(ap)*integral_abs_tent*(.5+1)*.0002**2
    area_weight_budget=8*math.pi*float(g)*eps_a*2*float(m*H)
    # Extra differential nuisance bound covers apertures/probes and off-model coupling.
    pair_error=source_budget+shear_theta_budget+area_weight_budget+.0001
    screen_error=.000001
    return {"screens":[float(s) for s in SCREENS],"h":float(H),"aperture_area":float(ap),
            "flat_second_area_differences_example":str(first),"flat_fourth_screen_null":0,
            "p_high_y0_y1":[str(v) for v in p],"net_heat_y0_y1":[str(v) for v in j],
            "p_final_page_difference":str(final),"p_net_page_difference":str(net),
            "te_zero_one":rows,"design_bounds_per_emit_hold":{"source":source_budget,
                "theta_and_shear":shear_theta_budget,"area_weight":area_weight_budget,
                "total_including_extra":pair_error,"per_raw_conditional_screen":screen_error,
                "conservative_two_page_two_route_absolute_error":2*pair_error+32*screen_error},
            "flat_lens_inverse_focal_length":4*math.pi*float(g*m/ap),
            "four_area_delay_ratio":rows[1]["four_area_signal"]/rows[0]["four_area_signal"]}


def tidy(x):
    if isinstance(x,dict):
        return {k:tidy(v) for k,v in x.items()}
    if isinstance(x,list):
        return [tidy(v) for v in x]
    if isinstance(x,float):
        return round(x,10)+0.
    return x


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    data=tidy(run())
    content=json.dumps(data,indent=2,allow_nan=False)+"\n"
    if p.parse_args().check:
        if data!=read("independent_results.json"):
            raise SystemExit("independent computation differs")
    else:
        (HERE/"independent_results.json").write_text(content,encoding="utf-8")
    print("1964 independent",hashlib.sha256(content.encode()).hexdigest()[:12])
