"""Independent positive walk bounds and one normalized continuum mode on the old torus."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE / name).read_text(encoding="utf-8-sig"))


def path_weight(step, mass_spacing):
    # Walks of fixed odd length with net displacement of one unit on the infinite cubic lattice.
    h = (step-1)//2
    count = 0
    for nx in range(h+1):
        for ny in range(h+1-nx):
            nz = h-nx-ny
            denom = math.prod(math.factorial(j) for j in [nx+1,nx,ny,ny,nz,nz])
            count += math.factorial(step)//denom
    b = 6+mass_spacing**2
    return count * math.comb(2*step,step) / (4**step*b**step*2*math.sqrt(b))


def calc():
    grid=read("../../archive_2854_2877/2865/inputs.json")
    sides=read("../../archive_2854_2877/2857/inputs.json")["rectangles_in_inverse_higgs_mass"]["narrow"]
    region=read("../../archive_2854_2877/2866/results.json")["histories"]["narrow"]
    bank=read("../../archive_2854_2877/2866/inputs.json")["initial_bank_per_site_over_m"]*region["site_count"]
    area=math.prod(sides)
    volume=area*grid["normal_length_in_inverse_mass"]
    bounds={}
    for inverse in [4,8,16,32,64,128]:
        a=1/inverse
        cmin=sum(path_weight(j,a) for j in [1,3,5])
        bounds[str(inverse)]={"c_over_a_lower":cmin,"all_links_min_over_mass":3*volume*cmin/a**4,
                              "two_seams_min_over_mass":2*area*cmin/a**3}
    assert bounds["16"]["all_links_min_over_mass"]>bank
    assert bounds["128"]["two_seams_min_over_mass"]>bank
    assert bounds["4"]["all_links_min_over_mass"]<region["all_bonds_cost_over_m"]
    assert bounds["4"]["two_seams_min_over_mass"]<region["seam_two_copy_cost_over_m"]
    length=max(sides)
    width=8
    cutoff=1024
    weight_norm=length*151/(315*width)
    z={i:[] for i in [-1,1,2]}
    for n in range(cutoff+1):
        k=2*math.pi*n/length
        x=k*width/2
        p=(math.sin(x)/x if n else 1)**8/weight_norm*(2 if n else 1)
        for exponent, terms in z.items():
            terms.append(p*math.hypot(1,k)**exponent)
    m={i:math.fsum(terms) for i,terms in z.items()}
    tail=2*(length/(math.pi*width))**8 /weight_norm
    cap=tail*(1/(7*cutoff**7)+(2*math.pi/length)**2/(5*cutoff**5))
    work=(m[2]*m[-1]-m[1])/2
    err=(1+m[2]+m[-1]+cap)*cap/2+1e-13
    assert work-err>0
    lengths = [*sides, grid["normal_length_in_inverse_mass"]]
    cutoff_k = 22
    half_cell = math.sqrt(sum((math.pi/L)**2 for L in lengths))
    ks = [2*math.pi*np.arange(-int(cutoff_k*L/(2*math.pi)), int(cutoff_k*L/(2*math.pi))+1)/L for L in lengths]
    ky, kz = np.meshgrid(ks[1], ks[2], indexing="ij")
    coupling_k = 2*math.pi/lengths[2]
    batch = []
    for kx in ks[0]:
        norm2 = kx**2 + ky**2 + kz**2
        selected = norm2 <= cutoff_k**2
        wk = np.sqrt(1+norm2)
        for sign in [-1, 1]:
            wl = np.sqrt(1+kx**2+ky**2+(kz-sign*coupling_k)**2)
            pair = wk+wl
            gap = (coupling_k**2-2*sign*coupling_k*kz)/pair
            density = pair*gap**2/(16*wk*wl)*np.sinc(pair/(2*math.pi))**4
            batch.append(float(density[selected].sum()))
    partial = math.fsum(batch)
    ratio = coupling_k/cutoff_k
    tail = (2*coupling_k**2/((1-ratio)*(2-ratio)**3) *
            (1+half_cell/cutoff_k)**5 * volume/(2*math.pi)**3 *
            2*math.pi/(cutoff_k-half_cell)**2)
    return {"unchanged_total_bank_over_m":bank,"walk_bounds":bounds,
            "single_smeared_mode_read_work_interval_over_m":[work-err,work+err],
            "local_current_second_order_interval_over_m":[partial-1e-11,partial+tail+1e-11]}


def verify(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:verify(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for v,w in zip(a,b):verify(v,w)
    else:assert math.isclose(a,b,rel_tol=2e-12,abs_tol=1e-14)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    result=calc()
    if args.check: verify(result,read('independent_results.json'))
    else: (HERE/'independent_results.json').write_text(json.dumps(result,indent=2)+'\n','utf8')
    print('2881 independent walk and smooth-mode energy checks passed')

