"""Low-field Wigner sums, Gaussian transit and spontaneous-emission recoil budget."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
C=299792458.; H=6.62607015e-34; HB=H/(2*math.pi); EPS=8.8541878188e-12
EA=1.602176634e-19*5.29177210544e-11; ALPHA=1.64877727436e-41
EH_H_MHZ=6579683920.5; D1=4.2339; TAIL=10.695; L2=790.032326
CENTER=(377107463.38,384230484.4685); A=(407.25,84.7185); B=(0.,12.4965)
WIDTH_MHZ=(5.746,6.065); MASS=86.90918053*1.66053906892e-27


def fac(x): return math.factorial(round(x))


def triangle(a,b,c):
    if a+b<c or b+c<a or c+a<b: return 0.
    return math.sqrt(fac(a+b-c)*fac(a-b+c)*fac(-a+b+c)/fac(a+b+c+1))


def three(a,b,c,x,y,z):
    if x+y+z or abs(x)>a or abs(y)>b or abs(z)>c: return 0.
    pref=(-1)**round(a-b-z)*triangle(a,b,c)
    for j,m in ((a,x),(b,y),(c,z)):
        pref*=math.sqrt(fac(j+m)*fac(j-m))
    lo=round(max(0,b-c-x,a+y-c)); hi=round(min(a+b-c,a-x,b+y))
    return pref*sum((-1)**n/(fac(n)*fac(a+b-c-n)*fac(a-x-n)*fac(b+y-n)
                      *fac(c-b+x+n)*fac(c-a-y+n)) for n in range(lo,hi+1))


def six(a,b,c,d,e,f):
    tt=[(a,b,c),(a,e,f),(d,b,f),(d,e,c)]
    pref=math.prod(triangle(*v) for v in tt)
    ends=[sum(v) for v in tt]; upper=[a+b+d+e,a+c+d+f,b+c+e+f]
    return pref*sum((-1)**z*fac(z+1)/(math.prod(fac(z-n) for n in ends)*math.prod(fac(n-z) for n in upper))
                    for z in range(round(max(ends)),round(min(upper))+1))


def hfs(f,j,a,b):
    i=1.5; k=f*(f+1)-j*(j+1)-i*(i+1)
    return a*k/2 + (b*(.75*k*(k+1)-i*(i+1)*j*(j+1))/(2*i*(2*i-1)*j*(2*j-1)) if b else 0.)


def lines(fg):
    states=[(m,0,1/(2*fg+1)) for m in range(-fg,fg+1)] if fg==2 else [(0,-1,.5),(0,1,.5)]
    out=[]
    for branch,j in enumerate((.5,1.5)):
        for fe in range(round(1.5-j),round(1.5+j)+1):
            w=(2*fe+1)*(2*fg+1)*six(j,fe,1.5,fg,.5,1)**2*sum(p*three(fe,1,fg,-m-q,q,m)**2 for m,q,p in states)
            if w>1e-13:
                nu=CENTER[branch]+hfs(fe,j,A[branch],B[branch])-hfs(fg,.5,3417.341305452145,0)
                out.append((branch,fe,w,nu))
        assert abs(sum(w for jx,_,w,_ in out if jx==branch)-1/6)<1e-12
    return out


def alpha(ls,lam,ratio):
    nu=C*1e3/lam
    return TAIL + EH_H_MHZ*D1**2*sum(w*(ratio if j else 1)*(1/(e-nu)+1/(e+nu)) for j,_,w,e in ls)


def calculations():
    l1,l2=lines(1),lines(2)
    base=alpha(l2,L2,0.)
    ratio=-base/(alpha(l2,L2,1.)-base)
    lo,hi=789.9,790.15
    for _ in range(75):
        mid=(lo+hi)/2
        if alpha(l1,mid,ratio)>0:lo=mid
        else:hi=mid
    lam=(lo+hi)/2; wavelength=lam*1e-9; recoil=H/wavelength
    gradient=2e12; pulse=3e-6; speed=150.; waist=40e-6; sx=2e-6; sx_vel=.00030
    sx0=-waist/2; intensity_here=gradient*waist/2; peak=intensity_here*math.exp(.5)
    zr=math.pi*waist**2/wavelength
    nodes,weights=np.polynomial.legendre.leggauss(64)
    z=nodes*speed*pulse/2; spread=1+(z/zr)**2+4*(sx/waist)**2
    local_i=peak/spread*np.exp(-2*(sx0/waist)**2/spread)
    local_grad=-4*sx0*local_i/(waist**2*spread)
    imean=float(weights@local_i/2); gmean=float(weights@local_grad/2)
    rows=[]
    for v in (-speed,speed):
        beta=v/C; rest_lam=lam*math.sqrt((1+beta)/(1-beta)); nu=C*1e3/rest_lam
        pol=alpha(l1,rest_lam,ratio)
        impulse=ALPHA*pol*gmean*pulse/(2*EPS*C)
        rates=np.zeros(2)
        for j,_,w,e in l1:
            d2=(D1*EA)**2*w*(ratio if j else 1.)
            angular_detuning=2*math.pi*(nu-e)*1e6
            gamma=2*math.pi*WIDTH_MHZ[j]*1e6
            # RWA weak-drive excited population times integrated spontaneous rate.
            rates[j]+=gamma*imean*d2/(2*EPS*C*HB**2*angular_detuning**2)
        nsc=float(sum(rates))*pulse
        rows.append({'vz_m_s':v,'alpha_au':pol,'delta_px_over_hbar_k':impulse/recoil,
                     'delta_px_kg_m_s':impulse,'scattering_rates_by_D_line_s_inv':rates.tolist(),
                     'mean_scattered_photons':nsc,'P_at_least_one':-math.expm1(-nsc),
                     'emission_rms_transverse_recoil_range':[math.sqrt(nsc/5),math.sqrt(2*nsc/5)]})
    contrast=rows[0]['delta_px_over_hbar_k']-rows[1]['delta_px_over_hbar_k']
    nsum=sum(row['mean_scattered_photons'] for row in rows)
    counts={}
    for label, sigmap in [('scattering_alone',0.),('prepared_transverse_width',MASS*sx_vel/recoil)]:
        counts[label]=[(2*sigmap**2+a*nsum)/contrast**2 for a in (.2,.4)]
    return {'reduced_ratio_from_corrected_F2':ratio,'F1_predicted_nm':lam,
            'unfitted_F1_experiment_nm':790.01858,'measured_minus_predicted_pm':(790.01858-lam)*1e3,
            'Schmidt_table_I_ratio_branch_published_nm':790.01850,
            'published_table_residual_pm_before_2017_erratum':(790.01858-790.01850)*1e3,
            'wigner_line_strengths_times_reduced_element_squared':{'F1':l1,'F2':l2},
            'one_sided_Doppler_shift_pm':lam*speed/C*1e3,
            'beam':{'waist_um':40.,'initial_transverse_position_rms_each_um':2.,'initial_vx_rms_m_s':sx_vel,
                    'peak_W_m2':peak,'power_W':math.pi*waist**2*peak/2,'rayleigh_range_mm':zr*1e3,
                    'total_axial_travel_um':speed*pulse*1e6,'mean_intensity_W_m2':imean,
                    'mean_gradient_over_nominal':gmean/gradient},
            'velocity_branches':rows,'paired_impulse_difference_in_recoils':contrast,
            'single_atom_initial_transverse_rms_in_recoils':MASS*sx_vel/recoil,
            'Heisenberg_minimum_vx_rms_for_chosen_width_m_s':HB/(2*MASS*sx),
            'N_per_branch_for_one_standard_error_equal_to_difference':counts,
            'stationary_offset_pm_needed_for_sign_test_less_than':lam*speed/C*1e3}


def encode(v):
    if isinstance(v,dict):return {k:encode(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [encode(x) for x in v]
    if isinstance(v,(float,np.floating)):return float(f'{v:.12g}')
    return v


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--check',action='store_true');args=parser.parse_args()
    result=encode(calculations());path=HERE/'independent_results.json'
    if args.check:
        if json.loads(path.read_text(encoding='utf-8'))!=result:raise SystemExit('3341 independent reconstruction differs')
        print('3341 Wigner line weights, beam gradient and recoil budget verified')
    else:
        path.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
