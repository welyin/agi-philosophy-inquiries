"""--check uses frozen numeric inputs, --pdf also re-extracts publisher vector coordinates."""
import argparse
from bisect import bisect_left
import hashlib
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent


def read_published(path, expected_hash):
    import pdfplumber
    assert hashlib.sha256(path.read_bytes()).hexdigest()==expected_hash
    with pdfplumber.open(path) as doc:
        page=doc.pages[3]
        arrow=next(l for l in page.lines if l['stroking_color']==(0.,1.,1.,0.))
        data=next(c for c in page.curves if 397<=len(c['pts'])<=399 and 159<c['x0']<160)['pts']
        def top(fragment):
            return min(fragment,key=lambda pt:pt[1])[0]
        peaks=[top([pt for pt in data if predicate(pt[0])]) for predicate in
               (lambda x:177.606<x<213.473,lambda x:213.473<x<249.319)]
        groups=[]
        for color in [(0.,0.,0.,1.),(0.,.99,.95,0.)]:
            pts=set()
            for c in page.curves:
                if c['stroking_color']==color and 500-1<c['top']<555 and 242<c['x0']<267 and 1.6<c['width']<2.6:
                    pts.add((round((c['x0']+c['x1'])/2,5),round((c['top']+c['bottom'])/2,5)))
            groups.append(sorted(pts))
        return {'gate_arrow_x':max(x for x,y in arrow['pts']),'peak_x':peaks,
                'branch_black_xy':groups[0],'branch_red_xy':groups[1]}


def interpolate(pts,x):
    i=bisect_left([pt[0] for pt in pts],x)
    x0,y0=pts[i-1];x1,y1=pts[i]
    return y0+(x-x0)*(y1-y0)/(x1-x0)


def quantities(d):
    k,e=d['k_B'],d['e'];temp=d['temperature_K'];g_e=d['Gammapeak_per_s'];g_fit=d['Gammafit_per_s']
    C=d['capacitance_aF']*1e-18;a=d['jointfit_coupling'];f=d['reference_frequency_MHz']*1e6
    V=d['reference_gateMagnitude_V'];G=g_e*e**2/(8*k*temp)
    def prediction(s,rate):
        delta_f=-f*s*V**2*G/(rate*C**2)
        loss=2*math.pi*f*s*V**2*(2/(rate*C))**2*G
        assert math.isclose(loss,-8*math.pi*delta_f/rate)
        return {'conductance_softening_Hz':delta_f,'electron_invQ':loss,
                'total_Q_with_He_only':1/(loss+1/d['Qhelium']),
                'electronic_damping_sinverse':2*math.pi*f*loss}
    data=d['fig4_vector'];xy=d['axis_ticks_pdfpt']
    def rescale(x,axis):
        x0,x1,v0,v1=xy[axis]
        return v0+(v1-v0)*(x-x0)/(x1-x0)
    def panelC(gate):
        p0,p1,v0,v1=xy['C_gate_mV'];x=p0+(p1-p0)*(gate-v0)/(v1-v0)
        return [rescale(interpolate(data['branch_'+col+'_xy'],x),'C_freq_MHz') for col in ['black','red']]
    gate=rescale(data['gate_arrow_x'],'Ainset_gate_mV');tr=[rescale(x,'A_freq_MHz') for x in data['peak_x']]
    branches=panelC(gate);u=d['gate_sensitivity_mV']
    g_range=[gate-u,gate+u]
    # Piecewise linear differences attain their extrema at segment ends or knots.
    gate_knots=[rescale(p[0],'C_gate_mV') for col in ['black','red'] for p in data['branch_'+col+'_xy']]
    grid=g_range+[g for g in gate_knots if min(g_range)<g<max(g_range)]
    separations=[b-a for a,b in (panelC(g) for g in grid)]
    rate_ratio=g_e/g_fit
    return {'electronic_rate_over_joint_fit':rate_ratio,'implied_peak_conductance_uS':G*1e6,
        'effective_per_interface_times_ps':[1e12/g_e,1e12/g_fit],
        'equivalent_peak_thermometer_K_if_no_other_change':temp/rate_ratio,
        'loss_ratio_fixed_geometry':rate_ratio**-2,'loss_ratio_after_matching_softening':rate_ratio**-1,
        'q_geometry_required_factor_to_match_softening_or_loss':[rate_ratio,rate_ratio**2],
        'reference_jointfit_prediction':prediction(a,g_fit),'reference_electrical_rate_unchanged_geometry':prediction(a,g_e),
        'reference_electrical_rate_after_matching_softening':prediction(rate_ratio*a,g_e),
        'geometry_envelope_peak_total_Q_at_electrical_rate':[prediction(s,g_e)['total_Q_with_He_only'] for s in d['geometry_box']],
        'asymmetry_factor_to_meet_fit_needed':rate_ratio,
        'fig4a_gate_mV':gate,'fig4c_predicted_branch_MHz':branches,'fig4a_observed_peaks_MHz':tr,
        'fig4c_predicted_gap_MHz':branches[1]-branches[0],'fig4a_observed_gap_MHz':tr[1]-tr[0],
        'fig4_gap_residual_kHz':1000*((tr[1]-tr[0])-(branches[1]-branches[0])),
        'fig4c_gap_MHz_with_gate_sensitivity':[min(separations),max(separations)]}


def same(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for k in x:same(x[k],y[k])
    elif isinstance(x,(list,tuple)):
        assert len(x)==len(y)
        for a,b in zip(x,y):same(a,b)
    else: assert math.isclose(x,y,rel_tol=1e-9,abs_tol=1e-6),(x,y)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--check',action='store_true');cli.add_argument('--pdf',type=Path)
    args=cli.parse_args()
    data=json.loads((HERE/'inputs.json').read_text(encoding='utf8'))
    if args.pdf:same(data['fig4_vector'],read_published(args.pdf,data['pdf_sha256']))
    result=quantities(data)
    if args.check:
        same(result,json.loads((HERE/'results.json').read_text(encoding='utf8')))
        print('3777 main check passed')
    else: print(json.dumps(result,indent=2))