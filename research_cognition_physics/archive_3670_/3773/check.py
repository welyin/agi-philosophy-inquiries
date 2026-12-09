"""Run with --check, optionally --pdf path/to/published.pdf to re-read vector coordinates."""
import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHA256 = "dc2508e87f9e580a2991249ebb4b0485a31d5eaf68ba9cf3684118df25d8ca4f"


def polynomial(values):
    """Power-basis polynomial of a PDF line or cubic Bezier coordinate."""
    if len(values) == 2:
        return (0., 0., values[1]-values[0], values[0])
    a,b,c,d = values
    return (d-3*c+3*b-a, 3*(c-2*b+a), 3*(b-a), a)


def at(co, t):
    a,b,c,d = co
    return ((a*t+b)*t+c)*t+d


def turning_points(co):
    a,b,c,_ = co
    a,b = 3*a,2*b
    if abs(a) < 1e-13:
        return [-c/b] if abs(b)>1e-13 else []
    disc = b*b-4*a*c
    return [(-b+s*math.sqrt(disc))/(2*a) for s in (-1,1)] if disc>=0 else []


def parameter_at_x(x_poly, x):
    lo,hi = 0.,1.
    for _ in range(54):
        mid = (lo+hi)/2
        if at(x_poly,mid)<x:
            lo = mid
        else:
            hi = mid
    return (lo+hi)/2


def summarize_curve(curve, display, fixed_x):
    candidates = []
    probe_y = [None]*len(fixed_x)
    lo, hi = display
    for item in curve['items']:
        assert item[0] in ('l','c')
        xp = polynomial([p.x for p in item[1:]])
        yp = polynomial([p.y for p in item[1:]])
        start,end = at(xp,0.),at(xp,1.)
        assert start<end and not any(1e-6<t<1-1e-6 for t in turning_points(xp))
        if end<lo or start>hi:
            continue
        ts = [0.,1.,*turning_points(yp)]
        ts += [parameter_at_x(xp,x) for x in display if start<=x<=end]
        for t in ts:
            if 0<=t<=1 and lo-1e-8<=at(xp,t)<=hi+1e-8:
                candidates.append((at(xp,t),at(yp,t)))
        for j,x in enumerate(fixed_x):
            if start<=x<=end:
                probe_y[j] = at(yp,parameter_at_x(xp,x))
    assert candidates and all(y is not None for y in probe_y)
    # PDF coordinates start at top left. Smaller vertical coordinate = higher current.
    return min(candidates,key=lambda p:p[1]), max(candidates,key=lambda p:p[1]), probe_y


def read_vectors(path):
    import pymupdf
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SHA256
    with pymupdf.open(path) as doc:
        paths = doc[4].get_drawings()
        display = (98.641998,233.813995)
        fixed_x = []
        result = {}
        for name, pathstart in [('experiment', 94.586), ('model', 83.121)]:
            curves = [c for c in paths if abs(c['rect'].x0-pathstart)<.001]
            assert len(curves) == 5
            # Publisher orders the traces blue, teal, green, olive, red.
            curves.sort(key=lambda c:(c['color'][0], -c['color'][2]))
            data = []
            for curve in curves:
                high, low, probe_y = summarize_curve(curve,display,fixed_x)
                if not fixed_x:
                    fixed_x = [high[0],low[0]]
                    probe_y = [high[1],low[1]]
                data.append([round(v,6) for v in (*high,*low,*probe_y)])
            result[name] = data
        return result


def compute(d):
    exp_v, model_v = d['drive_exp_mV'], d['drive_theory_mV']
    dx = d['y_tick_distance_pts_exp_15pA']/15
    dt = d['y_tick_distance_pts_model_20pA']/20
    e, m = (d['published_vector_summary'][s] for s in ('experiment','model'))
    amp = [(r[3]-r[1])/dx for r in e]
    theory = [(r[3]-r[1])/dt for r in m]
    fixed = [(r[5]-r[4])/dx for r in e]
    fixed_model = [(r[5]-r[4])/dt for r in m]
    pred = [amp[0]*(v/exp_v[0])**d['sgs_exponent'] for v in exp_v]
    power = [amp[0]*(v/exp_v[0])**(2/3) for v in exp_v]
    delta = [1000*d['sgs_diff_coeff_K_per_Vpower']*(v/1000)**d['sgs_exponent'] for v in exp_v]
    slopes = [math.log(amp[i]/amp[0])/math.log(exp_v[i]/exp_v[0]) for i in range(1,5)]
    gain = [a/q for a,q in zip(amp,pred)]
    # With x in linewidth units, D(E,x) has positive sign at x>0.
    # An off-gate reference using a DIFFERENT even left window can create
    # three sign reversals despite a single Lorentzian on the right.
    def delta_right(E,x):
        return 1/(1+(E-x)**2)-1/(1+(E+x)**2)
    def difference(x):
        return delta_right(1,x)-delta_right(3,x)
    left,right=1,4
    for _ in range(80):
        mid=(left+right)/2
        if difference(mid)>0: left=mid
        else: right=mid
    sc = {'root_at_positive_detuning_over_width':(left+right)/2,
          'raw_sign_each_window_at_x_1_and_3':[delta_right(E,x) for E in (1,3) for x in (1,3)],
          'difference_at_x_1_and_3':[difference(1),difference(3)]}
    return {'drive_exp_mV':exp_v,'drive_theory_mV':model_v,'experimental_span_pA':amp,
            'author_coherent_model_span_pA':theory, 'matched_voltage_model_over_experiment':{
                str(v):theory[model_v.index(v)]/amp[i] for i,v in enumerate(exp_v) if v in model_v},
            'fixed_gate_two_point_span_pA':fixed,'model_fixed_gate_two_point_span_pA':fixed_model,
            'temperature_prediction_mK':delta,
            'thermometer_scaling_predicted_span_pA':pred,'power_one_third_predicted_span_pA':power,
            'apparent_gain_relative_to_5mV':gain,'endpoint_slope_vs_voltage':slopes,
            'span_ratio_29_over_5':amp[-1]/amp[0],'fixed_gate_ratio_29_over_5':fixed[-1]/fixed[0],
            'min_uniform_relative_shift_of_two_spans_for_fixed_thermal_ratio':
            abs(gain[-1]-1)/(gain[-1]+1),'background_counterexample':sc}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b): compare(x,y)
    elif isinstance(a,(float,int)): assert math.isclose(a,b,rel_tol=1e-8,abs_tol=1.5e-6),(a,b)
    else: assert a==b


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--pdf',type=Path)
    args=parser.parse_args()
    inputs=json.loads((HERE/'inputs.json').read_text(encoding='utf-8'))
    if args.pdf: compare(read_vectors(args.pdf),inputs['published_vector_summary'])
    results=compute(inputs)
    if args.check:
        compare(results,json.loads((HERE/'results.json').read_text(encoding='utf-8')))
        print('3773 main check passed')
    else:
        print(json.dumps(results,ensure_ascii=False,indent=2))
