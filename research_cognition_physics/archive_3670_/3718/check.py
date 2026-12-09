"""Held-out positions and accelerations of a synthetic-gauge-field domain wall."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np

HERE=Path(__file__).resolve().parent
spec=json.loads((HERE/'inputs.json').read_text(encoding='utf8'))


def summary(obs, width, pred, pred_width, extrap=False):
    good=np.isfinite(obs)
    err=(obs-pred)[good]
    width=np.hypot(width[good],pred_width[good])
    return dict(time_ms=times[good].tolist(),predicted_um=pred[good].tolist(),
                observed_minus_predicted_um=err.tolist(),quadrature_width_um=width.tolist(),
                rmse_um=float(np.sqrt(np.mean(err**2))),max_abs_um=float(np.max(np.abs(err))),
                inside_two_marginal_widths=int(np.count_nonzero(abs(err)<=2*width)),
                count=len(err),stresses_finite_cloud=extrap)


def calculate():
    cfg=spec['controls']
    table=np.array(spec['rows']['Fig4c'],float)
    t=table[:,0]/1000
    ramp=cfg['ramp_ms']/1000
    active=np.minimum(t,ramp)
    disp=.5*active**2+active*(t-active)
    # c is dimensionless ramp difference, normalized to the maximum positive drive.
    mapping={'magenta':1,'red':3,'blue':5,'black':7}
    scale={k:(v-cfg['initial_a0'])/(cfg['final_a0']['blue']-cfg['initial_a0'])
           for k,v in cfg['final_a0'].items()}
    static=table[:,1]
    blue=table[:,5]
    out={}
    # t=0 is a common defined origin, never score it as an independent holdout.
    for label in cfg['holdout']:
        j=mapping[label]
        c=scale[label]
        pred=((1-c)*static+c*blue)[1:]
        sigma=np.hypot((1-c)*table[1:,2],c*table[1:,6])
        out[label]=summary(table[1:,j],table[1:,j+1],pred,sigma,label=='black')
        # A constant shift and velocity of any trajectory cancel in this contrast.
        obs = table[1:,j]
        good = np.isfinite(obs)
        tt = t[1:][good]
        residual = (obs-pred)[good]
        envelope = (table[1:,j+1]+abs(1-c)*table[1:,2]+abs(c)*table[1:,6])[good]
        triples = []
        for start in range(len(tt)-2):
            for end in range(start+2,len(tt)):
                for mid in range(start+1,end):
                    f = (tt[mid]-tt[start])/(tt[end]-tt[start])
                    curve = residual[mid]-(1-f)*residual[start]-f*residual[end]
                    bound = envelope[mid]+(1-f)*envelope[start]+f*envelope[end]
                    triples.append((abs(curve)/bound, start,mid,end,curve,bound))
        factor,i,jj,k,curve,bound = max(triples)
        out[label]['three_time_lower_bound'] = {
            'times_ms':(tt[[i,jj,k]]*1000).tolist(),'curvature_um':curve,
            'one_width_box_um':bound,'required_width_factor':factor}
    # Compare to one common initial velocity, constant acceleration during ramp,
    # finite drift thereafter. Fit only zero and strongest ramp. Units um, seconds.
    xs=[]; ys=[]; ws=[]
    for label in cfg['training']:
        j=mapping[label]
        c=scale[label]
        xs.extend(np.column_stack((t,disp,c*disp))[1:])
        ys.extend(table[1:,j])
        ws.extend(table[1:,j+1])
    design=np.array(xs)
    ys=np.array(ys)
    ws=np.array(ws)
    fit=np.linalg.lstsq(design/ws[:,None],ys/ws,rcond=None)[0]
    cov=np.linalg.inv((design/ws[:,None]).T @ (design/ws[:,None]))
    for label in cfg['holdout']:
        c=scale[label]
        j=mapping[label]
        xx=np.column_stack((t,disp,c*disp))[1:]
        sigma=np.sqrt(np.einsum('ij,jk,ik->i',xx,cov,xx))
        out[label+'_pulse']=summary(table[1:,j],table[1:,j+1],xx@fit,sigma,label=='black')
    a=np.array(spec['rows']['Fig4d'])
    c=(a[1,0]-a[0,0])/(a[-1,0]-a[0,0])
    pred=(1-c)*a[0,1]+c*a[-1,1]
    width=float(np.sqrt(a[1,2]**2+((1-c)*a[0,2])**2+(c*a[-1,2])**2))
    out['tabulated_acceleration']={'middle_pred_mm_s2':pred,'middle_measured_mm_s2':a[1,1],
          'residual_mm_s2':a[1,1]-pred,'combined_marginal_width_if_independent':width}
    out['pulse_fit']={'initial_velocity_um_s':fit[0],'common_accel_mm_s2':fit[1]/1000,
          'delta_accel_strong_mm_s2':fit[2]/1000,'training_chisq_if_independent':float(np.sum(((ys-design@fit)/ws)**2)),
          'n_train':len(ys),'n_fit':len(fit)}
    return out


def verify_workbook(path):
    import openpyxl
    assert hashlib.sha256(path.read_bytes()).hexdigest()==spec['workbook']['sha256']
    wb=openpyxl.load_workbook(path,read_only=True,data_only=True)
    for name,values in spec['rows'].items():
        actual=[list(r) for r in wb[name].iter_rows(min_row=2,values_only=True)]
        assert actual==values
    print('Published workbook rows, blanks and SHA-256 verified')


times=np.array(spec['rows']['Fig4c'],float)[1:,0]
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--workbook',type=Path)
    args=parser.parse_args()
    if args.workbook: verify_workbook(args.workbook)
    out=calculate()
    path=HERE/'results.json'
    if args.check:
        orig=json.loads(path.read_text(encoding='utf8'))
        def compare(a,b):
            if isinstance(a,dict):
                assert a.keys()==b.keys()
                for k in a: compare(a[k],b[k])
            else: np.testing.assert_allclose(a,b,rtol=2e-10,atol=1e-9)
        compare(orig,out)
        print('3718 trajectory and acceleration holdouts checked')
    else:
        path.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
