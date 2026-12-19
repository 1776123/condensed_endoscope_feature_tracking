"""Compare SSD, LK and SIFT on real ESS-IO pairs and optional known synthetic translations.
Run: py -m scripts.compare_all_methods --show
All real-pair pose scores are provisional unless calibration is independently verified.
"""
import argparse
import csv
import time
from datetime import datetime
from pathlib import Path
import numpy as np
import cv2
import matplotlib.pyplot as plt
from src.dataset import get_image_paths, load_image, get_timestamp
from src.field_of_view_mask import create_fov_mask
from src.features import compute_gradients, compute_structure_tensor, shi_tomasi_response, select_features
from src.tracking import normalize_structure_tensor, track_features

from config import FOV_CENTER, FOV_RADIUS, FOV_MARGIN, ENDOSCOPE_POSE_DIR, ANATOMY_POSE_DIR, DATA_ROOT, PROJECT_ROOT


def read_calibrations(path):
    records = {}
    with open(path) as f:
        for line in f:
            if not line.strip() or line.lstrip().startswith('#'):
                continue
            fields = line.split()
            if len(fields) != 10:
                continue
            try:
                vals = list(map(float, fields[1:]))
            except ValueError:
                continue
            records[fields[0]] = vals
    return records


def calibration(records, path):
    if path.name not in records:
        raise ValueError(f'No frame-specific calibration for {path.name}')
    fx, fy, cx, cy, k1, k2, angle, _, _ = records[path.name]
    if not np.isfinite([fx,fy,cx,cy,k1,k2,angle]).all() or min(fx,fy)<=0 or min(cx,cy)<0:
        raise ValueError(f'Invalid calibration: {path.name}')
    return np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]]), np.array([k1,k2,0.,0.,0.]), angle


def ideal_pixels(p, cal, d_theta):
    K, dist, angle = cal
    # Existing repository convention: undo beta = -angle + d_theta.
    theta = np.deg2rad(angle-d_theta)
    R = np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
    center = K[:2,2]
    q = (np.asarray(p,dtype=float)-center) @ R.T + center
    return cv2.undistortPoints(q.reshape(-1,1,2),K,dist,P=K).reshape(-1,2)


def skew(t):
    x,y,z=t
    return np.array([[0,-z,y],[z,0,-x],[-y,x,0.]])


def sampson(p,q,F):
    p=np.column_stack((p,np.ones(len(p))))
    q=np.column_stack((q,np.ones(len(q))))
    l2=p @ F.T
    l1=q @ F
    num=np.sum(q*l2,axis=1)
    den=np.sum(l2[:,:2]**2,axis=1)+np.sum(l1[:,:2]**2,axis=1)
    out=np.full(len(p),np.nan)
    ok=den>1e-24
    out[ok]=np.abs(num[ok])/np.sqrt(den[ok])
    return out


def tensor(image):
    return compute_structure_tensor(*compute_gradients(image),sigma=2.0)


def inside(p,mask):
    ok=np.isfinite(p).all(axis=1)
    ids=np.flatnonzero(ok)
    xy=np.round(p[ids]).astype(int)
    h,w=mask.shape
    good=(xy[:,0]>=0)&(xy[:,0]<w)&(xy[:,1]>=0)&(xy[:,1]<h)
    ok[:]=False
    ok[ids[good]]=mask[xy[good,1],xy[good,0]]
    return ok


def track_pair(a,b,p,mask,method,radius,fb_threshold):
    if not len(p): return p.copy(),np.zeros(0,bool),np.zeros(0),0,0.0
    if method=='SSD':
        def track(x,y,z):
            q,_,valid=track_features(x,y,z,patch_radius=10,search_radius=radius,mask=mask)
            return q,valid
    else:
        def track(x,y,z):
            q,s,_=cv2.calcOpticalFlowPyrLK(x,y,z.astype(np.float32).reshape(-1,1,2),None,winSize=(31,31),maxLevel=3,criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,30,0.01))
            if q is None or s is None:
                return np.full(z.shape,np.nan),np.zeros(len(z),bool)
            return q.reshape(-1,2),s.ravel().astype(bool)
    start=time.perf_counter()
    q,valid=track(a,b,p)
    valid &= inside(q,mask)
    ids=np.flatnonzero(valid)
    fb=np.full(len(p),np.nan)
    accepted=np.zeros(len(p),bool)
    if len(ids):
        back,good=track(b,a,q[ids])
        fb[ids]=np.linalg.norm(back-p[ids],axis=1)
        accepted[ids]=good & np.isfinite(fb[ids]) & (fb[ids]<fb_threshold)
    return q,accepted,fb,len(ids),1000*(time.perf_counter()-start)


def write_csv(path,rows):
    if not rows:
        path.write_text('')
        return
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def stats(e):
    e=np.asarray(e); e=e[np.isfinite(e)]
    if not len(e): return dict(evaluated=0,median_px=np.nan,rmse_px=np.nan,p95_px=np.nan,within_threshold_pct=np.nan)
    return dict(evaluated=len(e),median_px=np.median(e),rmse_px=np.sqrt(np.mean(e**2)),p95_px=np.percentile(e,95),within_threshold_pct=np.nan)


def sift_pair(g1,g2,mask,ratio):
    sift=cv2.SIFT_create(nfeatures=0,nOctaveLayers=3,contrastThreshold=.02,edgeThreshold=10,sigma=1.6)
    m=np.where(mask,255,0).astype(np.uint8)
    k1,d1=sift.detectAndCompute(g1,m); k2,d2=sift.detectAndCompute(g2,m)
    p=np.array([k.pt for k in k1],np.float32).reshape(-1,2)
    q=np.full(p.shape,np.nan,np.float32); keep=np.zeros(len(p),bool); fb=np.full(len(p),np.nan)
    if d1 is None or d2 is None or min(len(d1),len(d2))<2: return p,q,keep,fb,0
    matcher=cv2.BFMatcher(cv2.NORM_L2)
    def ratio_matches(a,b):
        return {m.queryIdx:m.trainIdx for pair in matcher.knnMatch(a,b,k=2) if len(pair)==2 for m,n in [pair] if m.distance<ratio*n.distance}
    f=ratio_matches(d1,d2); b=ratio_matches(d2,d1)
    for i,j in f.items():
        q[i]=k2[j].pt
        if b.get(j)==i: keep[i]=True; fb[i]=0.0
    # Reciprocal SIFT identity makes cycle error zero by construction; do not compare it to LK/SSD FB residuals.
    return p,q,keep,np.full(len(p),np.nan),len(f)


def coverage(p,mask,n=8):
    # Fraction of valid FOV grid cells containing >=1 accepted source feature.
    h,w=mask.shape
    ys,xs=np.where(mask)
    if not len(xs): return np.nan
    x0,x1=xs.min(),xs.max()+1; y0,y1=ys.min(),ys.max()+1
    xe=np.linspace(x0,x1,n+1).astype(int); ye=np.linspace(y0,y1,n+1).astype(int)
    eligible=occupied=0
    for i in range(n):
        for j in range(n):
            if not mask[ye[i]:ye[i+1],xe[j]:xe[j+1]].any(): continue
            eligible+=1
            occupied+=bool(np.any((p[:,0]>=xe[j])&(p[:,0]<xe[j+1])&(p[:,1]>=ye[i])&(p[:,1]<ye[i+1])))
    return 100*occupied/eligible if eligible else np.nan


def model_consistency(p,q,threshold):
    # Self-fitted model is descriptive only. Distortion, degeneracy and outliers may invalidate it.
    if len(p)<8: return np.nan
    try:
        cv2.setRNGSeed(42)
        F, inliers=cv2.findFundamentalMat(p,q,cv2.FM_RANSAC,threshold,.99,5000)
        if F is None or F.shape!=(3,3) or inliers is None: return np.nan
        return 100*np.mean(inliers.ravel()!=0)
    except cv2.error: return np.nan


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--sequence',default='Left1End'); ap.add_argument('--start',type=int,default=34270)
    ap.add_argument('--pairs',type=int,default=10); ap.add_argument('--stride',type=int,default=10)
    ap.add_argument('--gaps',type=int,nargs='+',default=[1,5,10,20]); ap.add_argument('--radius',type=int,default=45)
    ap.add_argument('--ratio',type=float,default=.60); ap.add_argument('--fb',type=float,default=1.5)
    ap.add_argument('--inlier-px',type=float,default=2.0); ap.add_argument('--min-baseline-mm',type=float,default=1.0)
    ap.add_argument('--calibration',type=Path,default=DATA_ROOT/'calibration_test'/'endo_cal.txt')
    ap.add_argument('--marker-from-camera',type=Path); ap.add_argument('--d-theta',type=float,default=-1.09)
    ap.add_argument('--synthetic',action='store_true',help='Also test known horizontal translations of 5, 15, 30, 40 pixels instead of real pairs')
    ap.add_argument('--show',action='store_true'); args=ap.parse_args()
    if args.start<0 or min(args.pairs,args.stride,args.radius,*args.gaps)<=0 or not 0<args.ratio<1 or min(args.fb,args.inlier_px,args.min_baseline_mm)<=0: ap.error('Invalid experiment parameters')
    paths=get_image_paths(args.sequence); methods=['SSD','LK','SIFT']; rows=[]; details=[]; skips=[]
    records={}; pose=None
    if not args.synthetic:
        try:
            from src.pose_loader import load_poses, interpolate_pose
            records=read_calibrations(args.calibration)
            cam=load_poses(ENDOSCOPE_POSE_DIR/f'{args.sequence}.txt'); anatomy=load_poses(ANATOMY_POSE_DIR/f'{args.sequence}_anatomy.txt')
            ext=np.eye(4) if args.marker_from_camera is None else np.loadtxt(args.marker_from_camera)
            if ext.shape!=(4,4) or not np.allclose(ext[3],[0,0,0,1]) or not np.allclose(ext[:3,:3].T@ext[:3,:3],np.eye(3),atol=1e-5) or not np.isclose(np.linalg.det(ext[:3,:3]),1,atol=1e-5): raise ValueError('Invalid rigid extrinsic')
            def pose(path):
                ts=get_timestamp(path); return np.linalg.inv(interpolate_pose(ts,*anatomy))@interpolate_pose(ts,*cam)@ext
        except (OSError,ValueError,ImportError) as exc: print('Pose scoring unavailable:',exc); pose=None
    gaps=[5,15,30,40] if args.synthetic else args.gaps
    for i in range(args.start,min(len(paths),args.start+args.pairs*args.stride),args.stride):
        im1=load_image(paths[i]); mask=create_fov_mask(im1.shape,FOV_CENTER,FOV_RADIUS,FOV_MARGIN).astype(bool)
        for gap in gaps:
            j=i+gap
            if not args.synthetic and j>=len(paths): continue
            if args.synthetic:
                h,w=mask.shape; im2=cv2.warpAffine(im1,np.float32([[1,0,gap],[0,1,0]]),(w,h))
                # Restrict both frames to intersection of the original and shifted valid FOV.
                shifted=cv2.warpAffine(mask.astype(np.uint8),np.float32([[1,0,gap],[0,1,0]]),(w,h),flags=cv2.INTER_NEAREST).astype(bool)
                pairmask=mask&shifted
            else: im2=load_image(paths[j]); pairmask=mask
            F=None; c1=c2=None; reason=''; baseline=np.nan
            if not args.synthetic:
                try:
                    if pose is None: raise ValueError('Pose/calibration inputs unavailable')
                    c1=calibration(records,paths[i]); c2=calibration(records,paths[j]); T=np.linalg.inv(pose(paths[j]))@pose(paths[i]); t=T[:3,3]; baseline=np.linalg.norm(t)
                    if baseline<args.min_baseline_mm: raise ValueError('baseline_below_minimum')
                    F=np.linalg.inv(c2[0]).T@skew(t)@T[:3,:3]@np.linalg.inv(c1[0]); F/=np.linalg.norm(F)
                except (ValueError,KeyError,np.linalg.LinAlgError) as exc: reason=str(exc); skips.append(dict(frame1=i+1,frame2=j+1,reason=reason))
            for method in methods:
                start=time.perf_counter()
                if method=='SIFT':
                    g1=cv2.cvtColor(im1,cv2.COLOR_RGB2GRAY); g2=cv2.cvtColor(im2,cv2.COLOR_RGB2GRAY)
                    p,q,keep,fb,nforward=sift_pair(g1,g2,pairmask,args.ratio)
                else:
                    m1=tensor(im1); p,_=select_features(shi_tomasi_response(*m1),pairmask,threshold=.05,window_size=21,max_features=150); p=np.asarray(p,np.float32).reshape(-1,2)
                    if method=='SSD': a=normalize_structure_tensor(*m1); b=normalize_structure_tensor(*tensor(im2))
                    else: a=cv2.cvtColor(im1,cv2.COLOR_RGB2GRAY); b=cv2.cvtColor(im2,cv2.COLOR_RGB2GRAY)
                    q,keep,fb,nforward,_=track_pair(a,b,p,pairmask,method,args.radius,args.fb)
                ms=1000*(time.perf_counter()-start)
                keep &= inside(q,pairmask)
                if args.synthetic:
                    eligible=inside(p+np.array([gap,0]),pairmask)
                    keep &= eligible
                else: eligible=np.ones(len(p),bool)
                initial=int(eligible.sum()); count=int(keep.sum()); e=np.full(len(p),np.nan)
                if count and args.synthetic: e[keep]=np.linalg.norm(q[keep]-p[keep]-[gap,0],axis=1)
                elif count and F is not None: e[keep]=sampson(ideal_pixels(p[keep],c1,args.d_theta),ideal_pixels(q[keep],c2,args.d_theta),F)
                good=np.isfinite(e); hit=good&(e<=args.inlier_px); st=stats(e)
                row=dict(sequence=args.sequence,frame1=i+1,frame2='' if args.synthetic else j+1,gap=gap,method=method,initial=initial,forward=nforward,retained=count,yield_pct=100*count/initial if initial else np.nan,coverage_pct=coverage(p[keep],pairmask),pipeline_ms=ms,mean_fb_px=float(np.mean(fb[keep])) if count and method!='SIFT' else np.nan,ransac_inlier_pct=model_consistency(p[keep],q[keep],args.inlier_px) if not args.synthetic else np.nan,baseline_mm=baseline,geometry_note=reason,**st,accurate_yield_pct=100*hit.sum()/initial if initial and good.any() else np.nan)
                rows.append(row)
                for k in range(len(p)): details.append(dict(frame1=i+1,frame2=row['frame2'],gap=gap,method=method,feature_id=k,x1=p[k,0],y1=p[k,1],x2=q[k,0],y2=q[k,1],eligible=int(eligible[k]),accepted=int(keep[k]),fb_px=fb[k],error_px=e[k]))
                print(f'{i+1} gap {gap} {method}: {count}/{initial} | {ms:.1f} ms | error {st["median_px"]:.2f} px',flush=True)
    if not rows: raise RuntimeError('No frame pairs evaluated')
    out=PROJECT_ROOT/'figures'/f'comparison_all_{args.sequence}_{"synthetic" if args.synthetic else "real"}_{datetime.now():%Y%m%d_%H%M%S}'; out.mkdir(parents=True,exist_ok=True)
    write_csv(out/'pair_metrics.csv',rows); write_csv(out/'feature_metrics.csv',details); write_csv(out/'geometry_skips.csv',skips)
    metrics=['retained','yield_pct','coverage_pct','pipeline_ms','ransac_inlier_pct','median_px','rmse_px','accurate_yield_pct']
    agg=[]
    for gap in gaps:
        for method in methods:
            rr=[r for r in rows if r['gap']==gap and r['method']==method]; row=dict(gap=gap,method=method,pairs=len(rr),geometry_pairs=sum(r['evaluated']>0 for r in rr))
            for key in metrics:
                v=np.array([r[key] for r in rr],float); v=v[np.isfinite(v)]
                row[key+'_n']=len(v); row[key+'_mean']=v.mean() if len(v) else np.nan; row[key+'_sd']=v.std(ddof=1) if len(v)>1 else np.nan
            agg.append(row)
    write_csv(out/'summary.csv',agg)
    def plot(filename,keys,titles,title):
        fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
        for ax,key,label in zip(axes.flat,keys,titles):
            for method in methods:
                rr=[r for r in agg if r['method']==method]; x=np.array([r['gap'] for r in rr]); y=np.array([r[key+'_mean'] for r in rr]); sd=np.array([r[key+'_sd'] for r in rr]); ok=np.isfinite(y)
                if ok.any(): ax.errorbar(x[ok],y[ok],yerr=np.nan_to_num(sd[ok]),marker='o',capsize=3,label=method)
            ax.set(xlabel='Known horizontal translation (px)' if args.synthetic else 'Frame gap',ylabel=label,xticks=gaps); ax.grid(alpha=.2)
            if ax.has_data(): ax.legend()
            else: ax.text(.5,.5,'No eligible observations',transform=ax.transAxes,ha='center')
        fig.suptitle(title+' | mean across pairs ± SD'); fig.savefig(out/filename,dpi=300)
    plot('comparison.png',metrics[:4],['Accepted correspondences','Match yield (%)','Occupied FOV grid cells (%)','Pipeline runtime (ms)'],args.sequence+' | Three-method comparison')
    if args.synthetic: plot('accuracy.png',['median_px','rmse_px','accurate_yield_pct','retained'],['Median endpoint error (px)','Endpoint RMSE (px)','Accurate matches / eligible initial (%)','Accepted correspondences'],'Known synthetic translations (not physical camera motion)')
    else: plot('geometry.png',metrics[4:],['Self-fitted RANSAC inliers (%)','Provisional median Sampson error (px)','Provisional Sampson RMSE (px)','Provisional geometric inliers / initial (%)'],'Geometric consistency | calibration not independently verified')
    print('Saved:',out.resolve())
    if args.show: plt.show()
    plt.close('all')

if __name__=='__main__': main()
