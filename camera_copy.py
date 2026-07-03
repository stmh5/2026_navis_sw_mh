"""
D455 Autonomy v3 + SLAM (OpenCV-only — no Open3D)
===================================================
SLAM: ORB features + solvePnPRansac + depth backprojection.
3D map: numpy point cloud, rendered as top/side CV2 views.
PLY export: pure numpy text writer.
"""

import argparse
import math
import time
from collections import deque

import cv2
import numpy as np
import pyrealsense2 as rs
from ultralytics import YOLO


# ═══════════════════════  Utility  ═══════════════════════════

def clamp(v, lo, hi):
    return max(lo, min(hi, v))

def danger_color_bgr(ratio):
    r = clamp(ratio, 0.0, 1.0)
    return (0, int(255*(1-r)), int(255*r))


# ═══════════════════════  Kalman 1-D  ════════════════════════

class KF1D:
    __slots__ = ("x","P","Q","R")
    def __init__(self, pv=1.0, mv=4.0, init=0.0):
        self.x, self.P, self.Q, self.R = init, 1.0, pv, mv
    def update(self, z):
        self.P += self.Q
        K = self.P / (self.P + self.R)
        self.x += K * (z - self.x)
        self.P *= 1.0 - K
        return self.x


# ═══════════════════════  RealSense  ═════════════════════════

def create_realsense_pipeline(cw=848, ch=480, cfps=30, dw=640, dh=480, dfps=30):
    pipe = rs.pipeline()
    cfg  = rs.config()
    cfg.enable_stream(rs.stream.color, cw, ch, rs.format.bgr8, cfps)
    cfg.enable_stream(rs.stream.depth, dw, dh, rs.format.z16, dfps)
    prof = pipe.start(cfg)
    align = rs.align(rs.stream.color)
    ds = prof.get_device().first_depth_sensor().get_depth_scale()
    sp = rs.spatial_filter(); tp = rs.temporal_filter(); hf = rs.hole_filling_filter()
    intr = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    return pipe, align, ds, sp, tp, hf, intr


# ═══════════════════════  Lazy depth  ════════════════════════

def median_depth_lazy(dr, x1, y1, x2, y2, ds, patch=9):
    cx, cy = (x1+x2)//2, (y1+y2)//2
    h, w = dr.shape[:2]
    xa, xb = clamp(cx-patch,0,w-1), clamp(cx+patch,0,w-1)
    ya, yb = clamp(cy-patch,0,h-1), clamp(cy+patch,0,h-1)
    roi = dr[ya:yb+1, xa:xb+1]; v = roi[roi>0]
    return float(np.median(v))*ds if v.size else None


# ═══════════════════════  SLAM (OpenCV only)  ════════════════

class SLAMMapper:
    def __init__(self, fx, fy, cx, cy, depth_scale,
                 slam_scale=0.4, depth_trunc=4.0,
                 voxel_size=0.05, max_points=500000):
        s = slam_scale
        self.ss = slam_scale
        self.ds = depth_scale
        self.dt = depth_trunc
        self.vs = voxel_size
        self.mp = max_points

        self.fx, self.fy = fx*s, fy*s
        self.cx, self.cy = cx*s, cy*s
        self.K = np.array([[self.fx,0,self.cx],[0,self.fy,self.cy],[0,0,1]], dtype=np.float64)
        self.dist = np.zeros(4, dtype=np.float64)

        self.orb = cv2.ORB_create(nfeatures=800, scaleFactor=1.2, nlevels=4)
        self.bf  = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

        self.pose = np.eye(4, dtype=np.float64)
        self.prev_gray = None
        self.prev_kp   = None
        self.prev_des  = None
        self.prev_dep  = None

        self.pts = np.empty((0,3), dtype=np.float32)
        self.cols = np.empty((0,3), dtype=np.uint8)
        self.traj = []
        self._cnt = 0

    def _small(self, bgr, dep):
        s = self.ss
        sh, sw = int(bgr.shape[0]*s), int(bgr.shape[1]*s)
        return (cv2.resize(bgr,(sw,sh),interpolation=cv2.INTER_LINEAR),
                cv2.resize(dep,(sw,sh),interpolation=cv2.INTER_NEAREST))

    def _to3d(self, u, v, d):
        return np.array([(u-self.cx)*d/self.fx, (v-self.cy)*d/self.fy, d], dtype=np.float64)

    def _to_world(self, pc):
        return (self.pose @ np.append(pc, 1.0))[:3]

    def process_frame(self, bgr, dep_raw):
        cs, ds = self._small(bgr, dep_raw)
        gray = cv2.cvtColor(cs, cv2.COLOR_BGR2GRAY)
        kp, des = self.orb.detectAndCompute(gray, None)

        if self.prev_gray is None or des is None or self.prev_des is None:
            self.prev_gray, self.prev_kp, self.prev_des, self.prev_dep = gray, kp, des, ds
            self.traj.append(self.pose[:3,3].copy())
            self._add_pts(cs, ds)
            return True, self.pose[:3,3].copy()

        matches = self.bf.match(self.prev_des, des)
        if len(matches) < 12:
            self.prev_gray, self.prev_kp, self.prev_des, self.prev_dep = gray, kp, des, ds
            return False, self.pose[:3,3].copy()

        matches = sorted(matches, key=lambda m: m.distance)[:150]

        p3, p2 = [], []
        h, w = self.prev_dep.shape
        for m in matches:
            pp = self.prev_kp[m.queryIdx].pt
            cp = kp[m.trainIdx].pt
            pu, pv = int(round(pp[0])), int(round(pp[1]))
            if pu<0 or pu>=w or pv<0 or pv>=h:
                continue
            dr = self.prev_dep[pv, pu]
            if dr == 0:
                continue
            dm = float(dr) * self.ds
            if dm > self.dt or dm < 0.2:
                continue
            p3.append(self._to3d(pp[0], pp[1], dm))
            p2.append(cp)

        if len(p3) < 8:
            self.prev_gray, self.prev_kp, self.prev_des, self.prev_dep = gray, kp, des, ds
            return False, self.pose[:3,3].copy()

        p3 = np.array(p3, dtype=np.float64)
        p2 = np.array(p2, dtype=np.float64)

        ok, rv, tv, inl = cv2.solvePnPRansac(
            p3, p2, self.K, self.dist,
            iterationsCount=200, reprojectionError=3.0,
            flags=cv2.SOLVEPNP_ITERATIVE)

        if not ok or inl is None or len(inl) < 6:
            self.prev_gray, self.prev_kp, self.prev_des, self.prev_dep = gray, kp, des, ds
            return False, self.pose[:3,3].copy()

        R, _ = cv2.Rodrigues(rv)
        T = np.eye(4, dtype=np.float64)
        T[:3,:3] = R; T[:3,3] = tv.flatten()

        self.pose = self.pose @ np.linalg.inv(T)
        self.traj.append(self.pose[:3,3].copy())
        self._add_pts(cs, ds)

        self.prev_gray, self.prev_kp, self.prev_des, self.prev_dep = gray, kp, des, ds
        return True, self.pose[:3,3].copy()

    def _add_pts(self, cs, ds, stride=8):
        h, w = ds.shape
        pp, cc = [], []
        for v in range(0, h, stride):
            for u in range(0, w, stride):
                dr = ds[v, u]
                if dr == 0: continue
                dm = float(dr)*self.ds
                if dm > self.dt or dm < 0.2: continue
                pw = self._to_world(self._to3d(u, v, dm))
                pp.append(pw); cc.append([cs[v,u,2], cs[v,u,1], cs[v,u,0]])
        if not pp: return
        self.pts  = np.vstack([self.pts,  np.array(pp, dtype=np.float32)])
        self.cols = np.vstack([self.cols, np.array(cc, dtype=np.uint8)])
        self._cnt += 1
        if self._cnt % 8 == 0 and len(self.pts) > self.mp:
            self._voxel()

    def _voxel(self):
        if len(self.pts)==0: return
        keys = (self.pts / self.vs).astype(np.int32)
        _, idx = np.unique(keys, axis=0, return_index=True)
        self.pts = self.pts[idx]; self.cols = self.cols[idx]

    def get_pos(self): return self.pose[:3,3].copy()
    def get_size(self): return len(self.pts)

    def save_ply(self, fn="slam_map.ply"):
        self._voxel()
        n = len(self.pts)
        if n == 0: print("[SLAM] empty map"); return
        with open(fn,"w") as f:
            f.write(f"ply\nformat ascii 1.0\nelement vertex {n}\n")
            f.write("property float x\nproperty float y\nproperty float z\n")
            f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
            f.write("end_header\n")
            for i in range(n):
                p=self.pts[i]; c=self.cols[i]
                f.write(f"{p[0]:.4f} {p[1]:.4f} {p[2]:.4f} {c[0]} {c[1]} {c[2]}\n")
        print(f"[SLAM] saved {fn} ({n} pts)")


def draw_slam_view(slam, sz=240):
    """Top-down + side view of 3D map."""
    img = np.zeros((sz, sz*2, 3), dtype=np.uint8)
    pts, cols, traj = slam.pts, slam.cols, slam.traj
    if len(pts) < 10:
        cv2.putText(img,"SLAM: building...",(10,sz//2),cv2.FONT_HERSHEY_SIMPLEX,0.5,(200,200,200),1)
        return img

    mg = 12
    step = max(1, len(pts)//2500)

    # top-down XZ
    xz = pts[:,[0,2]]
    xz_mn, xz_mx = xz.min(0), xz.max(0)
    xz_r = np.maximum(xz_mx - xz_mn, 0.01)
    def proj_xz(p):
        u = int(mg+(p[0]-xz_mn[0])/xz_r[0]*(sz-2*mg))
        v = int(mg+(p[1]-xz_mn[1])/xz_r[1]*(sz-2*mg))
        return (u, sz-1-v)
    for i in range(0, len(pts), step):
        px = proj_xz(xz[i])
        c = (int(cols[i][2]),int(cols[i][1]),int(cols[i][0]))
        cv2.circle(img, px, 1, c, -1)
    if len(traj)>=2:
        txz = np.array([[t[0],t[2]] for t in traj])
        for i in range(len(txz)-1):
            cv2.line(img, proj_xz(txz[i]), proj_xz(txz[i+1]), (0,100,255), 2, cv2.LINE_AA)
        cv2.circle(img, proj_xz(txz[-1]), 5, (0,255,0), -1)
    cv2.putText(img,"TOP(XZ)",(5,15),cv2.FONT_HERSHEY_SIMPLEX,0.4,(200,200,200),1)

    # side XY
    xy = pts[:,[0,1]]
    xy_mn, xy_mx = xy.min(0), xy.max(0)
    xy_r = np.maximum(xy_mx - xy_mn, 0.01)
    xo = sz
    def proj_xy(p):
        u = int(xo+mg+(p[0]-xy_mn[0])/xy_r[0]*(sz-2*mg))
        v = int(mg+(p[1]-xy_mn[1])/xy_r[1]*(sz-2*mg))
        return (u, sz-1-v)
    for i in range(0, len(pts), step):
        px = proj_xy(xy[i])
        c = (int(cols[i][2]),int(cols[i][1]),int(cols[i][0]))
        if 0<=px[0]<sz*2 and 0<=px[1]<sz:
            cv2.circle(img, px, 1, c, -1)
    if len(traj)>=2:
        txy = np.array([[t[0],t[1]] for t in traj])
        for i in range(len(txy)-1):
            cv2.line(img, proj_xy(txy[i]), proj_xy(txy[i+1]), (0,100,255), 2, cv2.LINE_AA)
        cv2.circle(img, proj_xy(txy[-1]), 5, (0,255,0), -1)
    cv2.putText(img,"SIDE(XY)",(xo+5,15),cv2.FONT_HERSHEY_SIMPLEX,0.4,(200,200,200),1)
    cv2.line(img,(sz,0),(sz,sz),(100,100,100),1)
    return img


# ═══════════════════════  Lane Detector  ═════════════════════

class LaneDetector:
    ROI_TOP=0.52; NW=12; WM=60; MP=25; LO=95; SK=0.9; MS=35.0; CH=16; CL=7

    def __init__(self, scale=0.5):
        self.s=scale; self.inv=1.0/scale
        self.kft=KF1D(1.5,6.0); self.kfs=KF1D(0.8,3.0)
        self.clahe=cv2.createCLAHE(3.0,(8,8))
        self.pl=None; self.pr=None
        self._k=cv2.getStructuringElement(cv2.MORPH_RECT,(3,3))

    def _pre(self, bgr):
        sm=cv2.resize(bgr,None,fx=self.s,fy=self.s,interpolation=cv2.INTER_LINEAR)
        lab=cv2.cvtColor(sm,cv2.COLOR_BGR2LAB); l,a,b=cv2.split(lab)
        l=self.clahe.apply(l)
        return cv2.cvtColor(cv2.merge([l,a,b]),cv2.COLOR_LAB2BGR)

    def _mask(self, sm):
        h,w=sm.shape[:2]; t=self.ROI_TOP
        poly=np.array([[int(.03*w),h],[int(.97*w),h],[int(.65*w),int(t*h)],[int(.35*w),int(t*h)]],np.int32)
        rm=np.zeros((h,w),np.uint8); cv2.fillPoly(rm,[poly],255)
        hls=cv2.cvtColor(sm,cv2.COLOR_BGR2HLS); hsv=cv2.cvtColor(sm,cv2.COLOR_BGR2HSV)
        wh=cv2.inRange(hls,(0,170,0),(255,255,255)); yl=cv2.inRange(hsv,(15,60,60),(40,255,255))
        co=cv2.bitwise_or(wh,yl); ed=cv2.Canny(cv2.cvtColor(sm,cv2.COLOR_BGR2GRAY),50,150)
        cb=cv2.bitwise_and(cv2.bitwise_or(co,ed),rm)
        cb=cv2.morphologyEx(cb,cv2.MORPH_OPEN,self._k,iterations=1)
        cb=cv2.morphologyEx(cb,cv2.MORPH_CLOSE,self._k,iterations=1)
        return cb,poly

    def _sw(self, mask):
        h,w=mask.shape; hist=np.sum(mask[h//2:],axis=0); mid=w//2
        lb=int(np.argmax(hist[:mid])); rb=int(np.argmax(hist[mid:]))+mid
        wh=h//self.NW; lc,rc=lb,rb; lp,rp=[],[]
        for t in range(self.NW):
            yl=h-(t+1)*wh; yh=h-t*wh; ym=(yl+yh)//2
            for cur,pts in [(lc,lp),(rc,rp)]:
                xa,xb=max(0,cur-self.WM),min(w,cur+self.WM)
                _,nx=mask[yl:yh,xa:xb].nonzero()
                if len(nx)>self.MP:
                    cx=int(np.mean(nx))+xa; pts.append((cx,ym))
                    if pts is lp: lc=cx
                    else: rc=cx
        return lp,rp

    @staticmethod
    def fp(pts,o=2):
        if len(pts)<max(o+2,4): return None
        xs=np.array([p[0] for p in pts],np.float64); ys=np.array([p[1] for p in pts],np.float64)
        try: return np.polyfit(ys,xs,o)
        except: return None

    @staticmethod
    def ep(c,ys): return np.polyval(c,ys)

    def _conf(self,l,r):
        n=len(l)+len(r)
        if n>=self.CH: return 1.0
        elif n>=self.CL: return .5+.5*(n-self.CL)/max(self.CH-self.CL,1)
        return max(.1,n/max(self.CL,1))

    def _stan(self,ct,he):
        return clamp(math.degrees(he+math.atan2(self.SK*ct,1.0)),-self.MS,self.MS)

    def detect(self, bgr):
        oh,ow=bgr.shape[:2]; s=self.inv
        sm=self._pre(bgr); sh,sw=sm.shape[:2]
        mask,poly=self._mask(sm); lp,rp=self._sw(mask)
        lpoly=self.fp(lp); rpoly=self.fp(rp); conf=self._conf(lp,rp)
        if conf<.5:
            if lpoly is None and self.pl is not None: lpoly=self.pl
            if rpoly is None and self.pr is not None: rpoly=self.pr
        self.pl=lpoly; self.pr=rpoly
        ys=np.arange(int(sh*.55),sh-3,3,np.float64); off=self.LO
        if lpoly is not None and rpoly is not None:
            cxs=(self.ep(lpoly,ys)+self.ep(rpoly,ys))/2
        elif lpoly is not None: cxs=self.ep(lpoly,ys)+off
        elif rpoly is not None: cxs=self.ep(rpoly,ys)-off
        else: return self._empty(mask,poly,ow,conf,s)
        cxs=np.clip(cxs,0,sw-1)
        lk=clamp(len(ys)//4,3,len(ys)-1)
        tx=float(cxs[lk]); bx=float(cxs[-1]); ic=sw/2.0
        he=math.atan2(tx-ic,float(sh-ys[lk])+1e-6); ct=bx-ic
        sr=self._stan(ct,he); txs=self.kft.update(tx); ss=self.kfs.update(sr)
        ofr=min(abs(txs-ic)/(sw*.22),1.0); ar=min(abs(ss)/self.MS,1.0)
        al=int(round(clamp(.55*ofr+.45*ar,0,1)*100))
        cl=np.stack([( cxs*s).astype(np.int32),(ys*s).astype(np.int32)],1)
        return {"mask_small":mask,"polygon":poly,"left_poly":lpoly,"right_poly":rpoly,
                "ys_small":ys,"scale":s,"centerline":cl,"target_x":txs*s,
                "steering_deg":ss,"arrow_level":al,"confidence":conf}

    def _empty(self,m,p,ow,c,s):
        return {"mask_small":m,"polygon":p,"left_poly":None,"right_poly":None,
                "ys_small":None,"scale":s,"centerline":None,"target_x":ow//2,
                "steering_deg":self.kfs.x,"arrow_level":0,"confidence":c}


# ═══════════════════════  Collision / Scheduler  ═════════════

class CollisionChecker:
    DM=2.0; WM=5.0
    @classmethod
    def evaluate(cls,dr,ds,boxes):
        al=[]
        for x1,y1,x2,y2 in boxes:
            d=median_depth_lazy(dr,x1,y1,x2,y2,ds,10)
            if d is None: continue
            if d<cls.DM: al.append(("DANGER",d,(x1,y1,x2,y2)))
            elif d<cls.WM: al.append(("WARN",d,(x1,y1,x2,y2)))
        return al

class InferenceScheduler:
    def __init__(self,base=3,th=3.5):
        self.b=base; self.th=th; self.pg=None
    def should_run(self,bgr,idx):
        if idx<=1:
            self.pg=cv2.cvtColor(cv2.resize(bgr,(160,90)),cv2.COLOR_BGR2GRAY); return True
        sm=cv2.cvtColor(cv2.resize(bgr,(160,90)),cv2.COLOR_BGR2GRAY)
        d=float(np.mean(cv2.absdiff(sm,self.pg))); self.pg=sm
        return idx%(self.b*2)==0 if d<self.th else idx%max(self.b,1)==0


# ═══════════════════════  Drawing  ═══════════════════════════

def draw_lane_overlay(f,ms,sc):
    h,w=f.shape[:2]; mf=cv2.resize(ms,(w,h),interpolation=cv2.INTER_NEAREST)
    a=mf>0; f[a]=(f[a]*.72+np.array([255,255,255],np.uint8)*.28).astype(np.uint8)
    return f

def draw_lane_lines(f,li,do_fill=True,lc=(0,0,255),rc=(255,0,0)):
    ys=li.get("ys_small");
    if ys is None: return f
    s=li["scale"]; lp=li.get("left_poly"); rp=li.get("right_poly"); w=f.shape[1]
    def p2p(po):
        xs=np.clip(LaneDetector.ep(po,ys)*s,0,w-1)
        return np.stack([xs.astype(np.int32),(ys*s).astype(np.int32)],1)
    ll=p2p(lp) if lp is not None else None
    rl=p2p(rp) if rp is not None else None
    if ll is not None: cv2.polylines(f,[ll],False,lc,3,cv2.LINE_AA)
    if rl is not None: cv2.polylines(f,[rl],False,rc,3,cv2.LINE_AA)
    if do_fill and ll is not None and rl is not None:
        ov=f.copy(); cv2.fillPoly(ov,[np.concatenate([ll,rl[::-1]])],(0,180,0))
        cv2.addWeighted(ov,.18,f,.82,0,dst=f)
    return f

def draw_predicted_path(f,cl,sd,hp=72,c=(0,255,255)):
    if cl is None or len(cl)<8: return f
    pts=cl.astype(np.float32); lc,rc=[],[]
    b=1.0+.35*min(abs(sd)/35,1); o=hp*b
    for i in range(len(pts)):
        p=pts[i]; p2=pts[min(i+1,len(pts)-1)]
        t=p2-p; n=np.linalg.norm(t)
        if n<1e-6: continue
        t/=n; nm=np.array([-t[1],t[0]],np.float32)
        lc.append((p-nm*o).astype(np.int32)); rc.append((p+nm*o).astype(np.int32))
    if len(lc)>=2: cv2.polylines(f,[np.array(lc)],False,c,2,cv2.LINE_AA)
    if len(rc)>=2: cv2.polylines(f,[np.array(rc)],False,c,2,cv2.LINE_AA)
    return f

def draw_guidance_arrow(f,sd,al,tx):
    h,w=f.shape[:2]; st=(w//2,int(h*.92))
    r=clamp(al/100,0,1); ln=int(50+r*180); rd=math.radians(sd)
    end=(int(st[0]+math.sin(rd)*ln),int(st[1]-math.cos(rd)*ln))
    c=danger_color_bgr(r)
    cv2.arrowedLine(f,st,end,c,5,cv2.LINE_AA,tipLength=.18)
    cv2.putText(f,f"MOVE:{al:03d}/100",(st[0]-95,st[1]-10),cv2.FONT_HERSHEY_SIMPLEX,.72,c,2,cv2.LINE_AA)
    cv2.line(f,(int(tx),int(h*.80)),(int(tx),int(h*.92)),c,2,cv2.LINE_AA)

def draw_steering_wheel(f,sd):
    h,w=f.shape[:2]; cx,cy=int(w*.12),int(h*.82); r=58
    cv2.circle(f,(cx,cy),r,(230,230,230),2,cv2.LINE_AA)
    cv2.circle(f,(cx,cy),10,(230,230,230),-1,cv2.LINE_AA)
    a=math.radians(-sd)
    for o in [0,2.094395,4.18879]:
        cv2.line(f,(cx,cy),(int(cx+math.cos(a+o)*48),int(cy+math.sin(a+o)*48)),(230,230,230),2,cv2.LINE_AA)
    cv2.putText(f,f"STEER {sd:+05.1f}",(cx-62,cy-r-12),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),2,cv2.LINE_AA)

def draw_collision_alerts(f,alerts):
    h,w=f.shape[:2]
    for lv,d,(x1,y1,x2,y2) in alerts:
        if lv=="DANGER":
            cv2.rectangle(f,(x1,y1),(x2,y2),(0,0,255),4,cv2.LINE_AA)
            cv2.putText(f,f"!! {d:.1f}m !!",(x1,max(y1-8,15)),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,0,255),2)
        else:
            cv2.rectangle(f,(x1,y1),(x2,y2),(0,180,255),2,cv2.LINE_AA)
            cv2.putText(f,f"{d:.1f}m",(x1,max(y1-8,15)),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,180,255),2)
    dgs=[a for a in alerts if a[0]=="DANGER"]
    if dgs:
        cl=min(dgs,key=lambda a:a[1])
        cv2.rectangle(f,(0,0),(w,42),(0,0,180),-1)
        cv2.putText(f,f"COLLISION WARNING {cl[1]:.1f}m",(w//2-180,30),cv2.FONT_HERSHEY_SIMPLEX,.85,(255,255,255),2)

def draw_confidence_badge(f,c):
    h=f.shape[0]
    if c>.7: l,cl="LANE:HIGH",(0,200,0)
    elif c>.4: l,cl="LANE:MED",(0,200,255)
    else: l,cl="LANE:LOW",(0,80,255)
    cv2.putText(f,l,(20,h-20),cv2.FONT_HERSHEY_SIMPLEX,.6,cl,2,cv2.LINE_AA)

def draw_bev_minimap(f,cl,sz=110):
    if cl is None or len(cl)<4: return
    h,w=f.shape[:2]; pts=cl.astype(np.float32)
    xs,ys=pts[:,0],pts[:,1]
    xn,xx=xs.min(),xs.max(); yn,yx=ys.min(),ys.max()
    xr,yr=max(xx-xn,1),max(yx-yn,1); m=8
    bev=np.zeros((sz,sz,3),np.uint8)
    bp=[(int(m+(x-xn)/xr*(sz-2*m)),int(m+(y-yn)/yr*(sz-2*m))) for x,y in zip(xs,ys)]
    for i in range(len(bp)-1): cv2.line(bev,bp[i],bp[i+1],(0,220,255),2,cv2.LINE_AA)
    if bp: cv2.circle(bev,bp[-1],4,(0,255,0),-1)
    xo,yo=w-sz-10,10
    roi=f[yo:yo+sz,xo:xo+sz]; cv2.addWeighted(roi,.4,bev,.6,0,dst=roi)
    cv2.rectangle(f,(xo,yo),(xo+sz,yo+sz),(180,180,180),1)

def draw_slam_badge(f,pos,n):
    h=f.shape[0]
    cv2.putText(f,f"SLAM ({pos[0]:.1f},{pos[1]:.1f},{pos[2]:.1f}) {n//1000}K pts",
                (20,h-45),cv2.FONT_HERSHEY_SIMPLEX,.48,(0,255,200),2,cv2.LINE_AA)

def draw_hud(f,fps,al,mp,conf):
    h,w=f.shape[:2]
    cv2.putText(f,f"FPS: {fps:.1f}",(20,30),cv2.FONT_HERSHEY_SIMPLEX,.8,(255,255,255),2,cv2.LINE_AA)
    cv2.putText(f,f"Model: {mp.split('/')[-1]}",(20,60),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),2,cv2.LINE_AA)
    bx1,by1,bx2,by2=w-70,135,w-40,380
    cv2.rectangle(f,(bx1,by1),(bx2,by2),(180,180,180),2)
    fh=int((by2-by1)*(al/100))
    for y in range(by2-fh,by2):
        r=1.0-(y-by1)/max(by2-by1,1)
        cv2.line(f,(bx1+2,y),(bx2-2,y),danger_color_bgr(r),1)
    draw_confidence_badge(f,conf)

def draw_object_boxes(f,res,dr,ds,ish):
    bo=[]
    if not res: return f,bo
    r=res[0]
    if r.boxes is None: return f,bo
    nm=r.names; dh,dw=f.shape[:2]
    ih,iw=(ish[:2] if ish else (dh,dw))
    sx,sy=dw/max(float(iw),1),dh/max(float(ih),1)
    for box in r.boxes:
        ci=int(box.cls[0].item()); co=float(box.conf[0].item())
        lb=nm.get(ci,str(ci)) if isinstance(nm,dict) else nm[ci]
        ip=lb=="person"; iv=lb in{"car","truck","bus","motorcycle"}
        if not(ip or iv): continue
        bx1,by1,bx2,by2=map(float,box.xyxy[0].tolist())
        x1=int(clamp(round(bx1*sx),0,dw-1)); y1=int(clamp(round(by1*sy),0,dh-1))
        x2=int(clamp(round(bx2*sx),0,dw-1)); y2=int(clamp(round(by2*sy),0,dh-1))
        cl=(0,255,0) if ip else (255,160,0)
        cv2.rectangle(f,(x1,y1),(x2,y2),cl,2,cv2.LINE_AA)
        t=f"{lb} {co:.2f}"; d=median_depth_lazy(dr,x1,y1,x2,y2,ds,8)
        t+=f" | {d:.2f}m" if d else " | n/a"
        (tw,th),_=cv2.getTextSize(t,cv2.FONT_HERSHEY_SIMPLEX,.52,2)
        cv2.rectangle(f,(x1,max(0,y1-th-10)),(x1+tw+6,y1),cl,-1)
        cv2.putText(f,t,(x1+3,y1-6),cv2.FONT_HERSHEY_SIMPLEX,.52,(0,0,0),2,cv2.LINE_AA)
        bo.append((x1,y1,x2,y2))
    return f,bo


# ═══════════════════════  Main  ══════════════════════════════

def parse_classes(raw):
    if not raw: return [0,2,5,7]
    return [int(x.strip()) for x in raw.split(",") if x.strip()]

def main():
    ap=argparse.ArgumentParser("D455 Autonomy v3 + SLAM (OpenCV)")
    ap.add_argument("--model",type=str,default="yolo11n.pt")
    ap.add_argument("--imgsz",type=int,default=416)
    ap.add_argument("--conf",type=float,default=0.35)
    ap.add_argument("--device",type=str,default="0")
    ap.add_argument("--half",action="store_true")
    ap.add_argument("--classes",type=str,default="0,2,5,7")
    ap.add_argument("--infer-every",type=int,default=3)
    ap.add_argument("--lane-scale",type=float,default=0.5)
    ap.add_argument("--color-width",type=int,default=848)
    ap.add_argument("--color-height",type=int,default=480)
    ap.add_argument("--color-fps",type=int,default=30)
    ap.add_argument("--depth-width",type=int,default=640)
    ap.add_argument("--depth-height",type=int,default=480)
    ap.add_argument("--depth-fps",type=int,default=30)
    ap.add_argument("--show-depth",action="store_true")
    ap.add_argument("--no-bev",action="store_true")
    ap.add_argument("--no-fill",action="store_true")
    ap.add_argument("--profile",action="store_true")
    ap.add_argument("--headless",action="store_true")
    ap.add_argument("--slam",action="store_true")
    ap.add_argument("--slam-every",type=int,default=5)
    ap.add_argument("--slam-voxel",type=float,default=0.05)
    ap.add_argument("--slam-max-pts",type=int,default=500000)
    ap.add_argument("--slam-scale",type=float,default=0.4)
    ap.add_argument("--slam-depth-trunc",type=float,default=4.0)
    args=ap.parse_args()

    if args.headless:
        args.profile=True
        print("=== HEADLESS mode: profile ON, 300 frames then exit ===")

    model=YOLO(args.model)
    lane_det=LaneDetector(scale=args.lane_scale)
    sched=InferenceScheduler(base=args.infer_every)
    classes=parse_classes(args.classes)

    pipe,align,ds,sp,tp,hf,intr=create_realsense_pipeline(
        args.color_width,args.color_height,args.color_fps,
        args.depth_width,args.depth_height,args.depth_fps)
    sp.set_option(rs.option.filter_magnitude,2)
    tp.set_option(rs.option.filter_smooth_alpha,0.4)
    tp.set_option(rs.option.filter_smooth_delta,20)

    slam=None; slam_pos=np.zeros(3); slam_sz=0
    if args.slam:
        slam=SLAMMapper(intr.fx,intr.fy,intr.ppx,intr.ppy,ds,
                        args.slam_scale,args.slam_depth_trunc,
                        args.slam_voxel,args.slam_max_pts)
        print(f"[SLAM] voxel={args.slam_voxel}m, every={args.slam_every}, scale={args.slam_scale}")

    fps_hist=deque(maxlen=20); prev_t=time.time()

    try:
        fidx=0; last_res=[]; last_sh=(args.imgsz,args.imgsz,3)

        while True:
            frames=pipe.wait_for_frames(); aligned=align.process(frames)
            df=aligned.get_depth_frame(); cf=aligned.get_color_frame()
            if not df or not cf: continue
            df=sp.process(df); df=tp.process(df); df=hf.process(df)
            color=np.asanyarray(cf.get_data()); depth_raw=np.asanyarray(df.get_data())

            t0=time.perf_counter()
            lane=lane_det.detect(color)
            t1=time.perf_counter()

            vis=color.copy()
            vis=draw_lane_overlay(vis,lane["mask_small"],lane["scale"])
            vis=draw_lane_lines(vis,lane,do_fill=not args.no_fill)
            if lane["centerline"] is not None:
                cv2.polylines(vis,[lane["centerline"]],False,(0,220,255),2,cv2.LINE_AA)
            vis=draw_predicted_path(vis,lane["centerline"],lane["steering_deg"])
            t2=time.perf_counter()

            fidx+=1; ran_yolo=False
            if sched.should_run(color,fidx):
                inf=cv2.resize(color,(args.imgsz,args.imgsz),interpolation=cv2.INTER_LINEAR)
                last_sh=inf.shape
                kw=dict(source=inf,imgsz=args.imgsz,conf=args.conf,
                        verbose=False,classes=classes,max_det=12,stream=False)
                if args.device: kw["device"]=args.device
                if args.half: kw["half"]=True
                last_res=model.predict(**kw); ran_yolo=True
            t3=time.perf_counter()

            vis,det_boxes=draw_object_boxes(vis,last_res,depth_raw,ds,last_sh)
            alerts=CollisionChecker.evaluate(depth_raw,ds,det_boxes)
            draw_collision_alerts(vis,alerts)
            draw_guidance_arrow(vis,lane["steering_deg"],lane["arrow_level"],lane["target_x"])
            draw_steering_wheel(vis,lane["steering_deg"])
            if not args.no_bev: draw_bev_minimap(vis,lane["centerline"])

            ts0=time.perf_counter()
            if slam and fidx%args.slam_every==0:
                ok,slam_pos=slam.process_frame(color,depth_raw)
                slam_sz=slam.get_size()
                if not ok and args.profile: print(f"[SLAM] odom fail @ {fidx}")
            ts1=time.perf_counter()

            if slam: draw_slam_badge(vis,slam_pos,slam_sz)
            t4=time.perf_counter()

            draw_hud(vis,float(np.mean(fps_hist)) if fps_hist else 0,
                     lane["arrow_level"],args.model,lane["confidence"])

            if not args.headless:
                cv2.imshow("D455 Autonomy v3+SLAM",vis)
                if slam and fidx%10==0 and slam_sz>10:
                    sv=draw_slam_view(slam)
                    cv2.imshow("SLAM 3D Map",sv)
            t5=time.perf_counter()

            if args.profile and fidx%60==0:
                ms=lambda a,b:(b-a)*1000
                yt="YOLO" if ran_yolo else "skip"
                print(f"[PROFILE {fidx}] lane:{ms(t0,t1):.1f} draw:{ms(t1,t2):.1f} "
                      f"{yt}:{ms(t2,t3):.1f} slam:{ms(ts0,ts1):.1f} "
                      f"hud:{ms(t4,t5):.1f} TOT:{ms(t0,t5):.1f}ms")

            now=time.time(); fps=1.0/max(now-prev_t,1e-6); prev_t=now; fps_hist.append(fps)

            if not args.headless:
                if args.show_depth:
                    cv2.imshow("Depth",cv2.applyColorMap(cv2.convertScaleAbs(depth_raw,alpha=.03),cv2.COLORMAP_JET))
                if (cv2.waitKey(1)&0xFF)==ord("q"): break
            else:
                if fidx>=300:
                    print(f"\n=== 300 frames — avg FPS: {float(np.mean(fps_hist)):.1f} ===")
                    if slam: print(f"[SLAM] map: {slam.get_size()} pts, traj: {len(slam.traj)} poses")
                    break
    finally:
        if slam and slam.get_size()>0:
            slam.save_ply("slam_map.ply")
        pipe.stop()
        if not args.headless: cv2.destroyAllWindows()

if __name__=="__main__":
    main()