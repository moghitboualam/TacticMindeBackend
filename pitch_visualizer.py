import numpy as np
import cv2
def create_pitch(lm, wm, scale):
    wp = int(lm * scale); hp = int(wm * scale)
    p  = np.zeros((hp, wp, 3), dtype=np.uint8)
    c1, c2, cl = (50,140,50),(42,122,42),(220,220,220)
    th = max(1, int(0.2*scale)); sw = int(5.0*scale)
    for i in range(0, wp, sw):
        cv2.rectangle(p, (i,0), (i+sw,hp),
                      c1 if (i//sw)%2==0 else c2, -1)
    cv2.rectangle(p, (0,0), (wp-1,hp-1), cl, th*2)
    mx, my = wp//2, hp//2
    cv2.line(p, (mx,0), (mx,hp), cl, th)
    cv2.circle(p, (mx,my), int(9.15*scale), cl, th)
    cv2.circle(p, (mx,my), int(0.40*scale), cl, -1)
    pd_=int(16.5*scale); pw=int(40.32*scale); py0=(hp-pw)//2
    cv2.rectangle(p,(0,py0),(pd_,py0+pw),cl,th)
    cv2.rectangle(p,(wp-pd_,py0),(wp,py0+pw),cl,th)
    gd=int(5.5*scale); gw=int(18.32*scale); gy0=(hp-gw)//2
    cv2.rectangle(p,(0,gy0),(gd,gy0+gw),cl,th)
    cv2.rectangle(p,(wp-gd,gy0),(wp,gy0+gw),cl,th)
    ps=int(11*scale)
    cv2.circle(p,(ps,my),int(0.3*scale),cl,-1)
    cv2.circle(p,(wp-ps,my),int(0.3*scale),cl,-1)
    return p


def draw_player(pitch, xm, ym, label, scale, pw, ph,
                speed_kmh, color, has_ball=False):
    mx = max(6, min(int(xm*scale), pw-7))
    my = max(6, min(int(ym*scale), ph-7))
    if has_ball:
        cv2.circle(pitch, (mx,my), 13, (255,255,255), 2)
    cv2.circle(pitch, (mx,my), 8, color, -1)
    cv2.circle(pitch, (mx,my), 8, (255,255,255), 1)
    cv2.putText(pitch, str(label), (mx-6,my+4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255,255,255), 1)


def draw_ball(pitch, xm, ym, scale, pw, ph):
    mx = max(4, min(int(xm*scale), pw-5))
    my = max(4, min(int(ym*scale), ph-5))
    cv2.circle(pitch, (mx,my), 6, (255,255,255), -1)
    cv2.circle(pitch, (mx,my), 6, (0,0,0), 1)


def show_resized(name, frame, mw=1200, mh=700):
    h, w = frame.shape[:2]
    s = min(mw/w, mh/h, 1.0)
    cv2.imshow(name, cv2.resize(frame, (int(w*s), int(h*s))))