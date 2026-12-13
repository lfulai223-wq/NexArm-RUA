"""Diagnostic for the isolated bottle pad trial, never a grasp success signal."""
import cv2
import numpy as np
from nexarm_rt import register


def pad_axis(img, empty, polygon, vp):
    delta = cv2.absdiff(cv2.GaussianBlur(img,(5,5),0),cv2.GaussianBlur(empty,(5,5),0))
    raw = (delta.max(axis=2)>register.DIFF_T).astype('uint8')
    mask = cv2.morphologyEx(raw,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    def blobs(a):
        return [c for c in cv2.findContours(a,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
                if cv2.pointPolygonTest(np.float32(polygon),cv2.minAreaRect(c)[0],False)>=0]
    default=max((cv2.contourArea(c) for c in blobs(register.change_mask(img,empty))),default=0)
    candidates = [c for c in blobs(mask) if cv2.contourArea(c)>=register.AREA[0]]
    info = dict(default_largest_area=default,status='unresolved')
    if len(candidates)!=1:
        return info
    c=candidates[0]
    center,(w,h),angle=cv2.minAreaRect(c)
    if w<h:
        w,h,angle=h,w,angle+90
    if h<=0 or w/h<np.exp(register.AXIS_MIN_ELONG):
        return info
    deviation=abs((angle-register.upright_axis(center,vp)+90)%180-90)
    return dict(info,area=cv2.contourArea(c),axis_deviation_deg=round(deviation,1),
                status='incompatible_with_upright' if deviation>register.AXIS_TOL_DEG
                else 'upright_possible')
