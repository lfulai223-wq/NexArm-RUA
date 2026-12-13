"""Offline feasibility only. Never infer actuator limits from a powered-on observation."""
import math


def review_travel(*, mode, peak, feedback, travel_cap, object_cap=None, lead=None,
                  visible_gap=False, width_mm=None, calibrated_min_gap_mm=None):
    """Classify the binding constraint before deciding whether to repeat a demo."""
    def count(x):
        return type(x) in (float,int) and math.isfinite(x) and 0<=x<=4095

    if mode not in ('force','width') or not all(map(count,(peak,feedback,travel_cap))):
        return 'invalid'
    if mode=='width' and object_cap is None:
        return 'missing_object_cap'
    if object_cap is not None and not count(object_cap):
        return 'invalid'
    if lead is not None and (not count(lead) or lead<=0):
        return 'invalid'
    cap = min(travel_cap,object_cap) if object_cap is not None else travel_cap
    if peak>cap:
        return 'review_cap_violation'
    if visible_gap and peak==cap:
        return 'object_cap_binding' if cap<travel_cap else 'travel_cap_binding'
    if visible_gap and lead is not None and peak-feedback>=lead:
        return 'review_following_lag'
    if visible_gap:
        return 'review_contact_and_alignment'
    if width_mm is None or calibrated_min_gap_mm is None:
        return 'missing_geometry'
    if any(type(x) not in (int,float) or not math.isfinite(x) or x<0
           for x in (width_mm,calibrated_min_gap_mm)) or width_mm==0:
        return 'invalid'
    if width_mm<=calibrated_min_gap_mm:
        return 'insufficient_travel_margin'
    return 'review_compression_and_slip'


def feasible_gaps(*, width, compression, measured, travel_cap, object_cap, lead, generation):
    """Screen discrete *measured* gaps. No extrapolation, no controller outputs.

    measured contains independently qualified empty-jaw measurements.
    Each entry is (setup, closing command, gap_mm, uncertainty_mm). Discard a
    setting if its uncertainty band could miss or exceed allowed compression.
    """
    def valid(x):
        return type(x) in (int,float) and math.isfinite(x) and x>=0

    def interval(pair):
        return (isinstance(pair,(list,tuple)) and len(pair)==2 and
                all(map(valid,pair)) and pair[0]<=pair[1])

    if (not generation or not measured or not interval(width) or not interval(compression)
            or width[0]<=compression[1] or not valid(lead) or not lead
            or not all(valid(v) and v<=4095 for v in (travel_cap,object_cap))):
        return dict(status='missing_or_invalid_evidence')
    lo,hi=width[1]-compression[1],width[0]-compression[0]
    if lo>hi:
        return dict(status='no_compression_margin')
    acceptable=[]
    last=None
    for version,command,gap,error in measured:
        if (version!=generation or not all(map(valid,(command,gap,error))) or not error
                or command>4095 or (last and (command<=last[0] or gap>last[1]))):
            return dict(status='invalid_calibration')
        last=(command,gap)
        if command>min(travel_cap,object_cap):
            continue
        if lo<=gap-error and gap+error<=hi:
            acceptable.append(gap)
    if not acceptable:
        return dict(status='no_validated_gap')
    return dict(status='offline_review_only',largest_supported_gap_mm=max(acceptable))
