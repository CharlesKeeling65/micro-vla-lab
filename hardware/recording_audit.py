"""Offline, aggregate-only checks for teaching logs. No imports for actuators or networks."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

CHANNELS = ('front','wrist','state')
JOINTS = ('shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper')
TEXT = ('session_id','episode_id','calibration_id','instruction','unit','split')
TIMES = tuple(k+s for k in CHANNELS for s in ('_us','_arrived_us')) + ('decision_us','command_us')
REQUIRED = set(TEXT+TIMES+('frame_id','joints','state','action','success'))


def example(broken=False):
    """Invented clock data to practice alignment. No videos, commands or identities from users."""
    for j in range(2):
        for frame in range(6):
            step = 1000000 + 33333*frame
            item = dict(session_id=f'demo-{j}',episode_id='000',calibration_id='example',
                        frame_id=frame,instruction='move red' if j==0 else 'move blue',
                        split='train' if j==0 else 'validation',success=(j==0),
                        joints=list(JOINTS),unit='example_only',
                        state=[0.,0.,0.,0.,0.,0.],action=[0.,0.,0.,0.,0.,0.],
                        front_us=step-18000,front_arrived_us=step-7000,
                        wrist_us=step-14000,wrist_arrived_us=step-4000,
                        state_us=step-5000,state_arrived_us=step-1000,
                        decision_us=step,command_us=step+3000)
            if broken:
                if (j,frame)==(0,2):
                    item['front_arrived_us']=step+2000
                if (j,frame)==(0,4):
                    item['wrist_us']=step-144000
                if (j,frame)==(1,3):
                    item['state']=item['state'][:5]
                if (j,frame)==(1,5):
                    item['split']='train'
            yield item


def unique(keys):
    obj=dict(keys)
    if len(obj)!=len(keys):
        raise ValueError('Duplicate JSON property')
    return obj


def rows(file):
    for line in file:
        try:
            yield json.loads(line,object_pairs_hook=unique)
        except (ValueError, RecursionError):
            yield None


def vector(v):
    try:
        return (isinstance(v,list) and len(v)==6 and all(
            type(x) in (int,float) and math.isfinite(x) for x in v))
    except OverflowError:
        return False


def describe(values):
    numbers=sorted(values)
    n=len(numbers)
    def quantile(p):
        return numbers[math.ceil(n*p)-1]/1000
    return dict(n=n,p50_ms=quantile(.5),p95_ms=quantile(.95),max_ms=numbers[-1]/1000)


def audit(stream,age_ms=None,skew_ms=None):
    """Report only counters, quantiles and row numbers. Never echo user-provided fields."""
    if any(x is not None and (not math.isfinite(x) or x<0) for x in (age_ms,skew_ms)):
        raise ValueError('Choose finite, nonnegative diagnostic limits')
    errors=Counter()
    examples={}
    times=defaultdict(list)
    repeats=Counter()
    bad=0
    total=0
    previous={}
    units=set()
    sessions={}
    episodes={}
    for total,r in enumerate(stream,1):
        issues=set()
        if r is None or not isinstance(r,dict) or not REQUIRED.issubset(r):
            issues.add('format_or_missing')
        elif (not all(isinstance(r[k],str) and r[k].strip() for k in TEXT) or
              type(r['success']) is not bool or r['split'] not in ('train','validation','test') or
              not all(type(r[k]) is int and 0<=r[k]<2**63 for k in ('frame_id',*TIMES))):
            issues.add('invalid_field')
        else:
            sid=r['session_id']
            ident=(sid,r['episode_id'])
            signature=tuple(r[k] for k in ('calibration_id','instruction','unit','split','success'))
            if sessions.setdefault(sid,r['split'])!=r['split']:
                issues.add('session_in_multiple_splits')
            if episodes.setdefault(ident,signature)!=signature:
                issues.add('episode_label_changed')
            if r['joints']!=list(JOINTS):
                issues.add('joint_order')
            if not vector(r['state']) or not vector(r['action']):
                issues.add('invalid_six_vector')
            units.add(r['unit'])
            if len(units)>1:
                issues.add('mixed_units')
            prev=previous.get(ident)
            expected=prev['frame_id']+1 if prev else 0
            if r['frame_id']!=expected:
                issues.add('frame_sequence')
            when=r['decision_us']
            if prev and (prev['decision_us']>=when or prev['command_us']>=r['command_us']):
                issues.add('control_clock')
            if r['command_us']<when:
                issues.add('command_before_decision')
            else:
                times['decision_to_command'].append(r['command_us']-when)
            for k in CHANNELS:
                capture,arrival=r[k+'_us'],r[k+'_arrived_us']
                if capture>arrival:
                    issues.add(k+'_clock')
                if arrival>when:
                    issues.add(k+'_unavailable')
                if prev:
                    old=prev[k+'_us']
                    if capture<old:
                        issues.add(k+'_backwards')
                    if capture==old:
                        repeats[k]+=1
                if capture<=arrival<=when:
                    times[k+'_age'].append(when-capture)
                    times[k+'_transport'].append(arrival-capture)
                    if age_ms is not None and when-capture>age_ms*1000:
                        issues.add(k+'_stale')
            skew=abs(r['front_us']-r['wrist_us'])
            times['camera_skew'].append(skew)
            if skew_ms is not None and skew>skew_ms*1000:
                issues.add('camera_skew')
            previous[ident]=r
        if issues:
            bad+=1
            for key in sorted(issues):
                errors[key]+=1
                if len(examples.setdefault(key,[]))<4:
                    examples[key].append(total)
    if total==0:
        errors['empty_file']=1
    return dict(records=total,flagged_records=bad,sessions=len(sessions),episodes=len(episodes),
                success_labels=sum(x[-1] for x in episodes.values()) if episodes and not bad else None,
                age_limit_ms=age_ms,skew_limit_ms=skew_ms,errors=dict(errors),sample_lines=examples,
                repeats=dict(repeats),timing={k:describe(v) for k,v in times.items()},
                note='Offline metadata check only. No motion, geometry or safety validation.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--sample',action='store_true',help='Print the invented practice JSONL')
    group.add_argument('--demo',choices=('clean','faults'))
    group.add_argument('--input',type=Path,help='One local UTF-8 JSON object per line')
    p.add_argument('--age-ms',type=float,help='Optional reason to flag old samples')
    p.add_argument('--skew-ms',type=float,help='Optional reason to flag image capture offset')
    a=p.parse_args()
    if a.sample:
        for r in example():
            print(json.dumps(r,ensure_ascii=False))
        return 0
    if a.demo:
        result=audit(example(a.demo=='faults'),a.age_ms,a.skew_ms)
    else:
        if not a.input.is_file():
            p.error('Expected a local JSONL file')
        with a.input.open(encoding='utf-8') as file:
            result=audit(rows(file),a.age_ms,a.skew_ms)
    print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
    return 1 if result['errors'] else 0


if __name__=='__main__':
    raise SystemExit(main())
