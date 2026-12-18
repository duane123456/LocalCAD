"""Standalone CadQuery STEP verification. Reads local evidence, never model code."""
import sys,hashlib,json,math,itertools
from pathlib import Path
import cadquery as cq
import numpy as np
from motion_bodies import world

def read(f):return json.loads(f.read_text(encoding='utf-8-sig'))
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def measured_bounds(s):
    b=s.BoundingBox()
    return np.array([b.xmin,b.ymin,b.zmin,b.xmax,b.ymax,b.zmax])
def cylinder_faces(body):
    for face in body.Faces():
        if face.geomType()!='CYLINDER':continue
        geo=face._geomAdaptor().Cylinder()
        yield geo.Radius()*2,np.array(geo.Axis().Direction().Coord()),np.array(geo.Location().Coord()),face
def find_cyl(cyls,ax,center,d,minimum=False):
    matches=[]
    for dia,axis,p,face in cyls:
        if (dia<d-.005 if minimum else abs(dia-d)>.005):continue
        if abs(axis@ax)<1-1e-7 or np.linalg.norm(np.cross(center-p,ax))>.005:continue
        bb=measured_bounds(face)
        k=int(np.argmax(abs(ax)))
        matches.append((dia,bb[k],bb[k+3]))
    merged=[]
    for d,a,b in sorted(matches):
        if merged and abs(d-merged[-1][0])<1e-5 and a<=merged[-1][2]+1e-5:
            merged[-1]=(d,merged[-1][1],max(b,merged[-1][2]))
        else:merged.append((d,a,b))
    return merged
def mate_survey(inner,outer,cyls_in,cyls_out,spec,axis,pivot):
    a=np.asarray(axis,dtype=float);a/=np.linalg.norm(a);o=np.asarray(pivot)
    k=int(np.argmax(abs(a)))
    if abs(a[k])<.999999:return None
    u=np.eye(3)[(k+1)%3];v=np.cross(a,u)
    pairs=[(max(lo,z),min(hi,w),di,do) for di,lo,hi in find_cyl(cyls_in,a,o,spec['bore'])
           for do,z,w in find_cyl(cyls_out,a,o,spec['shaft']) if min(hi,w)>max(lo,z)]
    if not pairs:return None
    lo,hi,di,do=max(pairs,key=lambda x:x[1]-x[0])
    gap=(di-do)/2
    # Probe both sides of the actual cylinder. A feature label alone is insufficient.
    ok=0
    for part in (.25,.75):
        pt=o.astype(float).copy();pt[k]=lo+(hi-lo)*part
        for theta in np.arange(8)*math.pi/4:
            vec=u*math.cos(theta)+v*math.sin(theta)
            probe=lambda b,r:b.isInside(tuple(pt+vec*r),1e-5)
            if probe(inner,di/2+.035) and not probe(inner,di/2-.035) and probe(outer,do/2-.035) and not probe(outer,do/2+.035):
                ok+=1
    return dict(clearance_mm=round(gap,6),engagement_mm=round(float(hi-lo),5),wall_probes=ok,probes=16)
def pose_error(data,link,moving):
    before=world(data[0]);errors=[]
    axis=np.array(link['axis'],float);axis/=np.linalg.norm(axis)
    pivot=np.array(link['pivot'])
    for i in range(1,5):
        current=world(data[2*i])
        if current.keys()!=before.keys():return 1e6
        amount=link['travel']*i/4
        T=np.eye(4)
        if link['kind']=='revolute':
            theta=math.radians(amount);x,y,z=axis
            W=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
            T[:3,:3]+=math.sin(theta)*W+(1-math.cos(theta))*W@W
            T[:3,3]=pivot-T[:3,:3]@pivot
        else:T[:3,3]=amount*axis
        for key,value in before.items():
            ideal=T@value if key[1] in moving else np.array(value)
            errors.append(np.max(abs(np.asarray(current[key])-ideal)))
    return float(max(errors))
def pivot_evidence(shapes, joint):
    """Look for a cylindrical pin and mating wall on two connected solids."""
    names=[joint['mate'],joint['id']]
    if any(k not in shapes for k in names):return None
    axis=np.array(joint['axis'],float);axis/=np.linalg.norm(axis)
    pivot=np.array(joint['pivot'],float)
    cyl={k:list(cylinder_faces(shapes[k])) for k in names}
    fits=[]
    for a,b in [names,names[::-1]]:
        for bore in set(c[0] for c in cyl[a]):
            for pin in set(c[0] for c in cyl[b]):
                gap=(bore-pin)/2
                if gap<-.001 or ('gap_mm' in joint and abs(gap-joint['gap_mm'])>.005):continue
                m=mate_survey(shapes[a],shapes[b],cyl[a],cyl[b],dict(bore=bore,shaft=pin),axis,pivot)
                if m and m['wall_probes']==16 and m['engagement_mm']>.01:
                    fits.append(dict(m,pin=b,hole=a,pin_diameter_mm=round(pin,5)))
    return max(fits,key=lambda v:v['engagement_mm'],default=None)

def preview_pivots(step,manifest):
    solids=cq.importers.importStep(str(step)).solids().vals()
    bodies=manifest['bodies']
    props=[(s,s.Volume(),measured_bounds(s)) for s in solids]
    errors=[];shapes={};used=set();evidence={}
    if len(solids)!=len(bodies):
        errors.append(f'{len(solids)} separate solids for {len(bodies)} parts. Each part must be connected.')
    for key,b in bodies.items():
        hits=[i for i,(s,v,bb) in enumerate(props) if abs(v-b['volume_mm3'])<=max(.02,abs(v)*1e-5)
              and np.max(abs(bb-b['minmax_XYZ_mm']))<.015]
        if len(hits)!=1 or hits[0] in used or not solids[hits[0]].isValid():
            errors.append(key+' could not be matched to one valid solid. Check for detached features.')
        else:
            used.add(hits[0]);shapes[key]=solids[hits[0]]
    for j in manifest['pivots']:
        label=j['mate']+'/'+j['id']
        m=pivot_evidence(shapes,j)
        evidence[label]=m
        if any(k not in shapes for k in (j['mate'],j['id'])):
            errors.append(label+' unresolved joint. Resolve the disconnected or unmatched component first.')
            continue
        from funcad_evidence import surface_pairs,pair_error
        pairs=surface_pairs(shapes[j['mate']],shapes[j['id']],j)
        why=pair_error(pairs,j,m)
        if why:
            errors.append(f"{label} at {j['pivot']}: {why}")
            evidence[label]=None
        else:m['surface_pair_verified']=True
    return dict(errors=errors,pivots=evidence)

def check_slider(test,k,u,shapes,moving):
    """Probe exported material outside the joint's software limits."""
    gap=u['stop_gap_mm'];axis=np.array(u['axis'],float)
    axis/=np.linalg.norm(axis)
    fit=u['bearing'];guide=shapes[fit['outer']]
    for label,amount,sign in [('home',0,-1),('end',u['travel'],1)]:
        def shift(distance):return shapes[k].translate(tuple(axis*(amount+distance*sign)))
        part=shift(0)
        m=mate_survey(part,guide,list(cylinder_faces(part)),list(cylinder_faces(guide)),fit,axis,u['pivot'])
        test('motion',k+' guided at '+label,m and m['wall_probes']==16 and
             abs(m['clearance_mm']-u['gap_mm'])<.005 and m['engagement_mm']>=fit['engagement']-.005,measured=m)
        before,at,after=shift(gap-.01),shift(gap),shift(gap+.01)
        stops=[];clear=True
        for name,body in shapes.items():
            if name in moving:continue
            if before.intersect(body).Volume()>1e-6 or at.intersect(body).Volume()>1e-6:clear=False
            if at.distance(body)<1e-5 and after.intersect(body).Volume()>1e-6:stops.append(name)
        test('motion',k+' material stop at '+label,clear and stops,contact=stops,gap_mm=gap,probe_mm=.01)

def check(root,contract,step):
    state=read(root/'state.json')
    last=(root/state['file']).parent.parent
    expected=read(contract);units=expected['units'];tests=[];missing=[]
    def test(area,key,ok,**observed):
        tests.append(dict(area=area,check=key,passed=bool(ok),observed=observed))
    test('interface','frozen plan',sha(root/'plan.json')==expected['plan_sha256'])
    test('interface','saved CAD',sha(root/state['file'])==state['cad_hash'])
    names={u['id']:u['parts'][0] for u in state['links'] if len(u['parts'])==1}
    test('interface','unit coverage',set(names)==set(units) and len(names)==len(state['bodies']))
    solids=cq.importers.importStep(str(step)).solids().vals()
    test('geometry','STEP solids',len(solids)==len(names),count=len(solids))
    props=[(s,s.Volume(),measured_bounds(s)) for s in solids]
    shapes={};cyls={};used=set()
    for uid,n in names.items():
        b=state['bodies'][n]
        hits=[i for i,(_,v,bb) in enumerate(props) if abs(v-b['volume'])<=max(.02,abs(v)*1e-5) and np.max(abs(bb-b['bounds']))<.015]
        if len(hits)!=1 or hits[0] in used:
            test('geometry',uid+' unique body match',False,candidates=len(hits));continue
        used.add(hits[0])
        s,v,bb=props[hits[0]]
        test('geometry',uid+' solid',v>0 and s.isValid(),volume_mm3=round(v,4))
        shapes[uid]=s;cyls[uid]=list(cylinder_faces(s))
    if props:
        bbox=np.array([item[2] for item in props])
        span=bbox[:,3:].max(0)-bbox[:,:3].min(0)
        limit=expected.get('limit')
        test('geometry','envelope',not limit or np.all(span<=np.array(limit)+.01),mm=span.round(5).tolist())
    # Preserve the native kernel's exact checks as a separate gate.
    joint,_,interference=read(last/'result.checks.json')
    test('geometry','native rebuild and interference',read(last/'result.rebuild.json')['clean'] and
         interference.get('count')==0 and not any(interference.get(k) for k in ('truncated','budget_exceeded','pairs_not_checked','unchecked','skipped_pairs','pairs_excluded')))
    test('motion','joint and constraint health',not joint.get('errors') and not joint.get('conflicts'))
    if expected.get('required_turn'):
        test('motion','required revolution',any(u['kind']=='revolute' and u['travel']>=360 for u in units.values()))
    for mate in expected['contacts']:
        a,b=mate['a'],mate['b']
        if a not in shapes or b not in shapes:continue
        d=shapes[a].distance(shapes[b])
        test('constraint',a+' to '+b+' separation',abs(d-mate['gap'])<.01,expected_mm=mate['gap'],actual_mm=round(d,6))
    for hole in expected['patterns']:
        i,j=hole['a'],hole['b']
        if i not in shapes or j not in shapes:continue
        ax=np.eye(3)[hole['axis']];p=np.array(hole['center'])
        a=find_cyl(cyls[i],ax,p,hole['diameter']);b=find_cyl(cyls[j],ax,p,hole['diameter'],True)
        clear=any(abs(hi)<.005 and lo<-.05 for _,lo,hi in a) and any(abs(lo)<.005 and hi>=hole['thickness']-.005 for _,lo,hi in b)
        test('constraint',j+' aligned through hole',clear,center=hole['center'])
    for k,u in units.items():
        l=next((r for r in state['links'] if r['id']==k),None)
        test('interface',k+' parent and joint',l and l['kind']==u['kind'] and l['parent']==u['parent'])
        if u['kind'] in ('revolute','rigid','slider'):
            test('interface',k+' native joint',len([j for j in joint['joints'] if j['name']=='link_'+k and j['type']==u['kind']])==1)
        if 'bearing' in u:
            fit=u['bearing'];a,b=fit['inner'],fit['outer']
            if a not in shapes or b not in shapes:continue
            m=mate_survey(shapes[a],shapes[b],cyls[a],cyls[b],fit,u['axis'],u['pivot'])
            test('constraint',k+' engaged bearing',m and m['wall_probes']==16 and abs(m['clearance_mm']-u.get('gap_mm',0))<.005
                 and m['engagement_mm']>=fit['engagement']-.01,measured=m)
        if 'travel' not in u:continue
        moving={k}
        for name,item in units.items():
            if item['parent'] in moving and item['kind']!='seat':moving.add(name)
        if 'stop_gap_mm' in u:
            if len(shapes)!=len(units) or moving!={k}:test('motion',k+' stop audit coverage',False)
            else:check_slider(test,k,u,shapes,moving)
            missing.append(k+' stop fastening and load capacity unverified.')
        poses=last/('drive-'+k+'.json')
        sweep=last/('drive-'+k+'-sweep.json')
        if not poses.exists() or not sweep.exists():
            test('motion',k+' movement evidence',False);continue
        frames=read(poses)
        targets={names[n] for n in moving if n in names}
        if u['kind']=='slider':
            from funcad_evidence import slider_cycle
            try:measure=slider_cycle(frames,targets,u['axis'],u['travel'])
            except (ValueError,KeyError,TypeError) as e:test('motion',k+' completed cycle',False,reason=str(e))
            else:test('motion',k+' completed cycle',bool(measure),bodies=measure)
        error=pose_error(frames,u,targets)
        test('motion',k+' quarter poses',error<.001,max_transform_error=round(error,7))
        r=read(sweep)[0];values=[x['value'] for x in r.get('samples',[])]
        test('motion',k+' full sweep',not any(r.get(q) for q in ['error','budget_exceeded','stopped_by']) and r.get('stopped_at') is None and r.get('pairs',0)>0
             and len(values)>=17 and abs(values[0])<.001 and abs(values[-1]-u['travel'])<.001 and all(a<b for a,b in zip(values,values[1:])),samples=len(values))
        if u['kind']=='revolute':missing.append(k+' axial retention has no verified retaining feature.')
    for pair in expected['stock_interfaces']:
        a,b=pair['a'],pair['b']
        if a not in shapes or b not in shapes:continue
        d=shapes[a].distance(shapes[b])
        fit=mate_survey(shapes[b],shapes[a],cyls[b],cyls[a],pair,units[b]['axis'],units[b]['pivot'])
        test('constraint',a+' nested in '+b,fit and fit['engagement_mm']>=pair['engagement']-.01 and fit['wall_probes']>=12 and abs(fit['clearance_mm']-(pair['bore']-pair['shaft'])/2)<.005,measured=fit)
        if d>.005:missing.append(f'{a} and {b} are separated by {d:.4f} mm. No direct torque path through this interface.')
        else:missing.append(f'{a} and {b} touch. Torque transfer is unverified.')
    if any(u['kind']=='rigid' for u in units.values()):missing.append('Rigid CAD joints do not establish physical fastening.')
    return dict(cadquery=cq.__version__,step_sha256=sha(step),contract_sha256=sha(contract),
        geometric_checks_pass=all(t['passed'] for t in tests),engineering_validated=False,
        checks=tests,open_requirements=missing)
if __name__=='__main__':
    if sys.argv[1]=='--preview-pivots':
        step,manifest,out=map(Path,sys.argv[2:])
        out.write_text(json.dumps(preview_pivots(step,read(manifest)),allow_nan=False),encoding='utf8')
        sys.exit(0)
    root,contract,step,out=map(Path,sys.argv[1:])
    audit=check(root,contract,step)
    out.write_text(json.dumps(audit,indent=2,allow_nan=False),encoding='utf8')
