"""Check the reopened STEP independently of the SolidCraft tessellation."""
from verify_interfaces import measured_bounds,cq,np,find_cyl,cylinder_faces,read
import itertools,sys,json
from pathlib import Path
import hashlib

def check(ok,reason):
    if not ok:raise ValueError(reason)

def inspect(d):
    data=read(d/'design.json')
    expected=read(d/'expected.json')
    groups=read(d/'groups.json')
    vendor=groups['fixed'][-1]
    check(Path(data['file']).name==data['file'],'Invalid stock path')
    stock=d/'project'/data['file']
    check(hashlib.sha256(stock.read_bytes()).hexdigest()==data['stock_sha'],'Stock reference changed')
    raw,=cq.importers.importStep(str(d/'project'/data['file'])).solids().vals()
    rawv=raw.Volume(1e-7);output=None
    if data.get('keys'):
        output=groups['rotating'][-1]
        partition=read(d/'partition.json')
        check(abs(sum(partition['volumes'])-rawv)<.01,'Stock split changed volume')
    solids=cq.importers.importStep(str(d/'project/result.step')).solids().vals()
    check(len(solids)==len(expected),'Wrong solid count')
    props=[(s,measured_bounds(s),s.Volume(1e-7)) for s in solids]
    shapes={};report={};inertia=0
    for k,b in expected.items():
        v0=rawv if k==vendor else b['volume']
        if output and k in (vendor,output):v0=partition['volumes'][int(k==output)]
        matches=[(s,v) for s,bb,v in props if max(abs(bb-b['bounds']))<.002 and abs(v-v0)<max(.01,v*.00001)]
        check(len(matches)==1,'No unique volume and bounds match for '+k)
        s,v=matches[0]
        check(s.isValid() and s not in shapes.values(),'Invalid or reused solid '+k)
        shapes[k]=s
        report[k]=dict(volume=v,reference_volume=v0)
        if k in groups['rotating']:
            c=s.Center()
            inertia+=cq.Shape.matrixOfInertia(s)[0][0]+v*(c.y**2+(c.z-data['axis_height'])**2)
    contacts=[];gaps=[];errors=[]
    for k,j in itertools.combinations(shapes,2):
        b,c=[expected[x]['bounds'] for x in (k,j)]
        p,q=shapes[k],shapes[j]
        overlap=min(min(b[i+3],c[i+3])-max(b[i],c[i]) for i in range(3))
        v=p.intersect(q).Volume() if overlap>=-.002 else 0
        check(np.isfinite(v),'Boolean intersection failed')
        if abs(v)>.0001:errors.append([k,j,'overlap mm3',v])
        if output and {k,j}=={vendor,output}:
            check(p.distance(q)<.001,'Stock seam is open')
            continue
        if (k in groups['fixed']) != (j in groups['fixed']):
            gap=-overlap if overlap < -max(data['axial'],data['radial'])-.01 else p.distance(q)
            gaps.append([gap,k,j])
            if not gap>=min(data['radial'],data['axial'])-.002:errors.append([k,j,'running gap mm',gap])
        elif overlap>=-.002 and p.distance(q)<.001:contacts.append([k,j])
    for parts in groups.values():
        linked={parts[0]}
        for _ in parts:
            for pair in contacts:
                if linked.intersection(pair):linked.update(pair)
        if set(parts)-linked:errors.append(['detached',sorted(set(parts)-linked)])
    measured=[]
    def verify(part,a,b,d,y=0,z=0):
        matches=find_cyl(list(cylinder_faces(shapes[part])),np.array([1.,0,0]),np.array([0,y,z+data['axis_height']]),d)
        if not any(l<=a+.002 and r>=b-.002 for _,l,r in matches):
            errors.append([part,'missing cylindrical interface',a,b,d,y,z])
        else:measured.append([part,d,a,b,y,z])
    for k,a,b,_,_,bore,drill in data['plates']:
        verify(k,a,b,bore)
        if drill:
            for (y,z),dia in data['holes']:
                verify(k,a,b,dia,y,z)
                holes=find_cyl(list(cylinder_faces(shapes[vendor])),np.array([1.,0,0]),np.array([0,y,z+data['axis_height']]),dia)
                check(any(l<-.002 and abs(r)<.002 for _,l,r in holes),'Mounting hole missing on stock face')
    if data['connection']:
        c=data['connection']
        verify(output or vendor,c['journal_start'],c['journal_end'],c['journal_diameter'])
    for k,_,sections in data['rounds']:
        if k in data['patterns']:
            count,hole=data['patterns'][k]
            a,b,outer,inner=sections[0]
            pitch=(outer+inner)/4
            for phi in np.arange(count)*2*np.pi/count:
                verify(k,a,b,hole,pitch*np.cos(phi),pitch*np.sin(phi))
        for a,b,outer,inner in sections:
            verify(k,a,b,outer)
            if inner:verify(k,a,b,inner)
    drive=dict(scope='No positive torque path verified');swept=None
    if output:
        from rotary_probe import test_path,envelopes
        drive=test_path(data,groups,shapes)
        swept=envelopes(data,groups,shapes)
        errors.extend(drive['errors']+swept['errors'])
    def digest(name):return hashlib.sha256((d/'project'/name).read_bytes()).hexdigest()
    result=dict(model_sha=digest('result.sc'),step_sha=digest('result.step'),drive=drive,swept=swept,parts=report,contact_pairs=contacts,errors=errors,interfaces=measured,
                dynamic_gap_lower_bounds_mm=sorted(gaps),inertia_mm5=inertia)
    (d/'step-check.json').write_text(json.dumps(result,indent=2))
    print(len(report),'solids',len(measured),'interfaces',sorted(gaps)[:4],str(errors)[:400])
    check(not errors,'Unresolved STEP fit. Check step-check.json.')
if __name__=='__main__':inspect(Path(sys.argv[1]))
