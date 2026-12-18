"""Direct axis profiles, plates and one rigid rotor. Distances in millimetres."""
from pathlib import Path
import json,shutil,hashlib,subprocess as sp
from engine import Engine,read,save
from subsystem_cad import compile_unit,num,ident,require,native,world,base
import numpy as np
from rotary_keys import key_operations,box
import os, sys
RUNTIME = os.environ.get("LOCALCAD_CAD_PYTHON", sys.executable)

def compile_rotary(design,stock):
    z=num(design['axis_height'])
    require(z>0,'The rotation axis must clear the base')
    groups=dict(fixed=[],rotating=[]);seen={'stock'}
    def add(name,mode,ops):
        require(ident(name).lower() not in seen and mode in groups,'Duplicate ID or invalid rigid group')
        groups[mode].append(dict(id=name,ops=ops));seen.add(name.lower())
    def tube(op,a,b,d,y=0,h=z):
        require(num(b)>num(a) and num(d)>0,'Positive section length and diameter required')
        return [op,'cyl',a,y,h,d,b-a,'X']
    a,b,w,t=map(num,design['base'])
    add('Base','fixed',[['new','box',a,-w/2,-t,b-a,w,t]])
    for k,a,b,w,h,bore,drill in design['plates']:
        a,b,w,h,bore=map(num,(a,b,w,h,bore))
        require(0<=bore<min(w,2*z,2*(h-z)) or bore==0,k+' bore breaks outside plate')
        ops=[['new','box',a,-w/2,0,b-a,w,h]]
        if bore:ops.append(tube('cut',a-1,b+1,bore))
        require(type(drill)==bool,'Use a boolean hole pattern selection')
        if drill:
            require(abs(a)<1e-5,'Stock mounting face is at X=0')
            for (y,dz),dia in stock['dimensions']['holes']:
                require(abs(y)+dia/2<w/2 and dia/2<z+dz<h-dia/2 and np.hypot(y,dz)>(bore+dia)/2,'Stock hole outside plate material')
                ops.append(tube('cut',a-1,b+1,dia,y,z+dz))
        add(k,'fixed',ops)
    for k,mode,sections in design['rounds']:
        ops=[];cuts=[]
        for a,b,outer,inner in sections:
            require(0<=num(inner)<num(outer),k+' requires bore smaller than outer diameter')
            if ops:require(abs(last-a)<1e-6 and min(outer,od)>max(inner,di),k+' section disconnected')
            ops.append(tube('join' if ops else 'new',a,b,outer))
            if inner:cuts.append(tube('cut',a,b,inner))
            last,od,di=b,outer,inner
        if k in design.get('patterns',{}):
            count,hole=design['patterns'][k]
            pitch=(outer+inner)/4
            require(1<count<=24 and 0<hole<min((outer-inner)/2,2*pitch*np.sin(np.pi/count)),k+' hole pattern cuts through a wall or itself')
            for phi in np.arange(count)*2*np.pi/count:
                cuts.append(tube('cut',a-1,b+1,hole,float(pitch*np.cos(phi)),float(z+pitch*np.sin(phi))))
        add(k,mode,ops+cuts+list(key_operations(design,k,z)))
    for k in design.get('keys',[]):add(k['id'],'rotating',[box(k,z)])
    for k,mode,x,X,y,Y,h,H in design.get('boxes',[]):
        add(k,mode,[['new','box',x,y,h,X-x,Y-y,H-h]])
    require(groups['rotating'],'Missing rotating group')
    u=stock['unit']
    code,mount=compile_unit(u,dict(parts=[dict(id='Stock',translation=[u['translation'][0],u['translation'][1],z+u['translation'][2]],rotation=u['rotation'])]),{})
    code=code.replace('group_Stock','group_fixed')
    fixed,_=compile_unit(dict(id='fixed',kind='base',needs=[]),dict(parts=groups['fixed']),{})
    rotor,_=compile_unit(dict(id='rotating',kind='base',needs=[]),dict(parts=groups['rotating']),{})
    # Move the inserted body into the same fixed component after it has been created.
    script=fixed+'\n'+code.splitlines()[-1]+'\n'+rotor.replace('"grounded":true','"grounded":false')
    spec=dict(type='revolute',a='group_fixed',b='group_rotating',name='Drive',at=dict(occurrence='group_fixed',point=[0,0,z],z=[1,0,0]))
    script+='\njoint.as_built('+json.dumps(spec)+');'
    return script,mount,{k:[v['id'] for v in items] for k,items in groups.items()}

def build(d,design,stock,*,stock_source):
    script,mount,groups=compile_rotary(design,stock)
    p=d/'project';p.mkdir()
    item=mount['stock']
    path=Path(stock_source).resolve(strict=True)
    require(path.name==item['path'] and path.suffix.lower() in ('.step','.stp')
            and hashlib.sha256(path.read_bytes()).hexdigest()==mount['stock_sha'],
            'Explicit local stock file does not match the survey')
    shutil.copyfile(path,p/path.name)
    if design.get('keys'):
        save(d/'survey-input.json',stock)
        with (d/'partition.log').open('w') as log:
            sp.run([RUNTIME,base/'rotary_output.py',p],check=True,stdout=log,stderr=sp.STDOUT,timeout=120,creationflags=sp.CREATE_NO_WINDOW)
        item=dict(path='Housing.step',name='Housing',matrix=[1,0,0,0,0,1,0,0,0,0,1,design['axis_height']])
    e=Engine(p)
    try:
        require(not native(e,'inspect_design').get('bodies'),'Expected empty document')
        report=native(e,'call_command',id='file.insert_step',params=item)
        save(d/'import.json',report)
        name,=report['created_bodies']
        require(name not in groups['fixed']+groups['rotating'],'Stock name collision')
        groups['fixed'].append(name)
        script=script.replace('["Stock"]',json.dumps([name]))
        if design.get('keys'):
            second=native(e,'call_command',id='file.insert_step',params=dict(item,path='Output.step',name='Output'))
            save(d/'output.json',second)
            tail,=second['created_bodies']
            require(tail not in groups['fixed']+groups['rotating'],'Output name collision')
            groups['rotating'].append(tail)
            move='component.move_bodies('+json.dumps(dict(bodies=[tail],component='group_rotating'))+');'
            script=script.replace('joint.as_built(',move+'\njoint.as_built(')
        save(d/'groups.json',groups)
        (d/'operations.ts').write_text(script,encoding='utf8')
        save(d/'native.json',native(e,'run_script',source=script))
        info=native(e,'inspect_design',measure=True,limit=100);save(d/'geometry.json',info)
        expected={b['name']:dict(bounds=b['bbox']['min']+b['bbox']['max'],volume=b['volume_mm3']) for b in info['bodies']}
        require(sorted(expected)==sorted(groups['fixed']+groups['rotating']),'Body inventory changed')
        save(d/'expected.json',expected)
        native(e,'save',path='result.sc',overwrite=False)
        native(e,'export',path='result.step',format='step')
    finally:e.close()
    return groups


def verify_contact_scope(d,s,design):
    contact=s.get('touching_at_start')
    if not contact:return
    require(design.get('keys') and len(contact)==1 and set(contact[0])=={'group_rotating:1','group_fixed:1'},'Unexpected initial contact')
    # Native sweep skips an entire rigid pair already in contact. The exact
    # cylindrical envelopes must have been checked for this specific export.
    report=read(d/'step-check.json')
    require(report['step_sha']==hashlib.sha256((d/'project/result.step').read_bytes()).hexdigest()
            and report['model_sha']==hashlib.sha256((d/'project/result.sc').read_bytes()).hexdigest()
            and report['errors']==[] and report['swept']['errors']==[]
            and report['swept']['minimum_mm']>=min(design['axial'],design['radial'])-.002
            and report['swept']['pairs']>0,'Unverified initial contact')

def verify_drive(d,groups,design):
    p=d/'project'
    e=Engine(p)
    try:
        native(e,'open',path='result.sc')
        def cmd(id,**params):return native(e,'call_command',id=id,params=params)
        js=cmd('joint.list');save(d/'joints.json',js)
        require(len(js['joints'])==1 and not js.get('floating'),'Wrong joint count or floating component')
        s=cmd('joint.sweep',**{'joint':'Drive','from':0,'to':360,'step':2,'budget_s':60})
        save(d/'sweep.json',s)
        print('sweep',len(s['samples']),s.get('pairs'),s.get('stopped_at'),str(s.get('stopped_by'))[:210],flush=True)
        verify_contact_scope(d,s,design)
        require(len(s['samples'])==181 and not any(s.get(k) for k in ('error','stopped_by','budget_exceeded')) and s.get('stopped_at') is None and s.get('pairs',0)>0 and np.allclose([row['value'] for row in s['samples']],np.arange(0,361,2)),'Incomplete contact sweep')
        def pose():return {k[1]:np.asarray(v) for k,v in world(cmd('component.list',compact=True,bodies=True)).items()}
        initial=pose();require(set(initial)==set(groups['fixed']+groups['rotating']),'Body coverage mismatch')
        states=[]
        for deg in range(0,361,6):
            reply=cmd('joint.drive',joint='Drive',value=deg)
            require(abs(reply['values'][0]['value']-deg)<.001 and not any(reply.get(k) for k in ('held','errors','conflicts','stopped_by_contact','stopped_by_loop')),'Native rotation did not reach target')
            angle=np.radians(deg);c=np.cos(angle);sine=np.sin(angle);z=design['axis_height']
            expected=np.array([[1,0,0,0],[0,c,-sine,sine*z],[0,sine,c,z*(1-c)],[0,0,0,1]])
            current=pose()
            require(current.keys()==initial.keys(),'Missing body during rotation')
            rel={k:v@np.linalg.inv(initial[k]) for k,v in current.items()}
            for k,m in rel.items():
                require(np.max(abs(m-(expected if k in groups['rotating'] else np.eye(4))))<.001,f'Unexpected world transform {k} at {deg}')
            states.append(dict(angle=deg,transforms={k:m.tolist() for k,m in rel.items()}))
        save(d/'motion.json',states)
    finally:e.close()


def evaluate(d,design,stock,*,stock_source):
    save(d/'design.json',design)
    groups=build(d,design,stock,stock_source=stock_source)
    with (d/'checker.log').open('w') as log:
        process=sp.run([RUNTIME,base/'rotary_check.py',d],stdout=log,stderr=sp.STDOUT,
                               timeout=180,creationflags=sp.CREATE_NO_WINDOW)
    report=d/'step-check.json'
    if process.returncode and report.is_file():
        raise ValueError('STEP geometry failed: '+str(read(report)['errors'])[:500])
    process.check_returncode()
    require(report.is_file() and read(report)['errors']==[],'No complete STEP evidence')
    verify_drive(d,groups,design)
    return d
