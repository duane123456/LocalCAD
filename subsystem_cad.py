"""Typed construction in a private SolidCraft document. No model-supplied code is executed."""
from pathlib import Path
import hashlib,json,math,re,shutil,subprocess as sp,sys
from engine import Engine,save,read
from native_session import unpack
from feedback import probe

from motion_bodies import movement,world
base=Path(__file__).resolve().parent
def require(ok,why):
    if not ok:raise ValueError(why)
def ident(name):
    require(isinstance(name,str) and re.fullmatch('[A-Za-z][A-Za-z0-9_]{0,36}',name),'Use a short alphanumeric ID')
    return name
def num(n):
    require(type(n) in (int,float) and math.isfinite(n) and abs(n)<=1e5,'Expected bounded number in mm')
    return n
def vec(x):
    require(isinstance(x,list) and len(x)==3,'3 numbers required')
    return list(map(num,x))
def add(a,b):return [x+y for x,y in zip(a,b)]
def frame(unit,prior):
    if not unit['needs']:return [0,0,0]
    for body in prior.values():
        if body['unit'] in unit['needs']:
            a,b,c,d,e,_=body['bounds']
            return [(a+d)/2,(b+e)/2,c]
    raise ValueError('Missing dependency frame')
def compile_unit(unit,design,prior):
    uid=ident(unit['id']);kind=unit['kind']
    parts=design['parts']
    require(isinstance(parts,list) and 1<=len(parts)<=16,'Use 1 to 16 parts per subsystem')
    names=[];ops=[]
    def emit(k,**kw):ops.append(k+'('+json.dumps(kw,separators=(',',':'))+');')
    owner='group_'+uid
    if kind=='base':
        require(not prior,'Only first unit may be the root')
        at=[0,0,0];parent=None
    else:
        ref=ident(design['reference'])
        eligible=[name for name,b in prior.items() if b['unit']==unit['mate']]
        matches=[k for k in eligible if k.lower()==ref.lower()]
        if len(matches)==1:ref=matches[0]
        elif ref.lower()==unit['mate'].lower() and len(eligible)==1:ref=eligible[0]
        require(ref in eligible,'Choose reference body from '+str(eligible))
        parent=prior[ref]['unit']
        require(parent==unit['mate'],'Reference must belong to the specified mate '+unit['mate']+'. Keep all requested dimensions.')
    at=frame(unit,prior)
    require('face' not in design and 'offset' not in design,'Use coordinates in supplied frame only, no face or offset')
    stock=None
    if 'stock' in unit:require(len(parts)==1,'Use one part for the catalog item')
    for p in parts:
        name=ident(p['id'])
        require(name.lower() not in {s.lower() for s in [*prior,*names]},'Part name already used')
        names.append(name)
        if 'stock' in unit:
            require('ops' not in p,'Do not change a stock part')
            r=p.get('rotation',[1,0,0,0,1,0,0,0,1])
            require(isinstance(r,list) and len(r)==9,'Rotation is a flat 9-value list')
            a,b,c,d,e,f,g,h,i=map(num,r)
            rows=[r[:3],r[3:6],r[6:9]]
            require(all(abs(sum(x*y for x,y in zip(u,v))-int(j==k))<1e-7 for j,u in enumerate(rows) for k,v in enumerate(rows))
                    and abs(a*(e*i-f*h)-b*(d*i-f*g)+c*(d*h-e*g)-1)<1e-7,'Only rigid rotations allowed')
            pos=add(at,vec(p['translation']))
            matrix=[x for row,t in zip(rows,pos) for x in [*row,t]]
            stock=dict(path=unit['stock'],name=name,matrix=matrix)
            continue
        require(1<=len(p['ops'])<=48,'Provide explicit solid operations')
        for j,row in enumerate(p['ops']):
            require(isinstance(row,list) and len(row)==8,'Each operation must have eight entries')
            op,shape,x,y,z,a,b,c=row
            require(op in (['new'] if j==0 else ['cut','join']),'First operation new, remaining cut or join')
            xyz=add(at,vec([x,y,z]))
            require(num(a)>0 and num(b)>0,'Use positive dimensions')
            if shape=='box':
                require(num(c)>0,'Box needs positive height')
                args=dict(corner=xyz,length=a,width=b,height=c)
            else:
                require(shape=='cyl' and c in ('X','Y','Z'),'cyl uses diameter, height, axis')
                args=dict(base=xyz,diameter=a,height=b,axis=c)
            if op=='new':args.update(operation='new',body_name=name)
            else:args.update(operation=op,targets=[name])
            emit('solid.'+('box' if shape=='box' else 'cylinder'),name=name+'_'+str(j+1),**args)
    if 'pose' in unit:
        from face_placement import place
        require(len(names)==1 and unit.get('connection')=='face','Frame requires a single face attachment')
        place(emit,names[0],unit['pose'],unit['ops'][0])
    emit('component.create',name=owner,parent='root',activate=False,grounded=kind=='base')
    emit('component.move_bodies',bodies=names,component=owner)
    link=dict(id=uid,kind=kind,parent=parent,parts=names,origin=at)
    if stock:link.update(stock=stock,stock_sha=unit['stock_sha'])
    if parent:
        gap=num(unit['gap_mm']) if kind in ('slider','revolute') else 0
        require(gap>=0 and (kind in ('slider','revolute') or gap==0),'Seats and fixed parts must touch. Use actual surface distance for running fit.')
        link.update(reference=ref,gap=gap)
        if kind!='seat':
            spec=dict(type=kind,a='group_'+parent,b=owner,name='link_'+uid)
            if kind in ('slider','revolute'):
                axis=vec(design['axis']);length=math.hypot(*axis);travel=num(design['travel'])
                require(length>0 and travel>0,'Provide joint axis and positive travel')
                axis=[x/length for x in axis]
                pt=add(at,vec(design['pivot']))
                spec.update(at=dict(occurrence=spec['a'],point=pt,z=axis),limits=[[0,travel]])
                link.update(axis=axis,travel=travel,pivot=pt)
            emit('joint.as_built',**spec)
    return '\n'.join(ops),link
def native(engine,method,**args):
    value=unpack(engine.call(method,**args))
    if not isinstance(value,dict) or value.get('error') or value.get('ok') is False:raise ValueError(str(value)[:500])
    return value
def verify_motion(d,links,joints):
    for link in links:
        if link['kind'] in ('base','seat'):continue
        candidates=[j for j in joints if j['name']=='link_'+link['id'] and j['type']==link['kind']]
        require(len(candidates)==1,'Joint missing or incorrect after reopen '+link['id'])
        if 'travel' not in link:continue
        jid=candidates[0]['id'];tag='drive-'+link['id']
        sweep={'joint':jid,'from':0,'to':link['travel']}
        proof=probe(d,d/'project/result.sc',sweep,tag,return_trip=link['kind']=='slider')
        save(d/(tag+'-audit.json'),proof)
        require(proof.get('drive_observed'),'Native drive did not move solids through requested range')
        poses=read(d/(tag+'.json'))
        moving={link['id']}
        for child in links:
            if child['parent'] in moving and child['kind']!='seat':moving.add(child['id'])
        intended={name for x in links if x['id'] in moving for name in x['parts']}
        if link['kind']=='slider':
            from funcad_evidence import slider_cycle
            proof['measured_cycle']=slider_cycle(poses,intended,link['axis'],link['travel'])
            save(d/(tag+'-audit.json'),proof)
        initial=world(poses[0])
        for idx in range(2,9,2):
            changes=movement(poses[0],poses[idx])
            if link['kind']=='revolute' and abs(link['travel']*(idx//2)/4%360)<1e-7:continue
            require({key[1] for key in changes}==intended,'Wrong bodies moved. Check component ownership.')
            current=world(poses[idx])
            if link['kind']=='slider':
                for key in changes:
                    for k in range(3):
                        require(abs(current[key][k][3]-initial[key][k][3]-link['axis'][k]*link['travel']*idx/8)<.005,'Wrong sliding displacement')
        cmd=d/(tag+'-sweep-input.json');out=d/(tag+'-sweep.json')
        save(cmd,{'commands':[{'command':'joint.sweep','params':dict(sweep,step=link['travel']/16,budget_s=30)}]})
        from engine import exe
        sp.run([str(exe.with_name('solidcraft.exe')),'--cli','run',str(cmd),'--in',str(d/'project/result.sc'),'--quiet','--results','--json-out',str(out)],cwd=d/'project',capture_output=True,creationflags=sp.CREATE_NO_WINDOW,timeout=55,check=True)
        r=read(out)[0]
        require(not any(r.get(n) for n in ['error','stopped_by','budget_exceeded']) and r.get('stopped_at') is None and r.get('pairs',0)>0 and len(r['samples'])>=17 and abs(r['samples'][-1]['value']-link['travel'])<.001,'Sweep stopped or incomplete')
