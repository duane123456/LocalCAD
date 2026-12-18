import hashlib
from engine import read
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def expected(plan,connections):
    ports=connections.get('ports',{})
    units=plan['units'];entries={};contacts=[];drives=[];holes=[]
    for u in units:
        k=u['id'];parent=u.get('mate')
        p=ports.get(k,{})
        entry=dict(kind=u['kind'],parent=parent,connection=u.get('connection'),stock=bool(u.get('stock')))
        if u['kind'] in ('slider','revolute'):
            entry.update({field:u[field] for field in ('pivot','axis','travel','gap_mm')})
        if 'stop_gap_mm' in u:
            if u['kind']!='slider' or u.get('connection')!='sleeve':raise ValueError('Expected a guided slider')
            entry['stop_gap_mm']=u['stop_gap_mm']
        entries[k]=entry
        if not parent:continue
        if parent not in entries:raise ValueError('Unresolved parent '+parent)
        contacts.append(dict(a=parent,b=k,gap=u.get('gap_mm',0)))
        if not p:continue
        main=ports[parent];typ=entry['connection']
        if typ=='mount':
            axis='XYZ'.index(p['axis'])
            for (x,y),diameter in main['holes']:
                center=[0,0,0];center[(axis+1)%3]=x;center[(axis+2)%3]=y
                holes.append(dict(a=parent,b=k,axis=axis,center=center,diameter=diameter,thickness=p['size'][2]))
        if typ in ('insert','sleeve'):
            if typ=='insert':
                if p.get('auxiliary_fit'):
                    second=p['auxiliary_fit']
                    contacts.append(dict(a=second['parent'],b=k,gap=second['radial_gap']))
                    entry['auxiliary_fit']=second
                fit=p['fit']
                entry['bearing']=dict(bore=fit['bore'],shaft=fit['od'],engagement=fit['length'],inner=parent,outer=k)
            else:
                entry['bearing']=dict(bore=p['bore'],shaft=main['journal'][0],engagement=p['engagement'],inner=k,outer=parent)
            if 'bearing' in entry and 'axis' not in entry:
                axis='XYZ'.index(p['axis']);entry['axis']=[int(i==axis) for i in range(3)]
                pivot=[0,0,0]
                for j,x in enumerate(p['center']):pivot[(axis+j+1)%3]=x
                entry['pivot']=pivot
            if p.get('on') and ports[p['on']]['shape']=='stock':
                drives.append(dict(a=p['on'],b=k,shaft=ports[p['on']]['journal'][0],bore=p['bore'],engagement=p['engagement']))
    return dict(version=1,units=entries,contacts=contacts,stock_interfaces=drives,patterns=holes,
                limit=plan.get('maximum_xyz'),required_turn=any(u.get('travel',0)>=360 and u['kind']=='revolute' for u in units))

def freeze(root,plan,save):
    target=root/'expected-interfaces.json'
    source=root/'connections.json'
    expected_value=expected(plan,read(source) if source.exists() else {})
    expected_value['plan_sha256']=digest(root/'plan.json')
    checklist=root/'tasks.json'
    if checklist.exists():
        tasks=read(checklist)['tasks']
        if [task['id'] for task in tasks]!=list(expected_value['units']):raise ValueError('Checklist and assembly differ')
        for task in tasks:
            u=expected_value['units'][task['id']]
            if task.get('parent') and task['parent']!=u['parent']:raise ValueError('Wrong mating parent for '+task['id'])
            if task.get('motion') in ('revolute','slider') and (task['motion']!=u['kind'] or task.get('travel',u.get('travel'))!=u.get('travel')):
                raise ValueError('Changed motion for '+task['id'])
        expected_value['checklist_sha256']=digest(checklist)
    if target.exists():
        if read(target)!=expected_value:raise ValueError('Interface contract changed after being frozen')
    else:save(target,expected_value)
    return target
