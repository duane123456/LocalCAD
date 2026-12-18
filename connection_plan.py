import face_placement,coaxial
def register(ports,units):
    out={}
    for u in units:
        name=u['id'];p=ports[name]
        connectors=[]
        if p['shape']=='stock':
            if not any(i.get('mate')==name and i.get('connection')=='mount' for i in units):
                connectors.append('mount')
        else:
            connectors+=['end','top','bottom','receiver']
            if p['shape']=='box':connectors+=['U+','U-','V+','V-']
        item=dict(shape=p['shape'],kind=u['kind'],axis=p['axis'],size=[round(t,3) for t in p['size']],connect=connectors)
        if p['shape'] in ('box','round'):
            if 'frame' in p:connectors.clear()
            connectors.insert(0,'face')
            item['face_axes']=face_placement.describe(p)
            item['face_normal_world']=face_placement.face_menu(p,u,units,ports)
            item['signed_offset_guide']=face_placement.ranges(p)
        if 'mate' in u:item.update(parent=u['mate'],connection=u['connection'])
        if 'socket' in p and name not in coaxial.consumed(units):
            connectors.append('insert')
            if p.get('source'):item['required_over']=p['source']
        if 'journal' in p:
            d,begin,end=p['journal']
            free=end-max([begin]+[s['end'] for s in ports.values() if s.get('on')==name])
            item.update(journal_diameter=d,free_length=round(max(0,free),3))
            if free>.25:connectors.append('sleeve')
        if 'holes' in p:item.update(mount_holes=len(p['holes']),max_mount_thickness=sum(p['journal'][1:])/2)
        if 'travel' in u:item.update(travel=u['travel'])
        if p.get('bore'):item.update(bore=p['bore'])
        out[name]=item
    return out
