import re
from subsystem_cad import require, ident
def validate_plan(plan):
    units=plan['units'];require(isinstance(units,list) and 1<=len(units)<=24,'Invalid number of units')
    ids=[]
    for idx,u in enumerate(units):
        uid=ident(u['id'])
        require(uid.lower() not in [x.lower() for x in ids],'Repeated unit')
        deps=u['needs']
        require(isinstance(deps,list) and len(deps)==len(set(deps)) and all(x in ids for x in deps),'Use existing dependency IDs')
        require((not idx and u['kind']=='base' and not deps) or (idx>0 and deps and u['kind'] in ('seat','rigid','revolute','slider')),'Use one base first and a supported relation for all other units')
        require(isinstance(u['goal'],str) and 0<len(u['goal'])<=900,'Give a concise local goal')
        if idx:
            if len(deps)==1:u['mate']=deps[0]
            require(u.get('mate') in deps,'Every dependent unit needs mate set to the primary mating unit ID')
        if u['kind'] not in ('slider','revolute'):u.pop('gap_mm',None)
        if u['kind'] in ('slider','revolute'):
            gap=u.get('gap_mm')
            require(type(gap) in (float,int) and 0<=gap<=1e5,'Provide numeric gap_mm for moving joints')
        ids.append(uid)
        for earlier in ids[:-1]:
            if earlier not in deps and re.search(r'(?<![a-zA-Z0-9_])'+re.escape(earlier)+r'(?![a-zA-Z0-9_])',u['goal']):
                print('Check possible missing datum',earlier,flush=True)
    return units
