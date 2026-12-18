def unpack(msg):
    if 'structuredContent' in msg and not msg.get('isError'):
        return msg['structuredContent'].get('result',msg['structuredContent'])
    return {'error' if msg.get('isError') else 'message':' '.join(c.get('text','') for c in msg.get('content',[]))}
