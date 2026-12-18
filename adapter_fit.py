"""Optional offline adapter continuation. Callers supply a verified local model and training records."""
from pathlib import Path
import hashlib
import json
import time

SEED = 4517


def sha(file):
    with Path(file).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(file, obj):
    with Path(file).open("x", encoding="utf8") as out:
        json.dump(obj, out, indent=2, allow_nan=False)


def encode_examples(tok, rows):
    """Rows have id, messages and a structured answer. Mask the prompt, include EOS."""
    if not __debug__:
        raise RuntimeError("Validation requires assertions")
    data=[]
    for row in rows:
        def encode(msgs,gen):
            return tok.encode(tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=gen,reasoning_effort='off'),add_special_tokens=False)
        head=encode(row['messages'],True)
        final=encode(row['messages']+[dict(role='assistant',content=json.dumps(row['answer'],separators=(',',':')))],False)
        assert final[:len(head)]==head
        body=final[len(head):];body=body[:body.index(tok.eos_token_id)+1]
        assert json.loads(tok.decode(body[:-1]))==row['answer'] and len(head)+len(body)<4096
        data.append((row['id'],head,body))
    if len(data) < 4 or len({name for name,_,_ in data}) != len(data):
        raise ValueError("Provide at least four distinct training IDs")
    return data


def padded_targets(items):
    """Return right-padded IDs, aligned answer labels and the logits suffix length."""
    head = min(len(x) for _, x, y in items)
    width = max(len(x)+len(y)-1 for _, x, y in items)
    keep = width-head+1
    inputs, targets = [], []
    for _, x, y in items:
        if not x or not y:
            raise ValueError("Empty prompt or answer")
        pad = width-len(x)-len(y)+1
        inputs.append(x+y[:-1]+[0]*pad)
        targets.append([-100]*(len(x)-head)+y+[-100]*pad)
    return inputs, targets, keep


def train(model, data, out, dev, check_device):
    """Use a frozen Qwen4 text backbone with the pilot adapter loaded as trainable.
    The caller's check_device callback must raise if the device is unavailable or too hot.
    Provide encoded examples in the intended training order. Writes only to a new directory.
    """
    import torch
    from peft import PeftModel
    if not __debug__ or not data:
        raise RuntimeError("Validation and training data required")
    out=Path(out)
    check_device()
    torch.cuda.set_device(dev)
    torch.manual_seed(SEED)
    model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant":False})
    out.mkdir()
    params={k:v for k,v in model.named_parameters() if v.requires_grad}
    assert sum(p.numel() for p in params.values())==4177920 and all('.lora_' in k and v.device==dev for k,v in params.items())
    model.train()
    optimizer=torch.optim.AdamW(list(params.values()),lr=6e-5,weight_decay=0.)
    print('Adapters ready',time.ctime(),len(params),flush=True)
    def loss(m,items):
        # Right padding follows every answer. No padded positions contribute to causal losses.
        inputs,targets,keep=padded_targets(items)
        ids=torch.tensor(inputs,device=dev)
        z=m(input_ids=ids,logits_to_keep=keep,use_cache=False).logits
        labels=torch.tensor(targets,device=dev)
        assert z.shape[:2]==labels.shape
        values=torch.nn.functional.cross_entropy(z.float().flatten(0,1),labels.flatten(),reduction='none').view_as(labels)
        v=values.sum(1)/(labels!=-100).sum(1)
        if not torch.isfinite(v).all():raise ValueError('Invalid loss')
        return v
    history=[]
    limit=4
    for start in range(0,len(data),4):
        batch=data[start:start+4]
        while True:
            optimizer.zero_grad(set_to_none=True);stats=[]
            try:
                for offset in range(0,len(batch),limit):
                    check_device()
                    t=time.monotonic()
                    sub=batch[offset:offset+limit]
                    value=loss(model,sub)
                    losses=value.detach().cpu().tolist()
                    print('forward',[r[0] for r in sub],losses,round(time.monotonic()-t,2),flush=True)
                    (value.sum()/len(batch)).backward()
                    stats.extend([[r[0],v] for r,v in zip(sub,losses)])
                    del value
                    print('backward',round(time.monotonic()-t,2),'s','peak MiB',torch.cuda.max_memory_allocated()//1048576,flush=True)
                break
            except torch.cuda.OutOfMemoryError:
                if limit==1:raise
                limit//=2
                print('Reducing microbatch to',limit,flush=True)
            optimizer.zero_grad(set_to_none=True)
            if 'value' in locals():del value
            import gc
            gc.collect();torch.cuda.empty_cache()
        norm=float(torch.nn.utils.clip_grad_norm_(list(params.values()),1.,error_if_nonfinite=True))
        assert norm>0 and all(p.grad is not None for p in params.values())
        optimizer.step()
        state=out/f'step-{1+start//4:02d}'
        model.save_pretrained(state,save_embedding_layers=False)
        torch.save(optimizer.state_dict(),state/'optimizer.pt')
        record=dict(examples=stats,norm=norm,adapter=sha(state/'adapter_model.safetensors'),optimizer=sha(state/'optimizer.pt'))
        history.append(record);write(state/'completed.json',record)
        print('saved',state,time.ctime(),flush=True)
    model.eval()
    with torch.no_grad():
        before=float(loss(model,data[:1]))
        restored=PeftModel.from_pretrained(model.unload(),state,is_trainable=False).eval()
        after=float(loss(restored,data[:1]))
    if not abs(before-after)<.001:raise RuntimeError('Reload failed')
    write(out/'complete.json',dict(checkpoint=state.name,history=history,pre_reload_loss=before,reloaded_loss=after))
    print('Reload matched',before,after,flush=True)
