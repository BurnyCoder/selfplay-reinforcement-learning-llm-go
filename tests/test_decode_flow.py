"""An early answer must be usable while an unrelated late answer continues to its own EOS."""
from types import SimpleNamespace

import torch

from go_study.decode_flow import Active, Queue
from go_study.scripted import Quiet


class History:
    """The cache stores token IDs so the test can independently inspect every future input."""

    def __init__(self):
        self.layers = [SimpleNamespace(keys=None,values=None)]

    def reorder_cache(self,index):
        layer = self.layers[0]
        layer.keys = layer.values = layer.keys[index]


class Text:
    """A marker token identifies each prompt. The model emits that token until its planned EOS."""
    config = SimpleNamespace(max_position_embeddings=20000)
    embed_tokens = SimpleNamespace(weight=torch.eye(11))

    def __init__(self,ends):
        self.ends = ends
        self.orders = []

    def __call__(self,input_ids,attention_mask,position_ids,cache,use_cache):
        assert use_cache
        t = input_ids[:,None,:,None]
        if cache is None:
            cache = History()
        else:
            t = torch.cat((cache.layers[0].keys,t),dim=2)
        cache.layers[0].keys = cache.layers[0].values = t
        assert torch.equal(t[:,0,:,0].ne(0),attention_mask.bool())
        assert torch.equal(attention_mask.sum(1)-1,position_ids[:,-1])
        logits = torch.full((len(t),1,11),-1000.)
        live = []
        for i,row in enumerate(t[:,0,:,0]):
            marker = row[-1].item()
            assert set(row.tolist())<={0,marker}
            live.append(marker)
            # Every input prompt has marker tokens repeated marker times.
            step = int(row.count_nonzero())-marker+1
            assert 0<step<=self.ends[marker]
            logits[i,0,10 if self.ends[marker]==step else marker] = 100
        self.orders.append(live)
        return SimpleNamespace(last_hidden_state=logits,cache=cache)


def actor():
    codec = SimpleNamespace(tok=SimpleNamespace(pad_token_id=0),ends=(10,0),decode=str,
                            ids=lambda k:[k]*k,prefix=lambda s:s)
    agent = SimpleNamespace(codec=codec,job=SimpleNamespace(seed=1),text=Text({1:13,2:1,3:6,4:7}),
                            log=Quiet(),answers=None,memo={},device="cpu")
    agent.score_answers = agent.memo.update
    return agent


def test_admit_while_decoding_with_immediate_and_delayed_completions():
    m = actor()
    done = {}
    a = Active(m,[1,2],[[1],[2,2]],done.__setitem__)
    assert done=={2:[10]}
    a.advance()
    a.admit(Active(m,[3],[[3]*3],done.__setitem__))
    while a.keys:
        a.advance()
    assert done=={2:[10],1:[1]*12+[10],3:[3]*5+[10]}
    assert m.text.orders.count([1,3])==5


def test_pending_work_is_deduplicated_and_new_leaf_joins_the_live_request():
    m = actor()
    q = Queue(m)
    waiting = {0:1,1:2,2:2}
    assert q.ready(waiting)==[1,2]
    assert m.memo=={2:[10]}
    waiting.update({1:3,2:4})
    while waiting:
        for i in q.ready(waiting):
            del waiting[i]
    assert q.idle()
    assert any(order==[1,3,4] for order in m.text.orders)
    assert m.memo=={k:[k]*(n-1)+[10] for k,n in m.text.ends.items()}
    assert q.ready({1:1,2:3})==[1,2] and q.idle()


def test_completed_prompt_recovery_before_generation():
    m = actor()
    m.answers = SimpleNamespace(read=lambda q:[8,10] if q==1 else None)
    q = Queue(m)
    assert q.ready({2:1})==[2]
    assert m.memo=={1:[8,10]} and q.idle() and not m.text.orders
