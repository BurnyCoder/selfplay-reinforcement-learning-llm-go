"""Variable-width training must give each position the same weight as a full-batch calculation."""
from types import SimpleNamespace

import torch
from torch import nn

from go_study.az_model import LanguagePlayer, specification
from go_study.learning import loss_terms


class Recording:
    """Collect per-microbatch input order, including repeated examples in the same update."""

    def __init__(self):
        self.groups = []

    def emit(self,event,**payload):
        if event=="train_batch":
            self.groups.append((payload["examples"],payload["prompts"]))


class Tiny(LanguagePlayer):
    """Use a differentiable exact-length feature to catch any silent cutting or extra padding."""

    def __init__(self):
        nn.Module.__init__(self)
        self.job,self.log = specification().job,Recording()
        self.graphs = self.answers = self.policy = self.value = None
        self.device = torch.device("cpu")
        self.memo = {}
        self.replay = SimpleNamespace(clear=lambda:None)
        self.codec = SimpleNamespace(ids=lambda prompt:[1]*len(prompt),suffixes=[[23],[23,7]])
        self.text = nn.Linear(1,2,bias=False)
        self.text.weight.data.copy_(torch.tensor([[.35],[-.17]]))

    def inputs(self,queries):
        return (torch.tensor([[len(q["tokens"])/10000.] for q in queries]),)

    def forward(self,x):
        logits = self.text(x)
        return logits,logits[:,1].tanh()


def test_explanations_of_different_lengths_preserve_adamw_and_exact_order():
    player = Tiny()
    rows = [{"id":str(i%3),"prompt":{"prompt":"Board","tokens":[4]*n+[9]},
             "target":[i%2,1-i%2],"legal":[True,True],"outcome":(-1)**i}
            for i,n in enumerate([10,13000,12,39,227,1870]+[5]*58)]
    # Reference: compute a single mean over all board examples. No length appears as a loss weight.
    ref = Tiny()
    reference_optim = ref.optimizer()
    x = ref.inputs([r["prompt"] for r in rows])
    tensors = (torch.tensor([r[k] for r in rows],dtype=dtype)
               for k,dtype in (("legal",torch.bool),("target",torch.float32),("outcome",torch.float32)))
    terms = loss_terms(*ref(*x),*tensors)
    terms["loss"].backward()
    reference_optim.step()
    actual_optim = player.optimizer()
    result = player.update(rows,actual_optim,micro=2)
    groups = player.log.groups
    assert [len(g[0]) for g in groups[:5]]==[1,1,2,1,1]
    assert [x for group,_ in groups for x in group]==[r["id"] for r in rows]
    assert [x for _,group in groups for x in group]==[r["prompt"] for r in rows]
    for key in terms:
        torch.testing.assert_close(torch.tensor(result[key]),terms[key].detach(),rtol=1e-5,atol=1e-6)
    torch.testing.assert_close(player.text.weight,ref.text.weight)
    for k in ("exp_avg","exp_avg_sq","step"):
        torch.testing.assert_close(actual_optim.state[player.text.weight][k],
                                   reference_optim.state[ref.text.weight][k],rtol=1e-5,atol=1e-8)
