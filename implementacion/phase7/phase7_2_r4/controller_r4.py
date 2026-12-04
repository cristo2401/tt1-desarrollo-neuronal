"""Deploy the frozen controller using public observations and the completed game's reward trace."""
import numpy as np
from access_r4 import Cards,apply,features,options,serving,visible_cue
from design_r4 import HORIZON,OUT,load_json,sha
from development_r1 import proposal
from integration_r2 import IntegratedController
from league_r3 import educate
from player_r2 import Member,observe
from policy_r4 import choice

class AccessController:
    def __init__(self,member,cards=None,victim="aprendida"):
        if victim not in ("aprendida","responde"):
            raise ValueError("política de víctima desconocida")
        stamp=load_json(OUT/"politica_congelada.json")
        if stamp["model_sha"]!=sha(OUT/"selector.json.gz"):
            raise ValueError("el selector difiere de los pesos congelados")
        self.config=stamp["config"]
        self.member=member
        self.cards=cards if cards is not None else Cards()
        self.victim=victim
        self.pending=None

    def _select(self,cue,trace=None,review=None):
        entry=trace is None
        m=self.member
        legacy="reusar" if entry else IntegratedController.load().choose(observe(m,trace,review)[0])
        menu=options(m,cue,legacy,review)
        sensors=[features(m,self.cards,cue,o,entry) for o in menu] if m.body.heads[0].cold else []
        op=menu[choice("selectivo",menu,sensors,legacy,entry,self.config)]
        if self.victim=="responde" and op.kind=="reactivar":
            source=serving(m,cue)[1]
            op=next(o for o in menu if o.kind=="reactivar" and o.victim==source)
        apply(m,cue,op,trace,review)
        self.cards.clean(m)
        return op

    def begin(self,observation):
        """Call before choosing the first move. Repeated calls for this game are idempotent."""
        cue=visible_cue(observation)
        if self.pending is not None:
            if self.pending!=cue:
                raise ValueError("falta cerrar la partida anterior")
            return None
        op=self._select(cue) if cue!=self.cards.last else None
        self.pending=cue
        return op

    def finish(self,trace):
        """Record exactly one game and one on-policy update in the registered cadence."""
        cue=visible_cue(trace["x"][0])
        if self.pending!=cue or not np.array_equal(trace["signature"],cue):
            raise ValueError("la experiencia no corresponde a la señal abierta")
        m=self.member
        self.cards.learn(m,trace)
        episode=m.age+1
        op=None
        if episode<=HORIZON:
            educate(m,trace,episode)
            if episode==HORIZON:
                m.fix_reference()
        elif (episode-4)%16==0:
            op=self._select(cue,trace,proposal(m,trace))
        else:
            m.practice(trace)
        self.pending=None
        return op

    def snapshot(self):
        return dict(member=self.member.snapshot(),cards=self.cards.snapshot(),victim=self.victim,pending=self.pending)

    @classmethod
    def restore(cls,record):
        obj=cls(Member.restore(record["member"]),Cards(record["cards"]),record["victim"])
        obj.pending=tuple(record["pending"]) if record["pending"] is not None else None
        return obj
