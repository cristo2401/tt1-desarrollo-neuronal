from __future__ import annotations

import torch
from galaxy35r1.runtime import BootstrapCarrier, assert_neutral_episode, empty_state
from galaxy35r2.runtime import use_probe
from neurodev_galaxy2.durability import load_checkpoint

from .common import SCHEMA, SITES


class PatchCarrier(BootstrapCarrier):
    """Independent Q site; parallel within a site, ordered across the body."""
    def __init__(self, seed, insertion='PRE_BODY', *, layout, width=16, policy='private', q_site=None):
        super().__init__(seed, insertion, layout=layout, width=width, policy=policy)
        self.q_site = insertion if q_site is None else q_site
        if self.q_site not in SITES or policy != 'private':
            raise ValueError('unsupported patch site or state policy')

    def description(self):
        return {**super().description(), 'schema': SCHEMA,
                'q_site': self.q_site, 'composition': 'parallel_per_site_ordered_body'}

    @classmethod
    def from_description(cls, d):
        if d['schema'] != SCHEMA or d['composition'] != 'parallel_per_site_ordered_body':
            raise ValueError('unknown patch carrier contract')
        model = cls(d['seed'], d['insertion'], layout=d['layout'], width=d['width'],
                    policy=d['bootstrap_policy'], q_site=d['q_site'])
        for slot in ('P', 'Q'):
            if slot in d['specs']:
                s = d['specs'][slot]
                model.install(slot, s.get('program'), seed=s['seed'], static_count=s.get('count'))
        if set(d['trainable']) != set(dict(model.named_parameters())):
            raise ValueError('trainability schema changed')
        for n, p in model.named_parameters():
            p.requires_grad_(d['trainable'][n])
        return model

    def forward(self, tokens, state=None):
        state = self.validate_state(state)
        public, private = dict(state['public']), dict(state['private'])
        writes = 0
        out = tokens
        for site in SITES:
            if site == 'POST_BODY':
                out = out + self.head['body'](out)
            x = out
            for slot in ('P', 'Q'):
                slot_site = self.insertion if slot == 'P' else self.q_site
                if slot not in self.slots or slot_site != site:
                    continue
                prefix = slot + '/'
                opened = bool(self.gates[slot].detach() != 0)
                if self.specs[slot]['kind'] == 'program':
                    pub = {k[len(prefix):]: v for k, v in state['public'].items() if k.startswith(prefix)}
                    pri = {k[len(prefix):]: v for k, v in state['private'].items() if k.startswith(prefix)}
                    local = (pub or pri) if opened else (pri or pub)
                    result = self.slots[slot](x, local)
                    value = result.output
                    if opened:
                        public.update({prefix+k: v for k, v in result.next_state.items()})
                        private = {k: v for k, v in private.items() if not k.startswith(prefix)}
                    else:
                        private.update({prefix+k: v for k, v in result.next_state.items()})
                    writes += result.state_writes
                else:
                    value = self.slots[slot](x)
                out = out + self.gates[slot].tanh() * (value-x)
        logits = self.head['readout'](out.mean(1))
        if not torch.isfinite(logits).all():
            raise FloatingPointError('nonfinite patch output')
        return logits, {'public': public, 'private': private}, writes


def restore(path, device='cpu'):
    saved = load_checkpoint(path, device=torch.device(device))
    model = PatchCarrier.from_description(saved['description']).to(device)
    model.load_state_dict(saved['model'])
    return model, saved
