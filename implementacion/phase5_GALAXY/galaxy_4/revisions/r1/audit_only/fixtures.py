"""Constructive engineering witnesses, NOT a source of search proposals."""
from galaxy4r1.programs import Genome
from neurodev_galaxy2.generation import Gene, GeneKind as K, ProgramGenome
from neurodev_galaxy2.contracts import SearchStratum as S
from neurodev_galaxy2.r2_api import Layout

FAMILIES=('residual','hidden_projection','local','pairs','state','composition')


def witness(family,layout,index=0):
    if family=='local' and layout=='SET':raise ValueError('local unsupported for SET')
    if family=='pairs' and layout=='SEQUENCE':raise ValueError('noncausal pair unsupported')
    state=family in ('state','composition')
    genes={
        'residual':(Gene(K.LINEAR,8),Gene(K.ADD_INPUT)),
        'hidden_projection':(Gene(K.LINEAR,8),),
        'local':(Gene(K.SHIFT,-1),Gene(K.LINEAR,8),Gene(K.ADD_INPUT)),
        'pairs':(Gene(K.LINEAR,8),Gene(K.PAIR_DOT,1),Gene(K.PAIR_NORMALIZE),Gene(K.PAIR_APPLY)),
        'state':(Gene(K.LINEAR,8),Gene(K.ADD_STATE),Gene(K.WRITE_STATE)),
        'composition':(Gene(K.LINEAR,8),Gene(K.ADD_STATE),Gene(K.WRITE_STATE),Gene(K.ADD_INPUT)),
    }[family]
    if family=='local' and layout=='GRID' and index%2:
        genes=(Gene(K.SHIFT_Y,1),)+genes[1:]
    base=ProgramGenome(Layout(layout),S.CROSS_CALL_STATE if state else S.STATELESS,genes)
    edges=tuple((('TANH','RELU','GELU','SIGMOID')[index%4],)
                if g.kind==K.LINEAR and family in ('hidden_projection','composition') else () for g in genes)
    return Genome(base,edges)
