"""Train-only feature-strength neighbor index using Phase IV descriptor conventions."""
from collections import defaultdict
from math import ceil
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree


def grouped_mask(mask):
    groups=defaultdict(list)
    for i,value in enumerate(np.packbits(mask,axis=1)):
        groups[value.tobytes()].append(i)
    return {key:np.asarray(rows,dtype=int) for key,rows in groups.items()}


class StrengthIndex:
    def __init__(self, description, masks, strength, identities, *, workers=1):
        if not all(i[1]=='train' for i in identities) or len(set(identities))!=len(description):
            raise ValueError('Reference may only contain distinct frozen Train identities')
        if len(strength)!=len(description) or len(masks)!=len(description):
            raise ValueError('Train descriptor, mask and label misalignment')
        self.workers=int(workers)
        self.scenes={i[0] for i in identities}
        self.strength=np.asarray(strength)
        self.index={key:(idx,cKDTree(description[idx])) for key,idx in grouped_mask(masks).items()}

    def predict(self, query, masks, scene):
        if scene in self.scenes or len(masks)!=len(query):
            raise ValueError('Validation query identity or masks conflict with the Train reference')
        sizes=(8,32,128)
        output={size:np.full(len(query),np.nan) for size in sizes}
        for key,group in grouped_mask(masks).items():
            found=self.index.get(key)
            if found is None:
                continue
            refs,tree=found
            k=min(max(sizes),len(refs))
            if k<min(sizes):
                continue
            for start in range(0,len(group),128):
                ids=group[start:start+128]
                _,local=tree.query(query[ids],k=k,workers=self.workers)
                strength=self.strength[refs[local]]
                for size in sizes:
                    if size<=k:
                        output[size][ids]=strength[:,:size].mean(axis=1)
        return output
