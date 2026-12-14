"""Restart-safe training-only preprocessing state for long native AHDT fits.

The checkpoint is scoped to one software execution and one training subset.
It never imports fitted state from another execution or a validation/test set.
Arrays are loaded with allow_pickle=False and matched to exact input bytes.
"""
from pathlib import Path
import hashlib,json
import numpy as np
import sklearn


class TrainingCheckpoint:
    def __init__(self,path,X,seed,k_max,implementation_sha256):
        self.path=Path(path)
        self.X=np.asarray(X,dtype=np.float64)
        self.expected=dict(format_version=1,shape=list(self.X.shape),seed=int(seed),k_max=int(k_max),
            input_sha256=hashlib.sha256(np.ascontiguousarray(self.X).tobytes()).hexdigest(),
            implementation_sha256=implementation_sha256,sklearn_version=sklearn.__version__,backend='sklearn')

    def load(self):
        if not self.path.exists():return None
        with np.load(self.path,allow_pickle=False) as data:
            metadata=json.loads(str(data['metadata'].item()))
            if metadata!=self.expected:raise ValueError('AHDT checkpoint does not match this exact training input and implementation')
            Z=data['bins'];offsets=data['center_offsets'];flat=data['centers']
        n,p=self.X.shape;done=Z.shape[1] if Z.ndim==2 else -1
        if Z.dtype!=np.int16 or Z.shape!=(n,done) or not 0<=done<=p:
            raise ValueError('Invalid checkpoint bin shape or dtype')
        if offsets.shape!=(done+1,) or offsets[0]!=0 or offsets[-1]!=len(flat):
            raise ValueError('Invalid checkpoint centroid offsets')
        if not np.issubdtype(offsets.dtype,np.integer) or np.any(np.diff(offsets)<1) or np.any(np.diff(offsets)>self.expected['k_max']):
            raise ValueError('Invalid checkpoint cluster counts')
        if not np.isfinite(flat).all():raise ValueError('Nonfinite checkpoint centroid')
        centers=[flat[offsets[j]:offsets[j+1]].copy() for j in range(done)]
        for j,c in enumerate(centers):
            expected=np.argmin(abs(self.X[:,j,None]-c[None,:]),axis=1)
            if not np.array_equal(expected,Z[:,j]):raise ValueError('Checkpoint bins do not match saved training centroids')
        return Z.copy(),centers

    def save(self,Z,centers):
        done=len(centers)
        if Z.shape!=self.X.shape or not 0<done<=Z.shape[1]:raise ValueError('Invalid preprocessing progress')
        offsets=np.r_[0,np.cumsum([len(c) for c in centers])].astype(np.int64)
        flat=np.concatenate(centers).astype(float)
        self.path.parent.mkdir(parents=True,exist_ok=True)
        temporary=self.path.with_suffix('.temporary.npz')
        with temporary.open('wb') as stream:
            np.savez_compressed(stream,metadata=json.dumps(self.expected,sort_keys=True),
                                bins=Z[:,:done],center_offsets=offsets,centers=flat)
        temporary.replace(self.path)

