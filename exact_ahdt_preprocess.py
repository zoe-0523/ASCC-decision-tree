"""Drop-in AHDT discretization with verified equivalent numerical kernels.

Original k=2..10, five seeded k-means++ starts, singleton handling, absolute
silhouette selection and nearest-center transforms remain unchanged. An
unsupported numerical runtime uses the original sklearn reference path.
"""
from pathlib import Path
import hashlib,json
import numpy as np
from ahdt import AdaptiveDiscretizer
from preprocessing_checkpoint import TrainingCheckpoint


def kernel_module():
    try:
        import exact_ahdt_kernel
        return exact_ahdt_kernel
    except (ImportError,OSError,AttributeError,IndexError,ValueError):return None


def implementation_hash():
    source=Path(__file__).parent
    hashes={name:hashlib.sha256((source/name).read_bytes()).hexdigest()
            for name in ['ahdt.py','preprocessing_checkpoint.py','exact_ahdt_kernel.py','exact_ahdt_preprocess.py']}
    return hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()


class ExactTrainingCheckpoint(TrainingCheckpoint):
    def __init__(self,path,X,seed,k_max):
        super().__init__(path,X,seed,k_max,implementation_hash())
        self.expected['backend']='equivalent_numpy_sklearn_kernels'
        self.expected['numpy_version']=np.__version__


class ExactAdaptiveDiscretizer(AdaptiveDiscretizer):
    def fit_transform(self,X):
        X=np.asarray(X,dtype=float)
        if X.ndim!=2 or not len(X) or not X.shape[1] or not np.isfinite(X).all():
            raise ValueError('Invalid finite training features')
        kernel=kernel_module()
        if kernel is None or len(X)>256 or not 2<=self.k_max<=10 or self.backend!='sklearn':
            self.actual_backend_='sklearn_reference'
            return super().fit_transform(X)
        self.actual_backend_='equivalent_numpy_sklearn_kernels'
        out=np.zeros(X.shape,dtype=np.int16);self.centers_=[];self.selected_k_=[]
        self.native_fallback_features_=[];self.resumed_columns_=0
        checkpoint=None
        if self.checkpoint_path is not None:
            checkpoint=ExactTrainingCheckpoint(self.checkpoint_path,X,self.seed,self.k_max)
            previous=checkpoint.load()
            if previous is not None:
                bins,self.centers_=previous;self.resumed_columns_=bins.shape[1]
                out[:,:self.resumed_columns_]=bins;self.selected_k_=[len(c) for c in self.centers_]
        for start in range(self.resumed_columns_,X.shape[1],self.checkpoint_every):
            end=min(start+self.checkpoint_every,X.shape[1])
            bins,centers,fallback=kernel.discretize(X[:,start:end],seed=self.seed,k_max=self.k_max)
            out[:,start:end]=bins;self.centers_.extend(centers)
            self.selected_k_.extend(len(c) for c in centers)
            self.native_fallback_features_.extend(start+j for j in fallback)
            if checkpoint is not None:checkpoint.save(out,self.centers_)
            if self.on_checkpoint is not None:self.on_checkpoint(end,X.shape[1])
        return out


def build_discretizer(**kwargs):
    return ExactAdaptiveDiscretizer(**kwargs)
