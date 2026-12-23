from .core import KernelEmbedder


class MWDK(KernelEmbedder):
    repeated = True

    def __init__(self, t, psi, h, seed, kind='voronoi', pooling='mean', concatenate=False):
        super().__init__(t, psi, h, seed, kind, pooling)
        self.concatenate = concatenate
