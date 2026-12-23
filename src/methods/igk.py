from .core import KernelEmbedder


class IGK(KernelEmbedder):
    concatenate = True
    include_input_layer = True

    def __init__(self, t, psi, h, seed, kind='forest', pooling='mean'):
        super().__init__(t, psi, h, seed, kind, pooling)
