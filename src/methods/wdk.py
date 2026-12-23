from .core import KernelEmbedder


class WDK(KernelEmbedder):
    """Pool the final propagation layer of a single initial IK map."""


class WDKConcat(WDK):
    """Concatenate the propagation layers of a single initial IK map."""

    concatenate = True
