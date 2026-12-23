class GraphEmbedder:
    """Fit on database graphs, then encode individual graphs in a shared space."""

    def fit(self, graphs):
        raise NotImplementedError

    def transform(self, graphs):
        raise NotImplementedError

    def metadata(self):
        return {}
