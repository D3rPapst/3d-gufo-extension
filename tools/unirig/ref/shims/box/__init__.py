class Box(dict):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        for k, v in list(self.items()):
            if isinstance(v, dict) and not isinstance(v, Box): self[k] = Box(v)
    def __getattr__(self, k):
        try: return self[k]
        except KeyError: raise AttributeError(k)
