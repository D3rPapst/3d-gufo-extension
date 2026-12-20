class _Reg:
    def register(self, obj=None):
        return (lambda o: o) if obj is None else obj
ARCH_REGISTRY = _Reg()
