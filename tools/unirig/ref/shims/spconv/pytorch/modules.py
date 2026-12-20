def is_spconv_module(m):
    from . import SubMConv3d
    return isinstance(m, SubMConv3d)
