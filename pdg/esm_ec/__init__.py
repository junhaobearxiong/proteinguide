import os
import pkgutil
import importlib
import sys

__all__ = []

src_dir = os.path.join(os.path.dirname(__file__), 'src')

for finder, name, ispkg in pkgutil.iter_modules([src_dir]):
    module = importlib.import_module(f'.src.{name}', package=__name__)
    globals()[name] = module
    sys.modules[f'{__name__}.{name}'] = module
    __all__.append(name)