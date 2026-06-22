from .sat_iso_mflike import SATISOMFLike # noqa
from .cmb_template import CMBTemplate # noqa
from importlib.metadata import version, PackageNotFoundError

try:
    __version__ = version("sat_iso_mflike")
except PackageNotFoundError:
    # package is not installed
    pass
