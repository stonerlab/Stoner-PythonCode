"""Provides utility classes for writing simple data analysis scripts more easily.

It has been developed by members of the `Condensed Matter Group<http://www.stoner.leeds.ac.uk/>` at the
`University  of Leeds<http://www.leeds.ac.uk>`.
"""

# pylint: disable=import-error
__all__ = [
    "core",
    "analysis",
    "formats",
    "enums",
    "plot",
    "tools",
    "Image",
    "Data",
    "ROI",
    "DataFolder",
    "ImageFile",
    "ImageFolder",
    "ImageStack",
    "set_option",
    "get_option",
    "Options",
]

import pathlib

from . import Image, analysis, core, enums, formats, plot, tools
from .core.data import Data
from .core.roi import ROI
from .folders import DataFolder
from .Image import ImageFile, ImageFolder, ImageStack
from .tools import Options as _Options
from .tools import get_option, set_option

# These fake the old namespace if you do an import Stoner


Options = _Options()


__version__ = "0.12.0rc1"
__version_info__ = tuple(__version__.split("."))

__homepath__ = pathlib.Path(__file__).parent.resolve()
__datapath__ = (__homepath__ / ".." / "sample-data").resolve()
__home__ = str(__homepath__)
