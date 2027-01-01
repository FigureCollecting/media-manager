"""The picture step: an uploaded picture in, five clean files or one fixed refusal code out.

``make_renditions`` is the whole interface. ``PictureDecoder(path).make_renditions`` is the same call for a process
that holds a key: the decoding then happens in another container (``server.py``). There is no bucket, no database and
no log line here. The package stands alone (nothing in it imports the rest of ``app``), so a small image can carry it.
The display lane's ``make_clean_copy`` (app.workers.mask_seed) is separate, and its bytes do not change.
"""

from .client import PictureDecoder
from .outcome import (
    PIPELINE_VERSION,
    Cancel,
    Cancelled,
    Code,
    Limits,
    Pictures,
    PictureStepFault,
    Refused,
    Rendition,
)
from .step import make_renditions

__all__ = [
    "PIPELINE_VERSION",
    "Cancel",
    "Cancelled",
    "Code",
    "Limits",
    "PictureDecoder",
    "PictureStepFault",
    "Pictures",
    "Refused",
    "Rendition",
    "make_renditions",
]
