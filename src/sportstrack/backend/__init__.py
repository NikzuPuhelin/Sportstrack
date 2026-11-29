"""The backend: what it takes to run the tracking engine and its server unattended.

* :mod:`.paths`   where things live, and the settings read from ``REPLAYMASTER_*`` variables
* :mod:`.weights` the model weights: a checked list, verified downloads, lookup
* :mod:`.doctor`  readiness checks (``sportstrack doctor``, ``/readyz``)
* :mod:`.serve`   the headless server (``sportstrack serve``)
* :mod:`.service` the systemd service (``sportstrack service``)
* :mod:`.cli`     the commands: ``serve``, ``doctor``, ``health``, ``models``, ``service``, ``token``
"""

from . import paths

__all__ = ["paths"]
