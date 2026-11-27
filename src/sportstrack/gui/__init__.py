"""ReplayMaster's graphical interface: a local web app (``sportstrack gui``).

The app is served from this machine by the standard library alone and opens in any browser (or as a
standalone window in Chromium-based browsers).  It drives the same live-capture sessions as
``sportstrack live`` and replays the recorded results.
"""

from .app import APP_NAME, GuiApp, GuiServer
from .launch import install_launcher, run_gui
from .library import SessionLibrary, analyze_log
from .manager import SessionManager
from .prefs import TUNABLES, PrefsStore

__all__ = [
    "APP_NAME",
    "TUNABLES",
    "GuiApp",
    "GuiServer",
    "PrefsStore",
    "SessionLibrary",
    "SessionManager",
    "analyze_log",
    "install_launcher",
    "run_gui",
]
