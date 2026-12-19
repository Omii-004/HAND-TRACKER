import logging
from typing import Any

logger = logging.getLogger(__name__)


class SystemController:
    """Executes OS-level automation actions from validated motion commands."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self._pyautogui: Any | None = None
        logger.info("System Controller initialized (enabled=%s).", enabled)

    def _load_pyautogui(self) -> Any | None:
        try:
            import pyautogui
        except Exception as exc:
            logger.warning("PyAutoGUI unavailable in this environment: %s", exc)
            return None
        pyautogui.FAILSAFE = True
        return pyautogui

    def trigger_action(self, motion_string: str | None) -> None:
        if not self.enabled or not motion_string:
            return

        if self._pyautogui is None:
            self._pyautogui = self._load_pyautogui()
        if self._pyautogui is None:
            return

        clean_motion = motion_string.lower()
        for token in (">>>", "<<<", "^^^", "vvv"):
            clean_motion = clean_motion.replace(token, "")
        clean_motion = clean_motion.strip()

        try:
            self._dispatch(self._pyautogui, clean_motion)
        except self._pyautogui.FailSafeException:
            logger.warning("PyAutoGUI fail-safe triggered; skipping action %s.", clean_motion)

    def _dispatch(self, pg: Any, clean_motion: str) -> None:
        if "swipe right" in clean_motion:
            pg.press("right")
            logger.info("Triggered Right Key")
        elif "swipe left" in clean_motion:
            pg.press("left")
            logger.info("Triggered Left Key")
        elif "swipe up" in clean_motion:
            pg.press("pgdn")
            logger.info("Scrolled Page Down")
        elif "swipe down" in clean_motion:
            pg.press("pgup")
            logger.info("Scrolled Page Up")
        elif "zoom in" in clean_motion:
            pg.hotkey("ctrl", "+")
            logger.info("Zoomed In")
        elif "zoom out" in clean_motion:
            pg.hotkey("ctrl", "-")
            logger.info("Zoomed Out")
