import logging

import pyautogui

# Safeguard: Move mouse to any corner of the screen to stop execution
pyautogui.FAILSAFE = True
logger = logging.getLogger(__name__)


class SystemController:
    """Executes OS-level automation actions from validated motion commands."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        logger.info("System Controller initialized (enabled=%s).", enabled)

    def trigger_action(self, motion_string: str | None) -> None:
        if not self.enabled or not motion_string:
            return

        clean_motion = motion_string.lower()
        for token in (">>>", "<<<", "^^^", "vvv"):
            clean_motion = clean_motion.replace(token, "")
        clean_motion = clean_motion.strip()

        try:
            self._dispatch(clean_motion)
        except pyautogui.FailSafeException:
            logger.warning("PyAutoGUI fail-safe triggered; skipping action %s.", clean_motion)

    def _dispatch(self, clean_motion: str) -> None:
        if "swipe right" in clean_motion:
            pyautogui.press("right")
            logger.info("Triggered Right Key")
        elif "swipe left" in clean_motion:
            pyautogui.press("left")
            logger.info("Triggered Left Key")
        elif "swipe up" in clean_motion:
            pyautogui.press("pgdn")
            logger.info("Scrolled Page Down")
        elif "swipe down" in clean_motion:
            pyautogui.press("pgup")
            logger.info("Scrolled Page Up")
        elif "zoom in" in clean_motion:
            pyautogui.hotkey("ctrl", "+")
            logger.info("Zoomed In")
        elif "zoom out" in clean_motion:
            pyautogui.hotkey("ctrl", "-")
            logger.info("Zoomed Out")
