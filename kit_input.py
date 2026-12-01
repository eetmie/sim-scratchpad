"""Joystick and keyboard input from the standard Isaac Kit window."""

import math


def apply_deadzone(value, threshold):
    """Zero small stick noise, then rescale so the output still spans -1..1."""
    magnitude = (abs(value) - threshold) / (1.0 - threshold)
    return 0.0 if magnitude <= 0.0 else math.copysign(min(magnitude, 1.0), value)


class KitInput:
    name = "Kit"

    def __init__(self, window):
        import carb
        import carb.input

        self.carb_input = carb.input
        self.input = carb.input.acquire_input_interface()
        self.gamepad = window.get_gamepad(0)
        self.keyboard = window.get_keyboard()
        # Otherwise the same sticks also fly the viewport camera.
        carb.settings.get_settings().set("/persistent/app/omniverse/gamepadCameraControl", False)
        name = self.input.get_gamepad_name(self.gamepad) if self.gamepad else ""
        self.description = f"Kit gamepad 0: {name or 'not found (R resets the pose)'}"

    def _pad(self, name):
        if not self.gamepad:
            return 0.0
        return float(self.input.get_gamepad_value(self.gamepad, getattr(self.carb_input.GamepadInput, name)))

    def stick(self, axis):
        side, direction = axis.split("_")
        side = side.upper()
        if direction == "x":
            return self._pad(f"{side}_STICK_RIGHT") - self._pad(f"{side}_STICK_LEFT")
        return self._pad(f"{side}_STICK_UP") - self._pad(f"{side}_STICK_DOWN")

    def button(self, name):
        return self._pad(name.upper()) > 0.5

    def key(self, name):
        return self.input.get_keyboard_value(self.keyboard, getattr(self.carb_input.KeyboardInput, name.upper())) > 0
