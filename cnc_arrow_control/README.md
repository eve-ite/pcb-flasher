# CNC Arrow Control

A small Python GUI for jogging a GRBL-compatible CNC controller over USB serial.

## Setup

1. Connect the CNC controller over USB.
2. On macOS, double-click `CNC Arrow Control.command`. The launcher uses the
   included virtual environment and opens the app.
3. Install the dependency:

```powershell
python -m pip install -r requirements.txt
```

4. Run the program:

```powershell
python cnc_arrow_control.py
```

On Windows, you can instead double-click `run.bat`.

5. The app prefers a non-Bluetooth serial device and connects automatically.
   Select **Enable Keys** whenever keyboard focus has moved to another control.

To open without connecting automatically, run:

```powershell
python cnc_arrow_control.py --no-auto-connect
```

## Controls

- Arrow keys: jog X/Y
- Space: jog Z up
- Shift (left or right): jog Z down
- Esc: cancel jog
- **Home Z**: seek the upward Z limit once at 300 mm/min, pull off,
  repeat the contact twice at 40 mm/min, set the final trigger point to work
  Z=0, and pull off 1 mm.

Each key press sends one relative move using the selected step size. Holding a
key uses the operating system's normal key-repeat rate.

## Notes

This is written for GRBL-style controllers that understand `$J=...` jog commands.
Start with a small step size and low feed rate. Keep one hand near the machine's
physical emergency stop.

Connecting does not unlock an alarmed controller. Verify that the machine is
clear to move, then use the **Unlock** button if GRBL reports an alarm. Keyboard
motion is disabled while a port, step, or feed field has focus.

Most GRBL boards use `115200` baud. Older boards may use `57600`.
