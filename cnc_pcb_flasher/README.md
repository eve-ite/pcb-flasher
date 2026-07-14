# Vision-Calibrated CNC PCB Flasher

Desktop software for calibrating two 20-board PCB sheets with a spindle-mounted
camera, fitting an independent rigid transform for each sheet, and moving shared
pogo contacts to every transformed programming location.

## Encoded assumptions

- Every board on one sheet has the same fiducial-to-pin offset.
- Each sheet has 20 known nominal fiducial coordinates.
- The camera-to-head offset and 2x2 pixel-to-machine conversion matrix were
  measured at the configured `camera_z_mm` working height.
- A sheet remains fixed from calibration through flashing. Recalibrate that
  sheet after any movement.
- `cnc.coordinate_system` explicitly states whether configured positions use
  the active GRBL work coordinate system or `G53` machine coordinates.

The camera and pogo contacts stay on the same head, so there is no tool-change
operation. `camera_offset_mm` still represents the fixed displacement from the
pogo/tool center to the optical center. Set it to `[0, 0]` only if those centers
are physically coincident or the existing conversion already incorporates it.

## Setup

1. On macOS, double-click `CNC PCB Flasher.command`. The launcher uses the
   included virtual environment and opens the app. To install manually:

   ```powershell
   python -m pip install -r requirements.txt
   ```

2. Edit `config.json` and replace every `[null, null]` value with measured or
   CAD coordinates. Also replace the example camera matrix, camera offset, Z
   heights, feeds, detector dimensions, and thresholds with validated values.

3. Start the application:

   ```powershell
   python pcb_flasher.py
   ```

   On Windows, `run.bat` performs the install and launch steps. The application prefers a
   non-Bluetooth serial port and opens camera index 0. Use `--no-auto-connect`
   to suppress startup connections.

## Calibration

Use **Home Z** in the top toolbar before calibration or flashing. It performs
one upward fast seek followed by two slow repeat contacts, records the final
limit trigger as work Z=0, and pulls off so the switch is released. **Cancel**
or Escape stops the sequence.

For each board, the program raises to safe Z, positions the camera's calibrated
optical center over the nominal fiducial, moves to `camera_z_mm`, captures and
detects the white rectangle, and converts its pixel center to machine units.
Detection failures are skipped. At least `minimum_points` are required.

A deterministic consensus pass identifies residual outliers, then Kabsch least
squares fits rotation and translation over all inliers. The app displays every
residual and writes `sheet_a_transform.json` or `sheet_b_transform.json` with
the transform, errors, inlier flags, and timestamp.

## Flash hook

Production flashing is intentionally disabled initially:

```json
"flash": {
  "mode": "disabled",
  "command": [],
  "timeout_s": 60.0
}
```

When the programmer command is known, change the mode to `command` and supply
an argument array. Available placeholders are `{sheet}`, `{board_id}`,
`{x_mm}`, and `{y_mm}`. The command runs without a shell and must return exit
code 0 for success.

```json
"flash": {
  "mode": "command",
  "command": ["C:\\Program Files\\Programmer\\flash.exe", "--board", "{board_id}"],
  "timeout_s": 60.0
}
```

Dry run is enabled by default and performs no CNC or programmer I/O.

## Safety

- Validate coordinate mode, Z heights, camera calibration, and feeds with the
  pogo fixture removed before allowing contact.
- GRBL must be homed and its soft limits should be enabled.
- Connecting does not automatically unlock an alarmed controller.
- Escape sends feed hold and jog cancel, but software controls are not an
  emergency stop. Keep the physical emergency stop accessible.
