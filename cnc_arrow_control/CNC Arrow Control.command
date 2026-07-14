#!/bin/zsh
launcher_tty=${TTY#/dev/}
cd "${0:A:h}" || exit 1
if [[ ! -x .venv/bin/python ]]; then
  osascript -e 'display alert "CNC Arrow Control" message "The Python environment is missing. Reinstall dependencies before launching." as critical'
  exit 1
fi
log_file="$HOME/Library/Logs/CNC Arrow Control.log"
nohup .venv/bin/python cnc_arrow_control.py >>"$log_file" 2>&1 &!
status=$?
if (( status != 0 )); then
  osascript -e 'display alert "CNC Arrow Control" message "The application could not be launched. Check ~/Library/Logs/CNC Arrow Control.log." as critical'
fi

# Close only the Terminal window that launched this command, after the GUI starts.
if [[ $TERM_PROGRAM == Apple_Terminal && -n $launcher_tty ]]; then
  (
    sleep 0.5
    osascript \
      -e 'on run argv' \
      -e 'set targetTTY to item 1 of argv' \
      -e 'tell application "Terminal"' \
      -e 'repeat with terminalWindow in windows' \
      -e 'repeat with terminalTab in tabs of terminalWindow' \
      -e 'if (tty of terminalTab) ends with targetTTY then' \
      -e 'close terminalWindow' \
      -e 'return' \
      -e 'end if' \
      -e 'end repeat' \
      -e 'end repeat' \
      -e 'end tell' \
      -e 'end run' \
      "$launcher_tty"
  ) >/dev/null 2>&1 &!
fi
exit $status
