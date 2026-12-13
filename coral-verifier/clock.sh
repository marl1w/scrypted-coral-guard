# Sourced by run.sh (0.3.68): the add-on option coral_max_clock picks the full-clock Edge TPU runtime unpacked in /opt/edgetpu-max (shorter
# invokes, a hotter USB stick) over the standard one installed system-wide. Anything but an explicit true (missing, false, unreadable
# options) keeps the standard clock. CORAL_OPTIONS / CORAL_MAX_DIR are test seams.
EDGETPU_CLOCK=std
if python3 -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get("coral_max_clock") is True else 1)' "${CORAL_OPTIONS:-/data/options.json}" 2>/dev/null \
        && [ -f "${CORAL_MAX_DIR:-/opt/edgetpu-max}/libedgetpu.so.1.0" ]; then
    EDGETPU_CLOCK=max
    LD_LIBRARY_PATH="${CORAL_MAX_DIR:-/opt/edgetpu-max}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export LD_LIBRARY_PATH
fi
export EDGETPU_CLOCK
