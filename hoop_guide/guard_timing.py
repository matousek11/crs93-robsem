"""Scheduling constants for opt-in guarded motion (not a safety system)."""

# Time reserved BEFORE a guarded motion command is sent. The IK solver and
# collision checks may take longer than the old MOVE_OVERHEAD allowance.
# Planning uses this future send time; simulation accounts for the same wait.
# A slow computation must fail closed rather than send a stale target.
GUARD_PREPARE_LEAD = 0.60  # [s], adjust only from measured upper bounds
GUARD_SEND_LATE_TOLERANCE = 0.025  # [s]
