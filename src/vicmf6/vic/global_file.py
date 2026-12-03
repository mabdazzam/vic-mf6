"""Render only the VIC directives owned by the coupling window.

The original template remains immutable. Removing owned directives before
appending replacements avoids ambiguous duplicate settings and keeps forcing
and physical model parameters under VIC ownership."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np

from ..errors import VicRuntimeError
from ..model_inputs.vic_global import _parse_vic_output_streams
from ..schedule import CouplingWindow


def render_directives(lines, settings, *, omit=()):
    """Preserve template lines except directives replaced or removed by the driver."""
    owned = settings.keys() | set(omit)
    result = []
    for line in lines:
        words = line.split(maxsplit=1)
        if not words or words[0].upper() not in owned:
            result.append(line)
    result.extend(
        f"{key:<11} {value}" for key, value in settings.items() if value is not None
    )
    return "\n".join(result) + "\n"


def _render_global_parameter_file(
    template_text: str,
    *,
    window: CouplingWindow,
    nrecs: int,
    output_directory: Path,
    state_prefix: Path,
    previous_state: Path | None,
) -> str:
    start, end = window.start, window.end
    settings = {
        "STARTYEAR": start.year,
        "STARTMONTH": start.month,
        "STARTDAY": start.day,
        "STARTSEC": _seconds_since_midnight(start),
        "NRECS": nrecs,
        "RESULT_DIR": output_directory,
        "AGGFREQ": aggregation_frequency(window.duration_days),
        "STATENAME": state_prefix,
        "STATEYEAR": end.year,
        "STATEMONTH": end.month,
        "STATEDAY": end.day,
        "STATESEC": _seconds_since_midnight(end),
        "STATE_FORMAT": "NETCDF4_CLASSIC",
        "INIT_STATE": previous_state,
    }
    return render_directives(
        template_text.splitlines(), settings, omit=("ENDYEAR", "ENDMONTH", "ENDDAY")
    )


def _resolve_exchange_output_prefix(
    template_text: str,
    *,
    exchange_variable: str,
    configured_prefix: str | None,
) -> str:
    streams = _parse_vic_output_streams(template_text.splitlines())
    target = exchange_variable.upper()
    matches = {stream.prefix for stream in streams if target in stream.variables}
    if configured_prefix is not None:
        prefix = Path(configured_prefix).name
        if prefix in matches:
            return prefix
        raise VicRuntimeError(
            f"Configured VIC stream {prefix!r} does not declare {target}"
        )
    if len(matches) != 1:
        raise VicRuntimeError(
            f"Expected one VIC output stream for {target}, found {sorted(matches)}"
        )
    return matches.pop()


def aggregation_frequency(duration_days: float) -> str:
    rounded_days = int(round(duration_days))
    if np.isclose(duration_days, rounded_days, atol=1.0e-12) and rounded_days >= 1:
        return f"NDAYS {rounded_days}"
    hours = duration_days * 24.0
    rounded_hours = int(round(hours))
    if np.isclose(hours, rounded_hours, atol=1.0e-10) and rounded_hours >= 1:
        return f"NHOURS {rounded_hours}"
    raise VicRuntimeError(
        f"coupling window {duration_days} days cannot be represented as an integer number of VIC output hours"
    )


def _seconds_since_midnight(timestamp: datetime) -> int:
    return timestamp.hour * 3600 + timestamp.minute * 60 + timestamp.second


def _is_whole_day(duration_days: float) -> bool:
    return np.isclose(duration_days, round(duration_days), atol=1.0e-12)
