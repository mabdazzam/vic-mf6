"""Read the accumulated exchange and water-error diagnostics from VIC NetCDF.

Missing values must survive summation. The exchange map later rejects missing
data on coupled cells while allowing the inactive raster outside the domain."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..errors import VicRuntimeError
from ..netcdf import read_netcdf_array, sum_vic_time_records


def read_vic_window_outputs(
    output_directory: Path,
    *,
    prefix: str,
    exchange_variable: str,
    runoff_variable: str | None = None,
) -> tuple[np.ndarray, float | None, np.ndarray | None]:
    try:
        from netCDF4 import Dataset
    except ImportError as exc:
        raise VicRuntimeError(
            "netCDF4 is required to read VIC output; install vicmf6[runtime]"
        ) from exc

    paths = sorted(output_directory.glob(f"{prefix}.*.nc"))
    if not paths:
        raise VicRuntimeError(
            f"no VIC output files matching {prefix}.*.nc were written in {output_directory}"
        )

    variables = [exchange_variable]
    if runoff_variable is not None and runoff_variable != exchange_variable:
        variables.append(runoff_variable)
    totals = {}
    maximum_water_error: float | None = None
    for path in paths:
        with Dataset(str(path), "r") as dataset:
            for name in variables:
                if name not in dataset.variables:
                    raise VicRuntimeError(f"{name} was not found in {path}")
                field = sum_vic_time_records(
                    read_netcdf_array(dataset[name]),
                    name,
                    path,
                    error_type=VicRuntimeError,
                )
                totals[name] = totals[name] + field if name in totals else field

            if "OUT_WATER_ERROR" in dataset.variables:
                water_error = read_netcdf_array(dataset.variables["OUT_WATER_ERROR"])
                finite = np.abs(water_error[np.isfinite(water_error)])
                if finite.size:
                    value = float(finite.max())
                    maximum_water_error = (
                        value
                        if maximum_water_error is None
                        else max(maximum_water_error, value)
                    )

    return totals[exchange_variable], maximum_water_error, totals.get(runoff_variable)
