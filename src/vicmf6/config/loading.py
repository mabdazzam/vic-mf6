"""Load a TOML or YAML run configuration.

VIC and MF6 input decks are authoritative for model metadata. The configuration adds only
cross-model controls and library locations, avoiding two competing calendars."""

from __future__ import annotations

import sys
from pathlib import Path

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

import yaml

from ..errors import ConfigurationError
from ..model_inputs import (
    parse_mf6_simulation,
    parse_vic_global,
)
from .records import (
    ApplicationConfig,
    CouplingConfig,
    DiagnosticsConfig,
    Mf6Config,
    VicConfig,
)
from .validation import (
    _bool,
    _config_path,
    _environment,
    _nonnegative_float,
    _optional_path,
    _positive_float,
    _positive_int,
    _reject_unknown_keys,
    _require_mapping,
    _required,
    _switch,
    _text,
    _validate_cross_section_contract,
    _validate_paths,
)

# Keys read from each section; anything else is rejected so that a misspelled
# option cannot silently fall back to its default.
_KNOWN_KEYS: dict[str | None, set[str]] = {
    None: {"run", "mf6", "vic", "coupling", "diagnostics"},
    "run": {"directory"},
    "mf6": {"namefile", "library", "max_solve_iterations"},
    "vic": {
        "global_file",
        "library",
        "mpi_processes",
        "environment",
    },
    "coupling": {
        "exchange_table",
        "interval_days",
        "surface_runoff_table",
        "scheme",
        "require_full_vic_coverage",
        "coverage_relative_tolerance",
        "conservation_absolute_tolerance_m3",
        "conservation_relative_tolerance",
        "api_absolute_tolerance_m3_per_day",
        "upward_supply",
        "exchange_length_m",
        "exchange_conductivity_scale",
        "head_transform",
        "saturated_soil_return",
        "exchange_bounds",
    },
    "diagnostics": {"verbosity", "write_rank_logs"},
}


def load_config(path: str | Path, *, check_paths: bool = True) -> ApplicationConfig:
    """read the configuration and derive everything already owned by VIC or MF6 inputs."""

    source_path = Path(path).expanduser().resolve()
    if not source_path.is_file():
        raise ConfigurationError(f"configuration file was not found: {source_path}")

    try:
        content = source_path.read_text(encoding="utf-8")
        if source_path.suffix.lower() == ".toml":
            raw = tomllib.loads(content)
        else:
            raw = yaml.safe_load(content) or {}
    except (yaml.YAMLError, tomllib.TOMLDecodeError) as exc:
        raise ConfigurationError(
            f"failed to parse configuration {source_path}: {exc}"
        ) from exc
    if not isinstance(raw, dict):
        raise ConfigurationError("top-level configuration must be a mapping")
    _reject_unknown_keys(raw, _KNOWN_KEYS[None], "configuration")
    for section, allowed in _KNOWN_KEYS.items():
        if section is not None and isinstance(raw.get(section), dict):
            _reject_unknown_keys(raw[section], allowed, section)

    config_dir = source_path.parent
    run_raw = raw.get("run", {}) or {}
    if not isinstance(run_raw, dict):
        raise ConfigurationError("run must be a mapping")
    run_directory = _config_path(config_dir, run_raw.get("directory", "run"))

    mf6_raw = _require_mapping(raw, "mf6")
    vic_raw = _require_mapping(raw, "vic")
    coupling_raw = _require_mapping(raw, "coupling")
    diagnostics_raw = raw.get("diagnostics", {}) or {}
    if not isinstance(diagnostics_raw, dict):
        raise ConfigurationError("diagnostics must be a mapping")

    # the yaml points at the two model entry files. their own inputs remain the
    # authoritative source for calendar, grid-file paths, output declarations,
    # model names, API package names, solution groups, and TDIS metadata.
    vic_global_file = _config_path(config_dir, _required(vic_raw, "global_file", "vic"))
    mf6_namefile = _config_path(config_dir, _required(mf6_raw, "namefile", "mf6"))

    vic_source = parse_vic_global(vic_global_file)
    mf6_source = parse_mf6_simulation(mf6_namefile)

    mf6 = Mf6Config(
        workspace=mf6_source.workspace,
        library=_config_path(config_dir, _required(mf6_raw, "library", "mf6")),
        simulation_namefile=mf6_source.namefile.name,
        start_time=vic_source.start_time,
        api_packages={model.name: model.api_package for model in mf6_source.models},
        solution_ids={model.name: model.solution_id for model in mf6_source.models},
        total_time_days=mf6_source.total_time_days,
        time_step_boundaries_days=mf6_source.time_step_boundaries_days(),
        max_solve_iterations=_positive_int(
            mf6_raw.get("max_solve_iterations", 100), "mf6.max_solve_iterations"
        ),
    )

    coupling = CouplingConfig(
        exchange_table=_config_path(
            config_dir, _required(coupling_raw, "exchange_table", "coupling")
        ),
        start_time=vic_source.start_time,
        end_time=vic_source.end_time,
        interval_days=_positive_float(
            _required(coupling_raw, "interval_days", "coupling"),
            "coupling.interval_days",
        ),
        diagnostics_directory=run_directory / "diagnostics",
        surface_runoff_table=_optional_path(
            config_dir, coupling_raw.get("surface_runoff_table")
        ),
        scheme=_text(coupling_raw.get("scheme", "explicit"), "coupling.scheme").lower(),
        require_full_vic_coverage=_bool(
            coupling_raw.get("require_full_vic_coverage", True),
            "coupling.require_full_vic_coverage",
        ),
        coverage_relative_tolerance=_nonnegative_float(
            coupling_raw.get("coverage_relative_tolerance", 1.0e-10),
            "coupling.coverage_relative_tolerance",
        ),
        conservation_absolute_tolerance_m3=_nonnegative_float(
            coupling_raw.get("conservation_absolute_tolerance_m3", 1.0e-6),
            "coupling.conservation_absolute_tolerance_m3",
        ),
        conservation_relative_tolerance=_nonnegative_float(
            coupling_raw.get("conservation_relative_tolerance", 1.0e-12),
            "coupling.conservation_relative_tolerance",
        ),
        api_absolute_tolerance_m3_per_day=_nonnegative_float(
            coupling_raw.get("api_absolute_tolerance_m3_per_day", 1.0e-6),
            "coupling.api_absolute_tolerance_m3_per_day",
        ),
        **_upward_supply(coupling_raw.get("upward_supply")),
    )

    vic = VicConfig(
        working_directory=vic_source.working_directory,
        library=_config_path(config_dir, _required(vic_raw, "library", "vic")),
        global_file=vic_source.global_file,
        outputs_directory=run_directory / "vic" / "outputs",
        exchange_directory=run_directory / "vic" / "exchange",
        parameters_file=vic_source.parameters_file,
        domain_file=vic_source.domain_file,
        forcing_prefixes=vic_source.forcing_prefixes,
        exchange_variable="OUT_GW_EXCHANGE",
        exchange_output_prefix=vic_source.exchange_output_prefix,
        mpi_processes=_positive_int(
            vic_raw.get("mpi_processes", 1), "vic.mpi_processes"
        ),
        exchange_length_m=_positive_float(
            _required(coupling_raw, "exchange_length_m", "coupling"),
            "coupling.exchange_length_m",
        ),
        exchange_conductivity_scale=_positive_float(
            _required(coupling_raw, "exchange_conductivity_scale", "coupling"),
            "coupling.exchange_conductivity_scale",
        ),
        head_transform=_text(
            _required(coupling_raw, "head_transform", "coupling"),
            "coupling.head_transform",
        ).lower(),
        initial_state=vic_source.initial_state,
        environment=_environment(vic_raw.get("environment", {})),
        saturated_soil_return=_switch(
            coupling_raw.get("saturated_soil_return", "off"),
            "coupling.saturated_soil_return",
        ),
        exchange_bounds=_switch(
            coupling_raw.get("exchange_bounds", "off"),
            "coupling.exchange_bounds",
        ),
    )

    diagnostics = DiagnosticsConfig(
        verbosity=_text(
            diagnostics_raw.get("verbosity", "info"), "diagnostics.verbosity"
        ).lower(),
        write_rank_logs=_bool(
            diagnostics_raw.get("write_rank_logs", True), "diagnostics.write_rank_logs"
        ),
    )

    config = ApplicationConfig(
        source_path=source_path,
        run_directory=run_directory,
        mf6=mf6,
        vic=vic,
        coupling=coupling,
        diagnostics=diagnostics,
        vic_source=vic_source,
        mf6_source=mf6_source,
    )
    _validate_cross_section_contract(config)
    if check_paths:
        _validate_paths(config)
    return config


def _upward_supply(raw) -> dict[str, float | None]:
    """Read the optional groundwater supply bound.

    upward_supply:
      fraction: 0.5          # share of drainable storage VIC may take per window;
                             # 0 stops upward supply (downward exchange continues)
      dry_thickness_m: 1e-4  # saturated thickness treated as empty
    """
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ConfigurationError("coupling.upward_supply must be a mapping")
    unknown = sorted(set(raw) - {"fraction", "dry_thickness_m"})
    if unknown:
        raise ConfigurationError(
            "coupling.upward_supply has unknown keys: " + ", ".join(unknown)
        )
    fraction = _nonnegative_float(
        _required(raw, "fraction", "coupling.upward_supply"),
        "coupling.upward_supply.fraction",
    )
    if fraction > 1.0:
        raise ConfigurationError("coupling.upward_supply.fraction must be at most 1")
    return {
        "upward_supply_fraction": fraction,
        "upward_supply_dry_thickness_m": _nonnegative_float(
            raw.get("dry_thickness_m", 1.0e-4),
            "coupling.upward_supply.dry_thickness_m",
        ),
    }
