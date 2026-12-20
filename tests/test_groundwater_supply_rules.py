"""Optional groundwater supply bound and saturated-soil rule."""

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml
from test_config_preflight import _write_minimal_models

from vicmf6.config import load_config
from vicmf6.errors import ConfigurationError
from vicmf6.exchange import ExchangeTable
from vicmf6.mf6.runtime import Mf6Runtime
from vicmf6.vic.cesm import exchange_environment

REPOSITORY = Path(__file__).resolve().parents[1]


def _config(tmp_path, **coupling):
    global_file, namefile, library, vic_library = _write_minimal_models(tmp_path)
    path = tmp_path / "config.yml"
    path.write_text(
        yaml.safe_dump(
            {
                "mf6": {"namefile": str(namefile), "library": str(library)},
                "vic": {"global_file": str(global_file), "library": str(vic_library)},
                "coupling": {
                    "exchange_table": "exchange.csv",
                    "interval_days": 1,
                    "exchange_length_m": 0.3,
                    "exchange_conductivity_scale": 0.02,
                    "head_transform": "identity",
                    **coupling,
                },
            }
        ),
        encoding="utf-8",
    )
    return path


def test_rules_are_off_by_default(tmp_path):
    config = load_config(_config(tmp_path))
    assert config.coupling.upward_supply_fraction is None
    assert config.vic.saturated_soil_return == "off"
    assert exchange_environment(config.vic)["VIC_GW_SATURATED_RETURN"] == "off"
    assert config.vic.exchange_bounds == "off"
    assert exchange_environment(config.vic)["VIC_GW_EXCHANGE_BOUNDS"] == "off"


def test_zero_fraction_turns_upward_supply_off(tmp_path):
    config = load_config(_config(tmp_path, upward_supply={"fraction": 0}))
    assert config.coupling.upward_supply_fraction == 0.0


def test_rules_are_read_from_coupling_section(tmp_path):
    config = load_config(
        _config(
            tmp_path,
            upward_supply={"fraction": 0.5, "dry_thickness_m": 1.0e-4},
            saturated_soil_return="surface",
            exchange_bounds="physical",
        )
    )
    assert config.coupling.upward_supply_fraction == 0.5
    assert config.coupling.upward_supply_dry_thickness_m == 1.0e-4
    assert exchange_environment(config.vic)["VIC_GW_SATURATED_RETURN"] == "surface"
    assert exchange_environment(config.vic)["VIC_GW_EXCHANGE_BOUNDS"] == "physical"


@pytest.mark.parametrize(
    "coupling, message",
    [
        ({"upward_supply": {"fraction": -0.1}}, "fraction must"),
        ({"upward_supply": {"fraction": 1.5}}, "at most 1"),
        ({"upward_supply": {"fraction": 0.5, "dry_thickness_m": -1}}, "dry_thickness_m must"),
        ({"upward_supply": {"fraction": 0.5, "reserve": 0.5}}, "unknown keys"),
        ({"upward_supply": {}}, "fraction"),
        ({"saturated_soil_return": "ponded"}, "saturated_soil_return must"),
        ({"exchange_bounds": "gardner"}, "exchange_bounds must"),
    ],
)
def test_invalid_rule_settings_fail_before_launch(tmp_path, coupling, message):
    with pytest.raises(ConfigurationError, match=message):
        load_config(_config(tmp_path, **coupling))


def test_vic_environment_cannot_override_the_saturated_rule(tmp_path):
    path = _config(tmp_path)
    raw = yaml.safe_load(path.read_text())
    raw["vic"]["environment"] = {"VIC_GW_SATURATED_RETURN": "surface"}
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ConfigurationError, match="VIC_GW_SATURATED_RETURN"):
        load_config(path)


def _overlap(vic_id, row, col, vic_area, node, area):
    return dict(
        vic_id=vic_id,
        vic_row=row,
        vic_col=col,
        vic_area_m2=vic_area,
        mf6_model="GW",
        mf6_node=node,
        overlap_area_m2=area,
    )


def test_each_vic_cell_takes_the_smallest_allowance_it_overlaps():
    # A overlaps nodes 1 and 2; B overlaps nodes 2 and 3; C overlaps node 4.
    table = ExchangeTable.from_records(
        [
            _overlap("A", 0, 0, 100.0, 1, 60.0),
            _overlap("A", 0, 0, 100.0, 2, 40.0),
            _overlap("B", 0, 1, 100.0, 2, 50.0),
            _overlap("B", 0, 1, 100.0, 3, 50.0),
            _overlap("C", 0, 2, 100.0, 4, 100.0),
        ]
    )
    depth = np.array([0.30, 0.10, 0.20, 0.0])
    np.testing.assert_array_equal(
        table.minimum_by_vic_cell_for_model("GW", depth), [0.10, 0.10, 0.0]
    )


def test_minimum_bound_keeps_every_node_within_its_allowance():
    table = ExchangeTable.from_records(
        [
            _overlap("A", 0, 0, 100.0, 1, 60.0),
            _overlap("A", 0, 0, 100.0, 2, 40.0),
            _overlap("B", 0, 1, 100.0, 2, 50.0),
            _overlap("B", 0, 1, 100.0, 3, 50.0),
        ]
    )
    allowance_m = np.array([0.30, 0.10, 0.20])
    node_area = np.array([60.0, 90.0, 50.0])
    vic_limit_mm = table.minimum_by_vic_cell_for_model("GW", allowance_m) * 1000.0
    # VIC takes its full allowance (negative exchange is upward supply).
    mapped = table.map_vic_depth_to_model("GW", -vic_limit_mm, node_count=3)
    supplied_m3 = -mapped.volume_by_node_m3
    assert np.all(supplied_m3 <= allowance_m * node_area + 1e-12)


def test_cells_outside_a_model_are_neutral_for_the_mpi_minimum():
    table = ExchangeTable.from_records(
        [
            _overlap("A", 0, 0, 100.0, 1, 100.0),
            dict(_overlap("B", 0, 1, 100.0, 1, 100.0), mf6_model="OTHER"),
        ]
    )
    result = table.minimum_by_vic_cell_for_model("GW", np.array([0.2]))
    assert result[0] == 0.2 and np.isinf(result[1])


class _FakeXmi:
    """Two of three user nodes are active, as after IDOMAIN removal."""

    def __init__(self):
        self.values = {
            "GW/X": np.array([12.0, 9.0]),
            "GW/DIS/TOP": np.array([10.0, 10.0]),
            "GW/DIS/BOT": np.array([8.0, 8.5]),
            "GW/STO/SY": np.array([0.2, 0.1]),
        }

    def get_var_address(self, name, component, subcomponent=""):
        return "/".join(part for part in (component, subcomponent, name) if part)

    def get_value_ptr(self, address):
        return self.values[address]


def test_drainable_depth_uses_saturated_thickness_below_cell_top():
    runtime = Mf6Runtime.__new__(Mf6Runtime)
    runtime.model_name = "GW"
    runtime.xmi = _FakeXmi()
    runtime._head_address = "GW/X"
    runtime._node_count = 3
    runtime._active_user_indices = np.array([0, 2])
    runtime._storage_geometry = None
    depth = runtime.drainable_depth_m(0.5, 1.0e-4)
    # Node 1: head above top, so thickness is top - bottom = 2 m.
    # Node 3: head 9.0, bottom 8.5, so thickness is 0.5 m.
    np.testing.assert_allclose(
        depth, [0.5 * 0.2 * (2.0 - 1e-4), np.nan, 0.5 * 0.1 * (0.5 - 1e-4)]
    )


def test_drainable_depth_is_zero_below_the_dry_thickness():
    runtime = Mf6Runtime.__new__(Mf6Runtime)
    runtime.model_name = "GW"
    runtime.xmi = _FakeXmi()
    runtime.xmi.values["GW/X"] = np.array([8.00005, 8.4])
    runtime._head_address = "GW/X"
    runtime._node_count = 3
    runtime._active_user_indices = np.array([0, 2])
    runtime._storage_geometry = None
    depth = runtime.drainable_depth_m(0.5, 1.0e-4)
    assert depth[0] == 0.0 and depth[2] == 0.0


@pytest.mark.integration
def test_saturated_soil_cases_in_compiled_vic():
    """Run the seven hydraulic cases against the compiled VIC library."""
    library = os.environ.get("VICMF6_CESM_LIBRARY")
    compiler = shutil.which("mpicc") or shutil.which("cc")
    if not library or compiler is None:
        pytest.skip("set VICMF6_CESM_LIBRARY to a built libvic_cesm.so")
    vic = REPOSITORY / "bundle/components/vic/vic"
    source = REPOSITORY / "tests/native/saturated_return_cases.c"
    binary = Path(os.environ.get("TMPDIR", "/tmp")) / f"vicmf6-sat-{os.getpid()}"
    subprocess.run(
        [
            compiler,
            "-std=c99",
            f"-I{vic}/vic_run/include",
            f"-I{vic}/drivers/shared_all/include",
            str(source),
            library,
            "-lm",
            "-o",
            str(binary),
        ],
        check=True,
    )
    try:
        result = subprocess.run([str(binary)], capture_output=True, text=True)
    finally:
        binary.unlink(missing_ok=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.count(",") == 8 * 2


@pytest.mark.integration
def test_exchange_bound_cases_in_compiled_vic():
    """Check the capillary-rise and drainage caps against their closed forms."""
    library = os.environ.get("VICMF6_CESM_LIBRARY")
    compiler = shutil.which("mpicc") or shutil.which("cc")
    if not library or compiler is None:
        pytest.skip("set VICMF6_CESM_LIBRARY to a built libvic_cesm.so")
    vic = REPOSITORY / "bundle/components/vic/vic"
    source = REPOSITORY / "tests/native/exchange_bound_cases.c"
    binary = Path(os.environ.get("TMPDIR", "/tmp")) / f"vicmf6-bound-{os.getpid()}"
    subprocess.run(
        [
            compiler,
            "-std=c99",
            f"-I{vic}/vic_run/include",
            f"-I{vic}/drivers/shared_all/include",
            str(source),
            library,
            "-lm",
            "-o",
            str(binary),
        ],
        check=True,
    )
    try:
        result = subprocess.run([str(binary)], capture_output=True, text=True)
    finally:
        binary.unlink(missing_ok=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.count(",") == 7 * 2
