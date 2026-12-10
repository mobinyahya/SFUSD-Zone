"""reserve-settings.language_programs: reserves at language pathways too."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from assignment.student_assignment.da.guardrail_setup import GuardrailSetup
from assignment.student_assignment.market_generator import policy_market as pm

POLICY_CONFIG = Path(__file__).resolve().parents[3] / (
    "assignment/configs/policy_configs/restrictive_aa_sib_no_ctip_reserves.yaml"
)
CITYWIDE = 618
#: An attendance-area school (600) and a citywide one (618), each with GE and
#: language programs, plus a special-education program that never reserves.
PROGRAMS = ["600-GE-KG", "600-SN-KG", "600-CE-KG", "600-AF-KG", "618-GE-KG", "618-MN-KG"]
FRACTION = (0.5, 0.5)
RATIOS = (0.57, 0.43)


def _config(**reserve_settings):
    return {
        "guard-rails": 0,
        "reserve-settings": {
            "column": "freelunch_prob",
            "thresholds": "percentile:50",
            "lower_disadvantaged": True,
            "reserve_fraction": list(FRACTION),
            **reserve_settings,
        },
        "citywide-reserve-ratios": list(RATIOS),
        "citywide-separate-reserves": True,
    }


def _policy_market(config):
    frame = pd.DataFrame({"freelunch_prob": [0.1, 0.2, 0.8, 0.9]})
    table = pd.DataFrame(
        {
            "program_id": PROGRAMS,
            "school_id": [int(p.split("-")[0]) for p in PROGRAMS],
        }
    )
    return pm._reserves(config, frame, table, [CITYWIDE])


def _simulator(config):
    setup = GuardrailSetup.__new__(GuardrailSetup)
    setup.classOfStudent = np.array([0, 0, 1, 1])
    setup.num_classes = 2
    setup.num_programs = len(PROGRAMS)
    setup.n = 4
    setup.programs = SimpleNamespace(
        program_type=pd.Series([p.split("-")[1] for p in PROGRAMS]),
        indices={p: j + 1 for j, p in enumerate(PROGRAMS)},
    )
    setup.schools = SimpleNamespace(citywide_schools=[CITYWIDE])
    setup.market = SimpleNamespace(config=config)
    setup._set_up_program_reserves(config["reserve-settings"])
    return {
        program: tuple(setup.program_reserve_frac[j])
        for j, program in enumerate(PROGRAMS)
        if setup.program_reserve_frac[j].any()
    }


@pytest.mark.parametrize(
    ("settings", "expected"),
    [
        # Default: GE alone, the citywide school's at its own ratios.
        ({}, {"600-GE-KG": FRACTION, "618-GE-KG": RATIOS}),
        (
            {"language_programs": True},
            {
                "600-GE-KG": FRACTION,
                "600-SN-KG": FRACTION,
                "600-CE-KG": FRACTION,
                "618-GE-KG": RATIOS,
                "618-MN-KG": RATIOS,
            },
        ),
        # "DC citywide GE": the citywide school's GE program alone.
        ({"citywide_only": True}, {"618-GE-KG": RATIOS}),
        # "DC citywide all": every citywide seat -- the citywide school's GE
        # and every language program, wherever it is.
        (
            {"language_programs": True, "citywide_only": True},
            {
                "600-SN-KG": FRACTION,
                "600-CE-KG": FRACTION,
                "618-GE-KG": RATIOS,
                "618-MN-KG": RATIOS,
            },
        ),
    ],
)
def test_both_paths_reserve_the_same_programs(settings, expected):
    config = _config(**settings)
    _, _, _, fractions = _policy_market(config)
    assert fractions == expected
    assert _simulator(config) == pytest.approx(expected)


def test_without_separate_citywide_reserves_language_programs_take_the_fraction():
    config = {**_config(language_programs=True), "citywide-separate-reserves": False}
    _, _, _, fractions = _policy_market(config)
    assert fractions["618-MN-KG"] == FRACTION
    assert _simulator(config)["618-MN-KG"] == pytest.approx(FRACTION)


def _policy(**reserve_settings):
    """The 11-18 reserves policy, with ``reserve_settings`` added."""
    config = yaml.safe_load(POLICY_CONFIG.read_text())
    config["reserve-settings"] = {**config["reserve-settings"], **reserve_settings}
    return config


def test_off_is_the_default_and_keeps_the_market_key():
    assert _policy_market(_config())[3] == _policy_market(_config(language_programs=False))[3]
    # The settings that key the cache: an absent option stays absent, so every
    # existing policy keeps its market; turning it on keys a new one.
    base = pm.policy_market_settings(_policy())
    assert "language_programs" not in base["reserve-settings"]
    assert pm.policy_market_settings(_policy(language_programs=True)) != base


def test_a_non_boolean_is_rejected():
    with pytest.raises(ValueError, match="language_programs"):
        pm.reserved_program_types({"language_programs": "yes"})
    # Off the shared path, so the simulator would run its own code -- which
    # raises the same error.
    reasons = pm.unmodelled_policy_settings(_policy(language_programs=1), "simulator")
    assert [reason.split("=")[0] for reason in reasons] == ["reserve-settings"]
    for consumer in pm.CONSUMERS:
        assert pm.unmodelled_policy_settings(_policy(language_programs=True), consumer) == []


def test_zone_share_reserves_reject_language_programs():
    config = _config(language_programs=True)
    del config["reserve-settings"]["reserve_fraction"]
    with pytest.raises(ValueError, match="needs a reserve_fraction"):
        _simulator(config)
