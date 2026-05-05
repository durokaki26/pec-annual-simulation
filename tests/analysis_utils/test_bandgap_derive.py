"""Tests for analysis/utils/bandgap_derive.py."""
import sys
from pathlib import Path

import pytest

# analysis/ is not part of the installed package, so add it to the path.
SIM_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SIM_ROOT))

from analysis.utils.bandgap_derive import (  # noqa: E402
    derive_tandem_from_bandgap,
    baseline_anchors,
)
from simulation.config.simulation_config import SimulationConfig  # noqa: E402

BASE_YAML = SIM_ROOT / "analysis" / "thesis_runs" / "configs" / "base_scenario.yaml"


@pytest.fixture
def baseline_cfg() -> SimulationConfig:
    return SimulationConfig.from_yaml(str(BASE_YAML))


class TestBaselineRoundtrip:
    """At baseline bandgaps the function must reproduce the input exactly."""

    def test_eg_voc_jsc_unchanged_at_baseline(self, baseline_cfg):
        top_name = baseline_cfg.cell_config.top_cell
        bot_name = baseline_cfg.cell_config.bottom_cell
        eg_top0 = baseline_cfg.cells[top_name].Eg
        eg_bot0 = baseline_cfg.cells[bot_name].Eg

        new_cfg = derive_tandem_from_bandgap(baseline_cfg, eg_top0, eg_bot0)

        for name in (top_name, bot_name):
            old, new = baseline_cfg.cells[name], new_cfg.cells[name]
            assert new.Eg == pytest.approx(old.Eg, rel=1e-12)
            assert new.j_sc_ref == pytest.approx(old.j_sc_ref, rel=1e-10)
            assert new.V_oc_ref == pytest.approx(old.V_oc_ref, rel=1e-12)

    def test_other_fields_unchanged(self, baseline_cfg):
        new_cfg = derive_tandem_from_bandgap(baseline_cfg, 1.82, 1.42)
        # spot-check unrelated fields
        assert new_cfg.kinetics.her.j0 == baseline_cfg.kinetics.her.j0
        assert new_cfg.ohmic.R_series == baseline_cfg.ohmic.R_series
        assert new_cfg.degradation.k_deg == baseline_cfg.degradation.k_deg

    def test_input_unmodified(self, baseline_cfg):
        eg_top_before = baseline_cfg.cells[baseline_cfg.cell_config.top_cell].Eg
        derive_tandem_from_bandgap(baseline_cfg, 1.7, 1.3)  # unrelated pair
        eg_top_after = baseline_cfg.cells[baseline_cfg.cell_config.top_cell].Eg
        assert eg_top_before == eg_top_after


class TestPhysicalCoupling:
    """Anchored W_oc and EQE_eff coupling must produce sensible numbers."""

    def test_higher_eg_gives_higher_voc_lower_jsc(self, baseline_cfg):
        # Increase top-cell bandgap by 0.05 eV
        top_name = baseline_cfg.cell_config.top_cell
        eg_bot = baseline_cfg.cells[baseline_cfg.cell_config.bottom_cell].Eg
        eg_top = baseline_cfg.cells[top_name].Eg + 0.05

        new = derive_tandem_from_bandgap(baseline_cfg, eg_top, eg_bot)
        old = baseline_cfg
        # V_oc rises by exactly 0.05 V (W_oc constant)
        assert new.cells[top_name].V_oc_ref - old.cells[top_name].V_oc_ref == pytest.approx(0.05, abs=1e-9)
        # j_sc drops (less above-bandgap photon flux)
        assert new.cells[top_name].j_sc_ref < old.cells[top_name].j_sc_ref

    def test_w_oc_offset_constant_across_eg_perturbations(self, baseline_cfg):
        top_name = baseline_cfg.cell_config.top_cell
        eg_bot = baseline_cfg.cells[baseline_cfg.cell_config.bottom_cell].Eg
        eg0 = baseline_cfg.cells[top_name].Eg
        w0 = eg0 - baseline_cfg.cells[top_name].V_oc_ref
        for de in (-0.10, -0.05, 0.05, 0.10):
            cfg2 = derive_tandem_from_bandgap(baseline_cfg, eg0 + de, eg_bot)
            top2 = cfg2.cells[top_name]
            assert (top2.Eg - top2.V_oc_ref) == pytest.approx(w0, abs=1e-9)

    def test_baseline_anchors_match_yaml(self, baseline_cfg):
        # GaInP/GaAs baseline: equal-deficit split W_oc ≈ 0.42 V each
        w_top, w_bot, eqe_top, eqe_bot = baseline_anchors(baseline_cfg)
        assert w_top == pytest.approx(0.42, abs=1e-3)
        assert w_bot == pytest.approx(0.42, abs=1e-3)
        # EQE_eff is the ratio between measured 12.1 mA and SQ AM1.5G
        # ideal at the bandgap. Roughly 0.71 for top (GaInP), 0.43 for bot (GaAs).
        assert 0.55 < eqe_top < 0.85
        assert 0.30 < eqe_bot < 0.60


class TestErrorPaths:

    def test_negative_eg_raises(self, baseline_cfg):
        with pytest.raises(ValueError):
            derive_tandem_from_bandgap(baseline_cfg, -0.1, 1.42)


if __name__ == "__main__":
    pytest.main([__file__])
