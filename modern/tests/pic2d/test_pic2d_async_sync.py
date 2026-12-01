"""Pure CPU/NumPy unit and exact-equivalence tests for Tier 1.3 async sync."""

from __future__ import annotations

import json

import numpy as np
import pytest

from cft_revival.pic2d.async_sync import (
    TELEMETRY_STRIDE,
    AsyncSyncConfig,
    CpuTelemetryRingBuffer,
    DecoupledNeutralSubstepScheduler,
    DeviceTelemetryRingBuffer,
    SyncSchedulePlan,
    TelemetryRecord,
    create_telemetry_ring_buffer,
    step_neutral_continuity_pde,
)
from cft_revival.pic2d.mesh import build_mesh_masks
from cft_revival.pic2d.models import (
    ELEMENTARY_CHARGE_C,
    ChannelGeometry,
    Grid2D,
    PIC2DStabilityError,
    PIC2DValidationError,
)
from cft_revival.pic2d.neutrals_spatial import (
    NEUTRAL_RNG_STREAM,
    CellSinks,
    NeutralParticles,
    SpatialNeutralConfig,
    SpatialNeutrals,
    SpatialNeutralState,
)


# ---------------------------------------------------------------------------
# 1. AsyncSyncConfig validation & JSON round-trip
# ---------------------------------------------------------------------------
class TestAsyncSyncConfig:
    def test_defaults_and_properties(self) -> None:
        cfg = AsyncSyncConfig()
        assert cfg.enabled is False
        assert cfg.host_sync_steps == 500
        assert cfg.neutral_substep_steps == 50
        assert cfg.ring_buffer_slots == 32
        assert cfg.compact_on_sync_only is True
        assert cfg.fail_closed_overflow is True
        assert cfg.is_divisible is True
        assert cfg.neutral_substeps_per_sync == 10
        assert cfg.min_lossless_ring_slots == 10
        assert cfg.nominal_sync_reduction_ratio == pytest.approx(1.0)
        cfg.validate_lossless_ring_capacity()

        enabled_cfg = AsyncSyncConfig(enabled=True, host_sync_steps=500, neutral_substep_steps=50)
        assert enabled_cfg.nominal_sync_reduction_ratio == pytest.approx(10.0)

    def test_frozen_immutability(self) -> None:
        cfg = AsyncSyncConfig(enabled=True)
        with pytest.raises(AttributeError):
            cfg.host_sync_steps = 1000  # type: ignore[misc]

    def test_json_round_trip(self) -> None:
        cfg = AsyncSyncConfig(
            enabled=True,
            host_sync_steps=750,
            neutral_substep_steps=25,
            ring_buffer_slots=64,
            compact_on_sync_only=False,
            fail_closed_overflow=False,
        )
        encoded = json.dumps(cfg.to_dict())
        decoded = AsyncSyncConfig.from_dict(json.loads(encoded))
        assert decoded == cfg
        assert decoded.to_dict() == cfg.to_dict()

    def test_from_dict_defaults_and_error_handling(self) -> None:
        assert AsyncSyncConfig.from_dict({}) == AsyncSyncConfig()
        assert AsyncSyncConfig.from_dict({"enabled": True, "host_sync_steps": 1000}) == AsyncSyncConfig(
            enabled=True,
            host_sync_steps=1000,
        )

        with pytest.raises(PIC2DValidationError, match="mapping"):
            AsyncSyncConfig.from_dict(["not", "a", "mapping"])  # type: ignore[arg-type]

        with pytest.raises(PIC2DValidationError, match="Unknown AsyncSyncConfig"):
            AsyncSyncConfig.from_dict({"enabled": True, "bogus_key": 123})

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"enabled": 1},
            {"enabled": "true"},
            {"compact_on_sync_only": 0},
            {"fail_closed_overflow": None},
            {"host_sync_steps": 0},
            {"host_sync_steps": -10},
            {"host_sync_steps": True},
            {"host_sync_steps": 500.0},
            {"neutral_substep_steps": 0},
            {"neutral_substep_steps": False},
            {"ring_buffer_slots": 0},
            {"ring_buffer_slots": -4},
            {"ring_buffer_slots": 32.5},
        ],
    )
    def test_invalid_fields_rejected(self, kwargs: dict) -> None:
        with pytest.raises(PIC2DValidationError):
            AsyncSyncConfig(**kwargs)

    def test_validate_lossless_ring_capacity(self) -> None:
        # Divisible: 500 / 50 = 10 slots needed
        AsyncSyncConfig(enabled=True, host_sync_steps=500, neutral_substep_steps=50, ring_buffer_slots=10).validate_lossless_ring_capacity()
        with pytest.raises(PIC2DValidationError, match="ring_buffer_slots"):
            AsyncSyncConfig(enabled=True, host_sync_steps=500, neutral_substep_steps=50, ring_buffer_slots=9).validate_lossless_ring_capacity()

        # Non-divisible: ceil(120 / 50) = 3 neutral substeps + 1 chunk-end slot = 4
        non_div = AsyncSyncConfig(enabled=True, host_sync_steps=120, neutral_substep_steps=50, ring_buffer_slots=4)
        assert non_div.is_divisible is False
        assert non_div.min_lossless_ring_slots == 4
        non_div.validate_lossless_ring_capacity()
        with pytest.raises(PIC2DValidationError):
            AsyncSyncConfig(enabled=True, host_sync_steps=120, neutral_substep_steps=50, ring_buffer_slots=3).validate_lossless_ring_capacity()


# ---------------------------------------------------------------------------
# 2. SyncSchedulePlan exactness & edge cases
# ---------------------------------------------------------------------------
class TestSyncSchedulePlan:
    def test_ten_x_sync_reduction_and_exact_cadence(self) -> None:
        plan = SyncSchedulePlan.plan_window(
            start_step=0,
            n_steps=2000,
            host_sync_steps=500,
            neutral_substep_steps=50,
            diagnostic_steps=None,
        )
        assert plan.total_steps == 2000
        assert plan.host_sync_count == 4
        assert plan.host_sync_steps_at == (500, 1000, 1500, 2000)
        assert plan.neutral_substep_count == 40
        assert plan.all_neutral_substeps == tuple(range(50, 2001, 50))
        assert plan.baseline_sync_count == 40
        assert plan.sync_reduction_ratio == pytest.approx(10.0)
        assert plan.max_chunk_steps == 500
        assert plan.max_telemetry_slots_per_chunk == 10
        plan.verify_ring_buffer_capacity(10)

        for idx, chunk in enumerate(plan.chunks):
            assert chunk.chunk_index == idx
            assert chunk.start_step == idx * 500
            assert chunk.end_step == (idx + 1) * 500
            assert chunk.n_steps == 500
            assert chunk.neutral_substep_count == 10
            assert chunk.local_neutral_indices == tuple(range(49, 500, 50))
            assert chunk.telemetry_record_steps == chunk.neutral_substep_steps
            assert chunk.is_cadence_sync is True
            assert chunk.is_diagnostic_sync is False
            assert chunk.requires_host_sync is True
            assert chunk.requires_overflow_check is True
            assert chunk.graph_capturable is True
            segs = chunk.substep_segments()
            assert len(segs) == 10
            assert all(seg_end - seg_start == 50 and ends_n for seg_start, seg_end, ends_n in segs)

        assert plan.chunks[-1].is_window_end is True
        assert plan.chunks[-1].sync_reasons == ("cadence", "window_end")
        assert plan.chunks[0].sync_reasons == ("cadence",)

    def test_non_divisible_cadences_and_window_length(self) -> None:
        # Prime neutral cadence (37) inside 500-step macro-chunks across 1000 steps
        plan = SyncSchedulePlan.plan_window(
            start_step=0,
            n_steps=1000,
            host_sync_steps=500,
            neutral_substep_steps=37,
        )
        assert plan.total_steps == 1000
        assert plan.host_sync_count == 2
        assert plan.host_sync_steps_at == (500, 1000)
        expected_neutrals = tuple(range(37, 1001, 37))
        assert plan.all_neutral_substeps == expected_neutrals
        # Verify exact 37-step gap even across the host-sync boundary at step 500
        diffs = np.diff(plan.all_neutral_substeps)
        assert np.all(diffs == 37)
        # Because 500 is not a multiple of 37, chunk 0 also records chunk-end telemetry at 500
        assert plan.chunks[0].telemetry_record_steps[-1] == 500
        assert plan.chunks[0].substep_segments()[-1] == (481, 500, False)

        # Non-divisible n_steps, host_sync_steps, neutral_substep_steps
        plan2 = SyncSchedulePlan.plan_window(
            start_step=0,
            n_steps=123,
            host_sync_steps=50,
            neutral_substep_steps=15,
        )
        assert plan2.total_steps == 123
        assert plan2.host_sync_steps_at == (50, 100, 123)
        assert [c.n_steps for c in plan2.chunks] == [50, 50, 23]
        assert plan2.all_neutral_substeps == (15, 30, 45, 60, 75, 90, 105, 120)
        assert plan2.chunks[-1].sync_reasons == ("window_end",)

    def test_host_sync_shorter_than_neutral_substep(self) -> None:
        plan = SyncSchedulePlan.plan_window(
            start_step=0,
            n_steps=120,
            host_sync_steps=20,
            neutral_substep_steps=50,
        )
        assert plan.total_steps == 120
        assert plan.host_sync_steps_at == (20, 40, 60, 80, 100, 120)
        assert plan.all_neutral_substeps == (50, 100)
        # Chunks with 0 neutral substeps still record end-of-chunk telemetry
        assert plan.chunks[0].neutral_substep_steps == ()
        assert plan.chunks[0].telemetry_record_steps == (20,)
        assert plan.chunks[2].neutral_substep_steps == (50,)
        assert plan.chunks[2].telemetry_record_steps == (50, 60)

    def test_diagnostic_boundary_alignment(self) -> None:
        plan = SyncSchedulePlan.plan_window(
            start_step=0,
            n_steps=1000,
            host_sync_steps=500,
            neutral_substep_steps=50,
            diagnostic_steps=[750, 250, 250, 0, 1500, 500],  # unsorted, duplicate, out-of-range
        )
        assert plan.diagnostic_steps == (250, 500, 750)
        assert plan.host_sync_steps_at == (250, 500, 750, 1000)
        assert plan.total_steps == 1000
        assert plan.all_neutral_substeps == tuple(range(50, 1001, 50))
        assert plan.max_chunk_steps == 250
        assert [c.is_diagnostic_sync for c in plan.chunks] == [True, True, True, False]
        assert [c.is_cadence_sync for c in plan.chunks] == [False, True, False, True]
        assert plan.chunks[0].sync_reasons == ("diagnostic",)
        assert plan.chunks[1].sync_reasons == ("cadence", "diagnostic")

    def test_nonzero_start_step_and_window_split_invariance(self) -> None:
        full = SyncSchedulePlan.plan_window(
            start_step=0,
            n_steps=1000,
            host_sync_steps=500,
            neutral_substep_steps=37,
        )
        part_a = SyncSchedulePlan.plan_window(
            start_step=0,
            n_steps=350,
            host_sync_steps=500,
            neutral_substep_steps=37,
        )
        part_b = SyncSchedulePlan.plan_window(
            start_step=350,
            n_steps=650,
            host_sync_steps=500,
            neutral_substep_steps=37,
        )
        assert part_a.total_steps + part_b.total_steps == full.total_steps
        assert part_a.all_neutral_substeps + part_b.all_neutral_substeps == full.all_neutral_substeps
        assert part_b.host_sync_steps_at == (500, 1000)
        assert all(1 <= c.n_steps <= 500 for c in part_b.chunks)

    def test_empty_window_and_from_config(self) -> None:
        empty = SyncSchedulePlan.plan_window(100, 0, 500, 50, diagnostic_steps=[100, 200])
        assert empty.total_steps == 0
        assert empty.host_sync_count == 0
        assert empty.neutral_substep_count == 0
        assert empty.chunks == ()
        assert empty.sync_reduction_ratio == pytest.approx(1.0)

        disabled_cfg = AsyncSyncConfig(enabled=False, host_sync_steps=500, neutral_substep_steps=50)
        coupled = SyncSchedulePlan.from_config(disabled_cfg, start_step=0, n_steps=500)
        assert coupled.host_sync_count == 10
        assert coupled.sync_reduction_ratio == pytest.approx(1.0)

        enabled_cfg = AsyncSyncConfig(enabled=True, host_sync_steps=500, neutral_substep_steps=50)
        decoupled = SyncSchedulePlan.from_config(enabled_cfg, start_step=0, n_steps=500)
        assert decoupled.host_sync_count == 1
        assert decoupled.sync_reduction_ratio == pytest.approx(10.0)

        with pytest.raises(PIC2DValidationError):
            decoupled.verify_ring_buffer_capacity(9)

        # JSON-serializable summary
        serialized = json.dumps(decoupled.to_dict())
        assert '"sync_reduction_ratio": 10.0' in serialized


# ---------------------------------------------------------------------------
# 3. CpuTelemetryRingBuffer overflow, wraparound & lossless drain
# ---------------------------------------------------------------------------
class TestCpuTelemetryRingBuffer:
    def test_telemetry_record_round_trip(self) -> None:
        rec = TelemetryRecord(
            step=150,
            e_alive=42000,
            i_alive=41950,
            i_discharge_a=0.415,
            v_anode_v=285.5,
            i_wall_e_a=0.082,
            i_wall_i_a=0.079,
            overflow_flag=False,
            invalid_flag=False,
            peak_density_per_m3=3.5e17,
            max_speed2_m2_per_s2=1.2e13,
            neutral_substeps=3,
        )
        row = rec.to_row()
        assert row.shape == (TELEMETRY_STRIDE,)
        assert TelemetryRecord.from_row(row) == rec
        assert TelemetryRecord.from_dict(json.loads(json.dumps(rec.to_dict()))) == rec

    def test_lossless_drain_across_repeated_wraparounds(self) -> None:
        ring = CpuTelemetryRingBuffer(capacity=4, fail_closed_overflow=True)
        collected: list[TelemetryRecord] = []

        # 10 batches of 3 records = 30 records across a 4-slot ring (7+ full wraparounds)
        step = 0
        for batch in range(10):
            for _ in range(3):
                step += 50
                ring.record_values(
                    step=step,
                    e_alive=1000 + step,
                    i_alive=1000 + step - 5,
                    i_discharge_a=0.25 + 1e-4 * step,
                    v_anode_v=300.0 - 0.01 * batch,
                    i_wall_e_a=0.05,
                    i_wall_i_a=0.048,
                    neutral_substeps=step // 50,
                )
            assert ring.unread_count == 3
            assert ring.dropped_count == 0
            drained = ring.drain_to_records()
            assert len(drained) == 3
            assert ring.unread_count == 0
            collected.extend(drained)

        assert len(collected) == 30
        assert [r.step for r in collected] == [50 * (k + 1) for k in range(30)]
        assert [r.e_alive for r in collected] == [1000 + 50 * (k + 1) for k in range(30)]
        assert ring.total_written == 30
        assert ring.total_drained == 30
        assert ring.total_overflow_events == 0
        assert ring.last_dropped_count == 0
        # Draining an empty ring is lossless and returns []
        assert ring.drain_to_records() == []

    def test_exact_capacity_boundary_is_lossless(self) -> None:
        ring = CpuTelemetryRingBuffer(capacity=4, fail_closed_overflow=True)
        for k in range(1, 5):
            ring.record_values(
                step=k * 50,
                e_alive=100 * k,
                i_alive=100 * k,
                i_discharge_a=0.1 * k,
                v_anode_v=250.0,
                i_wall_e_a=0.01,
                i_wall_i_a=0.01,
            )
        assert ring.unread_count == 4
        assert ring.ring_overflow_count == 0
        records = ring.drain_to_records()
        assert [r.step for r in records] == [50, 100, 150, 200]

    def test_ring_wraparound_overflow_fail_closed_and_non_fatal(self) -> None:
        # Fail-closed mode raises PIC2DValidationError on overwrite
        ring_strict = CpuTelemetryRingBuffer(capacity=4, fail_closed_overflow=True)
        for k in range(1, 8):  # 7 writes into 4-slot ring -> 3 overwritten
            ring_strict.record_values(
                step=k * 50,
                e_alive=1000 + k,
                i_alive=1000 + k,
                i_discharge_a=0.2,
                v_anode_v=300.0,
                i_wall_e_a=0.02,
                i_wall_i_a=0.02,
            )
        assert ring_strict.unread_count == 7
        assert ring_strict.dropped_count == 3
        assert ring_strict.ring_overflow_count == 3
        with pytest.raises(PIC2DValidationError, match="ring buffer overflowed"):
            ring_strict.drain_to_records()
        assert ring_strict.last_dropped_count == 3
        assert ring_strict.total_overflow_events == 3

        # Non-fail-closed mode returns the 4 most recent records in exact chronological order
        ring_soft = CpuTelemetryRingBuffer(capacity=4, fail_closed_overflow=False)
        for k in range(1, 8):
            ring_soft.record_values(
                step=k * 50,
                e_alive=1000 + k,
                i_alive=1000 + k,
                i_discharge_a=0.2,
                v_anode_v=300.0,
                i_wall_e_a=0.02,
                i_wall_i_a=0.02,
            )
        retained = ring_soft.drain_to_records()
        assert [r.step for r in retained] == [200, 250, 300, 350]
        assert ring_soft.last_dropped_count == 3
        assert ring_soft.total_overflow_events == 3

    def test_particle_overflow_and_invalid_step_fail_closed(self) -> None:
        ring = CpuTelemetryRingBuffer(capacity=8, fail_closed_overflow=True)
        ring.record_values(
            step=50, e_alive=500, i_alive=500, i_discharge_a=0.3, v_anode_v=300.0, i_wall_e_a=0.05, i_wall_i_a=0.05
        )
        ring.record_values(
            step=100,
            e_alive=512,
            i_alive=500,
            i_discharge_a=0.3,
            v_anode_v=300.0,
            i_wall_e_a=0.05,
            i_wall_i_a=0.05,
            overflow_flag=True,
        )
        with pytest.raises(PIC2DValidationError, match="capacity overflow"):
            ring.drain_to_records()

        ring.reset()
        ring.record_values(
            step=150,
            e_alive=500,
            i_alive=500,
            i_discharge_a=0.3,
            v_anode_v=300.0,
            i_wall_e_a=0.05,
            i_wall_i_a=0.05,
            invalid_flag=True,
        )
        with pytest.raises(PIC2DStabilityError, match="Courant"):
            ring.drain_to_records()

    def test_interval_stats_delta_currents(self) -> None:
        ring = CpuTelemetryRingBuffer(capacity=8)
        macro_weight = 1.0e8
        q_macro = ELEMENTARY_CHARGE_C * macro_weight
        dt_s = 1.0e-11

        ring.reset_interval(base_step=500)
        # First substep (50 steps): 120 e anode, 20 i anode, 30 e wall, 10 i wall
        ring.record_from_interval_stats(
            local_step=50,
            e_alive=4000,
            i_alive=3990,
            cum_e_anode=120.0,
            cum_i_anode=20.0,
            cum_e_wall=30.0,
            cum_i_wall=10.0,
            v_anode_v=290.0,
            charge_per_macro=q_macro,
            dt_s=dt_s,
            neutral_substeps=1,
        )
        # Second substep (another 50 steps): cumulative increases by +180 e anode, +30 i anode, +40 e wall, +25 i wall
        ring.record_from_interval_stats(
            local_step=100,
            e_alive=4050,
            i_alive=4020,
            cum_e_anode=300.0,
            cum_i_anode=50.0,
            cum_e_wall=70.0,
            cum_i_wall=35.0,
            v_anode_v=288.0,
            charge_per_macro=q_macro,
            dt_s=dt_s,
            neutral_substeps=2,
        )
        recs = ring.drain_to_records()
        assert len(recs) == 2
        dt_sub = 50.0 * dt_s
        assert recs[0].step == 550
        assert recs[0].i_discharge_a == pytest.approx((120.0 - 20.0) * q_macro / dt_sub)
        assert recs[0].i_wall_e_a == pytest.approx(30.0 * q_macro / dt_sub)
        assert recs[0].i_wall_i_a == pytest.approx(10.0 * q_macro / dt_sub)

        assert recs[1].step == 600
        assert recs[1].i_discharge_a == pytest.approx((180.0 - 30.0) * q_macro / dt_sub)
        assert recs[1].i_wall_e_a == pytest.approx(40.0 * q_macro / dt_sub)
        assert recs[1].i_wall_i_a == pytest.approx(25.0 * q_macro / dt_sub)

    def test_factory_and_api_parity(self) -> None:
        cfg = AsyncSyncConfig(enabled=True, ring_buffer_slots=16, fail_closed_overflow=True)
        cpu_buf = create_telemetry_ring_buffer(cfg, device=None)
        assert isinstance(cpu_buf, CpuTelemetryRingBuffer)
        assert cpu_buf.capacity == 16
        assert cpu_buf.fail_closed_overflow is True

        # Confirm CPU and Device ring buffers expose identical core public methods
        for attr in ("reset", "reset_interval", "record", "record_values", "drain_to_records"):
            assert callable(getattr(CpuTelemetryRingBuffer, attr))
            assert callable(getattr(DeviceTelemetryRingBuffer, attr))


# ---------------------------------------------------------------------------
# 4. Exact numerical equivalence of decoupled neutral substepping
# ---------------------------------------------------------------------------
class TestDecoupledNeutralSubstepEquivalence:
    def test_pde_decoupled_vs_coupled_is_bit_identical(self) -> None:
        nr, nz = 4, 16
        z_frac = np.linspace(0.0, 1.0, nz)[None, :]
        r_frac = np.linspace(0.0, 1.0, nr)[:, None]
        initial_n = (8.0e19 * (1.0 - 0.65 * z_frac) * (1.0 + 0.05 * r_frac)).astype(np.float64)
        # Spatially peaked ionization rate in the mid-channel
        iz_rate = 1.5e4 * np.exp(-((z_frac - 0.55) / 0.2) ** 2) * np.ones((nr, 1))

        scheduler = DecoupledNeutralSubstepScheduler(
            neutral_substep_steps=50,
            macro_window_steps=500,
            ring_buffer_slots=32,
            fail_closed_overflow=True,
        )
        report = scheduler.verify_pde_equivalence(
            initial_density_per_m3=initial_n,
            n_steps=1500,
            dt_pic_s=5.0e-11,
            dz_m=5.0e-4,
            u_z_m_per_s=240.0,
            diffusion_m2_per_s=0.12,
            anode_feed_flux_per_m2_s=1.8e22,
            exit_effusion_speed_m_per_s=75.0,
            ionization_rate_per_s=iz_rate,
            recycle_fraction=0.25,
        )

        assert report.total_steps == 1500
        assert report.neutral_substeps_executed == 30
        assert report.coupled_host_syncs == 30
        assert report.decoupled_host_syncs == 3
        assert report.sync_reduction_ratio == pytest.approx(10.0)
        assert report.bitwise_identical is True
        assert report.max_abs_diff == 0.0
        assert report.max_rel_diff == 0.0
        assert np.array_equal(report.coupled_final_density, report.decoupled_final_density)
        # Ensure the PDE actually evolved the density non-trivially
        assert not np.array_equal(report.decoupled_final_density, initial_n)
        assert np.all(np.isfinite(report.decoupled_final_density))
        assert np.all(report.decoupled_final_density >= 0.0)
        assert len(report.drained_telemetry_records) == 30
        assert [r.step for r in report.drained_telemetry_records] == list(range(50, 1501, 50))
        assert report.to_dict()["bitwise_identical"] is True

    def test_pde_non_divisible_with_diagnostics_and_offset_start(self) -> None:
        initial_n = np.linspace(6.0e19, 2.0e19, 12, dtype=np.float64)
        scheduler = DecoupledNeutralSubstepScheduler(
            neutral_substep_steps=25,
            macro_window_steps=130,
            ring_buffer_slots=16,
        )
        report = scheduler.verify_pde_equivalence(
            initial_density_per_m3=initial_n,
            start_step=17,
            n_steps=500,
            dt_pic_s=4.0e-11,
            dz_m=6.0e-4,
            u_z_m_per_s=200.0,
            diffusion_m2_per_s=0.08,
            anode_feed_flux_per_m2_s=1.2e22,
            exit_effusion_speed_m_per_s=65.0,
            ionization_rate_per_s=8.0e3,
            diagnostic_steps=[200, 412],
        )
        assert report.bitwise_identical is True
        assert report.max_abs_diff == 0.0
        assert report.decoupled_host_syncs < report.coupled_host_syncs
        assert all(step % 25 == 0 for step in report.substep_global_steps)
        assert np.array_equal(report.coupled_final_density, report.decoupled_final_density)

    def test_step_neutral_continuity_pde_validation(self) -> None:
        with pytest.raises(PIC2DValidationError):
            step_neutral_continuity_pde(
                np.ones((2, 4)),
                np.zeros((2, 3)),
                dt_neutral_s=1e-9,
                dz_m=1e-3,
                u_z_m_per_s=100.0,
                diffusion_m2_per_s=0.1,
                anode_feed_flux_per_m2_s=1e20,
                exit_effusion_speed_m_per_s=50.0,
            )

    def test_spatial_neutrals_v1_decoupled_vs_coupled_bit_identical(self) -> None:
        """Prove Open-CFT's actual SpatialNeutrals model is bit-identical under decoupled substeps."""
        geom = ChannelGeometry(
            bore_radius_m=2.0e-3,
            z_min_m=0.0,
            z_max_m=8.0e-3,
            cone_start_z_m=8.0e-3,
            exit_radius_m=2.0e-3,
        )
        grid = Grid2D(geom, radial_cells=4, axial_cells=8)
        masks = build_mesh_masks(grid)

        dt_pic_s = 1.0e-10
        neutral_cfg = SpatialNeutralConfig(
            feed_atoms_per_s=4.0e18,
            macro_weight=5.0e10,
            substep_steps=50,
            time_acceleration=10.0,
            initial_profile="uniform",
            initial_density_per_m3=2.0e19,
        )
        spatial = SpatialNeutrals(
            neutral_cfg,
            masks,
            temperature_k=500.0,
            ceiling_density_per_m3=2.0e20,
            dt_s=dt_pic_s,
            ion_macro_weight=1.0e8,
        )
        base_seed = 20260904
        init_state = spatial.initial_state(np.random.default_rng(base_seed))

        def _clone_spatial(state: SpatialNeutralState) -> SpatialNeutralState:
            p = state.particles
            cloned_p = NeutralParticles(
                p.r_m.copy(),
                p.z_m.copy(),
                p.vr_m_per_s.copy(),
                p.vt_m_per_s.copy(),
                p.vz_m_per_s.copy(),
                p.weight.copy(),
                p.state.copy(),
            )
            return SpatialNeutralState(
                cloned_p,
                state.debt_ground.copy(),
                state.debt_meta.copy(),
                state.debt_meta_super.copy(),
                state.pending_feed.copy(),
                state.pending_recycle.copy(),
                state.pending_return.copy(),
                state.pending_meta.copy(),
                state.density_per_m3.copy(),
                state.meta_density_per_m3.copy(),
                state.drift_r.copy(),
                state.drift_t.copy(),
                state.drift_z.copy(),
                state.thermal_speed.copy(),
                state.neutral_time_s,
                state.substeps,
            )

        def _create_sinks() -> CellSinks:
            return CellSinks.zeros(spatial.n_cells, spatial.ion_macro_weight)

        plasma_flat = masks.plasma_cell.ravel()

        def _accumulate(sinks: CellSinks, step_0: int, state: SpatialNeutralState) -> None:
            # Deterministic ionization & wall recycling proportional to current cell neutral density
            scale = 1.0 + 0.05 * np.cos(0.1 * float(step_0))
            iz_atoms = np.where(plasma_flat, state.density_per_m3 * spatial.cell_volume * 1.0e-5 * scale, 0.0)
            sinks.ground_ionization += iz_atoms
            sinks.recycle += 0.3 * iz_atoms

        def _advance(
            state: SpatialNeutralState,
            sinks: CellSinks,
            completed_step: int,
        ) -> tuple[SpatialNeutralState, np.ndarray]:
            # Exact Open-CFT per-step RNG stream convention: [seed, step, NEUTRAL_RNG_STREAM]
            rng = np.random.default_rng([base_seed, completed_step, NEUTRAL_RNG_STREAM])
            spatial.substep(state, sinks, rng, accumulate=False)
            return state, state.density_per_m3.reshape(spatial.nr, spatial.nz)

        scheduler = DecoupledNeutralSubstepScheduler(
            neutral_substep_steps=50,
            macro_window_steps=500,
            ring_buffer_slots=32,
        )
        report = scheduler.verify_equivalence(
            start_step=0,
            n_steps=1000,
            initial_state=init_state,
            clone_state=_clone_spatial,
            create_sinks=_create_sinks,
            accumulate_step_sinks=_accumulate,
            advance_neutral=_advance,
        )

        assert report.neutral_substeps_executed == 20
        assert report.coupled_host_syncs == 20
        assert report.decoupled_host_syncs == 2
        assert report.sync_reduction_ratio == pytest.approx(10.0)
        assert report.bitwise_identical is True
        assert report.max_abs_diff == 0.0
        assert np.array_equal(report.coupled_final_density, report.decoupled_final_density)
        assert not np.array_equal(
            report.decoupled_final_density,
            init_state.density_per_m3.reshape(spatial.nr, spatial.nz),
        )


def test_cuda_warp_backend_async_sync_step_graph_telemetry_ring() -> None:
    """Tier 1.3 end-to-end CUDA test: WarpBackend with AsyncSyncConfig captures in step_graph and drains ring."""

    from cft_revival.pic2d.fields import uniform_field_map
    from cft_revival.pic2d.models import (
        BoundaryPotentials,
        ChannelGeometry,
        Grid2D,
        PoissonConfig2D,
        StabilityLimits,
    )
    from cft_revival.pic2d.simulation import PIC2DConfig, SeedPlasmaConfig, Simulation
    from cft_revival.pic2d.warp_backend import device_available, warp_available

    if not (warp_available() and device_available("cuda:0")):
        pytest.skip("CUDA device unavailable")

    geom = ChannelGeometry(bore_radius_m=2.0e-3, z_min_m=0.0, z_max_m=8.0e-3, cone_start_z_m=8.0e-3, exit_radius_m=2.0e-3)
    grid = Grid2D(geom, radial_cells=8, axial_cells=16)
    cfg = PIC2DConfig(
        grid=grid,
        potentials=BoundaryPotentials(100.0, 0.0),
        dt_s=1.0e-12,
        macro_weight=5.0e6,
        poisson=PoissonConfig2D(method="device-direct", relative_tolerance=1.0e-8, max_iterations=1000),
        limits=StabilityLimits(
            max_omega_pe_dt=0.5,
            max_omega_ce_dt=2.0,
            max_cell_debye_ratio=20.0,
            max_particle_courant=1.0,
            max_collision_probability=0.5,
        ),
        seed_plasma=SeedPlasmaConfig(density_per_m3=1.0e16, electron_temperature_ev=2.0, ion_temperature_ev=0.1),
        async_sync=AsyncSyncConfig(enabled=True, host_sync_steps=20, neutral_substep_steps=5, ring_buffer_slots=16),
        series_interval_steps=20,
        runtime_stability_check_steps=20,
        device_sync_steps=20,
        ion_subcycle=5,
        seed=123,
    )
    field = uniform_field_map(grid, b_z_t=0.05)
    sim = Simulation(cfg, field, backend="warp", device="cuda:0", step_graph=True)
    st = sim.run(40)
    assert st.step == 40
    backend = sim.backend
    assert backend.telemetry_ring is not None
    assert len(backend.last_telemetry_records) >= 1
    rec = backend.last_telemetry_records[-1]
    assert rec.step == 40
    assert rec.v_anode_v == pytest.approx(100.0)
    assert rec.overflow_flag == 0.0
    assert rec.invalid_flag == 0.0
    assert backend.step_graph_active is True

