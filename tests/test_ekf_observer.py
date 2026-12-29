"""Gate 3 tests: EKF observer tracks hidden thinning and pinhole faults under noise."""

from __future__ import annotations

import numpy as np

from hydrosafe.cell_electrochem import cell_voltage
from hydrosafe.degradation_model import advance_stack_bdf
from hydrosafe.params import StackParams, StackState
from hydrosafe.state_observer import StackEKF


def test_ekf_tracks_hidden_thinning_under_sensor_noise() -> None:
    params = StackParams()
    rng = np.random.default_rng(123)

    # Plant starts 16 um thinner than EKF assumes (162 um vs 178 um) with 12 mV fade
    true_state = StackState(
        t_k=350.15,
        y_h2_o2=0.012,
        delta_m_m=162.0e-6,
        delta_v_deg_v=0.012,
        prev_current_a=550.0,
    )
    ekf = StackEKF(
        params,
        initial_delta_m_m=params.delta_m0_m,
        initial_delta_v_deg_v=0.0,
        initial_y_h2_o2=0.008,
        sigma_v_v=0.002,
        sigma_t_k=0.2,
        sigma_y_mol_frac=0.0005,
    )

    dt_s = 10.0
    dm_errs: list[float] = []
    for k in range(80):
        # Varying load ensures strong excitation for observability
        current_a = 500.0 + 250.0 * np.sin(0.12 * k)
        advance_stack_bdf(
            true_state,
            current_a,
            params.t_cool_nominal_k,
            307.15,
            dt_s,
            params,
        )
        v_true = cell_voltage(
            current_a,
            true_state.t_k,
            true_state.delta_m_m,
            params,
            delta_v_deg_v=true_state.delta_v_deg_v,
        )
        z_noisy = (
            v_true + float(rng.normal(0.0, 0.002)),
            true_state.t_k + float(rng.normal(0.0, 0.2)),
            float(np.clip(true_state.y_h2_o2 + rng.normal(0.0, 0.0005), 0.0, 1.0)),
        )
        est = ekf.update(
            z_noisy,
            current_a=current_a,
            p_cathode_bar=params.p_cathode_bar,
            p_anode_bar=params.p_anode_bar,
            n_purge_mol_s=0.0,
            dt_s=dt_s,
        )
        if k >= 20:
            dm_errs.append((est["delta_m_m"] - true_state.delta_m_m) / true_state.delta_m_m)
        # Covariance stays symmetric PSD and finite
        assert np.all(np.isfinite(ekf.p))
        assert np.all(np.linalg.eigvalsh(ekf.p) > 0.0)

    rel_rmse = float(np.sqrt(np.mean(np.square(dm_errs))))
    assert rel_rmse < 0.05, f"EKF thinning rel RMSE {rel_rmse:.3%} exceeded 5%"


def test_ekf_detects_pinhole_step_fault() -> None:
    params = StackParams()
    rng = np.random.default_rng(456)
    true_state = StackState(
        t_k=351.15,
        y_h2_o2=0.009,
        delta_m_m=params.delta_m0_m,
        prev_current_a=700.0,
    )
    ekf = StackEKF(
        params,
        initial_delta_m_m=params.delta_m0_m,
        initial_y_h2_o2=0.009,
    )

    dt_s = 5.0
    for k in range(120):
        # Sudden pinhole fault at k = 25
        true_state.pinhole_factor = 6.0 if k >= 25 else 0.0
        current_a = 700.0
        advance_stack_bdf(
            true_state,
            current_a,
            params.t_cool_nominal_k,
            307.15,
            dt_s,
            params,
        )
        v_true = cell_voltage(
            current_a,
            true_state.t_k,
            true_state.delta_m_m,
            params,
            delta_v_deg_v=true_state.delta_v_deg_v,
        )
        z_noisy = (
            v_true + float(rng.normal(0.0, 0.002)),
            true_state.t_k + float(rng.normal(0.0, 0.2)),
            float(np.clip(true_state.y_h2_o2 + rng.normal(0.0, 0.0005), 0.0, 1.0)),
        )
        ekf.update(
            z_noisy,
            current_a=current_a,
            p_cathode_bar=params.p_cathode_bar,
            p_anode_bar=params.p_anode_bar,
            n_purge_mol_s=0.0,
            dt_s=dt_s,
        )

    assert ekf.pinhole_factor > 3.5, f"EKF failed to detect pinhole fault: {ekf.pinhole_factor:.2f}"
    # Membrane thickness estimate should not diverge wildly during pinhole fault
    rel_dm_err = abs(ekf.delta_m_m - true_state.delta_m_m) / true_state.delta_m_m
    assert rel_dm_err < 0.08, f"Thinning drifted excessively under fault: {rel_dm_err:.2%}"
