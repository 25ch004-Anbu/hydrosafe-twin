"""Extended Kalman Filter (EKF) observing hidden membrane thinning and pinhole faults.

Hidden state vector (scaled for O(1) covariance conditioning):
    x = [delta_m_um, delta_v_deg_mv, pinhole_factor]
Measurements:
    z = [V_cell [V], T_stack [K], y_H2_O2 [mol/mol]]

Why fusing y_H2_O2 resolves voltage ambiguity:
    Membrane thinning lowers ohmic voltage drop (-i*delta_m/sigma_m), masking
    irreversible catalyst/voltage fade inside V_cell alone. Simultaneously,
    thinning raises H2 crossover (~1/delta_m), while pinhole faults spike
    H2 crossover with differential pressure without altering V_cell.
"""

from __future__ import annotations

import math

import numpy as np

from hydrosafe.cell_electrochem import cell_voltage
from hydrosafe.crossover_safety import anode_holdup_moles, net_gas_production_mol_s
from hydrosafe.degradation_model import degradation_rates
from hydrosafe.params import StackParams


class StackEKF:
    """Discrete-time EKF reconstructing hidden degradation and pinhole state per stack."""

    def __init__(
        self,
        params: StackParams,
        *,
        initial_delta_m_m: float | None = None,
        initial_delta_v_deg_v: float = 0.0,
        initial_pinhole_factor: float = 0.0,
        initial_y_h2_o2: float = 0.005,
        sigma_v_v: float = 0.002,
        sigma_t_k: float = 0.2,
        sigma_y_mol_frac: float = 0.0005,
    ) -> None:
        self.params = params
        dm0_um = (params.delta_m0_m if initial_delta_m_m is None else initial_delta_m_m) * 1.0e6
        self.x = np.array([dm0_um, initial_delta_v_deg_v * 1.0e3, initial_pinhole_factor], float)
        self.y_h2_internal = float(initial_y_h2_o2)
        self.t_k_est = float(params.t_init_k)

        # Initial uncertainty: [um, mV, pinhole_factor] for an uncalibrated aged stack
        self.p = np.diag([10.0**2, 12.0**2, 0.5**2]).astype(float)
        # Measurement noise covariance matching Gate 3 specs
        self.r_meas = np.diag([sigma_v_v**2, sigma_t_k**2, sigma_y_mol_frac**2]).astype(float)
        # Base process noise per step (scaled mildly by dt for thinning/fade,
        # higher responsiveness on pinhole_factor to detect sudden faults)
        self._q_base_rate = np.array([0.08**2, 0.25**2, 0.25**2], dtype=float)
        self._prev_current_a = 0.0

    @property
    def delta_m_m(self) -> float:
        """Estimated membrane thickness [m]."""
        return float(self.x[0] * 1.0e-6)

    @property
    def delta_v_deg_v(self) -> float:
        """Estimated irreversible voltage fade [V]."""
        return float(self.x[1] * 1.0e-3)

    @property
    def pinhole_factor(self) -> float:
        """Estimated effective convective pinhole fault multiplier [-]."""
        return float(self.x[2])

    def _predict_y_h2(
        self,
        x_vec: np.ndarray,
        y_prev: float,
        current_a: float,
        t_k: float,
        p_cathode_bar: float,
        p_anode_bar: float,
        n_purge_mol_s: float,
        dt_s: float,
    ) -> float:
        dm_m = max(float(x_vec[0]) * 1.0e-6, 0.15 * self.params.delta_m0_m)
        pinhole = max(float(x_vec[2]), 0.0)
        rates = net_gas_production_mol_s(
            current_a,
            t_k,
            dm_m,
            self.params,
            p_cathode_bar=p_cathode_bar,
            p_anode_bar=p_anode_bar,
            pinhole_factor=pinhole,
        )
        n_cross = rates["n_h2_cross_mol_s"]
        n_o2_pos = max(rates["n_o2_net_mol_s"], 0.0)
        n_out = n_o2_pos + n_cross + max(n_purge_mol_s, 0.0)
        if n_out <= 0.0:
            return y_prev
        n_sep = anode_holdup_moles(t_k, p_anode_bar, self.params.v_sep_m3)
        y_ss = n_cross / n_out
        return float(np.clip(y_ss + (y_prev - y_ss) * math.exp(-(n_out / n_sep) * dt_s), 0.0, 1.0))

    def _meas_model(
        self,
        x_vec: np.ndarray,
        y_prev: float,
        current_a: float,
        t_k: float,
        p_cathode_bar: float,
        p_anode_bar: float,
        n_purge_mol_s: float,
        dt_s: float,
    ) -> np.ndarray:
        dm_m = max(float(x_vec[0]) * 1.0e-6, 0.15 * self.params.delta_m0_m)
        dv_v = max(float(x_vec[1]) * 1.0e-3, 0.0)
        v_pred = cell_voltage(
            current_a,
            t_k,
            dm_m,
            self.params,
            p_cathode_bar=p_cathode_bar,
            p_anode_bar=p_anode_bar,
            delta_v_deg_v=dv_v,
        )
        y_pred = self._predict_y_h2(
            x_vec, y_prev, current_a, t_k, p_cathode_bar, p_anode_bar, n_purge_mol_s, dt_s
        )
        return np.array([v_pred, t_k, y_pred], dtype=float)

    def _state_transition(
        self,
        x_vec: np.ndarray,
        current_a: float,
        di_dt_a_s: float,
        t_k: float,
        p_cathode_bar: float,
        p_anode_bar: float,
        dt_s: float,
    ) -> np.ndarray:
        dm_m = max(float(x_vec[0]) * 1.0e-6, 0.15 * self.params.delta_m0_m)
        pinhole = max(float(x_vec[2]), 0.0)
        rates = net_gas_production_mol_s(
            current_a,
            t_k,
            dm_m,
            self.params,
            p_cathode_bar=p_cathode_bar,
            p_anode_bar=p_anode_bar,
            pinhole_factor=pinhole,
        )
        ddm_m_s, ddv_v_s = degradation_rates(
            current_a, di_dt_a_s, t_k, rates["j_h2_total_mol_m2_s"], self.params
        )
        x_next = np.array(
            [
                x_vec[0] + ddm_m_s * dt_s * 1.0e6,
                x_vec[1] + ddv_v_s * dt_s * 1.0e3,
                pinhole,
            ],
            dtype=float,
        )
        x_next[0] = np.clip(x_next[0], 0.15 * self.params.delta_m0_m * 1.0e6, 250.0)
        x_next[1] = np.clip(x_next[1], 0.0, 1000.0)
        x_next[2] = np.clip(x_next[2], 0.0, 30.0)
        return x_next

    def update(
        self,
        z_meas: tuple[float, float, float] | np.ndarray,
        *,
        current_a: float,
        p_cathode_bar: float,
        p_anode_bar: float,
        n_purge_mol_s: float,
        dt_s: float,
    ) -> dict[str, float]:
        """Run one EKF predict-and-update cycle and return estimated physical states."""
        z = np.asarray(z_meas, dtype=float)
        t_k = float(np.clip(z[1], 274.15, 372.15))
        self.t_k_est = t_k
        di_dt_a_s = (current_a - self._prev_current_a) / max(dt_s, 1.0e-6)
        self._prev_current_a = current_a

        # Skip Kalman gain update when completely de-energized (V_cell carries no I*R info)
        x_pred = self._state_transition(
            self.x, current_a, di_dt_a_s, t_k, p_cathode_bar, p_anode_bar, dt_s
        )
        y_prev = self.y_h2_internal

        # Numerical state Jacobian F (central difference)
        eps = np.array([1.0e-2, 1.0e-2, 1.0e-3], dtype=float)
        f_jac = np.eye(3, dtype=float)
        for j in range(3):
            dx = np.zeros(3, dtype=float)
            dx[j] = eps[j]
            fp = self._state_transition(
                self.x + dx, current_a, di_dt_a_s, t_k, p_cathode_bar, p_anode_bar, dt_s
            )
            fm = self._state_transition(
                self.x - dx, current_a, di_dt_a_s, t_k, p_cathode_bar, p_anode_bar, dt_s
            )
            f_jac[:, j] = (fp - fm) / (2.0 * eps[j])

        # Time-scaled process noise (allow faster pinhole tracking on active steps)
        dt_scale = max(dt_s / 10.0, 0.2)
        q_mat = np.diag(self._q_base_rate * np.array([min(dt_scale, 4.0), min(dt_scale, 4.0), 1.0]))
        p_pred = f_jac @ self.p @ f_jac.T + q_mat

        h_pred = self._meas_model(
            x_pred, y_prev, current_a, t_k, p_cathode_bar, p_anode_bar, n_purge_mol_s, dt_s
        )
        innov = z - h_pred

        # If a sharp unmodeled crossover innovation hits, temporarily inflate pinhole variance
        # so the observer catches sudden pinhole step faults within a few sampling steps.
        if abs(innov[2]) > 0.004:
            p_pred[2, 2] += 1.5

        h_jac = np.zeros((3, 3), dtype=float)
        for j in range(3):
            dx = np.zeros(3, dtype=float)
            dx[j] = eps[j]
            hp = self._meas_model(
                x_pred + dx,
                y_prev,
                current_a,
                t_k,
                p_cathode_bar,
                p_anode_bar,
                n_purge_mol_s,
                dt_s,
            )
            hm = self._meas_model(
                x_pred - dx,
                y_prev,
                current_a,
                t_k,
                p_cathode_bar,
                p_anode_bar,
                n_purge_mol_s,
                dt_s,
            )
            h_jac[:, j] = (hp - hm) / (2.0 * eps[j])

        # Mask voltage row when stack is off (no polarization signal)
        r_eff = self.r_meas.copy()
        if current_a < 1.0e-3:
            h_jac[0, :] = 0.0
            r_eff[0, 0] = 1.0e6

        s_mat = h_jac @ p_pred @ h_jac.T + r_eff
        k_gain = np.linalg.solve(s_mat.T, (p_pred @ h_jac.T).T).T

        x_upd = x_pred + k_gain @ innov
        x_upd[0] = np.clip(x_upd[0], 0.15 * self.params.delta_m0_m * 1.0e6, 250.0)
        x_upd[1] = np.clip(x_upd[1], 0.0, 1000.0)
        x_upd[2] = np.clip(x_upd[2], 0.0, 30.0)

        # Joseph stabilized covariance update for symmetry and PSD guarantees
        i_kh = np.eye(3, dtype=float) - k_gain @ h_jac
        p_upd = i_kh @ p_pred @ i_kh.T + k_gain @ r_eff @ k_gain.T
        p_upd = 0.5 * (p_upd + p_upd.T)
        # Keep eigenvalues bounded positive to avoid numerical collapse
        eigvals, eigvecs = np.linalg.eigh(p_upd)
        eigvals = np.clip(eigvals, 1.0e-6, 1.0e3)
        p_upd = eigvecs @ np.diag(eigvals) @ eigvecs.T

        self.x = x_upd
        self.p = p_upd
        self.y_h2_internal = self._predict_y_h2(
            self.x, y_prev, current_a, t_k, p_cathode_bar, p_anode_bar, n_purge_mol_s, dt_s
        )
        # Gently anchor internal gas state to measurement to avoid open-loop drift
        self.y_h2_internal = float(np.clip(0.5 * self.y_h2_internal + 0.5 * z[2], 0.0, 1.0))

        return {
            "delta_m_m": self.delta_m_m,
            "delta_v_deg_v": self.delta_v_deg_v,
            "pinhole_factor": self.pinhole_factor,
            "std_delta_m_um": math.sqrt(float(self.p[0, 0])),
            "std_delta_v_mv": math.sqrt(float(self.p[1, 1])),
            "std_pinhole": math.sqrt(float(self.p[2, 2])),
        }
