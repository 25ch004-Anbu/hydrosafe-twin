"""Multi-stack supervisory controller implementing three ablation strategies.

Strategies:
1. ``equal_load``: splits available PV power equally across all stacks at rated
   cathode pressure with no adaptive purge or stack shedding.
2. ``static_curtailment``: fixed stack order [0..N-1], static 35% minimum load
   floor, constant rated pressure, and zero adaptive purge.
3. ``hydrosafe_twin``: uses EKF-estimated membrane thickness and pinhole state to:
   - choose optimal online stack count keeping active stacks above safe load floor,
   - rotate healthier/lower-hour stacks online and isolate pinhole-faulted stacks,
   - turn down cathode pressure at partial load to reduce H2 crossover driving force,
   - apply adaptive N2 anode purge and emergency interlocks targeting < 1.7 mol% H2 in O2,
   - limit current ramp rates to mitigate cycling degradation during cloud transients.
"""

from __future__ import annotations

from dataclasses import dataclass

from hydrosafe.cell_electrochem import solve_current_for_power, stack_power_w
from hydrosafe.crossover_safety import net_gas_production_mol_s, required_purge_for_target
from hydrosafe.params import SafetyLimits, StackParams, StackState
from hydrosafe.state_observer import StackEKF


@dataclass(frozen=True)
class ControlCommand:
    """Per-stack control setpoints issued by the supervisory controller."""

    currents_a: list[float]
    p_cathode_bar: list[float]
    p_anode_bar: list[float]
    n_purge_mol_s: list[float]
    active_mask: list[bool]
    curtailed_w: float
    isolated_mask: list[bool]


def _stack_rated_power_w(
    params: StackParams,
    t_k: float,
    delta_m_m: float,
    delta_v_deg_v: float,
    p_c_bar: float,
) -> float:
    return stack_power_w(
        params.i_nom_a,
        t_k,
        delta_m_m,
        params,
        p_cathode_bar=p_c_bar,
        p_anode_bar=params.p_anode_bar,
        delta_v_deg_v=delta_v_deg_v,
    )


def compute_dispatch(
    strategy: str,
    available_power_w: float,
    states: list[StackState],
    params: StackParams,
    safety: SafetyLimits,
    dt_s: float,
    *,
    ekfs: list[StackEKF] | None = None,
    min_load_fraction: float = 0.35,
    pinhole_isolate_threshold: float = 1.5,
) -> ControlCommand:
    """Compute multi-stack currents, pressures, purge rates, and curtailment [W]."""
    n_stacks = len(states)
    p_avail = max(available_power_w, 0.0)
    p_a_list = [params.p_anode_bar] * n_stacks

    if strategy == "equal_load":
        if p_avail < 100.0:
            return ControlCommand(
                [0.0] * n_stacks,
                [params.p_cathode_bar] * n_stacks,
                p_a_list,
                [0.0] * n_stacks,
                [False] * n_stacks,
                p_avail,
                [False] * n_stacks,
            )
        p_each = p_avail / n_stacks
        currents = [
            solve_current_for_power(
                p_each,
                st.t_k,
                st.delta_m_m,
                params,
                p_cathode_bar=params.p_cathode_bar,
                delta_v_deg_v=st.delta_v_deg_v,
            )
            for st in states
        ]
        used_w = sum(
            stack_power_w(cur, st.t_k, st.delta_m_m, params, delta_v_deg_v=st.delta_v_deg_v)
            for cur, st in zip(currents, states, strict=True)
        )
        return ControlCommand(
            currents,
            [params.p_cathode_bar] * n_stacks,
            p_a_list,
            [0.0] * n_stacks,
            [cur > 0.0 for cur in currents],
            max(p_avail - used_w, 0.0),
            [False] * n_stacks,
        )

    if strategy == "static_curtailment":
        p_nom_each = _stack_rated_power_w(
            params,
            states[0].t_k,
            params.delta_m0_m,
            0.0,
            params.p_cathode_bar,
        )
        p_min_each = min_load_fraction * p_nom_each
        k_on = min(n_stacks, int(p_avail // p_min_each))
        if k_on == 0:
            return ControlCommand(
                [0.0] * n_stacks,
                [params.p_cathode_bar] * n_stacks,
                p_a_list,
                [0.0] * n_stacks,
                [False] * n_stacks,
                p_avail,
                [False] * n_stacks,
            )
        p_each = min(p_avail / k_on, p_nom_each * 1.05)
        currents = [0.0] * n_stacks
        active = [False] * n_stacks
        for idx in range(k_on):
            st = states[idx]
            currents[idx] = solve_current_for_power(
                p_each,
                st.t_k,
                st.delta_m_m,
                params,
                p_cathode_bar=params.p_cathode_bar,
                delta_v_deg_v=st.delta_v_deg_v,
            )
            active[idx] = True
        used_w = sum(
            stack_power_w(cur, st.t_k, st.delta_m_m, params, delta_v_deg_v=st.delta_v_deg_v)
            for cur, st in zip(currents, states, strict=True)
            if cur > 0.0
        )
        return ControlCommand(
            currents,
            [params.p_cathode_bar] * n_stacks,
            p_a_list,
            [0.0] * n_stacks,
            active,
            max(p_avail - used_w, 0.0),
            [False] * n_stacks,
        )

    if strategy != "hydrosafe_twin":
        raise ValueError(f"Unknown supervisory strategy '{strategy}'")

    # HydroSafe-Twin: EKF-informed health ranking + pinhole isolation + pressure/purge safety
    dm_hats = [
        ekfs[i].delta_m_m if ekfs is not None else states[i].delta_m_m for i in range(n_stacks)
    ]
    dv_hats = [
        ekfs[i].delta_v_deg_v if ekfs is not None else states[i].delta_v_deg_v
        for i in range(n_stacks)
    ]
    ph_hats = [
        ekfs[i].pinhole_factor if ekfs is not None else states[i].pinhole_factor
        for i in range(n_stacks)
    ]

    isolated = [ph >= pinhole_isolate_threshold for ph in ph_hats]
    healthy_indices = [i for i in range(n_stacks) if not isolated[i]]

    # Rank healthy stacks: prefer thicker membranes (higher delta_m_hat) and fewer op hours
    # with mild hysteresis bonus for already-active stacks to prevent unnecessary cycling
    def health_score(idx: int) -> float:
        dm_norm = dm_hats[idx] / params.delta_m0_m
        hr_norm = states[idx].operating_hours / max(
            100.0, max(s.operating_hours for s in states) + 1.0
        )
        warm_bonus = 0.04 if states[idx].prev_current_a > 0.0 else 0.0
        return dm_norm - 0.35 * hr_norm + warm_bonus

    ranked = sorted(healthy_indices, key=health_score, reverse=True)

    p_nom_ref = _stack_rated_power_w(
        params, states[0].t_k, params.delta_m0_m, 0.0, params.p_cathode_bar
    )
    # Slightly higher thermal/crossover efficiency floor while capturing extra PV with P turndown
    p_min_turndown = min_load_fraction * p_nom_ref
    n_healthy = len(ranked)

    if n_healthy == 0 or p_avail < 0.20 * p_nom_ref:
        k_on = 0
    elif p_avail < p_min_turndown:
        # Run 1 healthiest stack with reduced cathode pressure + adaptive purge rather than dumping
        k_on = 1
    else:
        k_on = min(n_healthy, max(1, int(p_avail // p_min_turndown)))

    currents = [0.0] * n_stacks
    p_c_list = [params.p_cathode_bar] * n_stacks
    n_purge_list = [0.0] * n_stacks
    active = [False] * n_stacks

    # Isolated faulted stacks: depressurize cathode immediately and purge anode headspace
    for idx in range(n_stacks):
        if isolated[idx]:
            p_c_list[idx] = params.p_cathode_min_bar
            n_purge_list[idx] = safety.max_purge_mol_s

    if k_on > 0:
        selected = ranked[:k_on]
        # Allocate power proportional to remaining membrane thickness ratio so healthier stacks
        # absorb slightly more load and equalize wear smoothly.
        weights = [max(dm_hats[i] / params.delta_m0_m, 0.3) for i in selected]
        w_sum = sum(weights)
        for idx, wt in zip(selected, weights, strict=True):
            st = states[idx]
            p_target = min(p_avail * (wt / w_sum), params.i_max_a * params.n_cells * 2.15)
            load_est = min(max(p_target / p_nom_ref, 0.0), 1.0)

            # Cathode pressure turndown below 65% load cuts crossover driving force without loss
            if load_est >= 0.65:
                p_c_cmd = params.p_cathode_bar
            else:
                frac = max(0.0, (load_est - 0.20) / 0.45)
                p_c_cmd = params.p_cathode_min_bar + frac * (
                    params.p_cathode_bar - params.p_cathode_min_bar
                )
            # Further reduce pressure on aged membranes (< 85% thickness)
            if dm_hats[idx] < 0.85 * params.delta_m0_m:
                p_c_cmd = min(p_c_cmd, 0.70 * params.p_cathode_bar)
                p_c_cmd = max(p_c_cmd, params.p_cathode_min_bar)
            # Thermal safety derating if approaching 90 C (e.g., chiller trip or 45 C ambient)
            if st.t_k > params.t_max_k - 5.0:
                derate = max(0.25, (params.t_max_k - st.t_k) / 5.0)
                p_target *= derate

            i_target = solve_current_for_power(
                p_target,
                st.t_k,
                dm_hats[idx],
                params,
                p_cathode_bar=p_c_cmd,
                delta_v_deg_v=dv_hats[idx],
            )
            # Ramp-rate limiter on fast cloud transients (protects catalyst and membrane cycling)
            max_di = safety.max_ramp_a_s * dt_s
            i_cmd = max(
                st.prev_current_a - max_di,
                min(st.prev_current_a + max_di, i_target),
            )
            i_cmd = max(0.0, min(i_cmd, params.i_max_a))

            # Predictive adaptive N2 purge using EKF estimate + extra margin if measured y rises
            pred_rates = net_gas_production_mol_s(
                i_cmd,
                st.t_k,
                dm_hats[idx],
                params,
                p_cathode_bar=p_c_cmd,
                p_anode_bar=params.p_anode_bar,
                pinhole_factor=ph_hats[idx],
            )
            # Extra safety factor 1.15 on estimated crossover for model uncertainty
            purge_ff = required_purge_for_target(
                1.15 * pred_rates["n_h2_cross_mol_s"],
                pred_rates["n_o2_net_mol_s"],
                safety.h2_in_o2_target_mol_frac,
                safety.max_purge_mol_s,
            )
            # Feedback interlock if measured anode H2 mole fraction approaches alarm threshold
            if st.y_h2_o2 >= 0.85 * safety.h2_in_o2_alarm_mol_frac:
                purge_fb = safety.max_purge_mol_s * min(
                    1.0, (st.y_h2_o2 - 0.012) / 0.012
                )
                purge_ff = max(purge_ff, purge_fb)
                # Emergency depressurization if exceeding alarm
                if st.y_h2_o2 >= safety.h2_in_o2_alarm_mol_frac:
                    p_c_cmd = params.p_cathode_min_bar

            currents[idx] = i_cmd
            p_c_list[idx] = p_c_cmd
            n_purge_list[idx] = purge_ff
            active[idx] = i_cmd > 0.0

    # Standby stacks bleed cathode pressure down to equalized anode pressure (1 bar)
    # so diffusive H2 crossover stops overnight without wasting N2 purge gas.
    for idx in range(n_stacks):
        if not active[idx] and not isolated[idx]:
            p_c_list[idx] = params.p_anode_bar
            if states[idx].y_h2_o2 > 0.015:
                n_purge_list[idx] = 0.005

    used_w = sum(
        stack_power_w(
            currents[i],
            states[i].t_k,
            states[i].delta_m_m,
            params,
            p_cathode_bar=p_c_list[i],
            delta_v_deg_v=states[i].delta_v_deg_v,
        )
        for i in range(n_stacks)
        if currents[i] > 0.0
    )
    return ControlCommand(
        currents,
        p_c_list,
        p_a_list,
        n_purge_list,
        active,
        max(p_avail - used_w, 0.0),
        isolated,
    )
