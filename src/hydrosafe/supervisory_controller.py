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

import casadi as ca

from hydrosafe.cell_electrochem import (
    nafion_conductivity_s_m,
    nernst_reversible_potential,
    solve_current_for_power,
    stack_power_w,
    water_vapor_pressure_pa,
)
from hydrosafe.crossover_safety import (
    hydrogen_permeability_mol_m_s_pa,
    net_gas_production_mol_s,
    required_purge_for_target,
    water_dynamic_viscosity_pa_s,
)
from hydrosafe.params import FARADAY, R_GAS, SafetyLimits, StackParams, StackState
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


def optimize_dispatch_casadi(
    target_power_w: float,
    active_indices: list[int],
    states: list[StackState],
    params: StackParams,
    safety: SafetyLimits,
    *,
    ekfs: list[StackEKF] | None = None,
    min_load_fraction: float = 0.35,
    crossover_weight: float = 4.0e7,
    purge_weight: float = 6.0e5,
) -> ControlCommand:
    """Solve constrained nonlinear multi-stack dispatch via CasADi + IPOPT.

    Optimizes stack currents ``I_k``, cathode pressures ``P_c,k``, and N2 purge
    rates ``n_purge,k`` across ``active_indices`` to match ``target_power_w``
    while minimizing electrical power, crossover flux penalty, and purge cost
    subject to ``y_H2_O2 <= safety.h2_in_o2_target_mol_frac``.
    """
    n_stacks = len(states)
    n_act = len(active_indices)
    if n_act == 0 or target_power_w <= 0.0:
        return ControlCommand(
            [0.0] * n_stacks,
            [params.p_anode_bar] * n_stacks,
            [params.p_anode_bar] * n_stacks,
            [0.0] * n_stacks,
            [False] * n_stacks,
            max(target_power_w, 0.0),
            [False] * n_stacks,
        )

    i_var = ca.SX.sym("I", n_act)
    p_c_var = ca.SX.sym("P_c", n_act)
    purge_var = ca.SX.sym("purge", n_act)
    x_sym = ca.vertcat(i_var, p_c_var, purge_var)

    p_sum = 0.0
    cost = 0.0
    g_list: list[ca.SX] = []
    lbg: list[float] = []
    ubg: list[float] = []

    i_nom_a_m2 = params.i_nom_a_cm2 * 1.0e4
    target_y = safety.h2_in_o2_target_mol_frac

    for pos, idx in enumerate(active_indices):
        st = states[idx]
        t_k = st.t_k
        dm = ekfs[idx].delta_m_m if ekfs is not None else st.delta_m_m
        dv = ekfs[idx].delta_v_deg_v if ekfs is not None else st.delta_v_deg_v
        ph = ekfs[idx].pinhole_factor if ekfs is not None else st.pinhole_factor

        cur = i_var[pos]
        pc_bar = p_c_var[pos]
        prg = purge_var[pos]
        i_a_m2 = cur / params.cell_area_m2

        # Smooth symbolic cell voltage mirroring cell_electrochem.py
        e_rev0 = nernst_reversible_potential(t_k, params.p_cathode_bar, params.p_anode_bar)
        p_vap = water_vapor_pressure_pa(t_k)
        p_h2_dry_ref = max(params.p_cathode_bar * 1.0e5 - p_vap, 1.0e3)
        p_h2_dry = ca.fmax(pc_bar * 1.0e5 - p_vap, 1.0e3)
        e_rev = e_rev0 + (R_GAS * t_k / (2.0 * FARADAY)) * ca.log(p_h2_dry / p_h2_dry_ref)

        inv_t_diff = 1.0 / t_k - 1.0 / params.t_kinetics_ref_k
        i0_a = params.i0_anode_ref_a_m2 * float(
            ca.exp(-(params.e_act_anode_j_mol / R_GAS) * inv_t_diff)
        )
        i0_c = params.i0_cathode_ref_a_m2 * float(
            ca.exp(-(params.e_act_cathode_j_mol / R_GAS) * inv_t_diff)
        )
        eta_a = (R_GAS * t_k / (params.alpha_anode * FARADAY)) * ca.asinh(i_a_m2 / (2.0 * i0_a))
        eta_c = (R_GAS * t_k / (params.alpha_cathode * FARADAY)) * ca.asinh(i_a_m2 / (2.0 * i0_c))
        r_ohm = dm / nafion_conductivity_s_m(t_k, params.lambda_hydration) + params.r_contact_ohm_m2
        eta_ohm = i_a_m2 * r_ohm
        eta_conc = -(R_GAS * t_k / (2.0 * FARADAY)) * ca.log(
            1.0 - ca.fmin(i_a_m2 / params.i_lim_a_m2, 0.99)
        )
        v_cell = e_rev + eta_a + eta_c + eta_ohm + eta_conc + dv
        p_stk = params.n_cells * cur * v_cell
        p_sum += p_stk

        # Smooth symbolic H2/O2 crossover mirroring crossover_safety.py
        eps_h2 = hydrogen_permeability_mol_m_s_pa(t_k, params)
        supersat = 1.0 + params.supersat_coeff * (i_a_m2 / i_nom_a_m2)
        j_diff = eps_h2 * (supersat * p_h2_dry) / dm
        k_p_eff = params.k_p_intact_m2 + ph * params.k_p_pinhole_unit_m2
        dp_pa = ca.fmax((pc_bar - params.p_anode_bar) * 1.0e5, 0.0)
        mu_w = water_dynamic_viscosity_pa_s(t_k)
        c_h2 = params.s_h2_ref_mol_m3_pa * supersat * p_h2_dry
        j_conv = k_p_eff * (dp_pa / (mu_w * dm)) * c_h2
        n_cross = (j_diff + j_conv) * params.total_area_m2

        p_o2_dry = max(params.p_anode_bar * 1.0e5 - p_vap, 0.0)
        n_o2_cross = (params.eps_o2_ratio * eps_h2 * p_o2_dry / dm) * params.total_area_m2
        n_o2_net = params.n_cells * cur / (4.0 * FARADAY) - n_o2_cross

        # Linearized crossover safety constraint: n_cross <= y_t / (1 - y_t) * (n_o2_net + purge)
        safety_margin = n_cross - (target_y / (1.0 - target_y)) * (n_o2_net + prg)
        g_list.append(safety_margin)
        lbg.append(-ca.inf)
        ubg.append(0.0)

        # Penalize electrical power, crossover flux (drives thinning), and purge usage
        cost += p_stk + crossover_weight * n_cross + purge_weight * prg

    # Exact plant power tracking constraint
    g_list.append(p_sum - target_power_w)
    lbg.append(0.0)
    ubg.append(0.0)

    i_lo = min_load_fraction * params.i_nom_a
    i_hi = params.i_max_a
    lbx = (
        [i_lo] * n_act
        + [params.p_cathode_min_bar] * n_act
        + [0.0] * n_act
    )
    ubx = (
        [i_hi] * n_act
        + [params.p_cathode_bar] * n_act
        + [safety.max_purge_mol_s] * n_act
    )
    i_guess = min(max(target_power_w / (n_act * params.n_cells * 1.90), i_lo), i_hi)
    x0 = [i_guess] * n_act + [0.5 * (params.p_cathode_bar + params.p_cathode_min_bar)] * n_act + [
        0.002
    ] * n_act

    nlp = {"x": x_sym, "f": cost, "g": ca.vertcat(*g_list)}
    opts = {
        "print_time": False,
        "ipopt.print_level": 0,
        "ipopt.sb": "yes",
        "ipopt.max_iter": 200,
        "ipopt.tol": 1.0e-6,
    }
    solver = ca.nlpsol("hydrosafe_dispatch", "ipopt", nlp, opts)
    sol = solver(x0=x0, lbx=lbx, ubx=ubx, lbg=lbg, ubg=ubg)
    stats = solver.stats()
    if not stats.get("success", False):
        raise RuntimeError(
            f"CasADi IPOPT dispatch failed ({stats.get('return_status', 'unknown')}) "
            f"for target_power_w={target_power_w:.1f}"
        )

    x_opt = [float(v) for v in sol["x"].full().ravel()]
    currents = [0.0] * n_stacks
    p_c_list = [params.p_anode_bar] * n_stacks
    n_purge_list = [0.0] * n_stacks
    active = [False] * n_stacks
    for pos, idx in enumerate(active_indices):
        currents[idx] = x_opt[pos]
        p_c_list[idx] = x_opt[n_act + pos]
        n_purge_list[idx] = x_opt[2 * n_act + pos]
        active[idx] = True

    used_w = sum(
        stack_power_w(
            currents[i],
            states[i].t_k,
            states[i].delta_m_m,
            params,
            p_cathode_bar=p_c_list[i],
            delta_v_deg_v=states[i].delta_v_deg_v,
        )
        for i in active_indices
    )
    return ControlCommand(
        currents,
        p_c_list,
        [params.p_anode_bar] * n_stacks,
        n_purge_list,
        active,
        max(target_power_w - used_w, 0.0),
        [False] * n_stacks,
    )
