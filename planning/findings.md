# Verified Research Findings & Reference Ledger

- **India Context:**
  - National Green Hydrogen Mission outlay ₹19,744 crore (5 MMT/yr target by 2030).
  - Tuticorin (V.O. Chidambaranar Port, Tamil Nadu) 10 Nm³/hr green-hydrogen pilot commissioned Sept 2025 (₹3.87 crore, PIB release).
  - Regional solar climate: GHI ~5.2–5.5 kWh/m²/day, dry peak Mar–May, NE monsoon dip Oct–Dec, coastal ambient typically 24–36 °C (with 45 °C extreme heat-wave fault scenario).
  - Techno-economic anchors (2025 India references, NITI Aayog / IEEFA / SECI): USD/INR ~83–84 (using 83.5), PEM electrolyzer CapEx ~₹60,000–85,000+/kW (using ₹75,000/kW), standalone utility solar tariff ~₹2.40–2.80/kWh (using ₹2.60/kWh).
- **Safety Thresholds:** H2-in-O2 lower explosion limit (LEL) ~4 mol%; industrial alarm setpoint typically 2.0 mol%; low partial-load operation (<40% load in alkaline, <20–25% in PEM at high $\Delta P$) drives crossover toward 2–4+ mol%.
- **Primary Literature (DOIs verified 2026-12-29):**
  - Maoulida, Guilbert, Camara, & Dakyo (2026, online Aug 2025), *Dynamic electrical degradation of PEM electrolyzers under renewable energy intermittency*, *RSER* 225, 116170 (`10.1016/j.rser.2025.116170`).
  - Franz, Papakonstantinou, & Sundmacher (2023), *Transient hydrogen crossover in dynamically operated PEM water electrolysis cells – A model-based analysis*, *J. Power Sources* 559, 232582 (`10.1016/j.jpowsour.2022.232582`).
  - *Fuel* (2026) multiscale dynamic PEM modeling (`10.1016/j.fuel.2026.142362` — cited from project spec).
  - Springer, Zawodzinski, & Gottesfeld (1991), *J. Electrochem. Soc.* 138, 2334 — Nafion proton conductivity correlation.
  - Schalenbach et al., wet Nafion H2 permeability `2.0–5.0e-9 mol/(m·s·bar)` at 80 °C; solution-diffusion governs intact dense Nafion (`K_p_intact = 0`).
  - LeRoy et al. (1980), *J. Electrochem. Soc.* 127, 1954 — reversible cell potential temperature correlation.
- **Public Data:** NREL NSRDB SUNY India 10 km hourly GHI/DNI/ambient T/wind (`https://developer.nlr.gov/docs/solar/nsrdb/suny-india-data-download/`).
- **Known Pitfalls:** Stiff ODE chatter during abrupt ON/OFF steps (integrate piecewise across load discontinuities with SciPy `BDF`); ohmic drop reduction from membrane thinning can mask irreversible voltage fade unless `y_H2_O2` is fused into the EKF observer.
