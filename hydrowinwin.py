#!/usr/bin/env python3
"""
hydrowinwin.py
==============

Reproducible model for:

    "When is floating solar a hydrological win-win? Scaling relations,
    ecological limits and climate-neutral coverage for water-supply reservoirs
    in southwest Nigeria." Manuscript submitted to Water Science and
    Engineering (Elsevier).

The script reproduces every number, table and data chart in the manuscript from
published inputs only. It has eight modules, run in sequence:

  1. Open-water evaporation (Penman 1948) for five reservoirs, anchored to the
     published Oyan Lake estimate (Ufoegbune et al. 2011).
  2. Scale-up coverage scenarios (5-40 % of the water surface) and Monte Carlo
     uncertainty.
  3. The 120 MWp floating photovoltaic (FPV) project: footprint, water retained,
     energy, levelised cost, avoided emissions.
  4. Screening environmental loads for the mooring and anchoring system
     (wind drag and fetch-limited waves). NOT A DESIGN CALCULATION.
  5. Climate change (IPCC AR6, CMIP6 regional warming for Western Africa).
  6. Sensitivity analysis and the SDG interaction matrix (Nilsson et al. 2016).
  7. Scaling relations (Eqs. 1-6 of the manuscript): water intensity of FPV
     electricity, leverage ratio of the energy-for-water pathway, climate-neutral
     coverage, ecological maximum reduction, and the energy-partition estimate of
     suppression efficiency from the Penman radiative fraction.
  8. Win-win window (Eq. 6): max(P_works, P_cn) <= P <= P_eco for each reservoir,
     and seasonal drawdown amplification of the relative saving (Eq. 8).

Coverage c is expressed as a fraction of the seasonal-mean water surface, so the
reservoir-wide reduction is R = eta * c.

Usage
-----
    python hydrowinwin.py                 # results, tables and figures in ./outputs
    python hydrowinwin.py --outdir runs/a # choose an output folder
    python hydrowinwin.py --no-figures    # numbers and tables only
    python hydrowinwin.py --check         # also assert the headline values in the paper

Requirements: Python >= 3.9, numpy, matplotlib (figures only).

All inputs are defined in the INPUTS section below, each with its source, so that
users can replace them with site measurements (bathymetry, gust statistics, measured
evaporation) as these become available.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

# =============================================================================
# INPUTS
# =============================================================================
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
DAYS = np.array([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
DRY_SEASON = [10, 11, 0, 1, 2]  # Nov-Mar (month indices)

# WMO climate normals 1991-2020 (NOAA NCEI): mean monthly air temperature (degC)
TEMP = {
    "Ibadan":    [28.1, 29.6, 29.5, 28.6, 27.7, 26.5, 25.4, 24.9, 25.7, 26.5, 28.1, 28.1],
    "Abeokuta":  [28.8, 30.4, 30.5, 29.8, 28.6, 27.5, 26.4, 26.1, 26.7, 27.6, 28.8, 28.7],
    "Osogbo":    [26.4, 28.4, 28.8, 27.9, 27.0, 25.9, 24.8, 24.4, 25.1, 25.9, 27.1, 26.4],
    "Akure":     [26.3, 28.2, 28.4, 27.6, 26.9, 25.8, 25.0, 24.6, 25.2, 26.0, 27.1, 26.4],
    "Ado-Ekiti": [26.3, 28.1, 28.4, 27.5, 26.8, 25.8, 25.0, 24.6, 25.2, 26.0, 27.0, 26.4],
}
# WMO climate normals 1991-2020: mean monthly relative humidity (%)
RH = {
    "Ibadan":    [73.4, 77.8, 84.0, 87.5, 89.1, 90.0, 90.1, 89.8, 90.1, 89.4, 84.2, 76.1],
    "Abeokuta":  [76.0, 79.7, 84.3, 87.3, 89.0, 90.1, 89.6, 88.6, 89.7, 89.6, 85.5, 78.5],
    "Osogbo":    [64.6, 67.8, 76.7, 83.3, 86.5, 88.3, 89.0, 89.1, 88.9, 87.3, 79.2, 68.6],
    "Akure":     [75.9, 80.7, 86.8, 89.9, 91.2, 91.9, 91.5, 90.7, 91.5, 91.2, 86.8, 78.8],
    "Ado-Ekiti": [68.1, 72.5, 80.3, 85.4, 88.1, 89.7, 90.1, 89.8, 90.0, 88.9, 82.2, 72.2],
}
LATITUDE = {"Ibadan": 7.4, "Abeokuta": 7.2, "Osogbo": 7.8, "Akure": 7.3, "Ado-Ekiti": 7.6}
# Global solar radiation (MJ/m2/day), measured at Osogbo (Yusuf et al. 2019)
RS = np.array([14.56, 15.31, 16.59, 15.12, 16.47, 14.13, 11.58, 8.98, 11.46, 14.53, 15.73, 15.70])
U2 = 1.37  # wind speed at 2 m (m/s), Ibadan grid cell (Ndulue et al. 2021)
ALBEDO = 0.08
# Published Penman open-water evaporation, Oyan Lake (mm/month) (Ufoegbune et al. 2011)
OYAN_PUBLISHED = np.array([86.6, 89.6, 109.6, 108.2, 115.9, 106.6, 101.0, 94.6, 85.5, 106.7, 89.8, 84.4])

# Seasonal surface-area factor (fraction of full-supply area); mean 0.85 benchmarked so
# that the modelled Oyan loss falls within the published 35.9-47.1 Mm3/yr.
AREA_FACTOR = np.array([0.84, 0.78, 0.72, 0.70, 0.74, 0.80, 0.87, 0.92, 0.97, 1.00, 0.96, 0.90])

# Reservoirs: A = surface area at full supply (km2); S = gross storage (Mm3, None if unreliable);
# supply = design water supply (m3/day). Sources in Table 1 of the manuscript.
DAMS = {
    "Asejire": dict(station="Ibadan",    A=23.42, S=None,  supply=186000, role="project"),
    "Owena":   dict(station="Akure",     A=7.38,  S=36.25, supply=60000,  role="project"),
    "Owalla":  dict(station="Osogbo",    A=14.5,  S=94,    supply=None,   role="project"),
    "Oyan":    dict(station="Abeokuta",  A=40.0,  S=270,   supply=700000, role="comparator"),
    "Ero":     dict(station="Ado-Ekiti", A=11.8,  S=112,   supply=None,   role="project"),
}

# Suppression efficiency under arrays (share of evaporation stopped beneath floats)
ETA = dict(low=0.45, central=0.65, high=1.00)
COVERAGES = [0.05, 0.10, 0.20, 0.30, 0.40]
PER_CAPITA_M3 = 120 * 365 / 1000  # 120 L/person/day (Federal Republic of Nigeria 2000)

# 120 MWp project (allocation by surface area is an assumption of the study)
ALLOCATION_MWP = {"Asejire": 50, "Owalla": 30, "Ero": 25, "Owena": 15}
HA_PER_MWP = 1.0            # float area (World Bank Group et al. 2019a)
WATER_HA_PER_MWP = 1.7      # incl. mooring footprint
YIELD = dict(low=1100, central=1250, high=1400)  # kWh/kWp/yr
DEGRADATION = 0.006         # per year (Luo et al. 2021)
OPEX = 0.015                # fraction of installed cost per year
LIFE_YEARS = 25
WORKS_KWH_PER_M3 = 0.7      # treatment-works electricity intensity (Skoczko 2025)
LIGHT_UNDER_ARRAY = 0.73    # irradiance reduction beneath arrays (Ilgen et al. 2023)
EF_GRID = 0.477             # t CO2/MWh, combined margin for solar, Nigeria (IFI TWG 2019)
EF_DIESEL = 0.73            # t CO2/MWh, derived from Ijeoma et al. (2024)
FPV_LCA = (0.036, 0.049)    # t CO2/MWh life-cycle (Seitz et al. 2026; Kester et al. 2024)
TARIFF_BAND_A = 0.144       # US$/kWh
DIESEL_COST = 0.23          # US$/kWh (Ijeoma et al. 2024)
NGN_PER_USD = 1450.0
VENDOR_WATER_NGN = 900.0    # NGN/m3 paid to vendors (AfDB 2021)

# Screening load basis (NOT design values)
DRAG_COEFF = 0.75           # low-tilt array (Mignone et al. 2021)
TILT_DEG = 12
MODULE_W_PER_M2 = 210
FLOAT_FRAME_FACTOR = 1.2
SHELTERING = dict(low=0.3, central=0.5, high=0.7)
AIR_DENSITY = 1.225
GUSTS = np.arange(20, 58, 2)  # m/s
FETCH_KM = {"Asejire": 11.2, "Owalla": 12.0, "Owena": 2 * np.sqrt(7.38 / np.pi),
            "Ero": 2 * np.sqrt(11.8 / np.pi), "Oyan": 2 * np.sqrt(40 / np.pi)}

# CMIP6 median [P10, P90] warming of Western Africa (degC above 1995-2014), IPCC WGI Atlas
WARMING = {
    "SSP1-2.6": {"2021-2040": (0.68, 0.44, 1.14), "2041-2060": (1.00, 0.67, 1.54), "2081-2100": (1.07, 0.57, 1.78)},
    "SSP2-4.5": {"2021-2040": (0.69, 0.43, 1.02), "2041-2060": (1.25, 0.87, 1.74), "2081-2100": (2.12, 1.69, 3.15)},
    "SSP3-7.0": {"2021-2040": (0.71, 0.40, 0.88), "2041-2060": (1.53, 1.09, 1.89), "2081-2100": (3.33, 2.50, 4.32)},
    "SSP5-8.5": {"2021-2040": (0.74, 0.43, 1.14), "2041-2060": (1.65, 0.94, 2.36), "2081-2100": (4.13, 2.89, 6.08)},
}
SENS_CENTRAL, SENS_HIGH = 3.0, 4.0  # % evaporation per degC (central; Zhou et al. 2021 upper)
N_DRAWS = 20000

# SDG interaction scores (Nilsson et al. 2016 scale, -3..+3); columns:
# Asejire, Owalla, Owena, Ero, scale-up to 20 % cover. Expert judgement (Table 9).
SDG_COLUMNS = ["Asejire", "Owalla", "Owena", "Ero", "Scale-up to 20% cover"]
SDG_ROWS = [
    ("6.1", "Safe and affordable drinking water", [2, 1, 2, 1, 2]),
    ("6.3", "Water quality", [0, 0, -1, 0, 1]),
    ("6.4", "Water-use efficiency and scarcity", [1, 1, 1, 1, 2]),
    ("6.6", "Water-related ecosystems", [0, 0, -1, 0, -1]),
    ("7.1", "Reliable modern energy services", [2, 2, 2, 2, 3]),
    ("7.2", "Share of renewable energy", [2, 2, 2, 2, 3]),
    ("2.4", "Sustainable food production", [0, 0, 1, 0, 1]),
    ("2.3/14.b", "Small-scale fishers' access", [0, 0, 0, 0, -1]),
    ("13.1", "Resilience and adaptive capacity", [1, 1, 1, 1, 2]),
    ("13.2", "Climate change mitigation", [2, 2, 2, 2, 3]),
    ("11.5", "Disaster losses (structural failure, floods)", [-1, -1, -1, -1, -1]),
    ("12.5", "Waste generation (end-of-life floats)", [-1, -1, -1, -1, -2]),
    ("17.17", "Public-private partnerships", [1, 1, 1, 1, 1]),
]


# =============================================================================
# MODULE 1  Open-water evaporation
# =============================================================================
def sat_vp(t):
    """Saturation vapour pressure (kPa) at air temperature t (degC)."""
    return 0.6108 * np.exp(17.27 * t / (t + 237.3))


def extraterrestrial_radiation(lat_deg):
    """Monthly extraterrestrial radiation Ra (MJ/m2/day), FAO-56 (Allen et al. 1998)."""
    doy = np.array([15, 46, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349])
    phi = np.radians(lat_deg)
    dr = 1 + 0.033 * np.cos(2 * np.pi * doy / 365)
    dec = 0.409 * np.sin(2 * np.pi * doy / 365 - 1.39)
    ws = np.arccos(-np.tan(phi) * np.tan(dec))
    return 24 * 60 / np.pi * 0.0820 * dr * (ws * np.sin(phi) * np.sin(dec) + np.cos(phi) * np.cos(dec) * np.sin(ws))


def penman_monthly(temp, rh, lat_deg, dT=0.0, rs=RS, u2=U2, albedo=ALBEDO):
    """Penman (1948) open-water evaporation, mm/month. dT perturbs air temperature."""
    t = np.asarray(temp, float) + dT
    ea = sat_vp(t) * np.asarray(rh, float) / 100
    vpd = sat_vp(t) - ea
    delta = 4098 * sat_vp(t) / (t + 237.3) ** 2
    gamma, lam = 0.066, 2.45
    rso = 0.75 * extraterrestrial_radiation(lat_deg)
    rnl = 4.903e-9 * (t + 273.16) ** 4 * (0.34 - 0.14 * np.sqrt(ea)) * (1.35 * np.minimum(rs / rso, 1) - 0.35)
    rn = (1 - albedo) * rs - rnl
    aero = 6.43 * (1 + 0.536 * u2) * vpd / lam
    e_daily = delta / (delta + gamma) * rn / lam + gamma / (delta + gamma) * aero
    return e_daily * DAYS


def evaporation_module():
    raw = {s: penman_monthly(TEMP[s], RH[s], LATITUDE[s]) for s in TEMP}
    k = OYAN_PUBLISHED.sum() / raw["Abeokuta"].sum()       # regional anchoring coefficient
    E = {s: raw[s] * k for s in TEMP}
    sens = {s: (penman_monthly(TEMP[s], RH[s], LATITUDE[s], dT=1).sum() / raw[s].sum() - 1) * 100 for s in TEMP}
    bench = dict(rmse=float(np.sqrt(np.mean((E["Abeokuta"] - OYAN_PUBLISHED) ** 2))),
                 r=float(np.corrcoef(E["Abeokuta"], OYAN_PUBLISHED)[0, 1]))
    res = {}
    for d, v in DAMS.items():
        e = E[v["station"]]
        vol = e / 1000 * v["A"] * AREA_FACTOR          # Mm3 per month
        o = dict(E_mm=e, E_ann=float(e.sum()), vol_m=vol, V=float(vol.sum()), Vdry=float(vol[DRY_SEASON].sum()),
                 meanA=float(v["A"] * AREA_FACTOR.mean()))
        o["pct_S"] = o["V"] / v["S"] * 100 if v["S"] else None
        o["days_supply"] = o["V"] * 1e6 / v["supply"] if v["supply"] else None
        o["cover"] = {c: {n: o["V"] * eta * c for n, eta in ETA.items()} for c in COVERAGES}
        res[d] = o
    return dict(raw_abeokuta=float(raw["Abeokuta"].sum()), k=float(k), E=E, sens=sens, bench=bench, res=res)


# =============================================================================
# MODULE 2  Monte Carlo uncertainty for scale-up coverage
# =============================================================================
def monte_carlo_coverage(res, seed=42):
    rng = np.random.default_rng(seed)
    out = {}
    for d in DAMS:  # order matters for reproducibility of the published draws
        eta = rng.triangular(0.45, 0.65, 1.0, N_DRAWS)
        ef = rng.triangular(0.90, 1.0, 1.25, N_DRAWS)
        a = rng.triangular(0.75, 0.85, 0.95, N_DRAWS) / AREA_FACTOR.mean()
        base = res[d]["V"] * ef * a
        out[d] = dict(base=np.percentile(base, [5, 50, 95]).tolist(),
                      **{f"cover_{c}": np.percentile(base * eta * c, [5, 50, 95]).tolist() for c in (0.1, 0.2, 0.3)})
    return out


# =============================================================================
# MODULE 3  The 120 MWp project
# =============================================================================
def lcoe(capex=1.0, wacc=0.10, y=YIELD["central"], opex=OPEX, n=LIFE_YEARS, deg=DEGRADATION):
    """Levelised cost (US$/kWh); capex in US$/Wp, y in kWh/kWp/yr."""
    crf = wacc * (1 + wacc) ** n / ((1 + wacc) ** n - 1)
    disc = [1 / (1 + wacc) ** t for t in range(1, n + 1)]
    levelised_yield = sum(y * (1 - deg) ** (t - 1) * disc[t - 1] for t in range(1, n + 1)) / sum(disc)
    return capex * 1e6 * (crf + opex) / (levelised_yield * 1000)


def project_module(ev, seed=7):
    res = ev["res"]
    dams = {}
    for d, mw in ALLOCATION_MWP.items():
        A_ha = DAMS[d]["A"] * 100
        ha = mw * HA_PER_MWP
        e_m = res[d]["E_ann"] / 1000
        save = {k: ha * 1e4 * e_m * eta / 1e6 for k, eta in ETA.items()}
        dams[d] = dict(MWp=mw, ha=ha, cov_fsl=ha / A_ha * 100, cov_low=ha / (A_ha * 0.70) * 100, save=save,
                       pct_loss=save["central"] / res[d]["V"] * 100, people=save["central"] * 1e6 / PER_CAPITA_M3,
                       GWh={k: mw * y / 1000 for k, y in YIELD.items()},
                       light=LIGHT_UNDER_ARRAY * ha / (A_ha * AREA_FACTOR.mean()) * 100,
                       works_GWh=(DAMS[d]["supply"] * 365 * WORKS_KWH_PER_M3 / 1e6 if DAMS[d]["supply"] else None))
    A4 = sum(DAMS[d]["A"] for d in ALLOCATION_MWP)
    V4 = sum(res[d]["V"] for d in ALLOCATION_MWP)
    total_mwp = sum(ALLOCATION_MWP.values())
    save_tot = {k: sum(x["save"][k] for x in dams.values()) for k in ETA}
    gen = total_mwp * YIELD["central"] / 1000 * (1 - DEGRADATION) ** np.arange(LIFE_YEARS)
    G = total_mwp * YIELD["central"] / 1000
    rng = np.random.default_rng(seed)
    eta = rng.triangular(0.45, 0.65, 1.0, N_DRAWS)
    ef = rng.triangular(0.90, 1.0, 1.25, N_DRAWS)
    base = sum(x["ha"] * 1e4 * res[d]["E_ann"] / 1000 / 1e6 for d, x in dams.items())
    total = dict(
        MWp=total_mwp, ha=total_mwp * HA_PER_MWP, water_ha=total_mwp * WATER_HA_PER_MWP, A4_km2=A4, V4=V4,
        cov=total_mwp * HA_PER_MWP / (A4 * 100) * 100, save=save_tot,
        pct={k: v / V4 * 100 for k, v in save_tot.items()}, people=save_tot["central"] * 1e6 / PER_CAPITA_M3,
        GWh={k: total_mwp * y / 1000 for k, y in YIELD.items()}, gen25=gen, life_GWh=float(gen.sum()),
        yr25_pct=float((1 - DEGRADATION) ** (LIFE_YEARS - 1) * 100),
        mc_save=np.percentile(base * eta * ef, [5, 50, 95]).tolist(),
        capex_musd={c: total_mwp * c for c in (0.8, 1.0, 1.2)},
        lcoe_cents={c: {w: lcoe(c, w) * 100 for w in (0.08, 0.10, 0.12)} for c in (0.8, 1.0, 1.2)},
        capacity_for_30pct_cover=0.30 * A4 * 100 * AREA_FACTOR.mean() / HA_PER_MWP,   # 30% of the seasonal-mean surface
    )
    lc = lcoe()
    total["development"] = dict(
        co2_avoided_grid_kt=G * EF_GRID, net_co2_grid_kt=G * (EF_GRID - FPV_LCA[1]), net_co2_diesel_kt=G * (EF_DIESEL - FPV_LCA[0]),
        lifetime_net_co2_grid_Mt=total["life_GWh"] * (EF_GRID - FPV_LCA[1]) / 1000,
        avoided_cost_vs_grid_musd=G * (TARIFF_BAND_A - lc), avoided_cost_vs_diesel_musd=G * (DIESEL_COST - lc),
        water_value_musd=save_tot["central"] * 1e6 * VENDOR_WATER_NGN / NGN_PER_USD / 1e6,
        energy_value_musd_at_7c=G * 0.07)
    return dict(dams=dams, total=total)


# =============================================================================
# MODULE 4  Screening environmental loads (NOT A DESIGN CALCULATION)
# =============================================================================
def loads_module():
    frontal_m2_per_mwp = 1e6 / MODULE_W_PER_M2 * np.sin(np.radians(TILT_DEG)) * FLOAT_FRAME_FACTOR

    def force_kN(v, ks):
        return 0.5 * AIR_DENSITY * v ** 2 * DRAG_COEFF * frontal_m2_per_mwp * ks / 1000

    wind = {k: force_kN(GUSTS, ks) for k, ks in SHELTERING.items()}
    waves = {}
    g = 9.81
    for d, F in FETCH_KM.items():
        waves[d] = {"fetch_km": float(F)}
        for U in (15, 25):  # Shore Protection Manual (USACE 1984), deep-water fetch-limited
            hs = 1.6e-3 * U * np.sqrt(F * 1000 / g)
            tp = 0.2857 * U / g * (g * F * 1000 / U ** 2) ** (1 / 3)
            waves[d][U] = dict(Hs=float(hs), Tp=float(tp))
    return dict(frontal_m2_per_mwp=float(frontal_m2_per_mwp), gusts=GUSTS, wind_kN_per_MWp=wind,
                at={v: {k: float(force_kN(v, ks)) for k, ks in SHELTERING.items()} for v in (30, 42, 56)}, waves=waves)


# =============================================================================
# MODULE 5  Climate change
# =============================================================================
def climate_module(ev, proj):
    s_low = float(np.mean(list(ev["sens"].values())))
    V4, save = proj["total"]["V4"], proj["total"]["save"]["central"]
    rows = []
    for ssp, periods in WARMING.items():
        for per, (m, lo, hi) in periods.items():
            pct = SENS_CENTRAL * m
            rows.append(dict(scenario=ssp, period=per, warming_C=m, evap_change_pct=pct, low_pct=s_low * lo, high_pct=SENS_HIGH * hi,
                             loss_4_reservoirs_Mm3=V4 * (1 + pct / 100), project_saving_Mm3=save * (1 + pct / 100),
                             loss_5_reservoirs_Mm3=sum(r["V"] for r in ev["res"].values()) * (1 + pct / 100)))
    return dict(sens_low=s_low, rows=rows)


# =============================================================================
# MODULE 6  Sensitivity and SDG interactions
# =============================================================================
def sensitivity_module(proj):
    base = lcoe() * 100
    lc = [("Installed cost (US$0.8-1.2/Wp)", dict(capex=0.8), dict(capex=1.2)),
          ("Discount rate (8-12%)", dict(wacc=0.08), dict(wacc=0.12)),
          ("Specific yield (1,400-1,100 kWh/kWp)", dict(y=1400), dict(y=1100)),
          ("Operating cost (1.0-2.0%/yr)", dict(opex=0.01), dict(opex=0.02)),
          ("Design life (30-20 years)", dict(n=30), dict(n=20)),
          ("Performance loss (0.4-0.8%/yr)", dict(deg=0.004), dict(deg=0.008))]
    lcoe_rows = [(n, lcoe(**a) * 100, lcoe(**b) * 100) for n, a, b in lc]
    T = proj["total"]
    w0 = T["save"]["central"]
    water_rows = [("Suppression efficiency (0.45-1.00)", T["save"]["low"], T["save"]["high"]),
                  ("Evaporation rate (-10% to +25%)", w0 * 0.9, w0 * 1.25),
                  ("Float density (0.6-1.2 ha per MWp)", w0 * 0.6, w0 * 1.2),
                  ("Warming 2081-2100, SSP5-8.5 (0 to +12%)", w0, w0 * (1 + SENS_CENTRAL * WARMING["SSP5-8.5"]["2081-2100"][0] / 100))]
    return dict(lcoe_base=base, lcoe=lcoe_rows, water_base=w0, water=water_rows)


# =============================================================================
# OUTPUTS
# =============================================================================
def to_jsonable(o):
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return [to_jsonable(v) for v in o.tolist()]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    return o


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def write_tables(out, ev, mc, proj, loads, clim, sens):
    res = ev["res"]
    write_csv(out / "table4_evaporation.csv",
              ["reservoir", "role", "evaporation_mm_yr", "mean_area_km2", "loss_Mm3_yr", "dry_season_loss_Mm3", "loss_pct_of_storage", "loss_p5", "loss_p95"],
              [[d, DAMS[d]["role"], round(r["E_ann"], 1), round(r["meanA"], 2), round(r["V"], 2), round(r["Vdry"], 2),
                (round(r["pct_S"], 1) if r["pct_S"] else ""), round(mc[d]["base"][0], 2), round(mc[d]["base"][2], 2)] for d, r in res.items()])
    write_csv(out / "evaporation_monthly_mm.csv", ["reservoir"] + MONTHS, [[d] + [round(x, 1) for x in r["E_mm"]] for d, r in res.items()])
    write_csv(out / "table5_project.csv",
              ["reservoir", "MWp", "float_ha", "cover_fsl_pct", "cover_low_pct", "GWh_yr", "water_retained_Mm3_low", "central", "high", "share_of_loss_pct", "person_years"],
              [[d, x["MWp"], x["ha"], round(x["cov_fsl"], 2), round(x["cov_low"], 2), x["GWh"]["central"], round(x["save"]["low"], 3),
                round(x["save"]["central"], 3), round(x["save"]["high"], 3), round(x["pct_loss"], 2), round(x["people"])] for d, x in proj["dams"].items()])
    write_csv(out / "scaleup_coverage.csv", ["reservoir", "coverage", "retained_low_Mm3", "retained_central_Mm3", "retained_high_Mm3"],
              [[d, c, round(v["low"], 3), round(v["central"], 3), round(v["high"], 3)] for d, r in res.items() for c, v in r["cover"].items()])
    write_csv(out / "table6_loads.csv", ["reservoir", "fetch_km", "Hs_15ms_m", "Tp_15ms_s", "Hs_25ms_m", "Tp_25ms_s"],
              [[d, round(w["fetch_km"], 2), round(w[15]["Hs"], 2), round(w[15]["Tp"], 2), round(w[25]["Hs"], 2), round(w[25]["Tp"], 2)] for d, w in loads["waves"].items()])
    write_csv(out / "wind_load_kN_per_MWp.csv", ["gust_ms"] + list(SHELTERING),
              [[int(v)] + [round(loads["wind_kN_per_MWp"][k][i], 1) for k in SHELTERING] for i, v in enumerate(loads["gusts"])])
    write_csv(out / "table7_climate.csv", list(clim["rows"][0].keys()), [[(round(v, 3) if isinstance(v, float) else v) for v in r.values()] for r in clim["rows"]])
    write_csv(out / "sensitivity.csv", ["outcome", "parameter", "low", "high"],
              [["LCOE_cents_kWh", n, round(a, 2), round(b, 2)] for n, a, b in sens["lcoe"]] +
              [["water_retained_Mm3", n, round(a, 3), round(b, 3)] for n, a, b in sens["water"]])
    write_csv(out / "sdg_interactions.csv", ["target", "description"] + SDG_COLUMNS, [[t, s] + v for t, s, v in SDG_ROWS])


def make_figures(out, ev, proj, loads, clim, sens):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e1e0d9", "axes.axisbelow": True, "savefig.dpi": 300, "savefig.bbox": "tight"})
    col = {"Asejire": "#2a78d6", "Owena": "#eb6834", "Owalla": "#1baf7a", "Oyan": "#eda100", "Ero": "#e87ba4"}
    res = ev["res"]

    # Monthly evaporation and benchmark
    f, axs = plt.subplots(1, 2, figsize=(7.4, 3.4))
    for d, r in res.items():
        axs[0].plot(MONTHS, r["E_mm"], marker="o", ms=3, lw=2, color=col[d], label=f"{d} ({r['E_ann']:.0f} mm/yr)")
    axs[0].set_ylabel("Open-water evaporation (mm/month)"); axs[0].legend(fontsize=7); axs[0].set_title("(a) Modelled evaporation", loc="left")
    axs[1].plot(MONTHS, OYAN_PUBLISHED, marker="s", ms=3, lw=2, color="#52514e", label="Published (Ufoegbune et al. 2011)")
    axs[1].plot(MONTHS, res["Oyan"]["E_mm"], marker="o", ms=3, lw=2, color=col["Oyan"], label="This model (anchored)")
    axs[1].legend(fontsize=7); axs[1].set_title(f"(b) Oyan benchmark: RMSE {ev['bench']['rmse']:.1f} mm, r = {ev['bench']['r']:.2f}", loc="left")
    for ax in axs:
        ax.tick_params(axis="x", labelsize=7)
    f.tight_layout(); f.savefig(out / "fig_evaporation.png"); plt.close(f)

    # Project water retained and scale-up pathway
    T = proj["total"]
    f, axs = plt.subplots(1, 2, figsize=(7.4, 3.4))
    names = list(proj["dams"])
    vals = [proj["dams"][d]["save"]["central"] for d in names]
    err = [[proj["dams"][d]["save"]["central"] - proj["dams"][d]["save"]["low"] for d in names],
           [proj["dams"][d]["save"]["high"] - proj["dams"][d]["save"]["central"] for d in names]]
    axs[0].bar(names, vals, color=[col[d] for d in names], yerr=err, capsize=3)
    axs[0].set_ylabel("Water retained (Mm³/yr)"); axs[0].set_title("(a) 120 MWp project", loc="left")
    mw = np.linspace(0, 1800, 60); c = mw * HA_PER_MWP / (T["A4_km2"] * 100 * AREA_FACTOR.mean()) * 100
    axs[1].fill_between(mw, 0.45 * c, 1.0 * c, color="#b7d3f6", alpha=0.6, label="η = 0.45–1.00")
    axs[1].plot(mw, 0.65 * c, color="#184f95", lw=2, label="Central η = 0.65")
    axs[1].plot(T["MWp"], T["pct"]["central"], "o", color="#eb6834", ms=7, label="This project")
    axs[1].axhline(30, color="#d03b3b", ls="--", lw=1); axs[1].set_xlabel("Installed capacity (MWp)"); axs[1].set_ylabel("Evaporation reduction (%)")
    axs[1].legend(fontsize=7); axs[1].set_title("(b) Capacity needed for larger cuts", loc="left")
    f.tight_layout(); f.savefig(out / "fig_project_water.png"); plt.close(f)

    # Wind loads
    f, ax = plt.subplots(figsize=(5.0, 3.4))
    ax.fill_between(loads["gusts"], loads["wind_kN_per_MWp"]["low"], loads["wind_kN_per_MWp"]["high"], color="#b7d3f6", alpha=0.6, label="Sheltering 0.3–0.7")
    ax.plot(loads["gusts"], loads["wind_kN_per_MWp"]["central"], color="#184f95", lw=2, label="Central (0.5)")
    ax.set_xlabel("Design gust (m/s)"); ax.set_ylabel("Horizontal wind load (kN per MWp)"); ax.legend(fontsize=7)
    ax.set_title("Screening wind load on moorings (not a design value)", loc="left")
    f.savefig(out / "fig_wind_load.png"); plt.close(f)

    # Climate
    f, ax = plt.subplots(figsize=(5.6, 3.4))
    periods = ["2021-2040", "2041-2060", "2081-2100"]
    for j, ssp in enumerate(WARMING):
        y = [r["evap_change_pct"] for r in clim["rows"] if r["scenario"] == ssp]
        ax.bar(np.arange(3) + (j - 1.5) * 0.2, y, 0.18, label=ssp, color=["#1baf7a", "#2a78d6", "#eda100", "#e34948"][j])
    ax.set_xticks(range(3)); ax.set_xticklabels(periods); ax.set_ylabel("Change in evaporation (%)"); ax.legend(fontsize=7)
    ax.set_title("Climate penalty on open-water evaporation", loc="left")
    f.savefig(out / "fig_climate.png"); plt.close(f)

    # Sensitivity tornado
    f, axs = plt.subplots(2, 1, figsize=(6.8, 5.6), gridspec_kw={"hspace": 0.55})
    for ax, items, base, lab in [(axs[0], sens["lcoe"], sens["lcoe_base"], "Levelised cost (US¢/kWh)"),
                                 (axs[1], sens["water"], sens["water_base"], "Water retained (Mm³/yr)")]:
        items = sorted(items, key=lambda x: abs(x[2] - x[1]))
        for i, (n, lo, hi) in enumerate(items):
            ax.barh(i, lo - base, left=base, color="#2a78d6", height=0.6)
            ax.barh(i, hi - base, left=base, color="#eb6834", height=0.6)
        ax.axvline(base, color="k", lw=1); ax.set_yticks(range(len(items))); ax.set_yticklabels([x[0] for x in items], fontsize=7.5)
        ax.set_xlabel(lab); ax.grid(axis="y", visible=False)
    f.savefig(out / "fig_sensitivity.png"); plt.close(f)

    # SDG heatmap
    M = np.array([r[2] for r in SDG_ROWS])
    cmap = ListedColormap(["#a52a2a", "#e34948", "#f2a3a3", "#f0efec", "#b7d3f6", "#5598e7", "#184f95"])
    f, ax = plt.subplots(figsize=(7.0, 5.0))
    ax.imshow(M, cmap=cmap, norm=BoundaryNorm(np.arange(-3.5, 4, 1), 7), aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:+d}" if M[i, j] else "0", ha="center", va="center", fontsize=9, fontweight="bold")
    ax.set_xticks(range(len(SDG_COLUMNS))); ax.set_xticklabels(SDG_COLUMNS, fontsize=8, rotation=15)
    ax.set_yticks(range(len(SDG_ROWS))); ax.set_yticklabels([f"SDG {t}  {s}" for t, s, _ in SDG_ROWS], fontsize=8)
    ax.grid(False); ax.set_title("SDG interaction scores (Nilsson et al. 2016 scale)", loc="left")
    f.savefig(out / "fig_sdg.png"); plt.close(f)


# =============================================================================
# MODULE 7  Scaling relations, energy partition and the operating space
# =============================================================================
TAU_R = dict(c=0.73, lo=0.60, hi=0.90)   # reduction of available energy beneath arrays (Ilgen et al. 2023; Bax et al. 2023)
TAU_A = dict(c=0.50, lo=0.20, hi=0.80)   # reduction of the aerodynamic term (assumption; not measured in the tropics)
E_TREAT = dict(c=0.7, lo=0.4, hi=1.2)    # kWh per m3 treated and pumped (Skoczko 2025)
ECO_CEILINGS = {"local effects": 0.08, "benthic cyanobacteria observed": 0.24, "precautionary ceiling": 0.30}


def penman_terms(temp, rh, lat_deg, rs=RS, u2=U2, albedo=ALBEDO):
    """Radiative and aerodynamic terms of the Penman equation, mm/month."""
    t = np.asarray(temp, float); ea = sat_vp(t) * np.asarray(rh, float) / 100; vpd = sat_vp(t) - ea
    delta = 4098 * sat_vp(t) / (t + 237.3) ** 2; gamma, lam = 0.066, 2.45
    rso = 0.75 * extraterrestrial_radiation(lat_deg)
    rn = (1 - albedo) * rs - 4.903e-9 * (t + 273.16) ** 4 * (0.34 - 0.14 * np.sqrt(ea)) * (1.35 * np.minimum(rs / rso, 1) - 0.35)
    return delta / (delta + gamma) * rn / lam * DAYS, gamma / (delta + gamma) * 6.43 * (1 + 0.536 * u2) * vpd / lam * DAYS


def scaling_module(ev, proj, seed=11):
    a, Y, ab = HA_PER_MWP * 1e4, YIELD["central"], AREA_FACTOR.mean()     # m2/MWp, MWh/MWp/yr, mean area factor
    part = {}
    for s in TEMP:
        r, q = penman_terms(TEMP[s], RH[s], LATITUDE[s])
        part[s] = dict(f_annual=float(r.sum() / (r + q).sum()), f_dry=float(r[DRY_SEASON].sum() / (r + q)[DRY_SEASON].sum()))
    rng = np.random.default_rng(seed); tr = rng.uniform(TAU_R["lo"], TAU_R["hi"], 20000); ta = rng.uniform(TAU_A["lo"], TAU_A["hi"], 20000)
    out = {}
    for d in proj["dams"]:
        E = ev["res"][d]["E_ann"] / 1000; A = DAMS[d]["A"] * 1e6; f = part[DAMS[d]["station"]]["f_annual"]; x = f * tr + (1 - f) * ta
        out[d] = dict(f=f, eta_p=f * TAU_R["c"] + (1 - f) * TAU_A["c"], eta_p_p5=float(np.percentile(x, 5)), eta_p_p95=float(np.percentile(x, 95)),
                      w_m3_per_MWh={k: v * a * E / Y for k, v in ETA.items()},                                   # Eq. 2
                      leverage={k: Y * 1000 / (e * ETA["central"] * a * E) for k, e in E_TREAT.items()},          # Eq. 3
                      cut_per_100MWp_pct={k: v * a * 100 / (A * ab) * 100 for k, v in ETA.items()})              # Eq. 1
    T = proj["total"]; Am = T["A4_km2"] * 100 * ab                                                               # ha
    neutral = {}
    for ssp, periods in WARMING.items():
        for p, (m, lo, hi) in periods.items():
            dl = SENS_CENTRAL * m / 100
            c = {k: dl / (v * (1 + dl)) for k, v in ETA.items()}                                                  # Eq. 4
            neutral[f"{ssp} {p}"] = dict(coverage_pct={k: v * 100 for k, v in c.items()}, MWp={k: v * Am / HA_PER_MWP for k, v in c.items()})
    rmax = {n: {k: v * c * 100 for k, v in ETA.items()} for n, c in ECO_CEILINGS.items()}                          # Eq. 5
    return dict(partition=part, reservoirs=out, climate_neutral=neutral, max_reduction_within_ceiling_pct=rmax,
                capacity_for_30pct_cut_MWp={k: 0.30 / v * Am / HA_PER_MWP for k, v in ETA.items()})


def window_module(ev, proj, sc):
    """Win-win window per reservoir (Eq. 6) and drawdown amplification (Eq. 8)."""
    ab = AREA_FACTOR.mean(); Y = YIELD["central"] / 1000                      # GWh per MWp
    dl = lambda s, p: SENS_CENTRAL * WARMING[s][p][0] / 100
    win = {}
    for d in ["Asejire", "Owalla", "Ero", "Owena", "Oyan"]:
        Am = DAMS[d]["A"] * 100 * ab                                           # ha = MWp at 1 ha/MWp
        works = DAMS[d]["supply"] * 365 * E_TREAT["c"] / 1e6 / Y if DAMS[d]["supply"] else None
        cn = {k: dl(*k) / (ETA["central"] * (1 + dl(*k))) * Am / HA_PER_MWP for k in [("SSP2-4.5", "2041-2060"), ("SSP5-8.5", "2081-2100")]}
        lo = max(works or 0, cn[("SSP2-4.5", "2041-2060")])
        win[d] = dict(P_works=works, P_cn_mid=cn[("SSP2-4.5", "2041-2060")], P_cn_late=cn[("SSP5-8.5", "2081-2100")],
                      P_eco8=0.08 * Am / HA_PER_MWP, P_eco24=0.24 * Am / HA_PER_MWP, window=(lo, 0.08 * Am / HA_PER_MWP))
    amp = {}
    for d, p in proj["dams"].items():
        st = DAMS[d]["station"]; r, q = penman_terms(TEMP[st], RH[st], LATITUDE[st]); fm = r / (r + q)
        em = fm * TAU_R["c"] + (1 - fm) * TAU_A["c"]; E = ev["res"][d]["E_mm"]
        save = em * p["ha"] * 1e4 * E / 1000 / 1e6; loss = E / 1000 * DAMS[d]["A"] * AREA_FACTOR
        Rm = save / loss; Ra = save.sum() / loss.sum()
        amp[d] = dict(R_month_pct=Rm * 100, peak_over_mean=float(Rm.max() / Ra), low_over_mean=float(Rm.min() / Ra))
    four = (sum(win[d]["window"][0] for d in proj["dams"]), sum(win[d]["window"][1] for d in proj["dams"]))
    return dict(window=win, four_reservoir_window_MWp=four, drawdown=amp)


def headline(ev, proj, loads, clim, sens, sc=None, wn=None):
    T, D = proj["total"], proj["total"]["development"]
    return {
        "evaporation_mm_yr_range": [round(min(r["E_ann"] for r in ev["res"].values())), round(max(r["E_ann"] for r in ev["res"].values()))],
        "anchoring_coefficient_k": round(ev["k"], 3),
        "loss_four_project_reservoirs_Mm3_yr": round(T["V4"], 1),
        "loss_five_reservoirs_Mm3_yr": round(sum(r["V"] for r in ev["res"].values()), 1),
        "project_float_area_ha": T["ha"], "project_coverage_pct": round(T["cov"], 2),
        "project_generation_GWh_yr": T["GWh"],
        "project_water_retained_Mm3_yr": {k: round(v, 3) for k, v in T["save"].items()},
        "project_monte_carlo_p5_p50_p95": [round(x, 3) for x in T["mc_save"]],
        "reservoir_wide_reduction_pct": {k: round(v, 2) for k, v in T["pct"].items()},
        "capacity_for_30pct_coverage_MWp": round(T["capacity_for_30pct_cover"]),
        "lcoe_cents_kWh_base": round(sens["lcoe_base"], 2),
        "lcoe_cents_kWh_range": [round(T["lcoe_cents"][0.8][0.08], 1), round(T["lcoe_cents"][1.2][0.12], 1)],
        "net_co2_avoided_vs_grid_kt_yr": round(D["net_co2_grid_kt"], 1),
        "wind_load_kN_per_MWp_at_42ms": {k: round(v) for k, v in loads["at"][42].items()},
        "evaporation_change_pct_SSP5-8.5_2081-2100": round([r for r in clim["rows"] if r["scenario"] == "SSP5-8.5" and r["period"] == "2081-2100"][0]["evap_change_pct"], 1),
        "radiative_fraction_range": [round(min(v["f_annual"] for v in sc["partition"].values()), 2), round(max(v["f_annual"] for v in sc["partition"].values()), 2)],
        "eta_p_p5_p95": [round(min(v["eta_p_p5"] for v in sc["reservoirs"].values()), 2), round(max(v["eta_p_p95"] for v in sc["reservoirs"].values()), 2)],
        "water_per_MWh_m3_four_reservoirs": round(T["save"]["central"] * 1e6 / (T["GWh"] * 1e3 if not isinstance(T["GWh"], dict) else T["GWh"]["central"] * 1e3), 2),
        "leverage_ratio_range": [round(min(v["leverage"]["c"] for v in sc["reservoirs"].values())), round(max(v["leverage"]["c"] for v in sc["reservoirs"].values()))],
        "climate_neutral_coverage_pct_SSP2-4.5_2041-2060": round(sc["climate_neutral"]["SSP2-4.5 2041-2060"]["coverage_pct"]["central"], 1),
        "climate_neutral_coverage_pct_SSP5-8.5_2081-2100": round(sc["climate_neutral"]["SSP5-8.5 2081-2100"]["coverage_pct"]["central"], 1),
        "capacity_for_30pct_cut_MWp_central_eta": round(sc["capacity_for_30pct_cut_MWp"]["central"]),
        "win_win_window_four_reservoirs_MWp": [round(x) for x in wn["four_reservoir_window_MWp"]],
        "drawdown_peak_amplification_pct": round((np.mean([v["peak_over_mean"] for v in wn["drawdown"].values()]) - 1) * 100),
    }


def check(h):
    """Assert the headline values reported in the manuscript."""
    assert h["loss_four_project_reservoirs_Mm3_yr"] == 55.7
    assert h["loss_five_reservoirs_Mm3_yr"] == 95.4
    assert round(h["project_water_retained_Mm3_yr"]["central"], 2) == 0.90
    assert round(h["reservoir_wide_reduction_pct"]["central"], 1) == 1.6
    assert h["capacity_for_30pct_coverage_MWp"] == 1456
    assert h["capacity_for_30pct_cut_MWp_central_eta"] == 2240
    assert h["radiative_fraction_range"] == [0.83, 0.88]
    assert h["eta_p_p5_p95"] == [0.58, 0.84]
    assert round(h["water_per_MWh_m3_four_reservoirs"]) == 6
    assert h["climate_neutral_coverage_pct_SSP2-4.5_2041-2060"] == 5.6
    assert h["climate_neutral_coverage_pct_SSP5-8.5_2081-2100"] == 17.0
    assert h["win_win_window_four_reservoirs_MWp"] == [270, 388]
    assert h["drawdown_peak_amplification_pct"] == 21
    assert round(h["lcoe_cents_kWh_base"], 1) == 10.5
    assert h["wind_load_kN_per_MWp_at_42ms"]["central"] == 481
    assert round(h["net_co2_avoided_vs_grid_kt_yr"]) == 64
    print("check: all headline values match the manuscript")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", default="outputs", help="output folder (default: outputs)")
    ap.add_argument("--no-figures", action="store_true", help="skip figure generation")
    ap.add_argument("--check", action="store_true", help="assert headline values reported in the manuscript")
    a = ap.parse_args()
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)

    ev = evaporation_module()
    mc = monte_carlo_coverage(ev["res"])
    proj = project_module(ev)
    loads = loads_module()
    clim = climate_module(ev, proj)
    sens = sensitivity_module(proj)
    sc = scaling_module(ev, proj)
    wn = window_module(ev, proj, sc)

    write_tables(out, ev, mc, proj, loads, clim, sens)
    h = headline(ev, proj, loads, clim, sens, sc, wn)
    with open(out / "results.json", "w", encoding="utf-8") as f:
        json.dump(to_jsonable(dict(headline=h, evaporation=ev, monte_carlo=mc, project=proj, loads=loads, climate=clim, sensitivity=sens, scaling=sc, window=wn)), f, indent=1)
    if not a.no_figures:
        make_figures(out, ev, proj, loads, clim, sens)
    print(json.dumps(h, indent=1))
    if a.check:
        check(h)
    print(f"Outputs written to {out.resolve()}")


if __name__ == "__main__":
    main()
