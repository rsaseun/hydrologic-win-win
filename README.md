# The hydrological win-win: floating solar on water-supply reservoirs in southwest Nigeria

Code accompanying the manuscript:

> *When is floating solar a hydrological win-win? Scaling relations, ecological limits and climate-neutral coverage for water-supply reservoirs in southwest Nigeria.* Submitted to *Water Science and Engineering* (Elsevier).

`hydrowinwin.py` reproduces every number, table and data chart in the manuscript from published inputs. It covers eight modules:

| Module | What it computes | Manuscript |
|---|---|---|
| 1 Evaporation | Penman (1948) open-water evaporation for Asejire, Owalla, Owena, Ero and Oyan, anchored to the published Oyan Lake estimate | Sect. 4.2, 5.1; Table 4; Fig. 3 |
| 2 Uncertainty | Monte Carlo (20,000 draws) for scale-up coverage | Sect. 4.6 |
| 3 Project | 120 MWp footprint, water retained, energy, LCOE, avoided emissions and costs | Sect. 4.3–4.4, 5.2–5.4; Table 5; Figs. 4–7 |
| 4 Loads | Screening wind drag and fetch-limited waves for the mooring system | Sect. 4.5, 5.5; Table 6; Fig. 8 |
| 5 Climate | IPCC AR6 CMIP6 warming for Western Africa applied to evaporation | Sect. 4.6, 5.6; Table 7; Fig. 9 |
| 6 Sensitivity and SDGs | One-at-a-time sensitivity; SDG interaction matrix | Sect. 5.7, 5.11; Figs. 10, 12; Table 9 |
| 7 Scaling | Water intensity of FPV electricity, leverage ratio of the energy-for-water pathway, climate-neutral coverage, ecological maximum reduction and the energy-partition estimate of suppression efficiency (Eqs. 1–6) | Sect. 2.2–2.4, 5.2, 5.4; Table 6; Figs. 4, 7 |
| 8 Window | Win-win window per reservoir, max(P_works, P_cn) ≤ P ≤ P_eco, and drawdown amplification (Eqs. 6, 8) | Sect. 2.3, 5.6; Table 8; Fig. 10 |

Coverage is expressed as a fraction of the seasonal-mean water surface, so the reservoir-wide reduction is R = ηc.

## Run

```bash
pip install -r requirements.txt
python hydrowinwin.py --check
```

Outputs go to `outputs/`: `results.json` (all results), CSV tables (`table4_evaporation.csv`, `table5_project.csv`, `table6_loads.csv`, `table7_climate.csv`, `scaleup_coverage.csv`, `sensitivity.csv`, `sdg_interactions.csv`, monthly series) and PNG charts. `--check` asserts that the headline values match the manuscript. Use `--outdir` to choose a folder and `--no-figures` to skip plotting.

## Changing inputs

All inputs are in the `INPUTS` section at the top of the script, each with its source. Replace them with site data as they become available, in particular:

- measured open-water evaporation or pan data (replaces the anchoring to Oyan Lake);
- surface-area time series from Landsat or Sentinel-2 (replaces `AREA_FACTOR`);
- the actual allocation of the 120 MWp (`ALLOCATION_MWP`) and float density (`HA_PER_MWP`);
- an extreme-value analysis of station gust records (replaces the `GUSTS` range).

## Important limitations

- The load module is a **screening calculation for scoping only**. It must not be used for structural design, which should follow DNV-RP-0584 with site wind statistics, bathymetry and geotechnical data.
- The SDG interaction scores are evidence-informed expert judgements, reported for transparency.
- Inputs are climatological normals; see Sect. 6.7 of the manuscript for all limitations.

## Citation

Please cite the manuscript above. A DOI will be added on publication. [Author to add licence and repository DOI, for example via Zenodo.]
