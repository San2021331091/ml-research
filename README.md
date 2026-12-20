<div align="center">

# TRUST-Carcinogen

### Towards Regulatory-Grade, Physics-Informed AI for Trustworthy Carcinogen Risk Profiling in Next-Generation Nicotine Products

**Santosh Saha · Harun Or Rashid Rasel**
Department of Computer Science and Engineering, Shahjalal University of Science and Technology, Sylhet, Bangladesh
Supervisor: Mohammad Shahidur Rahman, PhD

![Python](https://img.shields.io/badge/Python-3.12-blue) ![ML](https://img.shields.io/badge/Machine%20Learning-Physics--Informed-teal) ![XAI](https://img.shields.io/badge/XAI-SHAP%20%2B%20NLP-orange) ![Status](https://img.shields.io/badge/QPAIN%202027-Submitted%20Draft-green)


</div>

## Product gallery

<div align="center">
<img src="assets/cigarette_smoke.jpg" width="200" alt="cigarette smoke">
<img src="assets/eliquid_bottle.jpg" width="200" alt="eliquid bottle">
<img src="assets/heated_device.jpg" width="200" alt="heated device">
<img src="assets/pod_devices.jpg" width="200" alt="pod devices">
<img src="assets/product_13.jpg" width="200" alt="product 13">
<img src="assets/product_14.jpg" width="200" alt="product 14">
<img src="assets/product_15.jpg" width="200" alt="product 15">
<img src="assets/product_16.jpg" width="200" alt="product 16">
<img src="assets/product_17.jpg" width="200" alt="product 17">
<img src="assets/product_18.jpg" width="200" alt="product 18">
<img src="assets/product_19.jpg" width="200" alt="product 19">
<img src="assets/product_20.jpg" width="200" alt="product 20">
<img src="assets/product_21.jpg" width="200" alt="product 21">
<img src="assets/product_22.jpg" width="200" alt="product 22">
<img src="assets/product_23.jpg" width="200" alt="product 23">
<img src="assets/product_24.jpg" width="200" alt="product 24">
<img src="assets/product_25.jpg" width="200" alt="product 25">
<img src="assets/product_26.jpg" width="200" alt="product 26">
<img src="assets/product_27.jpg" width="200" alt="product 27">
<img src="assets/product_28.jpg" width="200" alt="product 28">
<img src="assets/product_29.jpg" width="200" alt="product 29">
<img src="assets/product_30.jpg" width="200" alt="product 30">
<img src="assets/product_31.jpg" width="200" alt="product 31">
<img src="assets/snus_pouches.jpg" width="200" alt="snus pouches">
<img src="assets/tobacco_pack.jpg" width="200" alt="tobacco pack">
<img src="assets/vape_bottles.jpg" width="200" alt="vape bottles">
<img src="assets/vape_hand.jpg" width="200" alt="vape hand">
<img src="assets/vape_mod.jpg" width="200" alt="vape mod">
<img src="assets/vapor_cloud.jpg" width="200" alt="vapor cloud">
<img src="assets/jorda_zarda.jpg" width="200" alt="jorda zarda">
<img src="assets/jorda_pack.jpg" width="200" alt="jorda pack">
<img src="assets/gul_tobacco.jpg" width="200" alt="gul tobacco">
<img src="assets/gul_powder.jpg" width="200" alt="gul powder">
<img src="assets/khaini.jpg" width="200" alt="khaini">
<img src="assets/chaini_khaini.jpg" width="200" alt="chaini khaini">
</div>

<sub>Gallery photos: Unsplash (Elsa Olofsson, Sven Kucinic, Sierra Alpha Juliet, Dimitri Bong), Pexels (Renz Macorol), Pixabay (Couleur, Bishnu Sarangi), and product illustrations from GSTHR / Snushus. Used for illustration only; all rights remain with the photographers.</sub>

---

## What is this project?

Next-generation nicotine products — e-cigarettes, heated tobacco, nicotine pouches, snus, and South Asian smokeless products such as **zarda, gul and sada pata** — emit carcinogens, but every laboratory measures them differently. A model that looks accurate in one laboratory can fail in another.

**TRUST-Carcinogen** predicts carcinogen emissions with physics-informed machine learning and tests the hardest question: *how well does the model work in a laboratory it has never seen?*

## Key results

| Evaluation | Result |
|---|---|
| Unseen-laboratory test accuracy (with NLP text features) | **75.7%** |
| After a 20-condition calibration panel from the new lab | **85.5%** |
| External cohort log RMSE (multitask MLP) | **0.801** |
| Nominal 90% interval coverage (external) | **89.1%** |
| Aerosol records / laboratories | 473 / 14 |
| Smokeless product records (TSNA, µg/g) | 52 |

![Model comparison](docs/fig_models.png)
![Calibration improves accuracy](docs/fig_calibration.png)
![Accuracy by chemical](docs/fig_accuracy.png)
![SHAP feature importance](docs/fig_shap.png)

## What the model does

- **Physics layer** — delivered energy `E = P·t`, power density `ρ = P/V`, and a power-monotonicity penalty so predicted yield cannot decrease when power rises.
- **Multitask heads** — formaldehyde, acetaldehyde and acrolein (µg/puff) for aerosol products; TSNA content (µg/g) modelled separately for smokeless products.
- **NLP branch** — TF-IDF features from device and flavour descriptions raised unseen-lab accuracy from 72.4% to 75.7%.
- **SHAP explainability** — device type and puffing conditions drive predictions; SHAP also exposed a reporting-pattern shortcut from missing-value indicators.
- **Trust layer** — per-laboratory error, interval coverage and abstention instead of one confident score.
- **Lab calibration** — a small panel of local measurements adapts the model to a new laboratory: 74.5% → 85.5%.

## Data sources

All data come from published studies with row-level provenance — no fabricated data. Sources include Goniewicz et al. (2014), El-Hellani et al., Uchiyama et al. (2018), Belushkin et al. (2020), Son et al. (2020), Ogunwale et al. (2017), Mallock et al. (2020), Farsalinos et al. (2018, IQOS), Talih et al. (2016, direct dripping), Davigo et al., Harris et al. and Fazeli et al. for aerosol emissions; Nasrin et al. (2020, *PLoS ONE*) for Bangladeshi/Indian/Pakistani/US smokeless TSNA, Mallock et al. (2022) for nicotine pouches, and CORESTA reference products for snus. Records were located via PubMed/NCBI and journal sites.

> **TSNA coverage:** tobacco-specific nitrosamines (NNN, NNK, NAT, NAB) are profiled for smokeless products. Bangladeshi zarda/gul total TSNA reaches 114 µg/g, versus 0.59 µg/g for the Swedish snus reference and ng-per-pouch levels in modern nicotine pouches.

## Repository structure

```
ml-research/
├── src/trustcarc/     # model code
├── notebooks/         # workflow and model walkthrough
├── data/processed/    # cleaned, provenance-linked datasets
├── results/           # experiment outputs
├── docs/              # paper, figures, calibration study design
├── configs/           # experiment configuration
├── scripts/           # runnable pipelines
└── tests/             # unit tests
```


## Ethics statement

An AI assistant (Codex, developed by OpenAI) was used to assist with data cleaning, validation of the experimental code, and refinement of the manuscript's English language.

## Future work

In future work, we plan to expand our dataset to improve the generalizability of the proposed approach. We also plan to conduct the prospective lab-calibration study and extend the framework with dual-uncertainty analysis.

## License

See [LICENSE](LICENSE).
