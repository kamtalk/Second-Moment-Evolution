# Second-Moment Evolution and Spatial Purity in Non-Paraxial and Aberrated Systems

Python reproduction suite for simulations and figures in *Optics Communications* (2026).

## Requirements
* Python 3.9+
* `numpy`, `scipy`, `matplotlib`

## Reproduction
First, navigate into the scripts directory:
```bash
cd paper3
```

1. **Figures 1, 2, 4 and Table 3 (Free-Space, Caustic Topology & Numerical Audit):**
   ```bash
   python cawoptics.py
   ```

2. **Figure 3 (High-NA Hyperbolic Metalens Suite):**
   ```bash
   python sim_optionA_metalens.py
   ```

3. **Independent Field-Level Angular-Spectrum Benchmark:**
   ```bash
   python ang_field_benchmark.py
   ```
