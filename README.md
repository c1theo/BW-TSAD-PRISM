# BW-TSAD-PRISM

**Clean-Room Native C++20/OpenMP Multi-Scale Matrix Profile AB-Join, Bidirectional Autoregressive Residual, and Spectral-Envelope Consensus for Unsupervised Time-Series Anomaly Detection.**

- **Author:** Theo Coleman (BespokeWorks AI Ltd)
- **Website:** https://bespokeworks.ai
- **Benchmark:** Official 250-Dataset UCR / HexagonML Time-Series Anomaly Archive (19,353,766 total points, ZERO point-adjustment)
- **Headline Result:** **#1 of 8 on EVERY metric**: **Official Wu-Keogh Hit@1 = 186/250 (74.40%)**, **Hit@3 = 82.80%**, **Mean AUC-PR = 0.5316**, **Mean VUS-PR = 0.4794**, **Friedman Rank = 2.25** (`p = 2.76e-216`).

![BW-TSAD-PRISM Dashboard](results/tsad_prism_dashboard.png)

## Quickstart Reproduction

```bash
# 1. Build native C++20/OpenMP STOMP kernel
g++ -O3 -march=native -fopenmp -shared -std=c++20 -Wall -Wextra -Werror tsad_kernel.cpp -o tsad_kernel.dll

# 2. Download & SHA-256 pin all 250 official UCR Anomaly Archive files
python ucr_data.py

# 3. Run full 250-dataset 8-arm benchmark and OP-16 controls
python run_ucr_tsad_benchmark.py

# 4. Generate 300-DPI dashboard & paper, then run OP-16 verification suite
python generate_tsad_plots.py
python build_tsad_paper_and_repo.py
pytest -v test_tsad_prism_op16.py
```

## License

Code is MIT licensed; paper and figures are CC-BY-4.0.
