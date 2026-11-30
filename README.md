# [TCAS-I'25] FireFly-S: Exploiting Dual-Side Sparsity for Spiking Neural Networks Acceleration With Reconfigurable Spatial Architecture

[![IEEE TCAS-I](https://img.shields.io/badge/IEEE%20TCAS--I'25-10.1109%2FTCSI.2024.3496554-00629B.svg)](https://ieeexplore.ieee.org/document/10754657)
[![arXiv](https://img.shields.io/badge/arXiv-2408.15578-b31b1b.svg)](https://arxiv.org/abs/2408.15578)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Authors:** Tenglong Li, Jindong Li, Guobin Shen, Dongcheng Zhao, Qian Zhang, Yi Zeng  
**Venue:** *IEEE Transactions on Circuits and Systems I: Regular Papers (TCAS-I)*, Vol. 72, No. 8, pp. 4007–4020, August 2025  
**Paper:** [IEEE Xplore (10754657)](https://ieeexplore.ieee.org/document/10754657) | [DOI](https://doi.org/10.1109/TCSI.2024.3496554) | [arXiv (2408.15578)](https://arxiv.org/abs/2408.15578)

Official open-source implementation of **FireFly-S**, a software–hardware co-designed **SpinalHDL** reconfigurable spatial FPGA accelerator for **Spiking Neural Networks (SNNs)** that jointly exploits **weight sparsity** and **activation spike sparsity** on Xilinx Zynq UltraScale+ FPGAs (KV260 / `xczu5ev`).

> **Related FireFly Series Repositories:** [FireFly-T (TC'26)](https://github.com/pikkali/FireFly-T) · [FireFly-P (ISCAS'26)](https://github.com/pikkali/FireFly-P) · [FireFly v2 (TCAD'24)](https://github.com/adamgallas/FireFly-v2) · [FireFly v1 (TVLSI'23)](https://github.com/adamgallas/FireFly-v1)

---

### Highlights & Architecture Overview

<p align="center">
  <img src="assets/architecture.png" width="100%" alt="FireFly-S Software-Hardware Co-Design and Dual-Side Sparsity Architecture"/>
</p>

- **Joint Pruning & SNN-Tailored LSQ Quantization** (`train/`): Combines gradient rewiring (`MAdamW`) with shared per-channel Learned Step Size Quantization (`quant_utils.py`) across weights, biases, and neuronal thresholds, achieving 85%–95% weight sparsity and fully integer 4-bit inference with negligible accuracy loss.
- **Dual-Side Bitmap Sparsity Engine** (`src/FireFly-S/source/core/`): Uses bitmap-based dual-side sparse decoding (`MaskAndAcc`, `MAAGetMaskData`, `MAAGetWeightData`) to skip zero weights and zero input spikes simultaneously, paired with pipelined IF/LIF neuron units (`Neuron`).
- **Spatial-Temporal Inter-Layer Pipelining** (`src/FireFly-S/source/dataflow/`): Adopts a parametric spatial architecture (`AnyPadding`, `LineBuffer`, `MaxPooling`) with automatic BRAM/LUTRAM port-packing optimization (`ResourceOptimizer`), eliminating long-term membrane-voltage buffering (`V_buf = P_Co`).

### Performance Summary on Xilinx KV260 (`xczu5ev`, 333 MHz)

| Model | Dataset | Top-1 Acc. | Weight Sparsity | Prec. | FPS | Power (W) | FPS/W | LUTs | FFs | BRAMs |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SCNN5** | MNIST | 98.03% | 93.82% | 4-bit | 10,047 | 1.301 | 7,722.52 | 30,911 (26%) | 55,986 (24%) | 5 (3%) |
| **SCNN7** | DVS-Gesture | 92.05% | 93.26% | 4-bit | 3,683 | 1.821 | 2,022.52 | 55,234 (47%) | 98,731 (42%) | 11 (8%) |
| **SCNN9** | CIFAR-10 | 87.00% | 86.12% | 4-bit | 2,327 | 3.799 | 612.53 | 84,641 (72%) | 139,780 (60%) | 76.5 (53%) |

<details>
<summary><b>Open-Source RTL Verification (Verilator Bit-Exact & Vivado 2024.2 Post-Route on KV260 @ 333.33 MHz)</b></summary>

All three benchmarks have been verified bit-exact in Verilator using the bundled real 4-bit sparse parameters and real test inputs in `data/params/`, and synthesized/implemented through full Post-Route P&R in Vivado 2024.2 (`xck26-sfvc784-2LV-c`, 3.0 ns clock period):

| Benchmark | Bundled Weight Sparsity | Verilator FPS (E2E / Steady) | Paper FPS | Post-Route LUTs | Post-Route FFs | BRAMs | DSPs | Power (W) | WNS (ns) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SCNN5** (MNIST) | 94.62% | **10,047.12** / 10,624.07 | 10,047 | 31,077 | 56,071 | 5.0 | 0 | 1.308 | +0.275 |
| **SCNN7** (DVS-Gesture) | 97.10% | **3,682.54** / 3,812.60 | 3,683 | 55,182 | 98,783 | 11.0 | 0 | 1.860 | +0.167 |
| **SCNN9** (CIFAR-10) | 86.26% | **2,327.86** / 2,685.68 | 2,327 | 84,859 | 139,904 | 76.5 | 0 | 3.984 | +0.108 |

</details>

---

### Repository Structure

```text
FireFly-S/
├── assets/
│   └── architecture.png       # System architecture overview diagram
├── build.sbt                  # SBT build definition (Scala 2.12.18, SpinalHDL 1.10.2a)
├── CITATION.cff               # Machine-readable citation metadata
├── project/
│   └── build.properties       # SBT version specification
├── src/
│   ├── FireFly-S/
│   │   ├── source/
│   │   │   ├── top/           # Top-level parametric spatial accelerator (FireFlyS.scala)
│   │   │   ├── core/          # Dual-side sparsity engine (MaskAndAcc, MAAGetMaskData, MAAGetWeightData, Neuron)
│   │   │   ├── dataflow/      # Spatial-temporal pipeline (AnyPadding, LineBuffer, MaxPooling, CycleTransferCmd)
│   │   │   └── config/        # NetworkBuilder/LayerConfig, ResourceOptimizer, SparseNNUtils, XilinxConfig
│   │   └── sim/
│   │       ├── FireFlySSimRunner.scala          # Shared Verilator harness & golden SW reference
│   │       ├── SimFireFlyS_Mnist_SCNN5.scala    # MNIST SCNN5 benchmark (real 4-bit weights)
│   │       ├── SimFireFlyS_DvsGesture_SCNN7.scala # DVS-Gesture SCNN7 benchmark (real 4-bit weights)
│   │       └── SimFireFlyS_Cifar10_SCNN9.scala  # CIFAR-10 SCNN9 benchmark (real 4-bit weights)
│   └── Lib/
│       └── source/utils/      # Shared counters, bundles, and sync memory helpers
├── data/
│   └── params/                # Bundled trained 4-bit sparse parameters & test inputs (~585 KB total)
│       ├── scnn5_mnist.tar.gz
│       ├── scnn7_dvsg.tar.gz
│       └── scnn9_cifar10.tar.gz
├── analysis/
│   └── sparse_format_analysis.py # COO / CSR / Bitmap / Dense throughput-to-storage analysis (Section III-B)
└── train/                     # PyTorch joint gradient-rewiring pruning & 4-bit LSQ QAT
    ├── train.py               # Training entry point
    ├── quant.py               # Quantized model conversion & binary export for SpinalHDL
    ├── quant_utils.py         # Per-channel shared-scale LSQ quantizers
    ├── madamw.py              # Gradient-rewiring optimizer (MAdamW)
    ├── snn7_model.py          # SNN model definition
    └── requirements.txt
```

---

### Hardware Build & Simulation

#### Prerequisites

- JDK 17 (or JDK 11+)
- [sbt](https://www.scala-sbt.org/) 1.10.x
- [Verilator](https://verilator.org/) (for cycle-accurate RTL simulation)

#### Compile RTL & Testbenches

```bash
sbt compile
sbt "Test / compile"
```

#### Run End-to-End RTL Simulation

All testbenches automatically extract and load the bundled trained 4-bit quantized sparse weights and real test inputs from `data/params/`, perform bit-exact verification against the golden software reference, and report both end-to-end and steady-state streaming FPS at 333.33 MHz (3.0 ns KV260 clock).

```bash
# MNIST SCNN5 (bundled real 4-bit weights)
sbt "Test / runMain SimFireFlyS_Mnist_SCNN5"

# DVS-Gesture SCNN7 (bundled real 4-bit weights)
sbt "Test / runMain SimFireFlyS_DvsGesture_SCNN7"

# CIFAR-10 SCNN9 (bundled real 4-bit weights)
sbt "Test / runMain SimFireFlyS_Cifar10_SCNN9"
```

Supported CLI flags: `--param-dir <DIR>`, `--synthetic`, `--batch <N>`, `--seed <S>`, `--weight-sparsity <R>`, `--fire-rate <F>`, `--freq-mhz <M>`, `--emit-verilog <DIR>`.

---

### Sparse Format Analysis & Model Training

```bash
# Sparse representation throughput-to-storage tradeoff (COO / CSR / Bitmap / Dense)
python analysis/sparse_format_analysis.py --parallel 32 --data-width 4 --output sparse_format_comparison.pdf

# Joint pruning + 4-bit quantization-aware training
cd train
pip install -r requirements.txt
python train.py --dataset cifar10 --model snn7 --step 4
python quant.py --checkpoint ./model/<run_dir>/model_best.pth.tar --export-dir ./saved_params/exported
```

---

### Citation

If you find this work useful in your research, please cite our paper:

```bibtex
@ARTICLE{10754657,
  author={Li, Tenglong and Li, Jindong and Shen, Guobin and Zhao, Dongcheng and Zhang, Qian and Zeng, Yi},
  journal={IEEE Transactions on Circuits and Systems I: Regular Papers},
  title={FireFly-S: Exploiting Dual-Side Sparsity for Spiking Neural Networks Acceleration With Reconfigurable Spatial Architecture},
  year={2025},
  volume={72},
  number={8},
  pages={4007-4020},
  keywords={Spiking neural networks;Sparsity;Field programmable gate arrays;Hardware;Quantization (signal);Pipelining;Training;Throughput;Dataflow computing;Energy efficiency;Spiking neural network;dual-side sparsity;reconfigurable spatial architecture;hardware accelerator},
  doi={10.1109/TCSI.2024.3496554}}
```

### License

This project is released under the [MIT License](LICENSE).
