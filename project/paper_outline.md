# Shifter-Based MAC Units in a DNN Accelerator

## 1. Introduction

- Motivation: reduce the energy cost of DNN inference.
- Research question: how do shifter-based MACs affect energy,
  execution cycles, and inference accuracy?

## 2. Background

- Systolic arrays and multiply-accumulate operations.
- Baseline, PoT, APoT, Mitchell, and bit-serial designs.
- Weight-, output-, and input-stationary dataflows.

## 3. Methodology

- SCALE-Sim for cycle counts and memory-access statistics.
- Energy estimation using project/energy.py.
- Cost assumptions and sources documented in project/costs.md.
- Separate functional evaluation for inference accuracy.
- Figure 1: evaluation workflow.

## 4. Experimental Setup

Figures 2–4 compare equal-area ResNet-18 arrays. The baseline is 32×32, PoT and bit-serial are 45×45, APoT is 35×35, and Mitchell is 34×34. Bit-serial uses eight cycles per MAC. The other designs use one. Figure 2 uses WS with 64 and 512 KB per SRAM buffer. Figures 3 and 4 use 64 KB per buffer.

EDP is estimated total energy times cycles excluding initial prefetch, assuming a common clock. Each EDP ratio uses the 32×32 baseline on the same dataflow.

## 5. Results

### 5.1 Where PoT saves energy (Figure 2)

At 64 and 512 KB respectively, enlarging the PoT array from 32×32 to 45×45 saves 2,949 and 2,028 µJ. At either capacity, the 32×32 comparison attributes 942 µJ to lower memory energy with 4-bit weights and 206 µJ to cheaper MACs. Components are rounded independently.

### 5.2 EDP by dataflow (Figure 3)

PoT has the lowest measured ratio in each dataflow, about 0.50 in WS, 0.36 in OS and 0.38 in IS. Bit-serial has a WS ratio of 4.52. Its OS and IS measurements are unavailable.

### 5.3 EDP versus accuracy (Figure 4)

WS EDP ratios are 1.00 for the baseline, 0.50 for PoT, 0.91 for APoT and 0.95 for Mitchell. On the 500-image Imagenette subset, baseline, PoT and APoT achieved 68.6%, 28.0% and 69.2% top-1 accuracy respectively.

Mitchell classified 64 of 100 images correctly, compared with 63 for its matched baseline. Figure 4 labels sample sizes and includes the matched baseline in the caption. The four plotted points combine modeled hardware efficiency with separately measured functional accuracy.

## 6. Discussion and Limitations

- Memory traffic dominates the WS energy estimate. Dataflow changes can therefore alter the gain from a cheaper PE.
- The functional baseline uses pretrained model weights. The hardware baseline uses an INT8 MAC cost. Accuracy comparisons describe the functional experiment and do not establish bit-exact INT8 hardware accuracy.
- The small Imagenette subsets limit conclusions about accuracy, particularly for the one-image Mitchell difference.
- The WS, OS and IS bars use separate baseline denominators. Ratios quantify gains within each dataflow.

## 7. Conclusion

PoT gives the largest equal-area EDP reduction among the measured WS designs, with a 40.6 percentage-point accuracy drop on the 500-image subset. APoT retains comparable accuracy on that subset with about 9% lower WS EDP.

## Reproducing the figures

From the repository root, activate the project Python 3.11 environment and run:

```bash
python project/plot.py
```

The script writes PNG and PDF versions to `project/plots/`. Inputs below are relative to `project/results/`.

| Figure | Input | Output basename |
|---|---|---|
| 1. Evaluation workflow | Diagram defined in the plotting script | `figure1_workflow` |
| 2. Equal-area PoT energy savings | `resnet18_ws_sram64.csv`, `resnet18_ws_sram512.csv` | `figure2_pot_savings` |
| 3. EDP by PE and dataflow | `resnet18_ws_sram64.csv`, `resnet18_os_is_sram64.csv` | `figure3_edp_dataflow` |
| 4. EDP versus accuracy | `resnet18_ws_sram64.csv`, `accuracy_500.csv`, `accuracy_mitchell_100.csv` | `figure4_edp_accuracy` |

The script also regenerates the supplementary fixed-array WS energy, EDP and cycle plots. See the [accuracy experiment notes](accuracy/accuracyREADME.md) for the dataset, subset sizes, seed, and inference commands.
