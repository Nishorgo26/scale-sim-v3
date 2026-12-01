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

The four figures focus on ResNet-18 with a fixed 32 × 32 array and 64 KB for each of the input, filter, and output buffers. Baseline, PoT, APoT, and Mitchell each use one cycle per MAC. The bit-serial configuration uses eight. Figure 3 covers WS, OS, and IS. Figures 2 and 4 use WS.

The energy model combines MAC energy with the energy of SRAM and DRAM accesses. We report EDP as estimated energy in µJ multiplied by cycles excluding initial prefetch, assuming a common clock. Figure 3 reports this product directly. Figure 4 divides each value by the WS baseline.

## 5. Results

### 5.1 Where PoT saves energy (Figure 2)

In WS, baseline and PoT both require 2,519,815 cycles. Estimated energy falls from 15.726 to 14.579 mJ (7.30%). Of the 1.147 mJ saved, approximately 0.934 mJ comes from DRAM, 0.206 mJ from MAC operations, and 0.007 mJ from SRAM. The model assigns four bits per PoT weight and eight per baseline weight. Reduced weight traffic accounts for most of the saving.

### 5.2 EDP by dataflow (Figure 3)

OS gives the lowest EDP for all four PE variants with measurements in all three dataflows. For PoT, WS, OS, and IS yield 36.7, 7.8, and 33.6 billion µJ·cycles, respectively. Bit-serial reaches 322.8 billion µJ·cycles in WS. Blank OS and IS bars indicate missing measurements in the ResNet-18 results used for this figure.

### 5.3 EDP versus accuracy (Figure 4)

On the 500-image Imagenette subset, top-1 accuracy was 68.6% for the baseline, 28.0% for PoT, and 69.2% for APoT. PoT's 7.30% WS EDP reduction accompanied a 40.6 percentage-point accuracy drop. APoT reduced WS EDP by 0.33% and classified three more of the 500 images correctly than the baseline.

Mitchell classified 64 of 100 images correctly, compared with 63 for its matched baseline. Figure 4 labels sample sizes and includes the matched baseline in the caption. The four plotted points combine modeled hardware efficiency with separately measured functional accuracy.

## 6. Discussion and Limitations

- Memory traffic dominates the WS energy estimate. Dataflow changes can therefore alter the gain from a cheaper PE.
- The functional baseline uses pretrained model weights. The hardware baseline uses an INT8 MAC cost. Accuracy comparisons describe the functional experiment and do not establish bit-exact INT8 hardware accuracy.
- The small Imagenette subsets limit conclusions about accuracy, particularly for the one-image Mitchell difference.
- Fixed-array figures answer a different question from the team's iso-area and SRAM sensitivity experiments. Discuss those separately when extending the paper.

## 7. Preliminary Conclusion

For fixed-array ResNet-18 under WS, PoT yields the largest EDP reduction among the four accuracy-tested designs, with a substantial loss of top-1 accuracy. APoT stays close to baseline accuracy and EDP. Across the three dataflows, PoT under OS yields the lowest EDP among the measured configurations.

## Reproducing the figures

From the repository root, activate the project Python 3.11 environment and run:

```bash
python project/plot.py
```

The script writes PNG and PDF versions to `project/plots/`. Inputs below are relative to `project/results/`.

| Figure | Input | Output basename |
|---|---|---|
| 1. Evaluation workflow | Diagram defined in the plotting script | `figure1_workflow` |
| 2. WS energy breakdown | `all.csv` | `resnet18_ws_energy` |
| 3. EDP by PE and dataflow | `resnet18_ws_sram64.csv`, `resnet18_os_is_sram64.csv` | `figure3_edp_dataflow` |
| 4. EDP versus accuracy | `resnet18_ws_sram64.csv`, `accuracy_500.csv`, `accuracy_mitchell_100.csv` | `figure4_edp_accuracy` |

The script also regenerates the WS-only EDP and cycle plots. See the [accuracy experiment notes](accuracy/accuracyREADME.md) for the dataset, subset sizes, seed, and inference commands.
