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

### Current completed ResNet-18 configuration

- Array: 32 × 32 processing elements.
- Dataflow: weight-stationary (WS).
- SRAM: 64 KB each for input, filter, and output buffers.
- PE types: Baseline, PoT, APoT, and Mitchell.
- Each of these PE types is modeled at one cycle per MAC.

### Metrics

- Estimated MAC, SRAM, DRAM, and total energy.
- Cycles currently exclude initial prefetch.
- EDP proxy: estimated energy × cycles, assuming a common clock.
- Normalized EDP: EDP divided by the matching baseline.
- Top-1 accuracy: pending results from the accuracy evaluation.

## 5. Results

### 5.1 Energy breakdown

- Figure 2: stacked horizontal bars for MAC, SRAM, and DRAM.
- Current WS result: PoT reduces estimated total energy by
  approximately 7.30% relative to the baseline.
- PoT savings include both cheaper MAC operations and
  reduced weight-storage/transfer bit counts.

### 5.2 EDP and cycle comparison

- Figure 3: EDP grouped by PE type and dataflow.
- Current results cover WS only.
- The four completed PE variants have 2,519,815 cycles each.
- Their current EDP reductions therefore come from energy savings,
  not reduced execution cycles.

### 5.3 EDP versus accuracy

- Figure 4: scatter plot with labeled PE variants.
- Pending accuracy results; do not substitute assumed values.

## 6. Discussion and Limitations

- DRAM dominates estimated energy in the current configuration.
- Energy values are model estimates, not hardware measurements.
- Accuracy must be considered before recommending a PE design.
- ResNet-18 bit-serial evaluation remains incomplete.
- Additional dataflows and iso-area comparisons remain to be integrated.
- Confirm a consistent prefetch convention for final cycle/EDP reporting.

## 7. Conclusion

- To be written after the planned comparisons are complete.

## Reproducing the Current Preliminary Plots

From the repository root, with the Python environment activated:

python project/plot.py

Input: project/results/all.csv
Output: project/plots/ (PNG and PDF)

## Remaining Work

- [ ] Create Figure 1.
- [ ] Refine Figure 2 with totals and savings annotations.
- [ ] Extend Figure 3 with validated dataflow results.
- [ ] Integrate accuracy results into Figure 4.
- [ ] Resolve the remaining bit-serial experiment.
- [ ] Document final reproduction commands and limitations.
- [ ] Submit changes through a pull request.
