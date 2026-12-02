# Development log

1. Reproduce causal, reference-based LMS. Compare reference-energy normalization using paired clean-truth SNR gain. Expect normalization to help after reference gain changes, with potential noise amplification at low reference energy and ECG distortion when the reference contains ECG.
2. Verify fixed-step LMS before introducing normalization. A two-sample calculation checks the update order and the zero-reference check confirms the residual equals the input.
3. Introduce NLMS in a separate module. Check its two-sample output and near-invariance to constant reference scaling with a small denominator floor.
4. Freeze the validation budgets, seed splits, SNR gain and paired uncertainty procedure. Add a fixed-energy ablation that holds the selected NLMS numerator step constant.
5. Run smoke and full comparisons. Plot the ablation on a symmetric log scale to show its practical divergence alongside the other conditions. Record the leakage case because SNR alone misses removal of the clean waveform.
