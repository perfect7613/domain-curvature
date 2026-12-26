# Design and primary contrast

Fix two equal halves A and B at the output of block 3 of a six-block decoder. Perturb all eight prompt positions during training. Evaluate clean behavior with the noise and router removed. Equal expected squared noise relative to clean per-token RMS across all noisy conditions.

Run plain, uniform, shuffled allocation per example, lookup protected in A and addition in B (oracle), reverse, and a supervised token-level protection router. Use three paired seeds, identical draws and schedules. No shared unperturbed coordinates at this layer. The primary comparison is whether the ablation effect reverses with the assignment at similar clean accuracy.

Let g(task) be accuracy after replacing B with its position-wise domain mean minus accuracy after replacing A. The signed score is (g(lookup) - g(sum_test))/2, in percentage points. Compare oracle and reverse using (score_oracle - score_reverse)/2 per paired seed. Also report the seen sum_train contrast separately. A strong assignment effect on seen examples alone supports localization of recall, not generalization. Inspect clean accuracies first, as a failed learner cannot establish localization.

Secondary checks include activation variance, sampled predictive Fisher trace by half, and same-domain activation interchange between correctly answered prompts with different answers. A successful patch changes the output to the donor answer. The supervised router sees an explicit relation token and controls noise only. Router accuracy does not demonstrate discovery of latent domains. No claim of parameter-level knowledge storage follows from these interventions.
