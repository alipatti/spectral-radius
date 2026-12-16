# TODO

## Robustness

- [ ] Robustness to the item set,
  e.g. leave-one-out or k-fold over scale-identifying items.
  Replace the ad hoc homosex/premarsx fit in `scale_specs`.
- [ ] Simulate skewed margins with GSS-sized mean shifts
      (0.6–1.4 sd) at constant variance.
- [ ] Simulate a middle- or extreme-response style whose prevalence changes
      over time.
- [ ] Validate the party estimands under the camp latents,
      or label them exploratory.

## Paper

- [ ] Define scale as variance in invariant probit units,
  and say that for three-category items it is indistinguishable from
  contracting thresholds.
- [ ] Hedge concentration growth:
      shape drift overstates it most in the camp simulations.

## Tests

- [ ] Set expected bands in `tests/end_to_end/test_misspecification.py`.
- [ ] Check the copula diagnostic's calibration on 3 x 3 tables under
      stratified, clustered designs with nonzero intracluster correlation.
