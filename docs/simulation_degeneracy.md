# Simulation degeneracy in the physical density (post hoc)

Not pre-registered. Found while stress testing the one finding that survived Amendment 3. The pre-registered results in the README are unchanged and still computed exactly as specified; this note explains why they should be read with this flaw in mind.

## What goes wrong

Every model reweights 5000 simulated six month outcomes from the physical density, and the weight on an outcome grows exponentially as the outcome gets worse. That makes the fit sensitive to the very worst simulated paths.

The pre-specified simulation is GJR-GARCH with standardised residuals drawn from their own history since 1963. That history includes October 1987, a shock of about ten standard deviations. When such a shock is drawn, the GARCH recursion turns it into a very high variance for the following days, the next draws are scaled up, and a few paths spiral down to six month log returns far below anything ever observed. Once reweighted, one or two of those paths carry almost all of the risk-neutral probability, and the fitted distribution on that date is set by them rather than by the model.

The diagnostic is the Kish effective sample size of the reweighted simulation, `bpk.estimation.sdf.effective_sample_size`. A value near 5000 means the weights are spread out; a value near 1 means one path decides the date.

## The check

`python -m bpk.study.physical_robustness` now reports, for every physical density, the number of out-of-sample dates on which CRRA, habit-style or probability weighting has an effective sample below 50, and adds one variant: the pre-specified simulation with the simulated daily variance capped at the largest value in the filtered history known at that date. The cap uses only data available at the forecast date and has no tuning parameter. Everything else (dates, published points, walk-forward estimation, Diebold-Mariano settings) is the same as the main study. Results are in [results/real/physical_robustness.md](../results/real/physical_robustness.md).

## What it shows

- The pre-specified simulation has 14 degenerate out-of-sample dates. The doubled premium variant has 24. These are the only two variants under which probability weighting beats CRRA at 5 percent.
- With the variance cap, 1 degenerate date remains. Every model fits better: out-of-sample error is 5.1 points for CRRA, 4.2 for the habit-style model and 5.2 for probability weighting, against 7.8, 8.3 and 7.2 before.
- Under the cap, probability weighting no longer beats CRRA (Diebold-Mariano t = -1.1) and loses clearly to the habit-style model (t = -6.1).
- The fitted distortion still overweights tails: the median Prelec alpha is 0.86 and is below one on 91 percent of dates.
- The Gaussian shock variant, which cannot draw a 1987 sized shock, already pointed the same way (habit-style best, weighting not better than CRRA).

## What this changes

The claim that probability weighting is the best fitting model does not survive. Its out-of-sample edge in the pre-specified run came largely from dates where a few impossible simulated crashes decided the fit, and those dates hurt the other models more. What survives is narrower: the risk-neutral distribution looks like a tail-overweighted version of the physical one under every physical density tried, but a two parameter state-dependent risk aversion term fits it better than the Prelec form once the simulation is well behaved. The habit-style coefficient on drawdowns is still negative, so that model remains a reduced form and not evidence for habit formation.

## Not done here

- The 12 month tenor was not rerun with the cap; it uses the same simulation and very likely has the same problem.
- H2 to H4 use the curvature estimated under the pre-specified simulation. They all failed already, so the cap cannot rescue them, but their exact statistics would move.
- Making the capped simulation the primary specification would need a new amendment to docs/hypotheses.md, committed before any further estimation.
