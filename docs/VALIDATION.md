# Validation plan

This plan is written before any detector is run on real camera footage, so the standard cannot be adjusted to fit the results.

## Ground truth

- Frames and short clips are taken from the public cameras the project uses, spread across conditions: day, night, rain and snow, and quiet and busy periods.
- People count every object of each class by hand. Moving objects are counted at the same lines and zones the system uses; stationary objects are counted per view.
- A portion of the clips is set aside as a locked test set before any tuning. The list of locked clips is recorded with a SHA-256 checksum, and no setting is chosen by looking at it.
- Where a public benchmark with hand counts is available under a license that allows it, it is used as a second, independent test.

## Measures

For each class and each condition, on the locked test set:

- **Count error:** the system's count minus the hand count, per clip, reported as mean absolute error and as a percentage of the hand count.
- **Bias:** whether the system tends to count too many or too few.
- **Uncertainty:** 95% confidence intervals from a bootstrap over clips.
- **Speed:** frames processed per second on stated hardware.

## Comparison

The system is compared with a simple baseline: counting detections frame by frame with no tracking. A gain only counts if its confidence interval excludes zero.

## Reporting rules

- Every class and condition is reported, including those where the system does poorly.
- A class or condition with too few hand counted objects to measure reliably is marked "not validated" rather than given a number.
- Changes to this plan after it is first published are listed below with the date and the reason.

## Change log

None yet.
