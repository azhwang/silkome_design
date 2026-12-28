"""Can this corpus detect the effect we just failed to find?

Why this exists
---------------
Finding 16 is a negative result: cap chemical descriptors do not beat
concentration alone on the Simpson corpus, on any of 12 fold seeds. A
negative result is only worth reporting if the experiment could have come out
positive. With 32 compounds in 13 identity clusters, that is not obvious, and
"we found nothing" and "we could not have found anything" are different
claims with different consequences:

* no power  -> get more data; the feature set is untested, not refuted.
* has power -> the feature set really is wrong; more of the same data will
  not rescue it, and a better representation is the thing to build.

Choosing between those by intuition is how an underpowered study gets written
up as a discovery. This module decides it by construction.

Method
------
Keep everything real except the answer. The features, the compound grouping,
the fold assignment, the nested alpha selection and the 12-seed pairing are
exactly the ones Finding 16 used. Only the labels are synthetic, built as

    y = base(concentration) + effect * cap_signal + noise

where `cap_signal` is a linear combination of the *real* cap descriptors.
That last point is what makes this a power check rather than another
representation test: the injected effect is, by construction, perfectly
learnable from the features the model is given. If the protocol cannot find
an effect that it is handed in exactly the form it can use, it certainly
cannot find a real one of that size.

The sweep over `effect` is calibrated in the units the corpus is measured in.
For each effect size the module reports the median within-sequence G' spread
the synthetic labels induce, computed with the same
`within_sequence_spread_report` used on the real data. So the question is not
"is effect=0.3 detectable" -- a number with no interpretation -- but "is an
effect that produces the 0.43 log10 within-sequence spread we actually
observe detectable". That is the number Finding 13 measured and Finding 16
failed to explain.

Noise: two scenarios, deliberately
----------------------------------
Picking one noise level here decides the answer, and the first version of this
module picked the wrong one. It used the residual scale of the
concentration-only model (0.423 log10), reasoning that the synthetic problem
should be no easier than the real one. That is wrong for this question: that
residual is mostly *unexplained signal* -- sequence and cap effects the model
failed to capture -- not measurement error. Injecting it as noise injects the
very effect being detected. The tell was in the output: at effect=0, pure
noise induced a within-sequence spread of 0.53 log10, larger than the 0.43
actually observed. A synthetic corpus noisier than the real one is not a
conservative assumption, it is an invalid one.

Simpson reports a per-measurement error, mean 0.068 log10, which is the real
measurement noise. The two scenarios therefore bracket the truth:

  "measurement" (sd 0.068) -- instrument error only. An optimistic CEILING.
  "residual" (sd 0.423) -- everything concentration leaves unexplained. A
      pessimistic FLOOR, known to double-count the cap effect as noise.

Run alone, those two disagree, which would leave the question unsettled. But
the floor is wrong in a specific and correctable way, so the bracket is not
the best available answer: `variance_decomposition` splits the unexplained
variance into its parts and the third scenario uses the right one.

  "decomposed" -- the principled scenario, and the one to read.

The decomposition, estimated from the corpus itself:

    V(unexplained by concentration)     0.1768   sd 0.421
      = V(sequence) + V(cap) + V(measurement)
    V(within sequence AND concentration) 0.0968   sd 0.311   [29 dof]
      = V(cap) + V(measurement)        -- only the cap varies inside a group
    V(measurement), reported errors      0.0075   sd 0.087

  => V(cap)      0.0893  sd 0.299   the effect to be detected
  => V(sequence) 0.0800  sd 0.283   unmodeled in this comparison, so noise

Both models in the comparison (concentration, and concentration + cap
descriptors) lack sequence features, so sequence variation is genuine noise
here while the cap effect is not. The correct injected noise is therefore
sqrt(V(sequence) + V(measurement)) = 0.296, and the effect size to test is
sd 0.299 -- not the 0.43 within-sequence *spread*, which is a max-minus-min
statistic over a group and so runs larger than the standard deviation that
generates it.

Run `python3 -I power_check.py` for the self-check.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from baselines import mae, spearman  # noqa: E402
from xu2023_gelation import grouped_kfold  # noqa: E402


class PowerCheckError(ValueError):
    """Malformed input to the power check."""


#: Detection rule. A feature set counts as detected on a seed when it beats
#: the baseline on MAE, which is the same rule Finding 16 was judged by.
#: Reusing the rule matters: a power check that measures a different
#: criterion than the experiment it is vouching for proves nothing about it.
def _beats(model_err: float, base_err: float) -> bool:
    return model_err < base_err


def variance_decomposition(
    y: Sequence[float],
    concentration: Sequence[float],
    group_keys: Sequence[Tuple],
    measurement_errors: Sequence[Optional[float]],
) -> Dict[str, float]:
    """Split the variance left by concentration into cap, sequence and noise.

    The identifying trick is that inside a (sequence, concentration) group
    only the cap varies, so the within-group variance estimates
    V(cap) + V(measurement) directly. Subtracting the reported measurement
    error isolates the cap; subtracting the whole within-group term from the
    unexplained total leaves the sequence contribution.

    This matters because it decides which number counts as noise. Treating all
    unexplained variance as noise double-counts the effect under test and
    makes the corpus look underpowered; treating only instrument error as
    noise ignores real sequence variation neither model can explain and makes
    it look overpowered.
    """
    y_arr = np.asarray(y, dtype=float)
    conc = np.asarray(concentration, dtype=float)
    design = np.vstack([conc, np.ones_like(conc)]).T
    coefficients, *_ = np.linalg.lstsq(design, y_arr, rcond=None)
    residual = y_arr - design @ coefficients
    v_total = float(residual.var(ddof=2))

    buckets: Dict[Tuple, List[float]] = {}
    for key, value in zip(group_keys, residual):
        buckets.setdefault(key, []).append(float(value))
    repeated = [v for v in buckets.values() if len(v) > 1]
    dof = sum(len(v) - 1 for v in repeated)
    if dof == 0:
        raise PowerCheckError(
            "no (sequence, concentration) group has two members, so the cap "
            "and sequence contributions are not separately identifiable"
        )
    ss = sum(float(((np.asarray(v) - np.mean(v)) ** 2).sum()) for v in repeated)
    v_within = ss / dof

    errors = [e for e in measurement_errors if e is not None]
    v_measurement = (
        float(np.mean([e ** 2 for e in errors])) if errors else 0.0
    )
    v_cap = max(0.0, v_within - v_measurement)
    v_sequence = max(0.0, v_total - v_within)
    return {
        "v_total": v_total,
        "v_within": v_within,
        "v_measurement": v_measurement,
        "v_cap": v_cap,
        "v_sequence": v_sequence,
        "sd_cap": v_cap ** 0.5,
        "sd_sequence": v_sequence ** 0.5,
        "noise_sd": (v_sequence + v_measurement) ** 0.5,
        "dof_within": float(dof),
        "n_groups_repeated": float(len(repeated)),
    }


@dataclass
class PowerPoint:
    """Detection rate at one injected effect size."""

    effect: float
    induced_spread: Optional[float]
    detections: int
    n_seeds: int
    rho_mean: float
    mae_delta_mean: float

    @property
    def detection_rate(self) -> float:
        return self.detections / self.n_seeds if self.n_seeds else 0.0


@dataclass
class PowerReport:
    """A power curve, with the observed effect size marked on it."""

    points: List[PowerPoint]
    observed_spread: Optional[float]
    n_groups: int
    n_rows: int
    noise_sd: float
    detection_threshold: float = 0.8
    scenario: str = ""
    true_effect: Optional[float] = None

    def detectable_at(self, spread: float) -> Optional[bool]:
        """Would an effect producing this within-sequence spread be found?

        Interpolation is deliberately crude -- nearest point at or above the
        spread -- because a power curve estimated from 12 seeds does not
        support anything finer.
        """
        candidates = [
            p for p in self.points
            if p.induced_spread is not None and p.induced_spread >= spread
        ]
        if not candidates:
            return None
        nearest = min(candidates, key=lambda p: p.induced_spread or 0.0)
        return nearest.detection_rate >= self.detection_threshold

    def minimum_detectable_spread(self) -> Optional[float]:
        """Smallest induced spread the protocol reliably finds."""
        found = [
            p.induced_spread for p in self.points
            if p.induced_spread is not None
            and p.detection_rate >= self.detection_threshold
        ]
        return min(found) if found else None

    def format(self) -> str:  # noqa: A003
        lines: List[str] = []
        add = lines.append
        add("=" * 78)
        label = f"  [{self.scenario} noise]" if self.scenario else ""
        add(f"POWER CHECK: could this corpus detect a cap effect?{label}")
        add("=" * 78)
        add(f"rows {self.n_rows}, grouping units {self.n_groups}, "
            f"injected noise sd {self.noise_sd:.3f} log10")
        add(f"detection = beats the baseline on MAE in >= "
            f"{self.detection_threshold:.0%} of seeds")
        add("")
        add(f"{'injected effect':>15}  {'induced spread':>15}  "
            f"{'detected':>10}  {'rho':>8}  {'d_MAE':>8}")
        add("-" * 78)
        for p in self.points:
            spread = "n/a" if p.induced_spread is None else f"{p.induced_spread:.2f}"
            here = (
                "  <- actual cap effect"
                if self.true_effect is not None
                and abs(p.effect - self.true_effect) < 1e-6
                else ""
            )
            add(
                f"{p.effect:>15.3f}  {spread:>15}  "
                f"{p.detections:>4}/{p.n_seeds:<5}  "
                f"{p.rho_mean:>+8.3f}  {p.mae_delta_mean:>+8.3f}{here}"
            )
        add("")
        if self.true_effect is not None:
            at = [p for p in self.points
                  if abs(p.effect - self.true_effect) < 1e-6]
            if at:
                p = at[0]
                add(f"At the ACTUAL cap effect size (sd {self.true_effect:.3f}): "
                    f"detected {p.detections}/{p.n_seeds} seeds "
                    f"({p.detection_rate:.0%}).")
                add("")
        zero = [p for p in self.points if p.effect == 0.0]
        if zero and zero[0].induced_spread is not None:
            add(f"Note: the spread column has a noise floor -- at effect 0 the "
                f"noise alone")
            add(f"induces a spread of {zero[0].induced_spread:.2f} log10. So it "
                f"cannot be compared")
            add("against the observed 0.43 as if it were a threshold; that "
                "comparison")
            add("was the first version of this module's mistake. Read the "
                "effect-size")
            add("line above, which is on the same scale as the decomposition.")
            add(f"False-positive rate at effect 0: "
                f"{zero[0].detections}/{zero[0].n_seeds} "
                f"({zero[0].detection_rate:.0%}).")
        add("=" * 78)
        return "\n".join(lines)


def run_power_check(
    X_base: np.ndarray,
    X_full: np.ndarray,
    cap_signal: np.ndarray,
    base_component: np.ndarray,
    groups: Sequence[int],
    spread_fn,
    effects: Sequence[float] = (0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5),
    n_seeds: int = 12,
    n_folds: int = 5,
    noise_sd: float = 0.4,
    observed_spread: Optional[float] = None,
    alphas: Sequence[float] = (0.1, 1.0, 10.0, 100.0, 1000.0),
) -> PowerReport:
    """Sweep injected effect size and measure how often it is found.

    `spread_fn` maps a synthetic label vector to the median within-sequence
    spread it induces, so the sweep can be read in the corpus's own units
    rather than in arbitrary coefficient magnitudes.
    """
    from simpson2025_moduli import out_of_fold_ridge_nested

    if len(X_base) != len(X_full) or len(X_base) != len(cap_signal):
        raise PowerCheckError("feature matrices and signal must align")
    if len(groups) != len(X_base):
        raise PowerCheckError("groups must align with rows")

    points: List[PowerPoint] = []
    for effect in effects:
        detections = 0
        rhos: List[float] = []
        deltas: List[float] = []
        spreads: List[float] = []
        for seed in range(n_seeds):
            rng = np.random.default_rng(1000 + seed)
            noise = rng.normal(0.0, noise_sd, size=len(X_base))
            y = base_component + effect * cap_signal + noise
            y_list = [float(v) for v in y]
            spreads.append(spread_fn(y_list))

            folds = grouped_kfold(groups, n_folds=n_folds, seed=seed)
            base_pred, _ = out_of_fold_ridge_nested(
                X_base, y, folds, groups, alphas=alphas, seed=seed
            )
            full_pred, _ = out_of_fold_ridge_nested(
                X_full, y, folds, groups, alphas=alphas, seed=seed
            )
            base_err = mae(y_list, [float(v) for v in base_pred])
            full_err = mae(y_list, [float(v) for v in full_pred])
            if _beats(full_err, base_err):
                detections += 1
            deltas.append(full_err - base_err)
            rho = spearman(y_list, [float(v) for v in full_pred])
            rhos.append(0.0 if rho is None else rho)
        finite = [s for s in spreads if s is not None]
        points.append(PowerPoint(
            effect=effect,
            induced_spread=(sum(finite) / len(finite)) if finite else None,
            detections=detections,
            n_seeds=n_seeds,
            rho_mean=sum(rhos) / len(rhos),
            mae_delta_mean=sum(deltas) / len(deltas),
        ))

    return PowerReport(
        points=points,
        observed_spread=observed_spread,
        n_groups=len(set(groups)),
        n_rows=len(X_base),
        noise_sd=noise_sd,
    )


# --------------------------------------------------------------------------
# Applied to the Simpson corpus
# --------------------------------------------------------------------------

#: Candidate cap feature blocks, as build_features keyword sets.
FEATURE_BLOCKS: Dict[str, Dict[str, bool]] = {
    "cap": dict(use_cap_descriptors=True),
    "stacking": dict(use_stacking=True),
}


def simpson_power_check(
    n_seeds: int = 12,
    block: str = "cap",
) -> Dict[str, "PowerReport"]:
    """Build the Simpson inputs and run the noise scenarios for one block.

    `block` selects which candidate cap representation is under test, so the
    same check serves every feature set rather than being rewritten per
    experiment. Each must be re-checked rather than assumed: a block with more
    columns spends more degrees of freedom and need not inherit another
    block's power.

    Returns the "measurement" (ceiling), "residual" (floor) and "decomposed"
    (the one to read) reports.
    """
    if block not in FEATURE_BLOCKS:
        raise PowerCheckError(
            f"unknown feature block {block!r}; have {sorted(FEATURE_BLOCKS)}"
        )
    from simpson2025_moduli import (
        CAP_DESCRIPTORS,
        build_features,
        load_moduli,
        out_of_fold_ridge_nested,
        within_sequence_spread_report,
    )

    records = load_moduli()
    groups_list = sorted({r.compound for r in records}, key=int)
    index = {c: i for i, c in enumerate(groups_list)}
    groups = [index[r.compound] for r in records]

    X_base, _ = build_features(
        records, use_sequence=False, use_concentration=True, use_cap=False
    )
    X_full, _ = build_features(
        records, use_sequence=False, use_concentration=True, use_cap=False,
        **FEATURE_BLOCKS[block],
    )

    # The injected signal is a linear combination of the real cap
    # descriptors, standardised so `effect` is in label units. Weights are
    # fixed, not random per seed: the question is whether an effect of a
    # given SIZE is findable, and re-drawing the direction every seed would
    # fold direction-luck into the answer.
    cap_block = X_full[:, X_base.shape[1]:]
    standardised = cap_block - cap_block.mean(axis=0)
    scale = standardised.std(axis=0)
    scale[scale == 0] = 1.0
    standardised = standardised / scale
    # Fixed weights, not redrawn per seed: the question is whether an effect
    # of a given SIZE is findable, and redrawing the direction every seed would
    # fold direction-luck into the answer. Derived from the column index so the
    # pattern is reproducible at any block width.
    weights = np.asarray([
        (1.0 if i % 2 == 0 else -1.0) * (1.0 - 0.5 * ((i // 2) % 2))
        for i in range(cap_block.shape[1])
    ])
    cap_signal = standardised @ weights
    if cap_signal.std() > 0:
        cap_signal = cap_signal / cap_signal.std()

    # Base component and noise taken from the real concentration-only fit, so
    # the synthetic problem is no easier than the real one.
    y_real = np.asarray([r.log10_g_prime for r in records], dtype=float)
    folds0 = grouped_kfold(groups, n_folds=5, seed=0)
    base_pred, _ = out_of_fold_ridge_nested(X_base, y_real, folds0, groups)
    residual_sd = float(np.std(y_real - base_pred))
    conc = X_base[:, 0]
    slope = float(np.polyfit(conc, y_real, 1)[0])
    base_component = float(np.mean(y_real)) + slope * (conc - conc.mean())

    def spread_of(y_list: Sequence[float]) -> Optional[float]:
        """Median within-sequence spread induced by a synthetic label vector."""
        import dataclasses
        synthetic = [
            dataclasses.replace(rec, log10_g_prime=float(val))
            for rec, val in zip(records, y_list)
        ]
        return within_sequence_spread_report(synthetic).median_spread

    observed = within_sequence_spread_report(records).median_spread

    errors = [
        r.log10_g_prime_err for r in records if r.log10_g_prime_err is not None
    ]
    measurement_sd = (sum(errors) / len(errors)) if errors else 0.05

    parts = variance_decomposition(
        y=[r.log10_g_prime for r in records],
        concentration=list(conc),
        group_keys=[(r.sequence, r.concentration_mg_ml) for r in records],
        measurement_errors=[r.log10_g_prime_err for r in records],
    )
    print(f"-- variance decomposition  [block: {block}, "
          f"{cap_block.shape[1]} features]")
    print(f"   V(unexplained by conc) {parts['v_total']:.4f}  "
          f"sd {parts['v_total'] ** 0.5:.3f}")
    print(f"   V(within seq & conc)   {parts['v_within']:.4f}  "
          f"sd {parts['v_within'] ** 0.5:.3f}  "
          f"[{parts['dof_within']:.0f} dof, "
          f"{parts['n_groups_repeated']:.0f} groups]")
    print(f"   V(measurement)         {parts['v_measurement']:.4f}  "
          f"sd {parts['v_measurement'] ** 0.5:.3f}")
    print(f"   => cap effect sd {parts['sd_cap']:.3f}, "
          f"sequence sd {parts['sd_sequence']:.3f}, "
          f"noise sd {parts['noise_sd']:.3f}")
    print()

    reports: Dict[str, PowerReport] = {}
    scenarios = (
        ("measurement", measurement_sd),
        ("residual", residual_sd),
        ("decomposed", parts["noise_sd"]),
    )
    for scenario, sd in scenarios:
        report = run_power_check(
            X_base=X_base,
            X_full=X_full,
            cap_signal=cap_signal,
            base_component=base_component,
            groups=groups,
            spread_fn=spread_of,
            n_seeds=n_seeds,
            noise_sd=sd,
            observed_spread=observed,
            effects=tuple(sorted(
                {0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0,
                 round(parts["sd_cap"], 3)}
            )),
        )
        report.scenario = scenario
        report.true_effect = round(parts["sd_cap"], 3)
        reports[scenario] = report
    return reports


# --------------------------------------------------------------------------
# Self-check
# --------------------------------------------------------------------------

def _check_synthetic_sanity() -> None:
    """A huge injected effect must be detected; a zero effect must not be."""
    print("-- synthetic sanity")
    rng = np.random.default_rng(0)
    n, n_groups = 90, 30
    groups = [i % n_groups for i in range(n)]
    base_feature = rng.normal(size=(n, 1))
    extra = rng.normal(size=(n, 3))
    X_base = base_feature
    X_full = np.hstack([base_feature, extra])
    signal = extra @ np.array([1.0, -1.0, 0.5])
    signal = signal / signal.std()
    base_component = 4.0 + 0.5 * base_feature[:, 0]

    report = run_power_check(
        X_base=X_base, X_full=X_full, cap_signal=signal,
        base_component=base_component, groups=groups,
        spread_fn=lambda y: None,
        effects=(0.0, 3.0), n_seeds=6, noise_sd=0.3,
    )
    zero, large = report.points[0], report.points[1]
    assert large.detection_rate >= 0.8, large
    assert zero.detection_rate <= 0.5, zero
    print(f"   effect 0.0 detected {zero.detections}/6 (should be low)")
    print(f"   effect 3.0 detected {large.detections}/6 (should be high)")
    print("   the check can tell signal from nothing")


def _check_errors() -> None:
    print("-- error types")
    try:
        run_power_check(
            X_base=np.zeros((3, 1)), X_full=np.zeros((4, 2)),
            cap_signal=np.zeros(3), base_component=np.zeros(3),
            groups=[0, 1, 2], spread_fn=lambda y: None,
        )
    except PowerCheckError as exc:
        print(f"   PowerCheckError: {exc}")
    else:
        raise AssertionError("expected PowerCheckError")


def main() -> None:
    print("=" * 78)
    print("POWER CHECK -- SELF CHECK")
    print("=" * 78)
    _check_synthetic_sanity()
    _check_errors()
    print("\nSynthetic checks passed.")
    print()
    try:
        all_reports = {
            name: simpson_power_check(block=name) for name in FEATURE_BLOCKS
        }
    except FileNotFoundError as exc:
        print(exc)
        print("\n(Skipping the real-data section.)")
        return
    for name, reports in all_reports.items():
        _report_block(name, reports)


def _report_block(block: str, reports: Dict[str, PowerReport]) -> None:
    verdicts: Dict[str, Optional[bool]] = {}
    for scenario, report in reports.items():
        print(report.format())
        print()
        at = (
            [p for p in report.points
             if report.true_effect is not None
             and abs(p.effect - report.true_effect) < 1e-6]
        )
        verdicts[scenario] = (
            at[0].detection_rate >= report.detection_threshold if at else None
        )
    print("=" * 78)
    print(f"BRACKET  [block: {block}]")
    print("=" * 78)
    decomposed = reports.get("decomposed")
    if decomposed is not None and decomposed.true_effect is not None:
        at = [p for p in decomposed.points
              if abs(p.effect - decomposed.true_effect) < 1e-6]
        if at:
            rate = at[0].detection_rate
            print(f"Decomposed scenario (the one to read): an effect of the")
            print(f"actual size, sd {decomposed.true_effect:.3f}, against noise "
                  f"sd {decomposed.noise_sd:.3f},")
            print(f"is detected in {rate:.0%} of seeds.")
            print()
            if rate >= decomposed.detection_threshold:
                print("=> The corpus CAN resolve a cap effect of the size that is")
                print("   actually there. Finding 16 is a REAL negative: these")
                print("   features miss an effect large enough to have been found,")
                print("   so more of this same data will not rescue them.")
            else:
                print("=> The corpus CANNOT reliably resolve an effect of the size")
                print("   that is actually there. Finding 16 is UNINFORMATIVE about")
                print("   cap chemistry; sample size is the binding constraint.")
            print()
            print("The two bounds, for context:")
    ceiling = verdicts.get("measurement")
    pessimistic = verdicts.get("residual")
    state = {True: "detects it", False: "does not", None: "n/a"}
    print(f"  measurement (optimistic ceiling): {state[ceiling]}")
    print(f"  residual    (pessimistic floor, double-counts the effect as "
          f"noise): {state[pessimistic]}")
    print("=" * 78)


if __name__ == "__main__":
    main()
