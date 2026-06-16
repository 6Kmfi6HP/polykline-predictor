from __future__ import annotations

from typing import Any, Mapping

SHORT_WINDOWS = ('5s', '15s')
LOW_COVERAGE_THRESHOLD = 0.5
APPLY_COVERAGE_THRESHOLD = 0.8
MATERIAL_CAUSE_THRESHOLD = 0.5


def summarize_snapshot_cutoff_diagnostics(result: Mapping[str, Any]) -> dict[str, Any]:
    status = str(result.get('status') or '')
    bar_count = _int(result.get('bar_count'))
    snapshot_count = _int(result.get('snapshot_count'))
    coverage = result.get('window_coverage') if isinstance(result.get('window_coverage'), Mapping) else {}
    short_labels = tuple(label for label in SHORT_WINDOWS if label in coverage)

    if status == 'no_bars' or bar_count == 0:
        return _summary(
            reason='No bars were available for cutoff diagnostics.',
            recommendation='Collect or verify crypto_klines before any CLOB aggregate apply smoke.',
            decision='no_bars',
            apply=False,
        )
    if status == 'no_snapshots' or snapshot_count == 0:
        return _summary(
            reason='No CLOB snapshots were available for cutoff diagnostics.',
            recommendation='Collect CLOB snapshots before any aggregate apply smoke.',
            decision='no_snapshots',
            apply=False,
        )

    low_short = _low_short_windows(coverage, short_labels)
    before_outside = _material_window_count(coverage, short_labels, 'before_outside_only_bar_count', bar_count)
    after_only = _any_window_count(coverage, short_labels, 'after_only_bar_count')
    closed_slot = _any_window_count(coverage, short_labels, 'closed_slot_bar_count')

    if str(status) == 'no_visible_before_snapshots':
        reason = 'No feature-visible snapshots were found at or before cutoff.'
        if after_only:
            reason += ' Cutoff-after snapshots exist but are diagnostic-only.'
        return _summary(
            reason=reason,
            recommendation=(
                'Do not run apply; inspect CLOB snapshot cadence/cutoff timing. '
                'source_ts_ms > cutoff remains diagnostic-only.'
            ),
            decision='no_feature_visible_before_snapshots',
            apply=False,
        )

    if low_short:
        reason_parts = ['5s/15s visible coverage is below the decision threshold.']
        if before_outside:
            reason_parts.append('Feature-visible snapshots are mostly outside 5s/15s windows.')
        if after_only:
            reason_parts.append('Cutoff-after snapshots exist and are diagnostic-only.')
        if closed_slot:
            reason_parts.append('Closed slots reduce feature-visible coverage.')
        return _summary(
            reason=' '.join(reason_parts),
            recommendation=(
                'Do not run apply; continue read-only diagnostics and inspect CLOB snapshot '
                'cadence/cutoff timing before any materialization.'
            ),
            decision='insufficient_short_window_coverage',
            apply=False,
        )

    if _short_coverage_sufficient(coverage, short_labels):
        return _summary(
            reason='5s/15s visible coverage meets the manual apply-smoke threshold.',
            recommendation=(
                'A CLOB aggregate apply smoke is an explicit manual next step only; keep automated '
                'apply disabled and do not change trainer defaults.'
            ),
            decision='manual_apply_smoke_candidate',
            apply=True,
        )

    return _summary(
        reason='CLOB snapshot cutoff diagnostics are inconclusive for short-window materialization.',
        recommendation='Do not run apply; gather more read-only diagnostics first.',
        decision='inconclusive',
        apply=False,
    )


def _summary(reason: str, recommendation: str, decision: str, apply: bool) -> dict[str, Any]:
    return {
        'reason_summary': reason,
        'recommendation': recommendation,
        'short_window_decision': decision,
        'apply_smoke_recommended': apply,
    }


def _low_short_windows(coverage: Mapping[str, Any], labels: tuple[str, ...]) -> bool:
    return any(_coverage(coverage, label) < LOW_COVERAGE_THRESHOLD for label in labels)


def _short_coverage_sufficient(coverage: Mapping[str, Any], labels: tuple[str, ...]) -> bool:
    return bool(labels) and all(_coverage(coverage, label) >= APPLY_COVERAGE_THRESHOLD for label in labels)


def _material_window_count(coverage: Mapping[str, Any], labels: tuple[str, ...], key: str, total: int) -> bool:
    return any(_count(coverage, label, key) / max(1, total) >= MATERIAL_CAUSE_THRESHOLD for label in labels)


def _any_window_count(coverage: Mapping[str, Any], labels: tuple[str, ...], key: str) -> bool:
    return any(_count(coverage, label, key) > 0 for label in labels)


def _coverage(coverage: Mapping[str, Any], label: str) -> float:
    row = coverage.get(label)
    return float(row.get('visible_coverage') or 0.0) if isinstance(row, Mapping) else 0.0


def _count(coverage: Mapping[str, Any], label: str, key: str) -> int:
    row = coverage.get(label)
    return _int(row.get(key)) if isinstance(row, Mapping) else 0


def _int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0
