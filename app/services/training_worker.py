from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Callable

from app.config import INTERVAL_MS, get_settings
from app.features.build_feature_bar import build_and_store
from app.models.registry import latest_model, promote_active_model, sync_model_registry_from_artifacts
from app.models.selection import GateConfig, gate_model_candidate
from app.services.status import record_quality_event, record_worker_heartbeat
from app.storage.db import connect, fetch_one
from app.storage.migrations import init_db
from app.training.feature_set_candidates import select_gate_candidate_feature_set
from app.training.feature_set_recommendations import recommend_feature_sets
from app.training.train import train_direction_model, train_return_model
from app.training.walk_forward import walk_forward_feature_set_ablation, walk_forward_validate

WORKER_NAME = 'trainer'
LOCK_NAME = 'training-worker'
LOCK_TTL_SECONDS = 6 * 60 * 60


def run_once(force: bool = False) -> dict[str, Any]:
    init_db()
    sync_model_registry_from_artifacts()
    settings = get_settings()
    owner = f'{os.uname().nodename}:{os.getpid()}:{int(time.time())}'
    if not acquire_lock(LOCK_NAME, owner):
        details = {'skipped': 'lock_held'}
        record_worker_heartbeat(WORKER_NAME, status='locked', details=details)
        return details
    started = int(time.time())
    summary: dict[str, Any] = {'assets': {}, 'errors': [], 'models_trained': 0, 'started_at': started, 'force': force}
    record_worker_heartbeat(WORKER_NAME, status='training', details={'phase': 'scan_start', 'started_at': started, 'force': force})
    try:
        for asset in settings.train_assets:
            summary['assets'].setdefault(asset, {})
            for interval in settings.train_intervals:
                _heartbeat_training(asset, interval, 'scan_asset_interval', summary)
                item = _train_asset_interval(asset, interval, force=force, parent_summary=summary)
                summary['assets'][asset][interval] = item
                summary['models_trained'] += int(item.get('models_trained') or 0)
                summary['errors'].extend(item.get('errors') or [])
        status = 'partial' if summary['errors'] else 'ok'
        record_worker_heartbeat(WORKER_NAME, status=status, details=summary, error='; '.join(summary['errors'][:3]) if summary['errors'] else None)
        return summary
    finally:
        release_lock(LOCK_NAME, owner)


def _train_asset_interval(asset: str, interval: str, force: bool = False, parent_summary: dict[str, Any] | None = None) -> dict[str, Any]:
    settings = get_settings()
    asset = asset.upper()
    started = int(time.time())
    rows = _joined_row_count(asset, interval)
    result: dict[str, Any] = {'rows': rows, 'models_trained': 0, 'skipped': [], 'errors': []}
    _heartbeat_training(asset, interval, 'row_check', parent_summary, rows=rows)
    if rows < settings.min_train_rows:
        result['skipped'].append(f'not_enough_rows:{rows}<{settings.min_train_rows}')
        _insert_training_run(asset, interval, settings.train_feature_set, 'skipped', started, int(time.time()), rows, 0, '; '.join(result['skipped']))
        return result

    try:
        result['features_labels'] = build_and_store(asset, interval)
    except Exception as exc:
        msg = f'feature_builder: {type(exc).__name__}: {exc}'
        result['errors'].append(msg)
        record_quality_event('training_worker', msg, asset=asset, interval=interval)

    trainers: dict[str, Callable[[str, str, int, str], dict[str, Any]]] = {
        'direction': train_direction_model,
        'return': train_return_model,
    }
    total_targets = len([k for k in settings.train_kinds if k in trainers]) * len(settings.train_horizons)
    target_index = 0
    for kind in settings.train_kinds:
        if kind not in trainers:
            continue
        for horizon in settings.train_horizons:
            target_index += 1
            target = f'future_{kind}_{horizon}'
            _heartbeat_training(asset, interval, 'target_check', parent_summary, rows=rows, target=target, target_index=target_index, target_total=total_targets)
            if not force and not _should_train_target(asset, interval, target):
                result['skipped'].append(target)
                continue
            try:
                if settings.walk_forward_enabled:
                    feature_set_candidate = _resolve_training_feature_set(asset, interval, target, settings.train_feature_set)
                else:
                    feature_set_candidate = _default_training_feature_set_candidate(asset, interval, target, settings.train_feature_set, 'walk-forward gate disabled')
                feature_set = str(feature_set_candidate['feature_set'])
                result.setdefault('feature_set_candidates', []).append(feature_set_candidate)
                _heartbeat_training(
                    asset,
                    interval,
                    'training_target',
                    parent_summary,
                    rows=rows,
                    target=target,
                    target_index=target_index,
                    target_total=total_targets,
                    feature_set=feature_set,
                    feature_set_candidate_status=feature_set_candidate.get('status'),
                )
                out = trainers[kind](asset, interval, int(horizon), feature_set)
                out['feature_set'] = feature_set
                result.setdefault('trained_targets', []).append(out)
                result['models_trained'] += 1
                evaluation = _maybe_evaluate_and_promote(
                    asset,
                    interval,
                    target,
                    out.get('model_version'),
                    feature_set,
                    parent_summary=parent_summary,
                    rows=rows,
                    target_index=target_index,
                    target_total=total_targets,
                )
                if evaluation:
                    result.setdefault('evaluations', []).append(evaluation)
                    if evaluation.get('status') == 'error':
                        result['errors'].append(str(evaluation.get('error') or f'{target}: walk_forward_error'))
                _heartbeat_training(asset, interval, 'target_done', parent_summary, rows=rows, target=target, target_index=target_index, target_total=total_targets, models_trained=result['models_trained'], feature_set=feature_set)
            except Exception as exc:
                msg = f'{target}: {type(exc).__name__}: {exc}'
                result['errors'].append(msg)
                record_quality_event('training_worker', msg, asset=asset, interval=interval)

    try:
        result['ablation'] = _maybe_run_feature_set_ablation(asset, interval, rows=rows, parent_summary=parent_summary)
    except Exception as exc:
        msg = f'ablation: {type(exc).__name__}: {exc}'
        record_quality_event('training_worker', msg, asset=asset, interval=interval)
        _heartbeat_training(asset, interval, 'ablation_error', parent_summary, rows=rows, error=msg)
        result['ablation'] = {'enabled': bool(getattr(settings, 'ablation_enabled', False)), 'status': 'error', 'error': msg}

    status = 'ok' if result['models_trained'] and not result['errors'] else ('partial' if result['models_trained'] else ('error' if result['errors'] else 'skipped'))
    _insert_training_run(asset, interval, _training_run_feature_set(result, settings.train_feature_set), status, started, int(time.time()), rows, int(result['models_trained']), '; '.join(result['errors'] or result['skipped']))
    _heartbeat_training(asset, interval, f'asset_interval_{status}', parent_summary, rows=rows, models_trained=result['models_trained'])
    return result


def _resolve_training_feature_set(asset: str, interval: str, target: str, default_feature_set: str) -> dict[str, Any]:
    fallback = _default_training_feature_set_candidate(asset, interval, target, default_feature_set, 'using configured default feature_set')
    try:
        recommendations = recommend_feature_sets(
            asset=asset,
            interval=interval,
            target=target,
            baseline_feature_set='kline_ta',
            limit=100,
        )
    except Exception as exc:
        msg = f'{target}: feature_set_recommendation: {type(exc).__name__}: {exc}'
        record_quality_event('training_worker', msg, asset=asset, interval=interval)
        return {**fallback, 'status': 'fallback_error', 'reason': msg}

    if not recommendations:
        return {**fallback, 'reason': 'no feature_set recommendation available'}
    recommendation = recommendations[0]
    settings = get_settings()
    gate_decision = _gate_decision_for_recommendation(asset, interval, target, recommendation, settings)
    selection = select_gate_candidate_feature_set(
        recommendation,
        gate_decision=gate_decision,
        require_gate_pass=True,
    )
    selected = selection.get('selected_feature_set')
    if selection.get('status') == 'selected' and selected:
        return {
            **fallback,
            'feature_set': str(selected),
            'selected_feature_set': str(selected),
            'status': 'selected',
            'reason': selection.get('reason'),
            'selection': selection,
        }
    return {
        **fallback,
        'status': 'fallback_rejected',
        'reason': selection.get('reason') or 'feature_set candidate rejected',
        'selection': selection,
    }


def _training_run_feature_set(result: dict[str, Any], default_feature_set: str) -> str:
    feature_sets = {
        str(row.get('feature_set'))
        for row in (result.get('trained_targets') or [])
        if isinstance(row, dict) and row.get('feature_set')
    }
    if not feature_sets:
        return default_feature_set
    if len(feature_sets) == 1:
        return next(iter(feature_sets))
    return 'mixed'


def _gate_decision_for_recommendation(
    asset: str,
    interval: str,
    target: str,
    recommendation: dict[str, Any],
    settings: Any,
) -> dict[str, Any] | None:
    run_id = recommendation.get('source_run_id')
    if run_id is None:
        return None
    row = fetch_one(
        '''SELECT summary_metrics_json, baseline_metrics_json FROM walk_forward_runs
           WHERE id=? AND asset=? AND interval=? AND target=? AND status=?''',
        (int(run_id), asset.upper(), interval, target, 'ok'),
    )
    if not row:
        return None
    summary = _json_mapping(row.get('summary_metrics_json'))
    baselines = _json_mapping(row.get('baseline_metrics_json'))
    return gate_model_candidate(target, summary, baselines, GateConfig.from_settings(settings))


def _json_mapping(raw: Any) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        value = json.loads(str(raw))
    except Exception:
        return {}
    return value if isinstance(value, dict) else {}


def _default_training_feature_set_candidate(asset: str, interval: str, target: str, default_feature_set: str, reason: str) -> dict[str, Any]:
    return {
        'asset': asset.upper(),
        'interval': interval,
        'target': target,
        'feature_set': default_feature_set,
        'default_feature_set': default_feature_set,
        'selected_feature_set': None,
        'status': 'fallback',
        'reason': reason,
        'selection': None,
    }


def _maybe_run_feature_set_ablation(
    asset: str,
    interval: str,
    *,
    rows: int | None = None,
    parent_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    settings = get_settings()
    enabled = bool(getattr(settings, 'ablation_enabled', False))
    if not enabled:
        _heartbeat_training(asset, interval, 'ablation_skipped', parent_summary, rows=rows, reason='disabled')
        return {'enabled': False, 'status': 'skipped', 'reason': 'disabled'}

    targets = _ablation_targets(settings)
    feature_sets = list(getattr(settings, 'ablation_feature_sets', []) or [])
    baseline_feature_set = str(getattr(settings, 'ablation_baseline_feature_set', 'kline_ta') or 'kline_ta')
    result: dict[str, Any] = {
        'enabled': True,
        'status': 'skipped',
        'feature_sets': feature_sets,
        'baseline_feature_set': baseline_feature_set,
        'targets': targets,
        'runs': [],
        'skipped': [],
        'errors': [],
    }
    if not targets:
        result['reason'] = 'no_targets'
        _heartbeat_training(asset, interval, 'ablation_skipped', parent_summary, rows=rows, reason='no_targets')
        return result
    if not feature_sets:
        result['reason'] = 'no_feature_sets'
        _heartbeat_training(asset, interval, 'ablation_skipped', parent_summary, rows=rows, reason='no_feature_sets')
        return result

    now = int(time.time())
    interval_seconds = max(0, int(getattr(settings, 'ablation_interval_seconds', 86400)))
    for target in targets:
        due = _ablation_due(asset, interval, target, interval_seconds, now)
        if not due['due']:
            skipped = {'target': target, 'reason': 'interval_not_elapsed', **due}
            result['skipped'].append(skipped)
            _heartbeat_training(asset, interval, 'ablation_skipped', parent_summary, rows=rows, **skipped)
            continue
        _heartbeat_training(
            asset,
            interval,
            'ablation',
            parent_summary,
            rows=rows,
            target=target,
            feature_sets=feature_sets,
            baseline_feature_set=baseline_feature_set,
        )
        try:
            run = walk_forward_feature_set_ablation(
                asset,
                interval,
                target,
                feature_sets=feature_sets,
                baseline_feature_set=baseline_feature_set,
                train_size=settings.walk_forward_train_size,
                test_size=settings.walk_forward_test_size,
                step_size=settings.walk_forward_step_size,
                gap_bars=settings.walk_forward_gap_bars,
                max_train_size=settings.walk_forward_max_train_size,
                expanding=settings.walk_forward_expanding,
                persist=True,
            )
        except Exception as exc:
            msg = f'{target}: ablation: {type(exc).__name__}: {exc}'
            run_id = _insert_ablation_error_run(asset, interval, target, settings, msg, now)
            result['errors'].append({'target': target, 'error': msg, 'run_id': run_id})
            record_quality_event('training_worker', msg, asset=asset, interval=interval)
            _heartbeat_training(asset, interval, 'ablation_error', parent_summary, rows=rows, target=target, error=msg, run_id=run_id)
            continue
        status = _ablation_result_status(run)
        run_ids = [row.get('run_id') for row in run.get('runs', []) if isinstance(row, dict) and row.get('run_id')]
        item = {
            'target': target,
            'status': status,
            'run_ids': run_ids,
            'comparison_status': (run.get('comparison') or {}).get('status'),
            'best_by_metric': run.get('best_by_metric') or {},
        }
        result['runs'].append(item)
        _heartbeat_training(asset, interval, 'ablation_done', parent_summary, rows=rows, target=target, status=status, run_ids=run_ids)

    if result['errors']:
        result['status'] = 'partial' if result['runs'] else 'error'
    elif result['runs']:
        result['status'] = 'ok' if all(row.get('status') == 'ok' for row in result['runs']) else 'partial'
    elif result['skipped']:
        result['status'] = 'skipped'
        result['reason'] = 'interval_not_elapsed'
    return result


def _ablation_targets(settings: Any) -> list[str]:
    configured = list(getattr(settings, 'ablation_targets', []) or [])
    if configured:
        return list(dict.fromkeys(configured))
    targets = []
    for kind in getattr(settings, 'train_kinds', []):
        if kind not in ('direction', 'return'):
            continue
        for horizon in getattr(settings, 'train_horizons', []):
            targets.append(f'future_{kind}_{int(horizon)}')
    return list(dict.fromkeys(targets))


def _ablation_due(asset: str, interval: str, target: str, interval_seconds: int, now: int) -> dict[str, Any]:
    last_started_at = _latest_ablation_started_at(asset, interval, target)
    if last_started_at is None or interval_seconds <= 0:
        return {'due': True, 'last_started_at': last_started_at, 'next_due_at': None}
    next_due_at = int(last_started_at) + int(interval_seconds)
    return {'due': now >= next_due_at, 'last_started_at': int(last_started_at), 'next_due_at': next_due_at}


def _latest_ablation_started_at(asset: str, interval: str, target: str) -> int | None:
    row = fetch_one(
        '''SELECT MAX(started_at) AS started_at FROM walk_forward_runs
           WHERE asset=? AND interval=? AND target=? AND model_version LIKE ?''',
        (asset.upper(), interval, target, 'ablation:%'),
    )
    if not row or row.get('started_at') is None:
        return None
    return int(row['started_at'])


def _insert_ablation_error_run(asset: str, interval: str, target: str, settings: Any, error: str, started_at: int) -> int | None:
    feature_set = str(getattr(settings, 'ablation_baseline_feature_set', 'kline_ta') or 'kline_ta')
    try:
        with connect() as conn:
            cur = conn.execute('''INSERT INTO walk_forward_runs
                (asset, interval, target, feature_set, model_version, train_size, test_size, step_size,
                 gap_bars, fold_count, summary_metrics_json, fold_metrics_json, baseline_metrics_json,
                 status, error, started_at, finished_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)''',
                (
                    asset.upper(),
                    interval,
                    target,
                    feature_set,
                    'ablation:error',
                    int(getattr(settings, 'walk_forward_train_size', 0) or 0),
                    int(getattr(settings, 'walk_forward_test_size', 0) or 0),
                    int(getattr(settings, 'walk_forward_step_size', 0) or 0),
                    int(getattr(settings, 'walk_forward_gap_bars', 0) or 0),
                    0,
                    None,
                    None,
                    None,
                    'error',
                    error,
                    int(started_at),
                    int(time.time()),
                ))
            conn.commit()
            return int(cur.lastrowid)
    except Exception as exc:
        record_quality_event('training_worker', f'{target}: ablation_error_persist: {type(exc).__name__}: {exc}', asset=asset, interval=interval)
        return None


def _ablation_result_status(run: dict[str, Any]) -> str:
    rows = [row for row in (run.get('runs') or []) if isinstance(row, dict)]
    if not rows:
        return 'error'
    if all(row.get('status') == 'ok' for row in rows) and (run.get('comparison') or {}).get('status') == 'ok':
        return 'ok'
    if any(row.get('status') == 'ok' for row in rows):
        return 'partial'
    return 'error'


def _heartbeat_training(asset: str, interval: str, phase: str, summary: dict[str, Any] | None = None, **extra: Any) -> None:
    details = {
        'phase': phase,
        'asset': asset.upper(),
        'interval': interval,
        'updated_at': int(time.time()),
    }
    details.update(extra)
    if summary is not None:
        details['started_at'] = summary.get('started_at')
        details['models_trained_so_far'] = summary.get('models_trained', 0)
        details['errors_so_far'] = len(summary.get('errors') or [])
        details['completed_assets'] = {a: list(v.keys()) for a, v in (summary.get('assets') or {}).items() if isinstance(v, dict)}
    record_worker_heartbeat(WORKER_NAME, status='training', details=details)


def _maybe_evaluate_and_promote(
    asset: str,
    interval: str,
    target: str,
    model_version: str | None,
    feature_set: str,
    *,
    parent_summary: dict[str, Any] | None = None,
    rows: int | None = None,
    target_index: int | None = None,
    target_total: int | None = None,
) -> dict[str, Any] | None:
    settings = get_settings()
    if not settings.walk_forward_enabled:
        return None
    if not model_version:
        msg = f'{target}: missing model_version for walk-forward gate'
        record_quality_event('training_worker', msg, asset=asset, interval=interval)
        return {'target': target, 'status': 'error', 'error': msg, 'promoted': False}

    _heartbeat_training(
        asset,
        interval,
        'walk_forward',
        parent_summary,
        rows=rows,
        target=target,
        target_index=target_index,
        target_total=target_total,
        model_version=model_version,
    )
    try:
        run = walk_forward_validate(
            asset,
            interval,
            target,
            feature_set=feature_set,
            train_size=settings.walk_forward_train_size,
            test_size=settings.walk_forward_test_size,
            step_size=settings.walk_forward_step_size,
            gap_bars=settings.walk_forward_gap_bars,
            max_train_size=settings.walk_forward_max_train_size,
            expanding=settings.walk_forward_expanding,
            persist=True,
            model_version=model_version,
        )
    except Exception as exc:
        msg = f'{target}: walk_forward: {type(exc).__name__}: {exc}'
        record_quality_event('training_worker', msg, asset=asset, interval=interval)
        _heartbeat_training(asset, interval, 'walk_forward_error', parent_summary, rows=rows, target=target, target_index=target_index, target_total=target_total, error=msg)
        return {'target': target, 'status': 'error', 'error': msg, 'promoted': False}

    fold_count = int(run.get('fold_count') or 0)
    if fold_count < int(settings.walk_forward_min_folds):
        reason = f'rejected: fold_count {fold_count} < min_folds {settings.walk_forward_min_folds}'
        _heartbeat_training(asset, interval, 'gate_rejected', parent_summary, rows=rows, target=target, target_index=target_index, target_total=target_total, fold_count=fold_count, reason=reason)
        return {
            'target': target,
            'status': 'rejected',
            'promoted': False,
            'run_id': run.get('run_id'),
            'fold_count': fold_count,
            'selection_reason': reason,
        }

    decision = gate_model_candidate(
        target,
        run.get('summary') or {},
        run.get('baseline_metrics') or {},
        GateConfig.from_settings(settings),
    )
    payload: dict[str, Any] = {
        'target': target,
        'status': decision['selection_status'],
        'promoted': False,
        'run_id': run.get('run_id'),
        'fold_count': fold_count,
        'selection_reason': decision['selection_reason'],
        'checks': decision.get('checks') or [],
    }
    if not decision['passed']:
        _heartbeat_training(asset, interval, 'gate_rejected', parent_summary, rows=rows, target=target, target_index=target_index, target_total=target_total, fold_count=fold_count, reason=decision['selection_reason'])
        return payload

    try:
        active = promote_active_model(
            asset,
            interval,
            target,
            model_version,
            feature_set,
            selection_status=decision['selection_status'],
            selection_reason=decision['selection_reason'],
            metrics=run.get('summary') or {},
            baseline_metrics=run.get('baseline_metrics') or {},
        )
    except Exception as exc:
        msg = f'{target}: promote_active_model: {type(exc).__name__}: {exc}'
        record_quality_event('training_worker', msg, asset=asset, interval=interval)
        _heartbeat_training(asset, interval, 'promote_error', parent_summary, rows=rows, target=target, target_index=target_index, target_total=target_total, error=msg)
        return {**payload, 'status': 'error', 'error': msg}

    payload['promoted'] = True
    payload['active_model_version'] = active.get('model_version') if active else model_version
    _heartbeat_training(asset, interval, 'gate_promoted', parent_summary, rows=rows, target=target, target_index=target_index, target_total=target_total, fold_count=fold_count, model_version=model_version)
    return payload


def _joined_row_count(asset: str, interval: str) -> int:
    row = fetch_one('''SELECT COUNT(*) AS c
        FROM feature_bars f JOIN labels l USING(asset, interval, bar_open_time)
        WHERE f.asset=? AND f.interval=?''', (asset.upper(), interval))
    return int(row['c']) if row else 0


def _latest_bar(asset: str, interval: str) -> int | None:
    row = fetch_one('SELECT MAX(bar_open_time) AS ts FROM feature_bars WHERE asset=? AND interval=?', (asset.upper(), interval))
    return int(row['ts']) if row and row.get('ts') is not None else None


def _should_train_target(asset: str, interval: str, target: str) -> bool:
    settings = get_settings()
    row = latest_model(asset, interval, target)
    if not row:
        return True
    latest_bar = _latest_bar(asset, interval)
    trained_until = row.get('trained_until')
    if latest_bar is None or trained_until is None:
        return True
    interval_ms = INTERVAL_MS.get(interval, 300_000)
    min_delta = int(settings.retrain_min_new_rows) * int(interval_ms)
    return int(latest_bar) - int(trained_until) >= min_delta


def _insert_training_run(asset: str, interval: str, feature_set: str, status: str, started: int, finished: int, rows: int, models: int, error: str | None) -> None:
    with connect() as conn:
        conn.execute('''INSERT INTO training_runs
            (asset, interval, feature_set, status, started_at, finished_at, rows_used, models_trained, error)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)''',
            (asset.upper(), interval, feature_set, status, started, finished, rows, models, error))
        conn.commit()


def acquire_lock(name: str, owner: str) -> bool:
    now = int(time.time())
    with connect() as conn:
        row = conn.execute('SELECT locked_at, owner FROM job_locks WHERE name=?', (name,)).fetchone()
        if row and now - int(row['locked_at']) < LOCK_TTL_SECONDS:
            return False
        conn.execute('INSERT INTO job_locks(name, locked_at, owner) VALUES(?, ?, ?) ON CONFLICT(name) DO UPDATE SET locked_at=excluded.locked_at, owner=excluded.owner', (name, now, owner))
        conn.commit()
        return True


def release_lock(name: str, owner: str) -> None:
    with connect() as conn:
        conn.execute('DELETE FROM job_locks WHERE name=? AND owner=?', (name, owner))
        conn.commit()


def clear_lock(name: str) -> int:
    # The Docker deployment runs a single trainer service. If the container is
    # recreated while a model fit is running, SQLite keeps the old lock but the
    # old process is gone. Clear this service-owned lock on startup so training
    # can recover immediately after restart instead of waiting for LOCK_TTL.
    with connect() as conn:
        cur = conn.execute('DELETE FROM job_locks WHERE name=?', (name,))
        conn.commit()
        return int(cur.rowcount or 0)


def loop() -> None:
    init_db()
    settings = get_settings()
    cleared = clear_lock(LOCK_NAME)
    if cleared:
        record_worker_heartbeat(WORKER_NAME, status='recovered', details={'cleared_stale_locks': cleared})
    if not settings.training_enabled:
        record_worker_heartbeat(WORKER_NAME, status='disabled', details={})
        return
    delay = max(0, int(settings.training_start_delay_seconds))
    if delay:
        record_worker_heartbeat(WORKER_NAME, status='starting', details={'start_delay_seconds': delay})
        time.sleep(delay)
    record_worker_heartbeat(WORKER_NAME, status='training', details={'phase': 'loop_ready'})
    while True:
        try:
            summary = run_once(force=False)
            status = 'ok' if not summary.get('errors') else 'partial'
            record_worker_heartbeat(WORKER_NAME, status=status, details={**summary, 'next_sleep_seconds': settings.training_interval_seconds})
        except Exception as exc:
            msg = f'{type(exc).__name__}: {exc}'
            record_quality_event('training_worker', msg)
            record_worker_heartbeat(WORKER_NAME, status='error', details={}, error=msg)
        time.sleep(max(60, int(settings.training_interval_seconds)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--once', action='store_true')
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    if args.once:
        print(run_once(force=args.force))
    else:
        loop()


if __name__ == '__main__':
    main()
