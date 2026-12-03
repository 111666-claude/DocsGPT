/**
 * Projections from the ordered run-live kernel into the three pages' existing
 * view models:
 *
 * - {@link patchLogsPagesWithUpdate} patches the Logs paginated rows in place
 *   (a start inserts a running row, a tool completion updates its steps, an end
 *   finalizes it), honoring the active filters and agent scope.
 * - {@link mergeRunningWithLive} overlays live records on the Activity › Now
 *   snapshot's running list, removing runs an end event closed.
 * - {@link applyInsightsDelta} applies additive stats deltas to the Insights
 *   aggregate model.
 *
 * Everything here is pure and unit-tested; the hooks/components only call
 * these inside state updaters.
 */

import type { RunningItem, RunningKind } from '../activity/types';
import { compareOrder } from './ordering';
import type {
  InsightsDelta,
  LiveRunRecord,
  LiveStep,
  RunUpdate,
} from './contract';
import type {
  ConversationInsights,
  LogData,
  LogEventType,
} from '../settings/types';

const RUN_TO_LOG_EVENT_TYPE: Record<string, LogEventType> = {
  chat: 'chat',
  api: 'chat',
  schedule: 'schedule',
  workflow: 'workflow',
  webhook: 'webhook',
  job: 'system',
  ingest: 'system',
  run: 'chat',
};

const RUN_TO_RUNNING_KIND: Record<string, RunningKind> = {
  chat: 'chat',
  api: 'api',
  job: 'job',
  schedule: 'schedule',
  workflow: 'workflow',
  webhook: 'webhook',
  ingest: 'ingest',
  run: 'chat',
};

const LIVE_ID_PREFIX = 'live-run:';

/** The deterministic row id a live-only run gets. */
export function liveRowId(update: RunUpdate): string {
  return update.run.logId ?? `${LIVE_ID_PREFIX}${update.key}`;
}

function timestampOf(update: RunUpdate): string {
  return (
    update.run.finishedAt ??
    update.run.startedAt ??
    (update.order[0] > 0
      ? new Date(update.order[0]).toISOString()
      : new Date().toISOString())
  );
}

function stepToToolCall(step: LiveStep): Record<string, unknown> {
  return {
    id: step.key,
    name: step.name,
    tool_name: step.name,
    status: step.status === 'completed' ? 'completed' : 'running',
    ...(step.durationMs != null ? { duration_ms: step.durationMs } : {}),
    ...(step.detail ? { output_tail: step.detail } : {}),
  };
}

function actionFor(update: RunUpdate): string {
  switch (update.run.kind) {
    case 'chat':
    case 'api':
      return 'stream_answer';
    case 'schedule':
      return 'schedule_run';
    case 'workflow':
      return 'workflow_run';
    case 'webhook':
      return 'webhook_run';
    case 'job':
      return 'background_job';
    default:
      return update.eventType.replace(/\./g, '_');
  }
}

function workflowProgressOf(update: RunUpdate): LogData['workflow_progress'] {
  const progress = update.run.progress;
  if (!progress) return undefined;
  return {
    done: progress.done,
    total: progress.total,
    current: progress.currentTitle
      ? { node_id: '', title: progress.currentTitle, type: 'step' }
      : null,
  };
}

/** Build a standalone Logs row from one update (used for a new live row). */
export function liveUpdateToLogRow(update: RunUpdate): LogData {
  const finished = update.phase === 'finished';
  return {
    id: liveRowId(update),
    action: actionFor(update),
    level: update.run.status === 'failed' ? 'error' : 'info',
    user: update.ownerUserId ?? '',
    question: update.run.title ?? '',
    timestamp: timestampOf(update),
    event_type: RUN_TO_LOG_EVENT_TYPE[update.run.kind] ?? 'chat',
    ...(update.run.agentId ? { agent_id: update.run.agentId } : {}),
    ...(update.run.messageId ? { message_id: update.run.messageId } : {}),
    ...(update.run.conversationId
      ? { conversation_id: update.run.conversationId }
      : {}),
    ...(update.run.activityId ? { activity_id: update.run.activityId } : {}),
    ...(update.run.startedAt ? { started_at: update.run.startedAt } : {}),
    ...(update.run.finishedAt ? { finished_at: update.run.finishedAt } : {}),
    status: finished ? update.run.status : 'running',
    running: !finished,
    ...(update.step ? { tool_calls: [stepToToolCall(update.step)] } : {}),
    ...(workflowProgressOf(update)
      ? { workflow_progress: workflowProgressOf(update) }
      : {}),
  };
}

/**
 * Merge one update into an existing Logs row, preserving server-owned fields
 * (id, response, labels, feedback, sources) and appending tool steps by id.
 */
export function mergeUpdateIntoLogRow(
  row: LogData,
  update: RunUpdate,
): LogData {
  const next: LogData = { ...row };
  const finished = update.phase === 'finished';

  if (update.run.title && !next.question) next.question = update.run.title;
  if (update.run.agentId && !next.agent_id) next.agent_id = update.run.agentId;
  if (update.run.messageId && !next.message_id)
    next.message_id = update.run.messageId;
  if (update.run.conversationId && !next.conversation_id) {
    next.conversation_id = update.run.conversationId;
  }
  if (update.run.activityId && !next.activity_id)
    next.activity_id = update.run.activityId;
  if (update.run.startedAt && !next.started_at)
    next.started_at = update.run.startedAt;
  if (update.run.finishedAt) next.finished_at = update.run.finishedAt;
  if (finished) {
    next.running = false;
    next.status = update.run.status;
    if (update.run.status === 'failed') next.level = 'error';
  } else {
    next.running = true;
    if (!next.status) next.status = 'running';
  }
  const progress = workflowProgressOf(update);
  if (progress) next.workflow_progress = progress;

  if (update.step) {
    const call = stepToToolCall(update.step);
    const calls = Array.isArray(next.tool_calls) ? [...next.tool_calls] : [];
    const at = calls.findIndex(
      (callEntry) =>
        callEntry && typeof callEntry === 'object' && callEntry.id === call.id,
    );
    if (at === -1) calls.push(call);
    else calls[at] = { ...calls[at], ...call };
    next.tool_calls = calls;
  }
  return next;
}

/** The filter state Logs derives its requests from (same keys). */
export interface LogViewFilter {
  /** Agent-scoped page prop; undefined on the account-wide Logs. */
  agentId?: string;
  level: string;
  type: string;
  search: string;
  label: string | null;
  conversation: string | null;
}

const emptyFilter: LogViewFilter = {
  level: 'all',
  type: 'all',
  search: '',
  label: null,
  conversation: null,
};

/** Whether a (possibly merged) row belongs to the current filtered view. */
export function logRowMatchesFilters(
  row: LogData,
  filter: LogViewFilter = emptyFilter,
): boolean {
  if (filter.agentId && row.agent_id !== filter.agentId) return false;
  if (filter.level !== 'all' && row.level !== filter.level) return false;
  if (filter.type !== 'all' && row.event_type !== filter.type) return false;
  if (filter.conversation && row.conversation_id !== filter.conversation)
    return false;
  if (filter.label) {
    const labels = row.labels ?? [];
    if (!labels.includes(filter.label)) return false;
  }
  const query = filter.search.trim().toLowerCase();
  if (query) {
    const haystack = [
      row.question,
      row.action,
      row.response,
      row.workflow_name,
      row.schedule_name,
      row.endpoint,
      ...(row.tool_calls ?? []).map((call) =>
        call && typeof call === 'object'
          ? String(
              (call as Record<string, unknown>).name ??
                (call as Record<string, unknown>).tool_name ??
                '',
            )
          : '',
      ),
    ]
      .filter(Boolean)
      .join('\n')
      .toLowerCase();
    if (!haystack.includes(query)) return false;
  }
  return true;
}

/** Identity candidates used to match a live update to a loaded server row. */
function rowMatchesUpdate(row: LogData, update: RunUpdate): boolean {
  const r = update.run;
  if (r.logId && row.id === r.logId) return true;
  if (row.id === liveRowId(update)) return true;
  if (
    r.messageId &&
    (row.message_id === r.messageId || row.id === r.messageId)
  ) {
    return true;
  }
  if (r.conversationId && row.conversation_id === r.conversationId) return true;
  if (
    r.activityId &&
    (row.activity_id === r.activityId || row.id === r.activityId)
  ) {
    return true;
  }
  return false;
}

/**
 * Correlates a live-inserted row with its kernel run key. A canonical run's
 * later tool/end frames may omit the row id the start carried; the WeakMap
 * lets them merge into the same row even though the row object is replaced on
 * every patch (the merged projection is re-registered). Entries die with the
 * row and never affect serialization.
 */
const liveRunKeyByRow = new WeakMap<LogData, string>();

function sameLiveRun(row: LogData, update: RunUpdate): boolean {
  return liveRunKeyByRow.get(row) === update.key;
}

/** Newest-first by parsed timestamp; stable for equal times. */
function newestFirst(rows: LogData[]): LogData[] {
  const at = (log: LogData) => Date.parse(log.timestamp) || 0;
  return [...rows].sort((a, b) => at(b) - at(a));
}

/**
 * Apply one accepted run update to the Logs paged state.
 *
 * Returns the same ``pages`` reference when the update does not touch the
 * filtered view (a foreign agent, a non-matching level/type/search/label or
 * conversation). Otherwise returns a new pages object with the row inserted
 * into page 1 or merged into the page that already holds it.
 */
export function patchLogsPagesWithUpdate(
  pages: Record<number, LogData[]>,
  update: RunUpdate,
  filter: LogViewFilter = emptyFilter,
): Record<number, LogData[]> {
  let targetPage = -1;
  let targetIndex = -1;
  let existing: LogData | null = null;
  for (const [pageNumber, rows] of Object.entries(pages)) {
    const index = rows.findIndex(
      (row) => rowMatchesUpdate(row, update) || sameLiveRun(row, update),
    );
    if (index !== -1) {
      targetPage = Number(pageNumber);
      targetIndex = index;
      existing = rows[index];
      break;
    }
  }

  const projected = existing
    ? mergeUpdateIntoLogRow(existing, update)
    : liveUpdateToLogRow(update);

  // Filters stay authoritative: an event for a row the current filter hides
  // is not painted into the list.
  if (!logRowMatchesFilters(projected, filter)) return pages;

  // Remember the kernel run key on the projected row so later frames merge.
  liveRunKeyByRow.set(projected, update.key);

  if (existing && targetPage !== -1) {
    const pageRows = pages[targetPage].map((row, index) =>
      index === targetIndex ? projected : row,
    );
    return { ...pages, [targetPage]: pageRows };
  }

  // Live-only row: page 1 is the head of the list.
  const firstPage = pages[1] ?? [];
  return { ...pages, 1: newestFirst([projected, ...firstPage]) };
}

/** Map a kernel record to an Activity Now RunningItem for a live-only run. */
export function liveRunToRunningItem(record: LiveRunRecord): RunningItem {
  const lastStep = record.steps[record.steps.length - 1];
  const progress = record.progress;
  return {
    kind: RUN_TO_RUNNING_KIND[record.kind] ?? ('run' as RunningKind),
    id: record.logId ?? record.activityId ?? record.id,
    title: record.title,
    ...(record.agentId ? { agent_id: record.agentId } : {}),
    ...(record.agentName ? { agent_name: record.agentName } : {}),
    ...(record.startedAt ? { started_at: record.startedAt } : {}),
    ...(record.conversationId
      ? { conversation_id: record.conversationId }
      : {}),
    ...(record.messageId ? { message_id: record.messageId } : {}),
    ...(record.activityId ? { message_id: record.activityId } : {}),
    ...(progress
      ? {
          workflow_progress: {
            done: progress.done,
            total: progress.total,
            current: progress.currentTitle
              ? { node_id: '', title: progress.currentTitle, type: 'step' }
              : null,
          },
        }
      : {}),
    ...(lastStep?.name
      ? { tool_name: lastStep.name, tool_label: lastStep.name }
      : {}),
    ...(lastStep?.detail ? { status_message: lastStep.detail } : {}),
    status: record.status === 'running' ? 'running' : record.status,
  };
}

function runningItemMatchesRecord(
  item: RunningItem,
  record: LiveRunRecord,
): boolean {
  return (
    (Boolean(record.conversationId) &&
      item.conversation_id === record.conversationId) ||
    (Boolean(record.messageId) && item.message_id === record.messageId) ||
    (Boolean(record.activityId) &&
      (item.id === record.activityId ||
        item.message_id === record.activityId)) ||
    (Boolean(record.logId) && item.id === record.logId) ||
    item.id === record.id
  );
}

function patchRunningItem(
  item: RunningItem,
  record: LiveRunRecord,
): RunningItem {
  const next: RunningItem = { ...item };
  if (!next.title && record.title) next.title = record.title;
  if (!next.agent_id && record.agentId) next.agent_id = record.agentId;
  if (!next.agent_name && record.agentName) next.agent_name = record.agentName;
  if (record.startedAt && !next.started_at) next.started_at = record.startedAt;
  if (record.progress) {
    next.workflow_progress = {
      done: record.progress.done,
      total: record.progress.total,
      current: record.progress.currentTitle
        ? { node_id: '', title: record.progress.currentTitle, type: 'step' }
        : null,
    };
  }
  const lastStep = record.steps[record.steps.length - 1];
  if (lastStep?.name) {
    next.tool_name = lastStep.name;
    next.tool_label = lastStep.name;
  }
  if (lastStep?.detail) next.status_message = lastStep.detail;
  if (record.status !== 'running') next.status = record.status;
  return next;
}

/**
 * Overlay the ordered live records on the Now snapshot's running list.
 *
 * - Terminal records remove a matching snapshot row (the end event closed it;
 *   the finished row is served by History/Logs).
 * - Non-terminal matching rows are patched with the newest step/progress.
 * - Unmatched live runs are prepended (newest kernel order first).
 * - Records of another workspace are ignored; the snapshot itself is left
 *   untouched and the caller owns filtering by kind.
 */
export function mergeRunningWithLive(
  snapshotRunning: RunningItem[],
  records: LiveRunRecord[],
  workspaceId: string,
): RunningItem[] {
  const scoped = records.filter((record) => record.workspaceId === workspaceId);
  const merged: RunningItem[] = [];
  for (const item of snapshotRunning) {
    const record = scoped.find((candidate) =>
      runningItemMatchesRecord(item, candidate),
    );
    if (!record) {
      merged.push(item);
    } else if (record.status !== 'running') {
      // Ended live: drop the running placeholder.
      continue;
    } else {
      merged.push(patchRunningItem(item, record));
    }
  }

  const fresh = scoped
    .filter((record) => record.status === 'running')
    .filter(
      (record) =>
        !snapshotRunning.some((item) => runningItemMatchesRecord(item, record)),
    )
    .sort((a, b) => compareOrder(b.order, a.order))
    .map(liveRunToRunningItem);

  return [...fresh, ...merged];
}

/**
 * Apply additive Insights stat deltas to a fetched aggregate model. The
 * server snapshot remains the authoritative full state; the next snapshot
 * (filter change, retry or reconnect gap-fill) replaces these optimistic
 * increments.
 */
export function applyInsightsDelta(
  data: ConversationInsights,
  delta: InsightsDelta | null | undefined,
): ConversationInsights {
  const coverageDelta = delta?.coverage;
  if (!coverageDelta) return data;
  const coverage = { ...data.coverage };
  for (const key of Object.keys(coverageDelta) as Array<
    keyof typeof coverageDelta
  >) {
    const amount = coverageDelta[key];
    if (typeof amount === 'number') {
      coverage[key] = (coverage[key] ?? 0) + amount;
    }
  }
  return { ...data, coverage };
}
