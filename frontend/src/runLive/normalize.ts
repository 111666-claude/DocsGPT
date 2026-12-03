/**
 * Maps inbound SSE envelopes onto the canonical {@link RunUpdate} model.
 *
 * Two vocabularies are understood:
 *
 * 1. The explicit run lifecycle contract (``run.started`` /
 *    ``run.tool_completed`` / ``run.finished``) used by the fixed
 *    verification sequence and available to future producers.
 * 2. The event types this backend already publishes for agent runs:
 *    chat turns (``message.started/finished``), webhook markers
 *    (``activity.updated``), scheduled runs (``schedule.run.*``), workflow
 *    steps (``workflow.run.step``) and background tool jobs
 *    (``job.updated``).
 *
 * The mapper is pure: it never touches React or Redux and throws nothing —
 * an unrecognised or incomplete envelope yields ``null``.
 */

import type { SSEEvent } from '../notifications/notificationsSlice';
import { PERSONAL_WORKSPACE } from '../workspace/requestWorkspace';
import { orderKeyFromEvent } from './ordering';
import {
  RUN_FINISHED_TYPES,
  RUN_STARTED_TYPES,
  RUN_TOOL_COMPLETED_TYPES,
  type InsightsDelta,
  type LiveStep,
  type RunKind,
  type RunStatus,
  type RunUpdate,
  type TerminalRunStatus,
} from './contract';

type Payload = Record<string, unknown>;

const asPayload = (value: unknown): Payload =>
  value && typeof value === 'object' && !Array.isArray(value)
    ? (value as Payload)
    : {};

const str = (value: unknown): string | null =>
  typeof value === 'string' && value.trim() ? value : null;

const num = (value: unknown): number | null => {
  if (typeof value === 'number' && Number.isFinite(value)) return value;
  if (
    typeof value === 'string' &&
    value.trim() &&
    Number.isFinite(Number(value))
  ) {
    return Number(value);
  }
  return null;
};

const bool = (value: unknown): boolean | null =>
  typeof value === 'boolean' ? value : null;

/** Map a producer's free-form outcome status to the canonical run status. */
export function mapOutcomeStatus(value: unknown): RunStatus | null {
  const status = str(value)?.toLowerCase();
  if (!status) return null;
  if (
    [
      'succeeded',
      'success',
      'successful',
      'completed',
      'complete',
      'done',
      'ok',
    ].includes(status)
  ) {
    return 'succeeded';
  }
  if (['failed', 'failure', 'error', 'errored', 'fatal'].includes(status)) {
    return 'failed';
  }
  if (
    [
      'cancelled',
      'canceled',
      'interrupted',
      'aborted',
      'skipped',
      'paused',
    ].includes(status)
  ) {
    return 'cancelled';
  }
  if (
    ['running', 'working', 'in_progress', 'started', 'progress'].includes(
      status,
    )
  ) {
    return 'running';
  }
  return null;
}

/** Map a producer's free-form outcome to a canonical terminal status. */
function terminalStatus(value: unknown): TerminalRunStatus {
  const mapped = mapOutcomeStatus(value);
  return mapped === 'failed' || mapped === 'cancelled' ? mapped : 'succeeded';
}

/** Map a background-job status (backgroundSlice vocabulary) to run status. */
function mapJobStatus(value: unknown): RunStatus {
  switch (str(value)?.toLowerCase()) {
    case 'completed':
      return 'succeeded';
    case 'failed':
    case 'lost':
      return 'failed';
    case 'cancelled':
      return 'cancelled';
    default:
      return 'running'; // working, queued or unknown-but-present
  }
}

const COVERAGE_KEYS = [
  'turns',
  'labelled_turns',
  'replies',
  'labelled_replies',
  'conversations',
  'labelled_conversations',
  'unlabelled_recent_turns',
  'unlabelled_older_turns',
  'failed_turns',
] as const;

/** Extract additive Insights counters from a canonical event's `insights`. */
function insightsDeltaFrom(payload: Payload): InsightsDelta | null {
  const insights = asPayload(payload.insights);
  const coverage = asPayload(insights.coverage);
  const patch: InsightsDelta['coverage'] = {};
  for (const key of COVERAGE_KEYS) {
    const delta = num(coverage[key]);
    if (delta !== null) patch[key] = delta;
  }
  return Object.keys(patch).length ? { coverage: patch } : null;
}

interface BaseFields {
  event: SSEEvent;
  payload: Payload;
  keyPrefix: string;
  runId: string;
  kind: RunKind;
}

/** Common field extraction shared by the canonical and backend mappings. */
function commonFields({ event, payload, keyPrefix, runId, kind }: BaseFields) {
  return {
    eventId: str(event.id),
    order: orderKeyFromEvent(event),
    ownerUserId: str(event.user_id) ?? str(payload.user_id),
    workspaceId: str(payload.team_id) ?? PERSONAL_WORKSPACE,
    key: `${keyPrefix}:${runId}`,
    run: {
      id: runId,
      kind,
      title: str(payload.title) ?? str(payload.name) ?? str(payload.question),
      agentId: str(payload.agent_id) ?? str(payload.api_key_id),
      agentName: str(payload.agent_name),
      activityId: str(payload.activity_id),
      conversationId: str(payload.conversation_id),
      messageId: str(payload.message_id),
      logId: str(payload.log_id) ?? str(payload.row_id),
      startedAt: str(payload.started_at),
      finishedAt: str(payload.finished_at),
    },
  };
}

function canonicalStart(event: SSEEvent, payload: Payload): RunUpdate | null {
  const runId = str(payload.run_id) ?? str(payload.id);
  if (!runId) return null;
  const kind = (str(payload.kind) as RunKind | null) ?? 'run';
  const base = commonFields({ event, payload, keyPrefix: 'run', runId, kind });
  return {
    ...base,
    eventType: event.type,
    phase: 'started',
    run: { ...base.run, status: 'running' },
    counters: { started: true },
    insightsDelta: insightsDeltaFrom(payload),
  };
}

function canonicalTool(event: SSEEvent, payload: Payload): RunUpdate | null {
  const runId = str(payload.run_id) ?? str(payload.id);
  if (!runId) return null;
  const kind = (str(payload.kind) as RunKind | null) ?? 'run';
  const base = commonFields({ event, payload, keyPrefix: 'run', runId, kind });
  const toolKey =
    str(payload.tool_call_id) ??
    str(payload.tool_id) ??
    str(payload.node_id) ??
    `tool-${num(payload.step_index) ?? 0}`;
  const index = num(payload.step_index);
  const step: LiveStep = {
    key: toolKey,
    name:
      str(payload.tool_label) ??
      str(payload.tool_name) ??
      str(payload.name) ??
      toolKey,
    status:
      str(payload.status)?.toLowerCase() === 'started'
        ? 'started'
        : 'completed',
    ...(index !== null ? { index } : {}),
    order: base.order,
    at:
      str(payload.completed_at) ?? str(payload.started_at) ?? event.ts ?? null,
    durationMs: num(payload.duration_ms),
    detail: str(payload.detail) ?? str(payload.output_tail),
  };
  return {
    ...base,
    eventType: event.type,
    phase: 'step',
    run: { ...base.run, status: 'running' },
    step,
    counters: step.status === 'completed' ? { toolCompleted: true } : undefined,
    insightsDelta: insightsDeltaFrom(payload),
  };
}

function canonicalFinish(event: SSEEvent, payload: Payload): RunUpdate | null {
  const runId = str(payload.run_id) ?? str(payload.id);
  if (!runId) return null;
  const kind = (str(payload.kind) as RunKind | null) ?? 'run';
  const base = commonFields({ event, payload, keyPrefix: 'run', runId, kind });
  const status = terminalStatus(payload.status);
  return {
    ...base,
    eventType: event.type,
    phase: 'finished',
    run: {
      ...base.run,
      status,
      finishedAt: base.run.finishedAt ?? event.ts ?? null,
    },
    counters: { finished: status },
    insightsDelta: insightsDeltaFrom(payload),
  };
}

/**
 * Normalize one SSE envelope into a run update.
 *
 * Returns:
 *   The update, or ``null`` when the envelope is not a recognized run event
 *   or lacks the identity needed to key its record.
 */
export function normalizeRunEvent(event: SSEEvent): RunUpdate | null {
  if (!event || typeof event.type !== 'string') return null;
  const payload = asPayload(event.payload);

  if ((RUN_STARTED_TYPES as readonly string[]).includes(event.type)) {
    return canonicalStart(event, payload);
  }
  if ((RUN_TOOL_COMPLETED_TYPES as readonly string[]).includes(event.type)) {
    return canonicalTool(event, payload);
  }
  if ((RUN_FINISHED_TYPES as readonly string[]).includes(event.type)) {
    return canonicalFinish(event, payload);
  }

  switch (event.type) {
    // A chat answer's lifecycle (background/live_turn.py and answer routes).
    case 'message.started': {
      const conversationId = str(payload.conversation_id);
      if (!conversationId) return null;
      const base = commonFields({
        event,
        payload,
        keyPrefix: 'chat',
        runId: conversationId,
        kind: 'chat',
      });
      return {
        ...base,
        eventType: event.type,
        phase: 'started',
        run: {
          ...base.run,
          status: 'running',
          activityId: str(payload.message_id),
        },
        counters: { started: true },
      };
    }
    case 'message.finished': {
      const conversationId = str(payload.conversation_id);
      if (!conversationId) return null;
      const base = commonFields({
        event,
        payload,
        keyPrefix: 'chat',
        runId: conversationId,
        kind: 'chat',
      });
      const status = terminalStatus(payload.status);
      return {
        ...base,
        eventType: event.type,
        phase: 'finished',
        run: { ...base.run, status, activityId: str(payload.message_id) },
        counters: { finished: status },
      };
    }

    // Webhook runs carry only a running marker + the Celery run id.
    case 'activity.updated': {
      const kind = str(payload.kind) ?? 'webhook';
      const runId = str(payload.run_id);
      if (!runId) return null;
      const runKind = (
        ['webhook', 'schedule', 'workflow'].includes(kind) ? kind : 'webhook'
      ) as RunKind;
      const base = commonFields({
        event,
        payload,
        keyPrefix: kind === 'webhook' ? 'webhook' : kind,
        runId,
        kind: runKind,
      });
      if (bool(payload.running) === true) {
        return {
          ...base,
          eventType: event.type,
          phase: 'started',
          run: {
            ...base.run,
            status: 'running',
            title: base.run.title ?? str(payload.summary),
          },
          counters: { started: true },
        };
      }
      const status = terminalStatus(payload.status);
      return {
        ...base,
        eventType: event.type,
        phase: 'finished',
        run: { ...base.run, status },
        counters: { finished: status },
      };
    }

    // Scheduled agent runs (scheduler_worker.py).
    case 'schedule.run.started': {
      const runId = str(payload.run_id);
      if (!runId) return null;
      const base = commonFields({
        event,
        payload,
        keyPrefix: 'schedule',
        runId,
        kind: 'schedule',
      });
      return {
        ...base,
        eventType: event.type,
        phase: 'started',
        run: {
          ...base.run,
          status: 'running',
          // The schedule row names the run in the Logs/History lists.
          title: base.run.title ?? str(payload.schedule_name),
        },
        counters: { started: true },
      };
    }
    case 'schedule.run.completed':
    case 'schedule.run.failed':
    case 'schedule.run.skipped': {
      const runId = str(payload.run_id);
      if (!runId) return null;
      const base = commonFields({
        event,
        payload,
        keyPrefix: 'schedule',
        runId,
        kind: 'schedule',
      });
      const status: TerminalRunStatus =
        event.type === 'schedule.run.failed'
          ? 'failed'
          : event.type === 'schedule.run.skipped'
            ? 'cancelled'
            : terminalStatus(payload.status);
      return {
        ...base,
        eventType: event.type,
        phase: 'finished',
        run: { ...base.run, status },
        counters: { finished: status },
      };
    }

    // Workflow step progress (workflow_agent.py): a step start with done/total.
    case 'workflow.run.step': {
      const runId = str(payload.workflow_run_id);
      if (!runId) return null;
      const progressPayload = asPayload(payload.progress);
      const current = asPayload(progressPayload.current);
      const done = num(progressPayload.done) ?? 0;
      const total = num(progressPayload.total);
      const nodeId = str(current.node_id) ?? `step-${done}`;
      const step: LiveStep = {
        key: nodeId,
        name: str(current.title) ?? str(current.type) ?? nodeId,
        status: 'started',
        index: done,
        order: orderKeyFromEvent(event),
        at: str(current.started_at),
      };
      const base = commonFields({
        event,
        payload,
        keyPrefix: 'workflow',
        runId,
        kind: 'workflow',
      });
      return {
        ...base,
        eventType: event.type,
        phase: 'step',
        run: {
          ...base.run,
          status: 'running',
          progress: { done, total, currentTitle: step.name },
        },
        step,
      };
    }

    // Background tool jobs (background/events.py).
    case 'job.updated': {
      const jobId = str(payload.job_id);
      if (!jobId) return null;
      const base = commonFields({
        event,
        payload,
        keyPrefix: 'job',
        runId: jobId,
        kind: 'job',
      });
      const status = mapJobStatus(payload.status);
      const progress =
        num(payload.progress) !== null
          ? {
              done: 0,
              total: null,
              currentTitle: str(payload.tool_label) ?? str(payload.tool_name),
            }
          : null;
      if (status === 'running') {
        const step: LiveStep | undefined =
          str(payload.tool_name) || str(payload.tool_label)
            ? {
                key: `job:${jobId}`,
                name:
                  str(payload.tool_label) ?? str(payload.tool_name) ?? jobId,
                status: 'started',
                order: base.order,
                at: str(payload.started_at),
                detail: str(payload.status_message),
              }
            : undefined;
        return {
          ...base,
          eventType: event.type,
          phase: 'step',
          run: {
            ...base.run,
            status,
            title:
              base.run.title ??
              str(payload.tool_label) ??
              str(payload.tool_name),
            progress,
          },
          step,
        };
      }
      return {
        ...base,
        eventType: event.type,
        phase: 'finished',
        run: {
          ...base.run,
          status,
          title: base.run.title ?? str(payload.tool_label),
        },
        counters: { finished: status },
      };
    }

    default:
      return null;
  }
}
