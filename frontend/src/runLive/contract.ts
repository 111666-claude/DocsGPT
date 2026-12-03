/**
 * Canonical run-live contract shared by the Activity, Insights and Logs
 * surfaces.
 *
 * The backend's existing user event stream (``GET /api/events``) carries the
 * real lifecycle vocabulary — ``message.started/finished``,
 * ``activity.updated`` (webhook runs), ``schedule.run.*``,
 * ``workflow.run.step`` and ``job.updated``. {@link normalizeRunEvent} maps
 * all of those onto the single model below.
 *
 * The fixed verification sequence additionally uses the explicit lifecycle
 * types below (``run.started`` → ``run.tool_completed`` → ``run.finished``),
 * which any producer can emit and which the page tests script directly:
 *
 * - ``run.started`` payload: ``{ run_id, kind?, agent_id?, agent_name?,
 *   title?, started_at?, user_id?, team_id?, log_id?, activity_id?,
 *   conversation_id?, message_id? }``
 * - ``run.tool_completed`` payload: the start fields plus
 *   ``{ tool_call_id?, tool_name?, tool_label?, step_index?, step_total?,
 *   status?, duration_ms?, completed_at? }``
 * - ``run.finished`` payload: the start fields plus
 *   ``{ status: 'succeeded'|'failed'|'cancelled', finished_at?,
 *   insights?: { coverage?: { <counter>: delta } } }``
 *
 * All ordering, deduplication and user scoping happens in the reducer; pages
 * only render the resulting records and apply the page-specific adapters.
 */

import type { OrderTuple } from './ordering';

/** Where a run belongs in the product's vocabulary. */
export type RunKind =
  | 'chat'
  | 'schedule'
  | 'workflow'
  | 'webhook'
  | 'job'
  | 'api'
  | 'ingest'
  | 'run';

/** Lifecycle phase of one accepted envelope. */
export type RunPhase = 'started' | 'step' | 'finished';

/** Run status, with a monotonic terminal rank (see runLiveSlice). */
export type RunStatus = 'running' | 'succeeded' | 'failed' | 'cancelled';

/** Outcome-only status a finished run can carry. */
export type TerminalRunStatus = 'succeeded' | 'failed' | 'cancelled';

/** One tool call / workflow step within a run, kept in run order. */
export interface LiveStep {
  /** Stable identity: tool call id, workflow node id, or ``step-<index>``. */
  key: string;
  name: string;
  status: 'started' | 'completed';
  /** Zero-based position when the producer knows it. */
  index?: number;
  /** Order key of the event that produced this step. */
  order: OrderTuple;
  at?: string | null;
  durationMs?: number | null;
  detail?: string | null;
}

/** A normalized, ordered view of one run across the event stream. */
export interface LiveRunRecord {
  /** Scope-aware unique key, e.g. ``chat:c-1`` or ``run:run-1``. */
  key: string;
  /** The producer's run id. */
  id: string;
  kind: RunKind;
  title: string | null;
  agentId: string | null;
  agentName: string | null;
  /** ``personal`` or a team id; events without ``team_id`` are personal. */
  workspaceId: string;
  /** The stream owner (the authenticated user); null when the envelope omits it. */
  ownerUserId: string | null;
  status: RunStatus;
  startedAt: string | null;
  finishedAt: string | null;
  /** Tool/step updates in display order, deduped by {@link LiveStep.key}. */
  steps: LiveStep[];
  /** Number of accepted tool-completion updates for this run. */
  toolCompletions: number;
  /** Matching identities for the server snapshot rows each page already holds. */
  activityId: string | null;
  conversationId: string | null;
  messageId: string | null;
  /** A Logs row id the producer/backend already assigned, when known. */
  logId: string | null;
  progress: {
    done: number;
    total: number | null;
    currentTitle: string | null;
  } | null;
  /** Last envelope type that moved this record. */
  lastEventType: string;
  /** High-water order key; older envelopes are rejected. */
  order: OrderTuple;
  firstEventId: string | null;
  lastEventId: string | null;
}

/** Cumulative counters the event layer maintains incrementally. */
export interface RunStats {
  started: number;
  finished: number;
  succeeded: number;
  failed: number;
  cancelled: number;
  toolCompletions: number;
}

export const EMPTY_RUN_STATS: RunStats = {
  started: 0,
  finished: 0,
  succeeded: 0,
  failed: 0,
  cancelled: 0,
  toolCompletions: 0,
};

/** Numeric deltas for the Insights window stats (applied additively). */
export interface InsightsDelta {
  coverage?: Partial<{
    turns: number;
    labelled_turns: number;
    replies: number;
    labelled_replies: number;
    conversations: number;
    labelled_conversations: number;
    unlabelled_recent_turns: number;
    unlabelled_older_turns: number;
    failed_turns: number;
  }>;
}

/** One normalized update produced by {@link normalizeRunEvent}. */
export interface RunUpdate {
  /** SSE stream id (duplicate suppression); null for id-less envelopes. */
  eventId: string | null;
  eventType: string;
  order: OrderTuple;
  ownerUserId: string | null;
  workspaceId: string;
  phase: RunPhase;
  key: string;
  run: {
    id: string;
    kind: RunKind;
    title?: string | null;
    agentId?: string | null;
    agentName?: string | null;
    status: RunStatus;
    startedAt?: string | null;
    finishedAt?: string | null;
    activityId?: string | null;
    conversationId?: string | null;
    messageId?: string | null;
    logId?: string | null;
    progress?: LiveRunRecord['progress'];
  };
  /** Present for tool/step events. */
  step?: LiveStep;
  /** Exactly-once counter increments the reducer applies for this update. */
  counters?: {
    started?: boolean;
    toolCompleted?: boolean;
    /** Terminal outcome to count as finished (and the matching stats bucket). */
    finished?: TerminalRunStatus;
  };
  /** Optional stats patch for the Insights page's aggregate model. */
  insightsDelta?: InsightsDelta | null;
}

/** State of the run-live slice / controller kernel. */
export interface RunLiveState {
  runs: Record<string, LiveRunRecord>;
  stats: RunStats;
  /** Per-agent counters keyed by agent id; ``*`` holds unattributed runs. */
  statsByAgent: Record<string, RunStats>;
  /** Applied envelope ids (newest-last, bounded) for immediate duplicate drops. */
  appliedEventIds: string[];
  /** Monotonic tie-break counter for id-less events. */
  ingestSeq: number;
  /** The last accepted update; page hooks patch their views from it. */
  lastUpdate: RunUpdate | null;
}

/** Canonical lifecycle event types the fixed verification sequence scripts. */
export const RUN_STARTED_TYPES: readonly string[] = [
  'run.started',
  'run.lifecycle.started',
  'agent_run.started',
];

export const RUN_TOOL_COMPLETED_TYPES: readonly string[] = [
  'run.tool_completed',
  'run.tool.completed',
  'agent_run.tool_completed',
  'tool.completed',
];

export const RUN_FINISHED_TYPES: readonly string[] = [
  'run.finished',
  'run.completed',
  'run.ended',
  'agent_run.finished',
  'agent_run.completed',
];

export const TERMINAL_RUN_STATUSES: ReadonlySet<RunStatus> = new Set([
  'succeeded',
  'failed',
  'cancelled',
]);

/** Higher rank = more final; a terminal record never reopens to running. */
export const STATUS_RANK: Record<RunStatus, number> = {
  running: 0,
  cancelled: 1,
  failed: 2,
  succeeded: 3,
};
