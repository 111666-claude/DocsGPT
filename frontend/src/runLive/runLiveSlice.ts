import { createSlice, type PayloadAction } from '@reduxjs/toolkit';

import {
  sseEventReceived,
  type SSEEvent,
} from '../notifications/notificationsSlice';
import { compareOrder, maxOrder } from './ordering';
import { normalizeRunEvent } from './normalize';
import {
  EMPTY_RUN_STATS,
  STATUS_RANK,
  TERMINAL_RUN_STATUSES,
  type LiveRunRecord,
  type RunStats,
  type RunUpdate,
  type RunLiveState,
} from './contract';

/** Bounded duplicate-id ring; replay + live overlap never grows forever. */
const APPLIED_IDS_CAP = 500;

/** Fresh kernel state (also the Redux initial state). */
export function createRunLiveState(): RunLiveState {
  return {
    runs: {},
    stats: { ...EMPTY_RUN_STATS },
    statsByAgent: {},
    appliedEventIds: [],
    ingestSeq: 0,
    lastUpdate: null,
  };
}

function emptyStats(): RunStats {
  return { ...EMPTY_RUN_STATS };
}

/**
 * Apply one normalized update to a kernel state in place.
 *
 * The function is shared by the Redux slice (immer drafts) and the
 * framework-agnostic controller/tests. It enforces, in order:
 *
 * 1. user scoping when ``currentUserId`` is supplied;
 * 2. envelope-id duplicate suppression;
 * 3. high-water ordering per run (strictly older events are dropped);
 * 4. terminal-status monotonicity (a late progress event never reopens a run);
 * 5. exactly-once cumulative counters.
 *
 * Args:
 *   state: The kernel state to mutate.
 *   event: The raw SSE envelope.
 *   currentUserId: The active user id; envelopes carrying another
 *       ``user_id`` are ignored. ``null``/``undefined`` disables the check
 *       (the SSE transport is already user-scoped).
 *
 * Returns:
 *   The accepted update, or ``null`` when the event was ignored.
 */
export function ingestEnvelope(
  state: RunLiveState,
  event: SSEEvent,
  currentUserId?: string | null,
): RunUpdate | null {
  if (currentUserId && event.user_id && event.user_id !== currentUserId) {
    return null;
  }

  const update = normalizeRunEvent(event);
  if (!update) return null;

  // Duplicate envelope (backlog replay overlapping the live tail, React
  // StrictMode remounts, or a test re-dispatching the same sequence).
  if (update.eventId && state.appliedEventIds.includes(update.eventId)) {
    return null;
  }

  const existing = state.runs[update.key] ?? null;

  // Out-of-order delivery: an update older than the record's high-water mark
  // cannot roll newer state back. Equal keys fall through to field merging.
  if (existing && compareOrder(update.order, existing.order) < 0) {
    return null;
  }

  // Id-less events get a local monotonic tie-break so their order is total.
  if (update.order[0] === 0 && update.order[1] === 0 && update.order[2] === 0) {
    state.ingestSeq += 1;
    update.order = [0, 0, state.ingestSeq];
  }

  const incomingTerminal = TERMINAL_RUN_STATUSES.has(update.run.status);
  const keepTerminal =
    existing !== null &&
    TERMINAL_RUN_STATUSES.has(existing.status) &&
    !incomingTerminal;

  const record: LiveRunRecord =
    existing ??
    ({
      key: update.key,
      id: update.run.id,
      kind: update.run.kind,
      title: null,
      agentId: null,
      agentName: null,
      workspaceId: update.workspaceId,
      ownerUserId: update.ownerUserId,
      status: 'running',
      startedAt: null,
      finishedAt: null,
      steps: [],
      toolCompletions: 0,
      activityId: null,
      conversationId: null,
      messageId: null,
      logId: null,
      progress: null,
      lastEventType: update.eventType,
      order: update.order,
      firstEventId: update.eventId,
      lastEventId: update.eventId,
    } satisfies LiveRunRecord);

  // Identity / display fields: incoming non-null wins, never blanked.
  if (update.run.title) record.title = update.run.title;
  if (update.run.agentId) record.agentId = update.run.agentId;
  if (update.run.agentName) record.agentName = update.run.agentName;
  if (update.workspaceId) record.workspaceId = update.workspaceId;
  if (update.ownerUserId) record.ownerUserId = update.ownerUserId;
  if (update.run.activityId) record.activityId = update.run.activityId;
  if (update.run.conversationId)
    record.conversationId = update.run.conversationId;
  if (update.run.messageId) record.messageId = update.run.messageId;
  if (update.run.logId) record.logId = update.run.logId;
  if (update.run.startedAt && !record.startedAt) {
    record.startedAt = update.run.startedAt;
  }
  if (update.run.progress) record.progress = { ...update.run.progress };

  // Status monotonicity: once terminal, only a terminal update at least as
  // new can move the outcome (and only to a higher/equal final rank).
  if (incomingTerminal) {
    const nextRank = STATUS_RANK[update.run.status];
    if (!existing || STATUS_RANK[existing.status] <= nextRank) {
      record.status = update.run.status;
      record.finishedAt = update.run.finishedAt ?? record.finishedAt;
    }
  } else if (!keepTerminal) {
    record.status = 'running';
  }

  // Steps/tools: dedupe by stable key, replace in place, keep run order.
  if (update.step) {
    const at = record.steps.findIndex((step) => step.key === update.step!.key);
    if (at === -1) {
      record.steps.push(update.step);
    } else {
      const previous = record.steps[at];
      // A repeated/late step frame must not replace a newer completion.
      if (compareOrder(update.step.order, previous.order) >= 0) {
        record.steps[at] = { ...previous, ...update.step };
      }
    }
    record.steps.sort((a, b) => {
      const ai = a.index ?? Number.MAX_SAFE_INTEGER;
      const bi = b.index ?? Number.MAX_SAFE_INTEGER;
      if (ai !== bi) return ai - bi;
      return compareOrder(a.order, b.order);
    });
    if (update.counters?.toolCompleted) record.toolCompletions += 1;
  }

  record.lastEventType = update.eventType;
  record.order = maxOrder(record.order, update.order);
  record.lastEventId = update.eventId ?? record.lastEventId;
  state.runs[update.key] = record;

  // Cumulative stats: each accepted envelope contributes at most once.
  const agentKey = record.agentId ?? '*';
  const agentStats = state.statsByAgent[agentKey] ?? emptyStats();
  const bump = (stats: RunStats) => {
    if (update.counters?.started) stats.started += 1;
    if (update.counters?.toolCompleted) stats.toolCompletions += 1;
    if (update.counters?.finished) {
      stats.finished += 1;
      stats[update.counters.finished] += 1;
    }
  };
  bump(state.stats);
  bump(agentStats);
  state.statsByAgent[agentKey] = agentStats;

  if (update.eventId) {
    state.appliedEventIds.push(update.eventId);
    if (state.appliedEventIds.length > APPLIED_IDS_CAP) {
      state.appliedEventIds.splice(
        0,
        state.appliedEventIds.length - APPLIED_IDS_CAP,
      );
    }
  }
  state.lastUpdate = update;
  return update;
}

/**
 * Redux slice hosting the kernel app-wide. The global SSE fan-out dispatches
 * ``sseEventReceived`` for every envelope, so this matcher is the single
 * ingestion point for all pages.
 */
const runLiveSlice = createSlice({
  name: 'runLive',
  initialState: createRunLiveState(),
  reducers: {
    resetRunLive: () => createRunLiveState(),
  },
  extraReducers: (builder) => {
    builder.addMatcher(
      (action) => action.type === sseEventReceived.type,
      (state, action: PayloadAction<SSEEvent>) => {
        ingestEnvelope(state, action.payload);
      },
    );
  },
});

export const { resetRunLive } = runLiveSlice.actions;
export default runLiveSlice.reducer;

// --- Selectors -----------------------------------------------------------

type RunLiveRoot = { runLive?: RunLiveState };

/** Stable empty map for stores/tests without the slice. */
const EMPTY_RUN_RECORDS: Record<string, LiveRunRecord> = {};

export const selectRunLiveState = (state: RunLiveRoot): RunLiveState =>
  state.runLive ?? createRunLiveState();

/** The raw records map (stable reference unless a run update lands). */
export const selectLiveRunRecordsMap = (
  state: RunLiveRoot,
): Record<string, LiveRunRecord> => state.runLive?.runs ?? EMPTY_RUN_RECORDS;

/** The most recently accepted update (page patch hooks subscribe to it). */
export const selectLastRunUpdate = (state: RunLiveRoot): RunUpdate | null =>
  state.runLive?.lastUpdate ?? null;

/** All known run records, newest activity first. */
export const selectLiveRuns = (state: RunLiveRoot): LiveRunRecord[] =>
  Object.values(state.runLive?.runs ?? {}).sort((a, b) =>
    compareOrder(b.order, a.order),
  );

export interface LiveScope {
  agentId?: string | null;
  userId?: string | null;
  workspaceId?: string | null;
}

/**
 * Records matching a page's scope: an agent filter, the active user and/or
 * workspace. Missing scope dimensions are not filtered (the transport already
 * scopes the stream to the authenticated user).
 */
export function selectLiveRunsForScope(
  state: RunLiveRoot,
  scope: LiveScope = {},
): LiveRunRecord[] {
  return selectLiveRuns(state).filter((record) => {
    if (scope.agentId && record.agentId && record.agentId !== scope.agentId) {
      return false;
    }
    // When both sides are known, a foreign owner never shows.
    if (
      scope.userId &&
      record.ownerUserId &&
      record.ownerUserId !== scope.userId
    ) {
      return false;
    }
    if (scope.workspaceId && record.workspaceId !== scope.workspaceId) {
      return false;
    }
    return true;
  });
}

/** Cumulative counters for one agent, or the whole stream when omitted. */
export const selectRunStats = (
  state: RunLiveRoot,
  agentId?: string | null,
): RunStats =>
  agentId
    ? (state.runLive?.statsByAgent[agentId] ?? EMPTY_RUN_STATS)
    : (state.runLive?.stats ?? EMPTY_RUN_STATS);
