import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import type { SSEEvent } from '../notifications/notificationsSlice';
import { FALLBACK_POLL_MS, RunLiveSyncController } from './syncController';

/**
 * The fixed verification sequence from the task:
 *
 *   start → tool completed (step 1) → tool completed (step 2) → end
 *
 * followed by the disconnect / reconnect sequence, asserted for:
 * - display/application order (steps keep run order; end is terminal);
 * - request counts (one snapshot while healthy; short polls only while down;
 *   exactly one gap-fill on recovery; polling stops);
 * - user isolation (another user's envelopes never enter this controller).
 */

const T = Date.UTC(2026, 11, 3, 10, 0, 0);

const iso = (ms: number) => new Date(ms).toISOString();

function runEvents(userId = 'u-a'): SSEEvent[] {
  return [
    {
      id: `${T}-0`,
      type: 'run.started',
      ts: iso(T),
      user_id: userId,
      payload: {
        run_id: 'run-1',
        user_id: userId,
        agent_id: 'agent-1',
        agent_name: 'Meridian',
        kind: 'chat',
        title: 'Quarterly carrier report',
        started_at: iso(T),
        log_id: 'log-run-1',
      },
    },
    {
      id: `${T + 1_000}-0`,
      type: 'run.tool_completed',
      ts: iso(T + 1_000),
      user_id: userId,
      payload: {
        run_id: 'run-1',
        agent_id: 'agent-1',
        kind: 'chat',
        tool_call_id: 'tc-search',
        tool_name: 'web_search',
        tool_label: 'Web search',
        step_index: 0,
        status: 'completed',
        duration_ms: 820,
        completed_at: iso(T + 1_000),
      },
    },
    {
      id: `${T + 2_000}-0`,
      type: 'run.tool_completed',
      ts: iso(T + 2_000),
      user_id: userId,
      payload: {
        run_id: 'run-1',
        agent_id: 'agent-1',
        kind: 'chat',
        tool_call_id: 'tc-parse',
        tool_name: 'parse_document',
        tool_label: 'Parse document',
        step_index: 1,
        status: 'completed',
        duration_ms: 430,
        completed_at: iso(T + 2_000),
      },
    },
    {
      id: `${T + 3_000}-0`,
      type: 'run.finished',
      ts: iso(T + 3_000),
      user_id: userId,
      payload: {
        run_id: 'run-1',
        agent_id: 'agent-1',
        kind: 'chat',
        status: 'succeeded',
        finished_at: iso(T + 3_000),
        insights: {
          coverage: { turns: 1, replies: 1, unlabelled_recent_turns: 1 },
        },
      },
    },
  ];
}

const flushMicrotasks = () => vi.advanceTimersByTimeAsync(0);

describe('fixed run sequence: order, stats and request counts while healthy', () => {
  it('applies start → tool → tool → end in order with exactly one snapshot', async () => {
    const loadSnapshot = vi.fn(async () => undefined);
    const onUpdate = vi.fn();
    const controller = new RunLiveSyncController({
      loadSnapshot,
      userId: 'u-a',
      onUpdate,
    });

    controller.start();
    await Promise.resolve();
    expect(loadSnapshot).toHaveBeenCalledTimes(1);

    // The stream is established before the scripted sequence.
    controller.setHealth('healthy');

    for (const event of runEvents()) controller.handleEvent(event);

    const record = controller.state.runs['run:run-1'];
    expect(record).toBeDefined();
    expect(record.status).toBe('succeeded');
    expect(record.startedAt).toBe(iso(T));
    expect(record.finishedAt).toBe(iso(T + 3_000));
    // Tool steps render in the fixed sequence's order.
    expect(record.steps.map((step) => step.key)).toEqual([
      'tc-search',
      'tc-parse',
    ]);
    expect(record.steps.map((step) => step.index)).toEqual([0, 1]);
    expect(record.steps[0].durationMs).toBe(820);
    expect(record.logId).toBe('log-run-1');

    // Incremental statistics from the same ordered stream.
    expect(controller.state.stats).toMatchObject({
      started: 1,
      toolCompletions: 2,
      finished: 1,
      succeeded: 1,
      failed: 0,
      cancelled: 0,
    });
    expect(controller.state.statsByAgent['agent-1']).toMatchObject({
      started: 1,
      toolCompletions: 2,
      finished: 1,
      succeeded: 1,
    });
    expect(controller.state.lastUpdate?.insightsDelta?.coverage).toEqual({
      turns: 1,
      replies: 1,
      unlabelled_recent_turns: 1,
    });
    expect(onUpdate).toHaveBeenCalledTimes(4);

    // Healthy stream: the initial snapshot is the only request.
    expect(loadSnapshot).toHaveBeenCalledTimes(1);
    expect(controller.counts).toEqual({
      initial: 1,
      fallbackPolls: 0,
      gapFills: 0,
      total: 1,
    });
    controller.stop();
  });

  it('ignores duplicate replays and older out-of-order events without rollback', () => {
    const loadSnapshot = vi.fn(async () => undefined);
    const controller = new RunLiveSyncController({
      loadSnapshot,
      userId: 'u-a',
    });
    controller.start();
    controller.setHealth('healthy');

    const [start, tool1, tool2, end] = runEvents();
    controller.handleEvent(start);
    controller.handleEvent(tool1);
    controller.handleEvent(tool2);
    controller.handleEvent(end);

    // Same envelopes again (replay + live overlap): duplicates are no-ops.
    for (const event of [start, tool1, tool2, end]) {
      expect(controller.handleEvent(event)).toBeNull();
    }

    // An older tool frame (between start and the first completion) arrives
    // after the end: it must not insert a step or reopen the run.
    const staleTool: SSEEvent = {
      id: `${T + 500}-0`,
      type: 'run.tool_completed',
      user_id: 'u-a',
      payload: {
        run_id: 'run-1',
        tool_call_id: 'tc-late',
        tool_name: 'late',
        step_index: 0,
        status: 'completed',
      },
    };
    expect(controller.handleEvent(staleTool)).toBeNull();

    const record = controller.state.runs['run:run-1'];
    expect(record.status).toBe('succeeded');
    expect(record.steps.map((step) => step.key)).toEqual([
      'tc-search',
      'tc-parse',
    ]);
    expect(controller.state.stats.toolCompletions).toBe(2);
    expect(controller.state.stats.finished).toBe(1);
    expect(loadSnapshot).toHaveBeenCalledTimes(1);
    controller.stop();
  });

  it('keeps the newer terminal state when end is delivered before the tools', () => {
    const controller = new RunLiveSyncController({
      loadSnapshot: vi.fn(async () => undefined),
      userId: 'u-a',
    });
    controller.start();
    controller.setHealth('healthy');

    const [start, tool1, tool2, end] = runEvents();
    controller.handleEvent(start);
    controller.handleEvent(end);
    // Reordered delivery: both tool completions are older than the end id.
    controller.handleEvent(tool2);
    controller.handleEvent(tool1);

    const record = controller.state.runs['run:run-1'];
    expect(record.status).toBe('succeeded');
    expect(record.steps).toHaveLength(0);
    expect(controller.state.stats.toolCompletions).toBe(0);
    expect(controller.state.stats.succeeded).toBe(1);
    controller.stop();
  });
});

describe('disconnect / reconnect sequence: polling counts and stop', () => {
  beforeEach(() => {
    vi.useFakeTimers();
  });
  afterEach(() => {
    vi.useRealTimers();
  });

  it('short-polls while down, gap-fills once on recovery and stops', async () => {
    const loadSnapshot = vi.fn(async () => undefined);
    const controller = new RunLiveSyncController({
      loadSnapshot,
      userId: 'u-a',
      intervalMs: 1_000,
    });

    controller.start();
    await flushMicrotasks();
    expect(loadSnapshot).toHaveBeenCalledTimes(1);

    controller.setHealth('healthy');
    controller.handleEvent(runEvents()[0]);
    expect(loadSnapshot).toHaveBeenCalledTimes(1);

    // Connection drops: an immediate short poll starts the fallback loop.
    controller.setHealth('unhealthy');
    await flushMicrotasks();
    expect(controller.isPolling).toBe(true);
    expect(loadSnapshot).toHaveBeenCalledTimes(2);
    expect(controller.counts.fallbackPolls).toBe(1);

    // Three interval ticks -> three more snapshot requests.
    for (let i = 0; i < 3; i += 1) {
      await vi.advanceTimersByTimeAsync(1_000);
    }
    expect(loadSnapshot).toHaveBeenCalledTimes(5);
    expect(controller.counts.fallbackPolls).toBe(4);

    // A reconnect attempt frame (connecting) must not restart/double the loop.
    controller.setHealth('connecting');
    await vi.advanceTimersByTimeAsync(1_000);
    expect(loadSnapshot).toHaveBeenCalledTimes(6); // one more interval tick
    expect(controller.isPolling).toBe(true);

    // Recovery: stop the timer and issue exactly one gap-fill.
    controller.setHealth('healthy');
    await flushMicrotasks();
    expect(controller.isPolling).toBe(false);
    expect(controller.counts.gapFills).toBe(1);
    expect(loadSnapshot).toHaveBeenCalledTimes(7);

    // Long after recovery, no further polls.
    await vi.advanceTimersByTimeAsync(10_000);
    expect(loadSnapshot).toHaveBeenCalledTimes(7);
    expect(vi.getTimerCount()).toBe(0);

    // Replayed missed events after reconnect still apply in order and cost
    // no snapshot requests beyond the gap-fill.
    for (const event of runEvents().slice(1)) controller.handleEvent(event);
    const record = controller.state.runs['run:run-1'];
    expect(record.status).toBe('succeeded');
    expect(record.steps.map((step) => step.key)).toEqual([
      'tc-search',
      'tc-parse',
    ]);
    expect(loadSnapshot).toHaveBeenCalledTimes(7);

    controller.stop();
  });

  it('uses the exported short fallback cadence by default', () => {
    expect(FALLBACK_POLL_MS).toBeGreaterThan(0);
    expect(FALLBACK_POLL_MS).toBeLessThanOrEqual(10_000);
  });
});

describe('user isolation', () => {
  it('never applies envelopes addressed to another user', () => {
    const loadA = vi.fn(async () => undefined);
    const loadB = vi.fn(async () => undefined);
    const onUpdateA = vi.fn();
    const userA = new RunLiveSyncController({
      loadSnapshot: loadA,
      userId: 'u-a',
      onUpdate: onUpdateA,
    });
    const userB = new RunLiveSyncController({
      loadSnapshot: loadB,
      userId: 'u-b',
    });
    userA.start();
    userB.start();
    userA.setHealth('healthy');
    userB.setHealth('healthy');

    // The same scripted stream is tagged for user b; controller A (the
    // authenticated user a) must ignore every envelope.
    for (const event of runEvents('u-b')) {
      expect(userA.handleEvent(event)).toBeNull();
      expect(userB.handleEvent(event)).not.toBeNull();
    }

    expect(userA.state.runs).toEqual({});
    expect(userA.state.stats).toMatchObject({ started: 0, toolCompletions: 0 });
    expect(onUpdateA).not.toHaveBeenCalled();

    const recordB = userB.state.runs['run:run-1'];
    expect(recordB).toBeDefined();
    expect(recordB.ownerUserId).toBe('u-b');
    expect(recordB.status).toBe('succeeded');

    // A controller without a configured user relies on the transport scoping
    // and applies the stream as delivered.
    const transport = new RunLiveSyncController({
      loadSnapshot: vi.fn(async () => undefined),
    });
    transport.start();
    expect(transport.handleEvent(runEvents('u-a')[0])).not.toBeNull();
    transport.stop();
    userA.stop();
    userB.stop();
  });
});
