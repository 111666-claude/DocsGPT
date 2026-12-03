import { describe, expect, it } from 'vitest';

import type { SSEEvent } from '../notifications/notificationsSlice';
import { normalizeRunEvent } from './normalize';
import {
  createRunLiveState,
  ingestEnvelope,
  selectLiveRunsForScope,
} from './runLiveSlice';
import {
  applyInsightsDelta,
  logRowMatchesFilters,
  mergeRunningWithLive,
  patchLogsPagesWithUpdate,
} from './pagePatches';
import type { RunUpdate } from './contract';
import type { ConversationInsights, LogData } from '../settings/types';

const event = (
  type: string,
  payload: Record<string, unknown>,
  id = '1000-0',
): SSEEvent => ({ id, type, user_id: 'u-a', payload }) as SSEEvent;

describe('normalizeRunEvent — backend vocabulary', () => {
  it('maps a chat answer start/finish to one chat run key', () => {
    const start = normalizeRunEvent(
      event('message.started', { conversation_id: 'c1', message_id: 'm1' }),
    );
    expect(start?.key).toBe('chat:c1');
    expect(start?.phase).toBe('started');
    expect(start?.run.status).toBe('running');
    expect(start?.counters?.started).toBe(true);

    const end = normalizeRunEvent(
      event(
        'message.finished',
        { conversation_id: 'c1', message_id: 'm1' },
        '1002-0',
      ),
    );
    expect(end?.key).toBe('chat:c1');
    expect(end?.phase).toBe('finished');
    expect(end?.run.status).toBe('succeeded');
    expect(end?.counters?.finished).toBe('succeeded');
  });

  it('maps webhook markers with their running flag', () => {
    const on = normalizeRunEvent(
      event('activity.updated', {
        kind: 'webhook',
        run_id: 'w9',
        running: true,
      }),
    );
    expect(on?.key).toBe('webhook:w9');
    expect(on?.phase).toBe('started');
    const off = normalizeRunEvent(
      event(
        'activity.updated',
        { kind: 'webhook', run_id: 'w9', running: false },
        '1001-0',
      ),
    );
    expect(off?.phase).toBe('finished');
    expect(off?.run.status).toBe('succeeded');
  });

  it('maps schedule run outcomes including skipped as terminal cancelled', () => {
    const start = normalizeRunEvent(
      event('schedule.run.started', {
        run_id: 's1',
        schedule_id: 'sch1',
        agent_id: 'a1',
      }),
    );
    expect(start?.key).toBe('schedule:s1');
    expect(start?.run.agentId).toBe('a1');

    const failed = normalizeRunEvent(
      event(
        'schedule.run.failed',
        { run_id: 's1', status: 'failed' },
        '1002-0',
      ),
    );
    expect(failed?.counters?.finished).toBe('failed');

    const skipped = normalizeRunEvent(
      event('schedule.run.skipped', { run_id: 's2' }, '1003-0'),
    );
    expect(skipped?.run.status).toBe('cancelled');
  });

  it('maps workflow steps to ordered progress updates', () => {
    const update = normalizeRunEvent(
      event('workflow.run.step', {
        workflow_run_id: 'wr1',
        workflow_id: 'wf1',
        progress: {
          done: 2,
          total: 5,
          current: {
            node_id: 'n3',
            title: 'Draft',
            type: 'agent',
            started_at: '2026-12-03T10:00:00Z',
          },
        },
      }),
    );
    expect(update?.key).toBe('workflow:wr1');
    expect(update?.step?.key).toBe('n3');
    expect(update?.step?.index).toBe(2);
    expect(update?.run.progress).toEqual({
      done: 2,
      total: 5,
      currentTitle: 'Draft',
    });
  });

  it('maps background job statuses and tool names', () => {
    const working = normalizeRunEvent(
      event('job.updated', {
        job_id: 'j1',
        status: 'working',
        tool_name: 'shell',
        tool_label: 'Shell',
      }),
    );
    expect(working?.key).toBe('job:j1');
    expect(working?.step?.name).toBe('Shell');
    const done = normalizeRunEvent(
      event('job.updated', { job_id: 'j1', status: 'completed' }, '1001-0'),
    );
    expect(done?.phase).toBe('finished');
    expect(done?.counters?.finished).toBe('succeeded');
    const lost = normalizeRunEvent(
      event('job.updated', { job_id: 'j2', status: 'lost' }, '1002-0'),
    );
    expect(lost?.run.status).toBe('failed');
  });

  it('returns null for unknown or incomplete envelopes', () => {
    expect(normalizeRunEvent(event('notification.created', {}))).toBeNull();
    expect(normalizeRunEvent(event('run.started', {}))).toBeNull();
    expect(normalizeRunEvent({ type: 'x' } as SSEEvent)).toBeNull();
  });
});

describe('runLive kernel scoping', () => {
  it('filters another user at ingestion and at the selector', () => {
    const state = createRunLiveState();
    // The envelope's transport-level owner is the stream's authenticated user.
    const foreign = {
      ...event('run.started', { run_id: 'r-b' }),
      user_id: 'u-b',
    } as SSEEvent;
    expect(ingestEnvelope(state, foreign, 'u-a')).toBeNull();
    expect(state.runs).toEqual({});

    ingestEnvelope(
      state,
      event('run.started', { run_id: 'r-a' }, '1000-0'),
      'u-a',
    );
    // No configured user means the transport scoping is trusted.
    ingestEnvelope(
      state,
      event('run.started', { run_id: 'r-c' }, '1001-0'),
      null,
    );
    // Agent-attributed records filter strictly; unattributed records are left
    // to the page adapter's stricter row-level scope check.
    ingestEnvelope(
      state,
      event('run.started', { run_id: 'r-a1', agent_id: 'agent-1' }, '1002-0'),
      'u-a',
    );
    ingestEnvelope(
      state,
      event('run.started', { run_id: 'r-a2', agent_id: 'agent-2' }, '1003-0'),
      'u-a',
    );

    const scoped = selectLiveRunsForScope(
      { runLive: state },
      { userId: 'u-a' },
    );
    expect(scoped.map((r) => r.id).sort()).toEqual([
      'r-a',
      'r-a1',
      'r-a2',
      'r-c',
    ]);

    const forAgent1 = selectLiveRunsForScope(
      { runLive: state },
      { agentId: 'agent-1' },
    ).map((r) => r.id);
    expect(forAgent1).toContain('r-a1');
    expect(forAgent1).not.toContain('r-a2');
  });
});

describe('Logs adapter', () => {
  const startUpdate = (overrides: Partial<RunUpdate> = {}): RunUpdate => ({
    eventId: '1000-0',
    eventType: 'run.started',
    order: [1_796_000_000_000, 0, 0],
    ownerUserId: 'u-a',
    workspaceId: 'personal',
    phase: 'started',
    key: 'run:run-1',
    run: {
      id: 'run-1',
      kind: 'chat',
      title: 'Carrier report',
      agentId: 'agent-1',
      status: 'running',
      startedAt: '2026-12-03T10:00:00.000Z',
      logId: 'log-run-1',
    },
    counters: { started: true },
    ...overrides,
  });

  const toolUpdate = (key = 'tc-1', index = 0): RunUpdate =>
    startUpdate({
      eventId: '1001-0',
      order: [1_796_000_001_000, 0, 0],
      eventType: 'run.tool_completed',
      phase: 'step',
      counters: { toolCompleted: true },
      step: {
        key,
        name: 'Web search',
        status: 'completed',
        index,
        order: [1_796_000_001_000, 0, 0],
        durationMs: 10,
      },
      run: { ...startUpdate().run, status: 'running' },
    });

  const endUpdate = (): RunUpdate =>
    startUpdate({
      eventId: '1002-0',
      order: [1_796_000_002_000, 0, 0],
      eventType: 'run.finished',
      phase: 'finished',
      counters: { finished: 'succeeded' },
      run: {
        ...startUpdate().run,
        status: 'succeeded',
        finishedAt: '2026-12-03T10:00:02.000Z',
      },
    });

  it('inserts a live running row into page 1 and updates it through tool and end', () => {
    let pages: Record<number, LogData[]> = { 1: [] };
    pages = patchLogsPagesWithUpdate(pages, startUpdate(), {
      level: 'all',
      type: 'all',
      search: '',
      label: null,
      conversation: null,
    });
    expect(pages[1]).toHaveLength(1);
    expect(pages[1][0]).toMatchObject({
      id: 'log-run-1',
      running: true,
      question: 'Carrier report',
    });

    pages = patchLogsPagesWithUpdate(pages, toolUpdate(), {
      level: 'all',
      type: 'all',
      search: '',
      label: null,
      conversation: null,
    });
    expect(pages[1][0].tool_calls).toHaveLength(1);
    expect(pages[1][0].tool_calls?.[0]).toMatchObject({
      id: 'tc-1',
      name: 'Web search',
    });

    // A second tool appends in sequence.
    pages = patchLogsPagesWithUpdate(pages, toolUpdate('tc-2', 1), {
      level: 'all',
      type: 'all',
      search: '',
      label: null,
      conversation: null,
    });
    expect(
      pages[1][0].tool_calls?.map((c) => (c as Record<string, unknown>).id),
    ).toEqual(['tc-1', 'tc-2']);

    pages = patchLogsPagesWithUpdate(pages, endUpdate(), {
      level: 'all',
      type: 'all',
      search: '',
      label: null,
      conversation: null,
    });
    expect(pages[1][0].running).toBe(false);
    expect(pages[1][0].status).toBe('succeeded');
    // Tool calls survive the end patch.
    expect(pages[1][0].tool_calls).toHaveLength(2);
  });

  it('keeps filter and agent scope effective', () => {
    const pages: Record<number, LogData[]> = { 1: [] };
    // Agent-scoped page ignores another agent's run.
    expect(
      patchLogsPagesWithUpdate(pages, startUpdate(), {
        agentId: 'agent-2',
        level: 'all',
        type: 'all',
        search: '',
        label: null,
        conversation: null,
      }),
    ).toBe(pages);

    // Type filter excludes a chat run when the page shows workflows only.
    expect(
      patchLogsPagesWithUpdate(pages, startUpdate(), {
        level: 'all',
        type: 'workflow',
        search: '',
        label: null,
        conversation: null,
      }),
    ).toBe(pages);

    // Search that does not match excludes it.
    expect(
      patchLogsPagesWithUpdate(pages, startUpdate(), {
        level: 'all',
        type: 'all',
        search: 'zzz-no-match',
        label: null,
        conversation: null,
      }),
    ).toBe(pages);

    // A matching search inserts it.
    const patched = patchLogsPagesWithUpdate(pages, startUpdate(), {
      level: 'all',
      type: 'all',
      search: 'carrier',
      label: null,
      conversation: null,
    });
    expect(patched[1]).toHaveLength(1);
  });

  it('merges a live update into an existing server row by conversation id', () => {
    const serverRow: LogData = {
      id: 'server-log-1',
      action: 'stream_answer',
      level: 'info',
      user: 'u-a',
      question: 'Carrier report',
      timestamp: '2026-12-03 10:00:00',
      event_type: 'chat',
      running: true,
      agent_id: 'agent-1',
      conversation_id: 'c-live',
    };
    const update = startUpdate({
      run: { ...startUpdate().run, logId: null, conversationId: 'c-live' },
      key: 'chat:c-live',
    });
    const pages = patchLogsPagesWithUpdate({ 1: [serverRow] }, update, {
      level: 'all',
      type: 'all',
      search: '',
      label: null,
      conversation: null,
    });
    expect(pages[1][0].id).toBe('server-log-1'); // server identity preserved
    expect(pages[1][0].running).toBe(true);
    expect(
      logRowMatchesFilters(pages[1][0], {
        level: 'all',
        type: 'all',
        search: '',
        label: null,
        conversation: 'c-live',
      }),
    ).toBe(true);
  });
});

describe('Now overlay adapter', () => {
  it('patches a matching snapshot row and drops it on end; prepends fresh runs', () => {
    const snapshot = [
      { kind: 'chat', id: 'm1', conversation_id: 'c1', title: 'Old chat' },
    ] as never;
    const records = [
      {
        key: 'chat:c1',
        id: 'c1',
        kind: 'chat',
        status: 'running',
        workspaceId: 'personal',
        conversationId: 'c1',
        messageId: 'm1',
        order: [2, 0, 0],
        steps: [
          { key: 't1', name: 'Search', status: 'completed', order: [2, 0, 0] },
        ],
      },
      {
        key: 'run:fresh',
        id: 'fresh',
        kind: 'workflow',
        status: 'running',
        workspaceId: 'personal',
        order: [3, 0, 0],
        steps: [],
        progress: { done: 1, total: 3, currentTitle: 'Classify' },
      },
      {
        key: 'chat:ended',
        id: 'ended',
        kind: 'chat',
        status: 'succeeded',
        workspaceId: 'personal',
        conversationId: 'c-ended',
        order: [4, 0, 0],
        steps: [],
      },
      {
        key: 'run:team',
        id: 'team-run',
        kind: 'chat',
        status: 'running',
        workspaceId: 'team-9',
        order: [5, 0, 0],
        steps: [],
      },
    ] as never;

    const merged = mergeRunningWithLive(snapshot, records, 'personal');
    // Fresh personal run first (newest order), then patched snapshot row.
    expect(merged[0].id).toBe('fresh');
    expect(merged[0].workflow_progress?.current?.title).toBe('Classify');
    const patched = merged.find((item) => item.conversation_id === 'c1');
    expect(patched?.tool_label).toBe('Search');
    // The ended chat matched nothing in the snapshot (no c-ended row), so it
    // is not inserted as running; the foreign-workspace run is excluded.
    expect(merged.some((item) => item.conversation_id === 'c-ended')).toBe(
      false,
    );
    expect(merged.some((item) => item.id === 'team-run')).toBe(false);
    expect(merged).toHaveLength(2);
  });
});

describe('Insights delta adapter', () => {
  it('adds coverage deltas to the snapshot without mutating it', () => {
    const data = {
      success: true,
      coverage: { turns: 10, labelled_turns: 8, replies: 9 },
    } as unknown as ConversationInsights;
    const next = applyInsightsDelta(data, {
      coverage: { turns: 1, replies: 1, unlabelled_recent_turns: 1 },
    });
    expect(next.coverage.turns).toBe(11);
    expect(next.coverage.replies).toBe(10);
    expect(next.coverage.unlabelled_recent_turns).toBe(1);
    expect(data.coverage.turns).toBe(10);
    expect(applyInsightsDelta(data, null)).toBe(data);
  });
});
