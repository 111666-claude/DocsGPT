import { act, useState } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { configureStore } from '@reduxjs/toolkit';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import type { SSEEvent } from '../notifications/notificationsSlice';
import {
  sseHealthChanged,
  sseEventReceived,
} from '../notifications/notificationsSlice';
import notificationsReducer from '../notifications/notificationsSlice';
import runLiveReducer from './runLiveSlice';
import Logs from '../settings/Logs';
import type { LogData } from '../settings/types';

/**
 * Page-level verification of the task's fixed sequence against the real
 * Settings/Agent Logs page:
 *
 *   start → tool completed → tool completed → end
 *
 * asserting the rendered order, that the initial snapshot is the only Logs
 * request while the stream stays healthy, and that an event for another
 * agent (the active filter/scope) never paints a row. The controller-level
 * disconnect/reconnect request counts and cross-user isolation live in
 * `runLiveSequence.test.ts`.
 *
 * The react-redux module is mocked to delegate to a real RTK store (the same
 * harness style as `settings/Logs.test.tsx`), so dispatched SSE actions flow
 * through the real `runLive` reducer while the page's selectors read it.
 */

const holder = vi.hoisted(() => ({
  store: null as unknown as ReturnType<typeof configureStore>,
}));

vi.mock('react-redux', () => ({
  useSelector: (selector: (state: unknown) => unknown) =>
    selector(holder.store.getState()),
}));

vi.mock('react-i18next', () => ({
  useTranslation: () => ({ t: (key: string) => key, i18n: { language: 'en' } }),
}));

// The loader's 250ms hide delay would outlast the test.
vi.mock('../hooks', async (importOriginal) => ({
  ...(await importOriginal<typeof import('../hooks')>()),
  useLoaderState: (initial: boolean) => useState(initial),
}));

vi.mock('../hooks/useLoadMore', () => ({
  useScrollSentinel: () => vi.fn(),
}));

vi.mock('../drafter/useDrafterConfig', () => ({
  useDrafterConfig: () => null,
}));
vi.mock('../settings/traces/TraceSheet', () => ({ default: () => null }));
vi.mock('../components/CopyButton', () => ({ default: () => null }));

const getLogs = vi.fn();
vi.mock('../api/services/userService', () => ({
  default: { getLogs: (...args: unknown[]) => getLogs(...args) },
}));

Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });

const T = Date.UTC(2026, 11, 3, 10, 0, 0);
const iso = (ms: number) => new Date(ms).toISOString();

const serverRow: LogData = {
  id: 'server-1',
  action: 'stream_answer',
  level: 'info',
  user: 'u-a',
  question: 'An older finished answer',
  timestamp: '2026-12-01T09:00:00.000Z',
  event_type: 'chat',
};

function sequenceEvents(): SSEEvent[] {
  return [
    {
      id: `${T}-0`,
      type: 'run.started',
      user_id: 'u-a',
      ts: iso(T),
      payload: {
        run_id: 'run-1',
        agent_id: 'agent-1',
        kind: 'chat',
        title: 'Quarterly carrier report',
        started_at: iso(T),
        log_id: 'log-run-1',
      },
    },
    {
      id: `${T + 1_000}-0`,
      type: 'run.tool_completed',
      user_id: 'u-a',
      ts: iso(T + 1_000),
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
      user_id: 'u-a',
      ts: iso(T + 2_000),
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
      user_id: 'u-a',
      ts: iso(T + 3_000),
      payload: {
        run_id: 'run-1',
        agent_id: 'agent-1',
        kind: 'chat',
        status: 'succeeded',
        finished_at: iso(T + 3_000),
      },
    },
  ];
}

describe('Logs page driven by the user event stream', () => {
  let container: HTMLDivElement;
  let root: Root;

  beforeEach(() => {
    holder.store = configureStore({
      reducer: {
        runLive: runLiveReducer,
        notifications: notificationsReducer,
        preference: (state = { token: 'token' }) => state,
        activity: (state = { now: null, revision: 0 }) => state,
      },
    });
    holder.store.dispatch(sseHealthChanged('healthy'));
    getLogs.mockReset();
    getLogs.mockResolvedValue({
      ok: true,
      json: async () => ({ logs: [serverRow], has_more: false, tag_names: {} }),
    });
    container = document.createElement('div');
    document.body.appendChild(container);
    root = createRoot(container);
  });

  afterEach(() => {
    act(() => root.unmount());
    container.remove();
  });

  const renderPage = async () => {
    await act(async () => {
      root.render(
        <MemoryRouter>
          <Logs agentId="agent-1" />
        </MemoryRouter>,
      );
    });
  };

  const rerender = async () => {
    await act(async () => {
      root.render(
        <MemoryRouter>
          <Logs agentId="agent-1" />
        </MemoryRouter>,
      );
    });
  };

  const dispatchAndRender = async (event: SSEEvent) => {
    await act(async () => {
      holder.store.dispatch(sseEventReceived(event));
    });
    await rerender();
  };

  it('shows the fixed sequence in order with one snapshot request and keeps the agent filter', async () => {
    await renderPage();
    // Snapshot first: exactly the initial page-1 request.
    expect(getLogs).toHaveBeenCalledTimes(1);
    expect(getLogs.mock.calls[0][0]).toMatchObject({
      page: 1,
      api_key_id: 'agent-1',
    });
    expect(container.querySelector('[data-log-id="server-1"]')).not.toBeNull();

    const [start, tool1, tool2, end] = sequenceEvents();

    // Start: the running row appears immediately, no extra request.
    await dispatchAndRender(start);
    const liveRow = container.querySelector<HTMLElement>(
      '[data-log-id="log-run-1"]',
    );
    expect(liveRow).not.toBeNull();
    expect(liveRow?.textContent).toContain('Quarterly carrier report');
    expect(liveRow?.textContent).toContain('settings.logs.running');
    expect(getLogs).toHaveBeenCalledTimes(1);

    // Tool completions patch the same row; expand it to read the steps.
    await dispatchAndRender(tool1);
    await dispatchAndRender(tool2);
    const rowAfterTools = container.querySelector<HTMLElement>(
      '[data-log-id="log-run-1"]',
    )!;
    const toggle = rowAfterTools.querySelector<HTMLButtonElement>(
      'button[aria-expanded]',
    )!;
    await act(async () => {
      toggle.click();
    });
    const expandedText = rowAfterTools.textContent ?? '';
    expect(expandedText).toContain('Web search');
    expect(expandedText).toContain('Parse document');
    // Fixed display order of the two tool steps in the JSON detail block.
    expect(expandedText.indexOf('Web search')).toBeLessThan(
      expandedText.indexOf('Parse document'),
    );
    expect(getLogs).toHaveBeenCalledTimes(1);

    // End: the running marker disappears; the row keeps its tool history.
    await dispatchAndRender(end);
    const endedRow = container.querySelector<HTMLElement>(
      '[data-log-id="log-run-1"]',
    )!;
    expect(endedRow.textContent).not.toContain('settings.logs.running');
    expect(endedRow.textContent).toContain('Web search');
    expect(endedRow.textContent).toContain('Parse document');
    expect(getLogs).toHaveBeenCalledTimes(1);

    // Duplicate end replay changes nothing and costs no request.
    await dispatchAndRender(end);
    expect(
      container.querySelectorAll('[data-log-id="log-run-1"]'),
    ).toHaveLength(1);
    expect(getLogs).toHaveBeenCalledTimes(1);

    // An event for a different agent is outside this page's filter/scope and
    // must not insert a row (permissions/filters stay effective).
    const foreign: SSEEvent = {
      id: `${T + 4_000}-0`,
      type: 'run.started',
      user_id: 'u-a',
      payload: {
        run_id: 'foreign-run',
        agent_id: 'agent-2',
        kind: 'chat',
        title: 'Foreign agent run',
        started_at: iso(T + 4_000),
        log_id: 'foreign-log',
      },
    };
    await dispatchAndRender(foreign);
    expect(container.querySelector('[data-log-id="foreign-log"]')).toBeNull();
    expect(container.textContent).not.toContain('Foreign agent run');
    expect(getLogs).toHaveBeenCalledTimes(1);
  });
});
