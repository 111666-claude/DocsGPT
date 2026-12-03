import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { configureStore } from '@reduxjs/toolkit';
import { Provider } from 'react-redux';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import type { SSEEvent } from '../../notifications/notificationsSlice';
import { sseEventReceived } from '../../notifications/notificationsSlice';
import notificationsReducer from '../../notifications/notificationsSlice';
import runLiveReducer from '../../runLive/runLiveSlice';
import type { ConversationInsights } from '../types';
import { useConversationInsights } from './useConversationInsights';

const getConversationInsights = vi.hoisted(() => vi.fn());
vi.mock('../../api/services/userService', () => ({
  default: { getConversationInsights },
}));

Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });

const body = (overrides: Partial<ConversationInsights['coverage']> = {}) =>
  ({
    success: true,
    available: true,
    enabled: true,
    coverage: {
      turns: 10,
      labelled_turns: 10,
      replies: 10,
      labelled_replies: 10,
      conversations: 4,
      labelled_conversations: 4,
      unlabelled_recent_turns: 0,
      unlabelled_older_turns: 0,
      ...overrides,
    },
    totals: {},
    series: [],
  }) as unknown as ConversationInsights;

const respond = (payload: unknown) =>
  Promise.resolve({ ok: true, json: () => Promise.resolve(payload) });

const T = Date.UTC(2026, 11, 3, 10, 0, 0);

function finishedEvent(
  agentId: string | null,
  id: string,
  delta?: Record<string, number>,
): SSEEvent {
  return {
    id,
    type: 'run.finished',
    user_id: 'u-a',
    ts: new Date(T).toISOString(),
    payload: {
      run_id: `run-${id}`,
      ...(agentId ? { agent_id: agentId } : {}),
      kind: 'chat',
      status: 'succeeded',
      finished_at: new Date(T).toISOString(),
      ...(delta ? { insights: { coverage: delta } } : {}),
    },
  };
}

describe('useConversationInsights incremental stats from the event stream', () => {
  let container: HTMLDivElement;
  let root: Root;
  let store: ReturnType<typeof configureStore>;
  let seen: ReturnType<typeof useConversationInsights>;

  function Probe({ agentId }: { agentId?: string }) {
    seen = useConversationInsights(agentId, 'last_30_days');
    return null;
  }

  beforeEach(() => {
    getConversationInsights.mockReset();
    getConversationInsights.mockResolvedValue(respond(body()));
    store = configureStore({
      reducer: {
        runLive: runLiveReducer,
        notifications: notificationsReducer,
        preference: (state = { token: 't' }) => state,
      },
    });
    container = document.createElement('div');
    document.body.appendChild(container);
    root = createRoot(container);
  });

  afterEach(() => {
    act(() => root.unmount());
    container.remove();
  });

  const mount = async (agentId?: string) => {
    await act(async () => {
      root.render(
        <Provider store={store}>
          <Probe agentId={agentId} />
        </Provider>,
      );
    });
  };

  it('applies agent-scoped stat deltas in order with one snapshot request', async () => {
    await mount('agent-1');
    expect(seen.status).toBe('ready');
    expect(seen.data?.coverage.turns).toBe(10);
    expect(getConversationInsights).toHaveBeenCalledTimes(1);

    // A finished run for this agent adds one turn and one reply incrementally.
    await act(async () => {
      store.dispatch(
        sseEventReceived(
          finishedEvent('agent-1', `${T + 3000}-0`, { turns: 1, replies: 1 }),
        ),
      );
    });
    expect(seen.data?.coverage.turns).toBe(11);
    expect(seen.data?.coverage.replies).toBe(11);

    // Duplicate replay is suppressed by the kernel and does not double-count.
    await act(async () => {
      store.dispatch(
        sseEventReceived(
          finishedEvent('agent-1', `${T + 3000}-0`, { turns: 1, replies: 1 }),
        ),
      );
    });
    expect(seen.data?.coverage.turns).toBe(11);

    // A delta attributed to another agent is filtered by the page's agent scope.
    await act(async () => {
      store.dispatch(
        sseEventReceived(
          finishedEvent('agent-2', `${T + 4000}-0`, { turns: 5 }),
        ),
      );
    });
    expect(seen.data?.coverage.turns).toBe(11);

    // A newer event with another delta applies once.
    await act(async () => {
      store.dispatch(
        sseEventReceived(
          finishedEvent('agent-1', `${T + 5000}-0`, { turns: 1 }),
        ),
      );
    });
    expect(seen.data?.coverage.turns).toBe(12);

    // The healthy stream never triggers another insights fetch.
    expect(getConversationInsights).toHaveBeenCalledTimes(1);
  });

  it('applies unattributed deltas on the account-wide page', async () => {
    await mount(undefined);
    expect(seen.data?.coverage.conversations).toBe(4);
    await act(async () => {
      store.dispatch(
        sseEventReceived(
          finishedEvent(null, `${T + 3000}-0`, { conversations: 1 }),
        ),
      );
    });
    expect(seen.data?.coverage.conversations).toBe(5);
    expect(getConversationInsights).toHaveBeenCalledTimes(1);
  });
});
