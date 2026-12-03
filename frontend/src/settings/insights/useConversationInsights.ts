import { useCallback, useEffect, useRef, useState } from 'react';
import { useSelector } from 'react-redux';

import userService from '../../api/services/userService';
import { selectToken } from '../../preferences/preferenceSlice';
import { applyInsightsDelta } from '../../runLive/pagePatches';
import {
  useConnectionFallback,
  useRunLiveUpdates,
} from '../../runLive/useRunLive';
import type { ConversationInsights } from '../types';
import {
  insightsState,
  type InsightsFetchStatus,
  type InsightsState,
} from './format';

/**
 * How often the page asks again while the sweep is still labelling the
 * window. The sweep runs every few minutes, so a minute keeps the progress
 * bar and the partial figures close behind it without asking for nothing.
 */
export const INSIGHTS_REFRESH_MS = 60_000;

/** The states the sweep is still working through, so worth asking again. */
const STILL_LABELLING: InsightsState[] = ['analyzing', 'partial'];

/** One read of the window's insights; rejects unless it succeeded. */
async function fetchInsights(
  agentId: string | undefined,
  filter: string,
  token: string | null,
): Promise<ConversationInsights> {
  const response = await userService.getConversationInsights(
    { api_key_id: agentId, filter_option: filter },
    token,
  );
  if (!response.ok) throw new Error('conversation insights');
  const body: ConversationInsights = await response.json();
  if (!body?.success) throw new Error('conversation insights');
  return body;
}

/**
 * The window's conversation insights (POST /api/get_conversation_insights),
 * fetched once when the agent or the time filter changes (the snapshot).
 *
 * After the snapshot, the current user's ordered run event stream updates
 * the figures incrementally: lifecycle events may carry additive coverage
 * deltas (``payload.insights.coverage``), applied through the same ordering
 * and duplicate guards as the run records, so a repeated or out-of-order
 * event cannot move the statistics backwards.
 *
 * While the sweep is still labelling the window (``analyzing`` or
 * ``partial``) it also asks again every ``INSIGHTS_REFRESH_MS``, and as soon
 * as a hidden tab comes back, until the window is labelled. Those refreshes
 * are quiet: the current figures stay on screen until the new ones arrive,
 * and a failed refresh keeps them (the next period tries again).
 *
 * Independently of the labelling sweep, the shared connection fallback
 * short-polls while the SSE stream is unhealthy and runs one gap-fill read
 * when it recovers; the timer stops on recovery.
 *
 * Args:
 *   agentId: The agent's id, or nothing for the whole account.
 *   filter: The page's time filter (`last_30_days`).
 *
 * Returns:
 *   The fetch status, the response once it is `ready`, and `retry`.
 */
export function useConversationInsights(
  agentId: string | undefined,
  filter: string,
) {
  const token = useSelector(selectToken);
  const [state, setState] = useState<{
    status: InsightsFetchStatus;
    data: ConversationInsights | null;
  }>({ status: 'loading', data: null });
  const [reloadKey, setReloadKey] = useState(0);
  // A response lands only if no newer request was issued meanwhile, so a
  // slow answer for an old filter can't replace the current one.
  const requestId = useRef(0);

  useEffect(() => {
    const id = ++requestId.current;
    setState({ status: 'loading', data: null });
    fetchInsights(agentId, filter, token)
      .then((body) => {
        if (id === requestId.current) setState({ status: 'ready', data: body });
      })
      .catch(() => {
        if (id === requestId.current) setState({ status: 'error', data: null });
      });
  }, [agentId, filter, token, reloadKey]);

  /** Quiet refresh: keeps the figures on screen; a stale answer is dropped. */
  const quietRefresh = useCallback(() => {
    const id = ++requestId.current;
    fetchInsights(agentId, filter, token)
      .then((body) => {
        if (id === requestId.current) setState({ status: 'ready', data: body });
      })
      .catch(() => {
        // Keep the figures on screen; the next period / reconnect tries again.
      });
  }, [agentId, filter, token]);

  const labelling = STILL_LABELLING.includes(
    insightsState(state.status, state.data),
  );

  useEffect(() => {
    if (!labelling) return;
    const refresh = () => {
      if (document.hidden) return;
      quietRefresh();
    };
    const timer = window.setInterval(refresh, INSIGHTS_REFRESH_MS);
    document.addEventListener('visibilitychange', refresh);
    return () => {
      window.clearInterval(timer);
      document.removeEventListener('visibilitychange', refresh);
    };
  }, [labelling, quietRefresh]);

  // Outage-only polling + reconnect gap-fill for the Insights snapshot.
  useConnectionFallback(quietRefresh);

  // Incremental statistics from the ordered run event stream. The kernel
  // already dropped duplicates and stale-ordered events before this fires.
  useRunLiveUpdates((update) => {
    const delta = update.insightsDelta;
    if (!delta?.coverage) return;
    // An agent page only takes deltas attributed to that agent; the account
    // page (no agentId) takes every scoped delta.
    if (agentId && update.run.agentId && update.run.agentId !== agentId) {
      return;
    }
    setState((prev) =>
      prev.data
        ? { ...prev, data: applyInsightsDelta(prev.data, delta) }
        : prev,
    );
  });

  const retry = useCallback(() => setReloadKey((key) => key + 1), []);
  return { ...state, retry };
}
