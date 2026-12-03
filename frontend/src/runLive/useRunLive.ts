import { useEffect, useRef } from 'react';
import { useSelector } from 'react-redux';

import type { PushHealth } from '../notifications/notificationsSlice';
import { ConnectionFallback } from './syncController';
import { selectLastRunUpdate } from './runLiveSlice';
import type { RunUpdate } from './contract';

/** Raw SSE health (the boolean selector already exists for other surfaces). */
export const selectRunStreamHealth = (state: {
  notifications?: { health?: PushHealth };
}): PushHealth | undefined => state.notifications?.health;

export interface UseConnectionFallbackOptions {
  /** Whether the page has live content to keep fresh (default: always). */
  active?: boolean;
  /** Fallback poll cadence while the stream is down (ms). */
  intervalMs?: number;
}

/**
 * Drive a page's snapshot refresh from the global event stream health.
 *
 * The supplied ``refresh`` is called:
 * - immediately and on a short interval while health is ``unhealthy``
 *   (``connecting`` between reconnect attempts keeps the loop alive);
 * - once as a gap-fill when health returns to ``healthy`` after an outage.
 *
 * When the stream is healthy the hook starts no timer, so a page driven by
 * event patches issues no periodic requests. The callback is read through a
 * ref, so a refresh closure that captures a renewed token or latest filter
 * always runs the newest version.
 *
 * Args:
 *   refresh: The page's snapshot/refresh read.
 *   options: ``active`` gate and optional interval.
 */
export function useConnectionFallback(
  refresh: () => void,
  options: UseConnectionFallbackOptions = {},
): void {
  const health = useSelector(selectRunStreamHealth);
  const active = options.active ?? true;
  const intervalMs = options.intervalMs;

  const refreshRef = useRef(refresh);
  refreshRef.current = refresh;

  const machineRef = useRef<ConnectionFallback | null>(null);
  if (machineRef.current === null) {
    machineRef.current = new ConnectionFallback({
      intervalMs,
      onPoll: () => refreshRef.current(),
    });
  }

  useEffect(() => {
    const machine = machineRef.current;
    return () => machine?.dispose();
  }, []);

  useEffect(() => {
    machineRef.current?.setActive(active);
  }, [active]);

  useEffect(() => {
    machineRef.current?.setHealth(health);
  }, [health]);
}

/**
 * Subscribe a page to accepted run-live updates and apply each one once.
 *
 * The global ``runLive`` slice ingests every SSE envelope with ordering and
 * dedup guards; this hook delivers only the accepted updates to the page's
 * patch callback. Replayed/duplicate/stale envelopes never reach the callback
 * twice (the kernel suppresses them and the ref keys the applied update).
 *
 * Args:
 *   onUpdate: Page-specific adapter that patches its snapshot/view state.
 */
export function useRunLiveUpdates(onUpdate: (update: RunUpdate) => void): void {
  // The selector normally returns the kernel's last update; tests that
  // blanket-mock react-redux's useSelector may return an arbitrary value, so
  // validate the shape before touching it.
  const lastUpdate = useSelector(selectLastRunUpdate) as unknown;
  const appliedRef = useRef<Set<string>>(new Set());
  const callbackRef = useRef(onUpdate);
  callbackRef.current = onUpdate;

  useEffect(() => {
    if (!lastUpdate || typeof lastUpdate !== 'object') return;
    const update = lastUpdate as RunUpdate;
    if (
      !update.key ||
      !Array.isArray(update.order) ||
      typeof update.eventType !== 'string'
    ) {
      return;
    }
    const key =
      update.eventId ??
      `${update.key}:${update.order.join('-')}:${update.eventType}`;
    if (appliedRef.current.has(key)) return;
    appliedRef.current.add(key);
    // Keep the dedup set bounded for a long-lived page.
    if (appliedRef.current.size > 500) {
      const first = appliedRef.current.values().next().value;
      if (first) appliedRef.current.delete(first);
    }
    callbackRef.current(update);
  }, [lastUpdate]);
}
