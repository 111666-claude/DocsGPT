/**
 * Connection-fallback orchestration for the live pages.
 *
 * The global SSE client (``eventStreamClient``) owns the long-lived stream
 * and its own reconnect backoff; Redux mirrors its health as
 * ``connecting | healthy | unhealthy``. The pages' contract here is:
 *
 * - while the stream is healthy, events update records incrementally and no
 *   periodic snapshot request runs;
 * - once a failure is observed (``unhealthy``), a short polling loop asks for
 *   the page snapshot again, so a missed end/tool step still appears;
 * - ``connecting`` during a reconnect attempt keeps the loop alive;
 * - the moment health returns to ``healthy``, the loop stops immediately and
 *   one final gap-fill snapshot reconciles anything the replay missed.
 *
 * {@link ConnectionFallback} is the timer/state machine;
 * {@link RunLiveSyncController} additionally owns the run-live kernel and
 * counts every snapshot request, which is what the fixed sequence
 * verification asserts.
 */

import type { PushHealth } from '../notifications/notificationsSlice';
import type { SSEEvent } from '../notifications/notificationsSlice';
import { createRunLiveState, ingestEnvelope } from './runLiveSlice';
import type { RunLiveState, RunUpdate } from './contract';

/** Short fallback cadence: only used while the event stream is down. */
export const FALLBACK_POLL_MS = 4_000;

/** Why the fallback asked for a snapshot (drives request accounting). */
export type FallbackPollReason = 'immediate' | 'interval' | 'gap';

export interface ConnectionFallbackOptions {
  /** Called for each fallback/gap snapshot; the caller owns the request. */
  onPoll: (reason: FallbackPollReason) => void;
  intervalMs?: number;
  /** Timer sink override (tests); defaults to the global timers. */
  setTimer?: (fn: () => void, ms: number) => ReturnType<typeof setInterval>;
  clearTimer?: (timer: ReturnType<typeof setInterval>) => void;
}

/**
 * Health-gated short-poll machine. Framework-agnostic and timer-injectable.
 *
 * The machine latches ``unhealthy`` so the ``connecting`` frames emitted
 * between reconnect attempts do not tear the poll loop down; only
 * ``healthy`` clears the latch and stops the timer.
 */
export class ConnectionFallback {
  private timer: ReturnType<typeof setInterval> | null = null;
  private latchedDown = false;
  private intervalRunning = false;
  private active = true;

  private readonly onPoll: (reason: FallbackPollReason) => void;
  private readonly intervalMs: number;
  private readonly setTimer: NonNullable<ConnectionFallbackOptions['setTimer']>;
  private readonly clearTimer: NonNullable<
    ConnectionFallbackOptions['clearTimer']
  >;

  constructor(options: ConnectionFallbackOptions) {
    this.onPoll = options.onPoll;
    this.intervalMs = options.intervalMs ?? FALLBACK_POLL_MS;
    this.setTimer = options.setTimer ?? ((fn, ms) => setInterval(fn, ms));
    this.clearTimer = options.clearTimer ?? ((timer) => clearInterval(timer));
  }

  /** The page still has live content worth refreshing (e.g. a running row). */
  setActive(active: boolean): void {
    this.active = active;
    if (!active) {
      this.stopInterval();
    } else if (this.latchedDown) {
      this.ensureInterval();
    }
  }

  /** Feed the SSE health machine's current state. */
  setHealth(health: PushHealth | undefined): void {
    if (health === 'unhealthy') {
      this.latchedDown = true;
      this.ensureInterval();
    } else if (health === 'connecting') {
      // A reconnect attempt is in flight after a real failure: keep polling.
      if (this.latchedDown) this.ensureInterval();
    } else if (health === 'healthy') {
      const wasDown = this.latchedDown;
      this.stopInterval();
      this.latchedDown = false;
      // Recovery: one gap-fill read to reconcile what replay missed, then quiet.
      if (wasDown) this.onPoll('gap');
    }
  }

  /** Whether the fallback interval is currently armed (test introspection). */
  get isPolling(): boolean {
    return this.intervalRunning;
  }

  /** Stop the loop and release timers (page unmount / controller stop). */
  dispose(): void {
    this.stopInterval();
    this.latchedDown = false;
    this.active = true;
  }

  private ensureInterval(): void {
    if (this.intervalRunning || !this.active) return;
    this.intervalRunning = true;
    // One immediate read so the outage is covered without waiting a period.
    this.onPoll('immediate');
    this.timer = this.setTimer(() => this.onPoll('interval'), this.intervalMs);
  }

  private stopInterval(): void {
    if (this.timer !== null) {
      this.clearTimer(this.timer);
      this.timer = null;
    }
    this.intervalRunning = false;
  }
}

export interface RunLiveControllerOptions {
  /** The page snapshot read (initial, fallback polls and reconnect gap-fill). */
  loadSnapshot: () => Promise<unknown> | unknown;
  intervalMs?: number;
  /** Active user id for event isolation; null disables the owner check. */
  userId?: string | null;
  /** Mirror each accepted update (for page-specific adapters in tests). */
  onUpdate?: (update: RunUpdate, state: RunLiveState) => void;
  setTimer?: ConnectionFallbackOptions['setTimer'];
  clearTimer?: ConnectionFallbackOptions['clearTimer'];
}

export interface ControllerCounts {
  initial: number;
  fallbackPolls: number;
  gapFills: number;
  /** Total snapshot requests actually issued (in-flight overlap is dropped). */
  total: number;
}

/**
 * Drives one page's snapshot-first live sync:
 *
 * 1. ``start()`` issues exactly one initial snapshot request;
 * 2. ``handleEvent`` feeds the user's event stream through the ordered kernel;
 * 3. ``setHealth`` drives the short-poll / gap-fill fallback.
 *
 * Request counts only increment when the loader is actually invoked, and
 * overlapping reads are coalesced so a slow snapshot cannot stack requests.
 */
export class RunLiveSyncController {
  readonly state: RunLiveState = createRunLiveState();
  readonly counts: ControllerCounts = {
    initial: 0,
    fallbackPolls: 0,
    gapFills: 0,
    total: 0,
  };

  private readonly fallback: ConnectionFallback;
  private readonly loadSnapshot: RunLiveControllerOptions['loadSnapshot'];
  private readonly userId: string | null;
  private readonly onUpdate?: RunLiveControllerOptions['onUpdate'];
  private started = false;
  private inflight = false;

  constructor(options: RunLiveControllerOptions) {
    this.loadSnapshot = options.loadSnapshot;
    this.userId = options.userId ?? null;
    this.onUpdate = options.onUpdate;
    this.fallback = new ConnectionFallback({
      intervalMs: options.intervalMs,
      setTimer: options.setTimer,
      clearTimer: options.clearTimer,
      onPoll: (reason) => {
        if (reason === 'gap') this.requestSnapshot('gap');
        else this.requestSnapshot('fallback');
      },
    });
  }

  /** Load the first snapshot once. */
  start(): void {
    if (this.started) return;
    this.started = true;
    void this.requestSnapshot('initial');
  }

  /** Ingest one envelope from the current user's event stream. */
  handleEvent(event: SSEEvent): RunUpdate | null {
    const update = ingestEnvelope(this.state, event, this.userId);
    if (update) this.onUpdate?.(update, this.state);
    return update;
  }

  /** Mirror the SSE health machine. */
  setHealth(health: PushHealth | undefined): void {
    this.fallback.setHealth(health);
  }

  /** Gate fallback polling on whether the page has live content. */
  setActive(active: boolean): void {
    this.fallback.setActive(active);
  }

  /** Tear down timers. */
  stop(): void {
    this.fallback.dispose();
    this.started = false;
  }

  /** Whether the fallback interval is armed. */
  get isPolling(): boolean {
    return this.fallback.isPolling;
  }

  private async requestSnapshot(
    reason: 'initial' | 'fallback' | 'gap',
  ): Promise<void> {
    if (this.inflight) return;
    this.inflight = true;
    if (reason === 'initial') this.counts.initial += 1;
    else if (reason === 'gap') this.counts.gapFills += 1;
    else this.counts.fallbackPolls += 1;
    this.counts.total += 1;
    try {
      await this.loadSnapshot();
    } catch {
      // The page owns its error/Retry UI; the loop must survive a failed read.
    } finally {
      this.inflight = false;
    }
  }
}
