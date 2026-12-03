/**
 * Monotonic ordering for live run events.
 *
 * The SSE endpoint stamps every envelope with a Redis Streams id
 * (``<millis>-<sequence>``), monotonic per user stream, and the same id rides
 * the SSE ``id:`` line as the reconnect cursor. Events without a stream id
 * fall back to their ISO ``ts`` and finally to an ingestion counter.
 *
 * The live layer compares these keys before applying an update, so a
 * duplicate replay or an out-of-order delivery (the finish event arriving
 * before the last tool step) can never roll a newer record back.
 */

/** ``[millis, per-ms sequence, ingestion tie-break]``; comparable elementwise. */
export type OrderTuple = readonly [number, number, number];

const STREAM_ID_RE = /^(\d+)-(\d+)$/;

/**
 * Build the comparable order key for an envelope.
 *
 * Args:
 *   event: The SSE envelope (only ``id`` and ``ts`` are read).
 *   ingestSeq: Monotonic counter assigned by the store for id-less events.
 *
 * Returns:
 *   A tuple comparable with {@link compareOrder}.
 */
export function orderKeyFromEvent(
  event: { id?: string | null; ts?: string | null },
  ingestSeq = 0,
): OrderTuple {
  const id = event.id;
  if (id) {
    const stream = STREAM_ID_RE.exec(id);
    if (stream) return [Number(stream[1]), Number(stream[2]), 0];
    // Bare numeric ids from alternate transports / scripted tests.
    if (/^\d+$/.test(id)) return [Number(id), 0, 0];
  }
  if (event.ts) {
    const ms = Date.parse(event.ts);
    if (Number.isFinite(ms)) return [ms, 0, 0];
  }
  return [0, 0, ingestSeq];
}

/**
 * Compare two order keys.
 *
 * Returns:
 *   -1 when ``a`` is older, ``0`` equal, ``1`` when ``a`` is newer.
 */
export function compareOrder(a: OrderTuple, b: OrderTuple): -1 | 0 | 1 {
  for (let i = 0; i < a.length; i += 1) {
    if (a[i] !== b[i]) return a[i] < b[i] ? -1 : 1;
  }
  return 0;
}

/** Whether ``incoming`` is not newer than the key already applied. */
export function isNotNewer(incoming: OrderTuple, applied: OrderTuple): boolean {
  return compareOrder(incoming, applied) <= 0;
}

/** The newer of two keys (for record order high-water marks). */
export function maxOrder(a: OrderTuple, b: OrderTuple): OrderTuple {
  return compareOrder(a, b) >= 0 ? a : b;
}
