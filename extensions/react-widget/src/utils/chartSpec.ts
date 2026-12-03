/**
 * The restricted chart spec a model can put in a ```` ```chart ```` fence, and
 * its validation. Mirrors the app's `frontend/src/conversation/chartSpec.ts`;
 * keep the two in step.
 *
 * The spec is data only — JSON, never code — so rendering it can execute
 * nothing. It is parsed with `JSON.parse` (no `eval`, no `new Function`),
 * every key is checked against an allowlist (an unknown key, `__proto__`
 * included, rejects the spec), and every string is bounded plain text that
 * the renderers output as text, never as HTML or a URL. There is no field
 * for a link, a script or a style, so a valid spec cannot smuggle one in.
 *
 * ```
 * {
 *   "type": "bar",                 // or "line"
 *   "title": "Monthly questions",  // optional
 *   "unit": "questions",           // optional, shown with the values
 *   "labels": ["2026-10", "2026-11"],
 *   "values": [128, 156]
 * }
 * ```
 */

/** The most data points a chart may carry; more would not read in a chat. */
export const CHART_MAX_POINTS = 24;
/** Character caps on the spec's free-text strings. */
export const CHART_MAX_LABEL = 40;
export const CHART_MAX_TITLE = 80;
export const CHART_MAX_UNIT = 24;

export type ChartSpec = {
  type: 'bar' | 'line';
  title?: string;
  unit?: string;
  labels: string[];
  values: number[];
};

export type ChartSpecErrorCode =
  | 'invalidJson'
  | 'notObject'
  | 'unknownField'
  | 'badType'
  | 'badTitle'
  | 'badUnit'
  | 'badLabels'
  | 'badValues'
  | 'lengthMismatch'
  | 'tooManyPoints';

export type ChartSpecError = {
  code: ChartSpecErrorCode;
  /** The offending key, for `unknownField`. */
  field?: string;
};

export type ChartSpecResult =
  { ok: true; spec: ChartSpec } | { ok: false; reason: ChartSpecError };

const KNOWN_FIELDS = new Set(['type', 'title', 'unit', 'labels', 'values']);

// Control characters (other than whitespace) make a label render oddly or
// smuggle terminal escapes into copied text.
const CONTROL_CHARS = /[\p{Cc}\p{Cf}]/u;

const isPlainText = (value: unknown, maxLength: number): value is string =>
  typeof value === 'string' &&
  value.length > 0 &&
  value.length <= maxLength &&
  !CONTROL_CHARS.test(value);

const fail = (code: ChartSpecErrorCode, field?: string): ChartSpecResult => ({
  ok: false,
  reason: { code, field },
});

/**
 * Validates a fence's source as a chart spec. Never throws: a bad spec comes
 * back as `{ ok: false, reason }` for the caller to show next to the raw
 * code.
 *
 * @param source The fence's text.
 * @returns The validated spec, or why it was rejected.
 */
export const parseChartSpec = (source: string): ChartSpecResult => {
  let raw: unknown;
  try {
    raw = JSON.parse(source);
  } catch {
    return fail('invalidJson');
  }
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) {
    return fail('notObject');
  }

  // Object.keys reports `__proto__` as an own key of a JSON.parse result, so
  // a pollution attempt lands here as an unknown field and is rejected.
  for (const key of Object.keys(raw)) {
    if (!KNOWN_FIELDS.has(key)) return fail('unknownField', key);
  }
  const record = raw as Record<string, unknown>;

  if (record.type !== 'bar' && record.type !== 'line') return fail('badType');

  if (
    record.title !== undefined &&
    !isPlainText(record.title, CHART_MAX_TITLE)
  ) {
    return fail('badTitle');
  }
  if (record.unit !== undefined && !isPlainText(record.unit, CHART_MAX_UNIT)) {
    return fail('badUnit');
  }

  if (
    !Array.isArray(record.labels) ||
    record.labels.length === 0 ||
    !record.labels.every((label) => isPlainText(label, CHART_MAX_LABEL))
  ) {
    return fail('badLabels');
  }
  if (
    !Array.isArray(record.values) ||
    record.values.length === 0 ||
    !record.values.every(
      (value) => typeof value === 'number' && Number.isFinite(value),
    )
  ) {
    return fail('badValues');
  }
  if (record.labels.length !== record.values.length) {
    return fail('lengthMismatch');
  }
  if (record.labels.length > CHART_MAX_POINTS) return fail('tooManyPoints');

  const spec: ChartSpec = {
    type: record.type,
    labels: record.labels,
    values: record.values,
  };
  if (record.title !== undefined) spec.title = record.title;
  if (record.unit !== undefined) spec.unit = record.unit;
  return { ok: true, spec };
};
