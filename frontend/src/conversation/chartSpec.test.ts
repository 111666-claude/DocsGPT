import {
  CHART_MAX_LABEL,
  CHART_MAX_POINTS,
  CHART_MAX_TITLE,
  parseChartSpec,
} from './chartSpec';

// The fixed two-month trend the feature is built for.
const TWO_MONTHS = JSON.stringify({
  type: 'bar',
  title: 'Monthly questions',
  unit: 'questions',
  labels: ['2026-10', '2026-11'],
  values: [128, 156],
});

describe('parseChartSpec', () => {
  it('accepts a two-month bar spec with title and unit', () => {
    const result = parseChartSpec(TWO_MONTHS);
    expect(result).toEqual({
      ok: true,
      spec: {
        type: 'bar',
        title: 'Monthly questions',
        unit: 'questions',
        labels: ['2026-10', '2026-11'],
        values: [128, 156],
      },
    });
  });

  it('accepts a minimal line spec', () => {
    const result = parseChartSpec(
      JSON.stringify({ type: 'line', labels: ['Jan'], values: [1.5] }),
    );
    expect(result).toEqual({
      ok: true,
      spec: { type: 'line', labels: ['Jan'], values: [1.5] },
    });
  });

  it('rejects text that is not JSON', () => {
    expect(parseChartSpec('not json {')).toEqual({
      ok: false,
      reason: { code: 'invalidJson' },
    });
  });

  it.each(['[1, 2]', '"bar"', '42', 'null'])(
    'rejects a non-object top level: %s',
    (source) => {
      expect(parseChartSpec(source)).toEqual({
        ok: false,
        reason: { code: 'notObject' },
      });
    },
  );

  it('rejects an unknown field and names it', () => {
    const result = parseChartSpec(
      JSON.stringify({
        type: 'bar',
        labels: ['2026-10'],
        values: [1],
        script: 'alert(1)',
      }),
    );
    expect(result).toEqual({
      ok: false,
      reason: { code: 'unknownField', field: 'script' },
    });
  });

  it('rejects a __proto__ key as an unknown field, without polluting anything', () => {
    const result = parseChartSpec(
      '{"__proto__": {"polluted": true}, "type": "bar", "labels": ["a"], "values": [1]}',
    );
    expect(result).toEqual({
      ok: false,
      reason: { code: 'unknownField', field: '__proto__' },
    });
    expect(({} as Record<string, unknown>).polluted).toBeUndefined();
  });

  it('rejects a chart type that is not bar or line', () => {
    const result = parseChartSpec(
      JSON.stringify({ type: 'pie', labels: ['a'], values: [1] }),
    );
    expect(result).toEqual({ ok: false, reason: { code: 'badType' } });
  });

  it('rejects labels and values of different lengths', () => {
    const result = parseChartSpec(
      JSON.stringify({ type: 'bar', labels: ['a', 'b'], values: [1] }),
    );
    expect(result).toEqual({ ok: false, reason: { code: 'lengthMismatch' } });
  });

  it('rejects non-finite numbers', () => {
    // JSON has no NaN, but 1e999 parses to Infinity.
    const result = parseChartSpec(
      '{"type": "bar", "labels": ["a"], "values": [1e999]}',
    );
    expect(result).toEqual({ ok: false, reason: { code: 'badValues' } });
  });

  it('rejects more points than a chat chart can read', () => {
    const labels = Array.from(
      { length: CHART_MAX_POINTS + 1 },
      (_, i) => `m${i}`,
    );
    const result = parseChartSpec(
      JSON.stringify({
        type: 'bar',
        labels,
        values: labels.map((_, i) => i),
      }),
    );
    expect(result).toEqual({ ok: false, reason: { code: 'tooManyPoints' } });
  });

  it('rejects overlong and control-character strings', () => {
    const longLabel = parseChartSpec(
      JSON.stringify({
        type: 'bar',
        labels: ['x'.repeat(CHART_MAX_LABEL + 1)],
        values: [1],
      }),
    );
    expect(longLabel).toEqual({ ok: false, reason: { code: 'badLabels' } });

    const longTitle = parseChartSpec(
      JSON.stringify({
        type: 'bar',
        title: 'x'.repeat(CHART_MAX_TITLE + 1),
        labels: ['a'],
        values: [1],
      }),
    );
    expect(longTitle).toEqual({ ok: false, reason: { code: 'badTitle' } });

    const control = parseChartSpec(
      JSON.stringify({
        type: 'bar',
        labels: ['a'],
        values: [1],
      }).replace('"a"', '"a\\u0007"'),
    );
    expect(control).toEqual({ ok: false, reason: { code: 'badLabels' } });
  });

  it('treats an injection string as inert label text, not markup', () => {
    // A label may be any short text; it is rendered as text, never as HTML,
    // so a spec carrying markup is still a valid, harmless spec.
    const label = '<script>alert(1)</script>';
    const result = parseChartSpec(
      JSON.stringify({ type: 'bar', labels: [label], values: [1] }),
    );
    expect(result).toEqual({
      ok: true,
      spec: { type: 'bar', labels: [label], values: [1] },
    });
  });
});
