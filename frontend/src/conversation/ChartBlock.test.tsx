import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';

Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });

// What the Chart.js canvas would get, captured instead of drawn.
const chartMock = vi.hoisted(() => ({
  props: null as null | {
    type: string;
    data: {
      labels: string[];
      datasets: {
        label: string;
        data: number[];
        backgroundColor: string;
        hoverBackgroundColor: string;
      }[];
    };
    options: {
      plugins: {
        legend: { display: boolean };
        tooltip: {
          callbacks: {
            title: (items: { label?: string }[]) => string;
            label: (item: { formattedValue?: string }) => string;
          };
        };
      };
    };
  },
  instance: {
    toBase64Image: vi.fn(() => 'data:image/png;base64,fake'),
  },
}));

vi.mock('react-chartjs-2', () => ({
  Chart: (props: Record<string, unknown> & { ref?: unknown }) => {
    chartMock.props = props as never;
    if (props.ref && typeof props.ref === 'object') {
      (props.ref as { current: unknown }).current = chartMock.instance;
    }
    return null;
  },
}));

// The palette is read from the DOM; fix it per test instead.
const paletteMock = vi.hoisted(() => ({
  palette: {
    primary: '#7d54d1',
    series: ['#7d54d1'],
    success: '#079455',
    warning: '#ca8a04',
    destructive: '#ef4444',
    info: '#2563eb',
    border: '#d9d9d9',
    mutedForeground: '#6b6b6b',
  },
}));
vi.mock('../utils/chartUtils', () => ({
  useChartPalette: () => paletteMock.palette,
  hoverColor: (color: string) => `${color}-hover`,
}));

vi.mock('react-i18next', () => ({
  useTranslation: () => ({
    // The key plus its interpolated values, so a test can read both.
    t: (key: string, opts?: Record<string, string>) =>
      [key, ...Object.values(opts ?? {})].filter(Boolean).join(' '),
  }),
}));
vi.mock('../hooks', () => ({ useDarkTheme: () => [false] }));
vi.mock('../components/CopyButton', () => ({ default: () => null }));

import ChartBlock from './ChartBlock';

// The fixed two-month trend.
const TWO_MONTHS = JSON.stringify({
  type: 'bar',
  title: 'Monthly questions',
  unit: 'questions',
  labels: ['2026-10', '2026-11'],
  values: [128, 156],
});

describe('ChartBlock', () => {
  let container: HTMLDivElement;
  let root: Root;

  beforeEach(() => {
    container = document.createElement('div');
    document.body.appendChild(container);
    root = createRoot(container);
    chartMock.props = null;
    chartMock.instance.toBase64Image.mockClear();
  });

  afterEach(() => {
    act(() => root.unmount());
    container.remove();
  });

  function render(source: string) {
    act(() => {
      root.render(<ChartBlock source={source} />);
    });
  }

  it('draws a two-month bar chart with the series colour and hover values', () => {
    render(TWO_MONTHS);

    expect(chartMock.props?.type).toBe('bar');
    expect(chartMock.props?.data.labels).toEqual(['2026-10', '2026-11']);
    const dataset = chartMock.props?.data.datasets[0];
    expect(dataset?.data).toEqual([128, 156]);
    expect(dataset?.backgroundColor).toBe('#7d54d1');
    expect(dataset?.hoverBackgroundColor).toBe('#7d54d1-hover');

    // The hover tooltip reads "2026-10" then "128 questions".
    const tooltip = chartMock.props?.options.plugins.tooltip.callbacks;
    expect(tooltip?.title([{ label: '2026-10' }])).toBe('2026-10');
    expect(tooltip?.label({ formattedValue: '128' })).toBe('128 questions');

    // The frame is titled, and the legend stays hidden for one series.
    expect(container.textContent).toContain('Monthly questions');
    expect(chartMock.props?.options.plugins.legend.display).toBe(false);
  });

  it('draws a line chart for a line spec', () => {
    render(
      JSON.stringify({
        type: 'line',
        labels: ['2026-10', '2026-11'],
        values: [128, 156],
      }),
    );
    expect(chartMock.props?.type).toBe('line');
  });

  it('re-reads the palette when the theme changes', () => {
    render(TWO_MONTHS);
    expect(chartMock.props?.data.datasets[0].backgroundColor).toBe('#7d54d1');

    paletteMock.palette = {
      ...paletteMock.palette,
      series: ['#8855f1'],
    };
    render(TWO_MONTHS);
    expect(chartMock.props?.data.datasets[0].backgroundColor).toBe('#8855f1');
  });

  it('downloads the canvas as a PNG', () => {
    render(TWO_MONTHS);
    const clicked: HTMLAnchorElement[] = [];
    const clickSpy = vi
      .spyOn(HTMLAnchorElement.prototype, 'click')
      .mockImplementation(function (this: HTMLAnchorElement) {
        clicked.push(this);
      });

    const button = Array.from(container.querySelectorAll('button')).find(
      (candidate) => candidate.textContent?.includes('chart.download'),
    );
    act(() => {
      button?.dispatchEvent(new MouseEvent('click', { bubbles: true }));
    });

    expect(chartMock.instance.toBase64Image).toHaveBeenCalledWith(
      'image/png',
      1,
    );
    expect(clicked[0]?.download).toBe('chart.png');
    expect(clicked[0]?.href).toBe('data:image/png;base64,fake');
    clickSpy.mockRestore();
  });

  it('falls back to the reason and the raw code for an illegal field', () => {
    const source = JSON.stringify({
      type: 'bar',
      labels: ['2026-10', '2026-11'],
      values: [128, 156],
      script: 'alert(1)',
    });
    render(source);

    expect(chartMock.props).toBeNull();
    expect(container.textContent).toContain('chart.invalidSpec');
    expect(container.textContent).toContain('chart.errors.unknownField');
    expect(container.textContent).toContain('script');
    // The raw spec is shown as readable code.
    expect(container.textContent).toContain('"values"');
  });

  it('falls back with the invalid-JSON reason for broken JSON', () => {
    render('{"type": "bar",');
    expect(chartMock.props).toBeNull();
    expect(container.textContent).toContain('chart.errors.invalidJson');
  });

  it('renders an injection-string title as inert text', () => {
    const title = '</div><script>alert(1)</script>';
    render(
      JSON.stringify({
        type: 'bar',
        title,
        labels: ['2026-10', '2026-11'],
        values: [128, 156],
      }),
    );

    expect(container.querySelector('script')).toBeNull();
    expect(container.textContent).toContain(title);
  });

  it('shows an injected spec as escaped raw code, never as markup', () => {
    const source =
      '{"type": "bar", "labels": ["<img src=x onerror=alert(1)>"], "values": "lots"}';
    render(source);

    expect(container.querySelector('img')).toBeNull();
    expect(container.querySelector('script')).toBeNull();
    expect(container.textContent).toContain('chart.errors.badValues');
    expect(container.textContent).toContain('<img src=x onerror=alert(1)>');
  });
});
