import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';

Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });

vi.mock('react-i18next', () => ({
  useTranslation: () => ({ t: (key: string) => key }),
}));
vi.mock('../hooks', () => ({ useDarkTheme: () => [false, vi.fn()] }));
vi.mock('../components/MermaidRenderer', () => ({ default: () => null }));
vi.mock('../components/CopyButton', () => ({ default: () => null }));
// The chart itself is covered in ChartBlock.test; here only the fence's
// routing matters.
vi.mock('./ChartBlock', () => ({
  default: ({ source }: { source: string }) => (
    <div data-testid="chart-block">{source}</div>
  ),
}));

import MarkdownAnswer from './MarkdownAnswer';

const TWO_MONTH_FENCE = [
  '```chart',
  JSON.stringify({
    type: 'bar',
    title: 'Monthly questions',
    labels: ['2026-10', '2026-11'],
    values: [128, 156],
  }),
  '```',
].join('\n');

describe('MarkdownAnswer chart fences', () => {
  let container: HTMLDivElement;
  let root: Root;

  beforeEach(() => {
    container = document.createElement('div');
    document.body.appendChild(container);
    root = createRoot(container);
  });

  afterEach(() => {
    act(() => root.unmount());
    container.remove();
  });

  function render(content: string, isStreaming = false) {
    act(() => {
      root.render(
        <MarkdownAnswer content={content} isStreaming={isStreaming} />,
      );
    });
  }

  it('renders a chart fence as a chart once the answer is complete', () => {
    render(TWO_MONTH_FENCE);
    expect(
      container.querySelector('[data-testid="chart-block"]'),
    ).not.toBeNull();
  });

  it('renders a chart fence as plain code while the answer streams', () => {
    render(TWO_MONTH_FENCE, true);
    expect(container.querySelector('[data-testid="chart-block"]')).toBeNull();
  });

  it('leaves an ordinary code fence an ordinary code block', () => {
    render('```js\nconsole.log("hi")\n```');
    expect(container.querySelector('[data-testid="chart-block"]')).toBeNull();
    expect(container.textContent).toContain('console.log("hi")');
  });

  it('leaves inline code alone', () => {
    render('use `npm run dev` to start');
    expect(container.querySelector('[data-testid="chart-block"]')).toBeNull();
    expect(container.querySelector('code')?.textContent).toBe('npm run dev');
  });
});
