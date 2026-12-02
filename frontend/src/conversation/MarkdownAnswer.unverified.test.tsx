/**
 * A citation the backend could not verify renders as an inert pill.
 *
 * The output layer rewrites an out-of-range ``[n]`` to
 * ``[n](#cite-unverified-n)``; the answer renderer must show the number
 * without linking it anywhere — opening a source would point the user at
 * evidence the model never had. The marker shares the ``#cite-`` prefix, so
 * the check order matters: an unverified pill must never fall through to the
 * source-opening branch (``parseInt('unverified-7')`` is ``NaN``).
 */
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';

vi.mock('react-i18next', () => ({
  useTranslation: () => ({
    t: (key: string, params?: Record<string, unknown>) =>
      params ? `${key}:${JSON.stringify(params)}` : key,
  }),
}));
vi.mock('../hooks', () => ({ useDarkTheme: () => [false, vi.fn()] }));
vi.mock('../components/MermaidRenderer', () => ({
  default: ({ code }: { code: string }) => (
    <div data-testid="mermaid">{code}</div>
  ),
}));
vi.mock('../components/CopyButton', () => ({ default: () => null }));

import MarkdownAnswer from './MarkdownAnswer';

Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });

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

function render(
  content: string,
  props: Partial<Parameters<typeof MarkdownAnswer>[0]> = {},
) {
  act(() => root.render(<MarkdownAnswer content={content} {...props} />));
}

function pills() {
  return Array.from(container.querySelectorAll('button'));
}

describe('unverified citations', () => {
  it('renders the number without opening any source', () => {
    const onOpenSource = vi.fn();
    render('See [7](#cite-unverified-7) for details.', { onOpenSource });

    const pill = pills().find((b) => b.textContent === '7');
    expect(pill).toBeDefined();
    act(() => pill!.dispatchEvent(new MouseEvent('click', { bubbles: true })));
    expect(onOpenSource).not.toHaveBeenCalled();
  });

  it('labels the pill as unverified', () => {
    render('See [7](#cite-unverified-7).');

    const pill = pills().find((b) => b.textContent === '7');
    expect(pill?.getAttribute('aria-disabled')).toBe('true');
    expect(pill?.getAttribute('aria-label')).toContain(
      'conversation.sources.unverified',
    );
  });

  it('does not parse the marker as a #cite- source link', () => {
    // `#cite-unverified-7` starts with `#cite-`; handled in the wrong order it
    // would open source NaN.
    const onOpenSource = vi.fn();
    render('See [7](#cite-unverified-7).', { onOpenSource });

    const pill = pills().find((b) => b.textContent === '7');
    act(() => pill!.dispatchEvent(new MouseEvent('click', { bubbles: true })));
    expect(onOpenSource).not.toHaveBeenCalledWith(NaN);
    expect(onOpenSource).not.toHaveBeenCalled();
  });

  it('still links a valid citation beside an unverified one', () => {
    const onOpenSource = vi.fn();
    render('Per [1], contra [7](#cite-unverified-7).', {
      sourceCount: 1,
      onOpenSource,
    });

    const valid = pills().find((b) => b.textContent === '1');
    act(() => valid!.dispatchEvent(new MouseEvent('click', { bubbles: true })));
    expect(onOpenSource).toHaveBeenCalledWith(0);
  });

  it('keeps the visible text of the answer intact', () => {
    render('See [7](#cite-unverified-7) for details.');

    expect(container.querySelector('p')?.textContent).toBe(
      'See 7 for details.',
    );
  });
});
