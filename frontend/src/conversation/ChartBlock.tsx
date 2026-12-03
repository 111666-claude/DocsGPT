import {
  BarController,
  BarElement,
  CategoryScale,
  Chart as ChartJS,
  LinearScale,
  LineController,
  LineElement,
  PointElement,
  Tooltip,
} from 'chart.js';
import { useMemo, useRef } from 'react';
import { Chart } from 'react-chartjs-2';
import { useTranslation } from 'react-i18next';
import { Download } from 'lucide-react';
import { Prism as SyntaxHighlighter } from 'react-syntax-highlighter';
import {
  oneLight,
  vscDarkPlus,
} from 'react-syntax-highlighter/dist/cjs/styles/prism';

import { Alert, AlertDescription } from '../components/ui/alert';
import { Button } from '../components/ui/button';
import { CodeFrame } from '../components/ui/code-block';
import { useDarkTheme } from '../hooks';
import { hoverColor, useChartPalette } from '../utils/chartUtils';
import {
  parseChartSpec,
  type ChartSpec,
  type ChartSpecError,
} from './chartSpec';

ChartJS.register(
  BarController,
  LineController,
  CategoryScale,
  LinearScale,
  BarElement,
  LineElement,
  PointElement,
  Tooltip,
);

/** The file the download button writes. */
const DOWNLOAD_NAME = 'chart.png';

function downloadChart(chart: ChartJS | undefined) {
  if (!chart) return;
  const url = chart.toBase64Image('image/png', 1);
  const link = document.createElement('a');
  link.href = url;
  link.download = DOWNLOAD_NAME;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
}

/**
 * A validated spec drawn as a bar or line chart: Chart.js gives the hover
 * values, the palette follows the theme tokens, and the header's button
 * downloads the canvas as a PNG.
 */
function ChartView({ spec, source }: { spec: ChartSpec; source: string }) {
  const { t } = useTranslation();
  const palette = useChartPalette();
  const chartRef = useRef<ChartJS>(null);

  const color = palette.series[0];
  const data = useMemo(
    () => ({
      labels: spec.labels,
      datasets: [
        {
          label: spec.unit ?? spec.title ?? '',
          data: spec.values,
          backgroundColor: color,
          borderColor: color,
          hoverBackgroundColor: hoverColor(color),
          // The line reads as a line, not an area.
          fill: false as const,
          tension: 0.3,
        },
      ],
    }),
    [spec, color],
  );

  const options = useMemo(
    () => ({
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: 'index' as const, intersect: false },
      plugins: {
        legend: { display: false },
        tooltip: {
          // The hover value: "label: value unit".
          callbacks: {
            title: (items: { label?: string }[]) => items[0]?.label ?? '',
            label: (item: { formattedValue?: string }) =>
              spec.unit
                ? `${item.formattedValue} ${spec.unit}`
                : (item.formattedValue ?? ''),
          },
        },
      },
      scales: {
        x: {
          grid: { display: false },
          ticks: { color: palette.mutedForeground },
          border: { color: palette.border },
        },
        y: {
          beginAtZero: true,
          grid: { color: palette.border },
          ticks: { color: palette.mutedForeground },
          border: { display: false },
        },
      },
    }),
    [palette, spec.unit],
  );

  return (
    <CodeFrame
      label={spec.title ?? t('chart.title')}
      copyText={source}
      actions={
        <Button
          type="button"
          variant="ghost-muted"
          size="xs"
          onClick={() => downloadChart(chartRef.current ?? undefined)}
        >
          <Download aria-hidden="true" />
          {t('chart.download')}
        </Button>
      }
    >
      <div className="bg-card h-64 p-4">
        <Chart
          ref={chartRef}
          type={spec.type}
          data={data}
          options={options}
          role="img"
          aria-label={spec.title ?? t('chart.title')}
        />
      </div>
    </CodeFrame>
  );
}

/**
 * A spec that failed validation: the reason, then the raw spec as readable
 * code — the same look a `json` fence would have.
 */
function ChartSpecFallback({
  source,
  reason,
}: {
  source: string;
  reason: ChartSpecError;
}) {
  const { t } = useTranslation();
  const [isDarkTheme] = useDarkTheme();
  return (
    <CodeFrame label={t('chart.title')} copyText={source}>
      <div className="bg-card flex flex-col gap-2 p-3">
        <Alert variant="destructive" className="w-auto">
          <AlertDescription className="wrap-break-word whitespace-normal">
            {t('chart.invalidSpec', {
              reason: t(`chart.errors.${reason.code}`, {
                field: reason.field ?? '',
              }),
            })}
          </AlertDescription>
        </Alert>
        <SyntaxHighlighter
          PreTag="div"
          language="json"
          /* eslint-disable-next-line shadcn/no-inline-styles -- SyntaxHighlighter's style prop is its Prism theme object (oneLight / vscDarkPlus), picked by theme at runtime; it is not CSS. See DESIGN.md, Approved exceptions. */
          style={isDarkTheme ? vscDarkPlus : oneLight}
          customStyle={{ margin: 0, borderRadius: 0, scrollbarWidth: 'thin' }}
        >
          {source}
        </SyntaxHighlighter>
      </div>
    </CodeFrame>
  );
}

/**
 * The renderer of a ```` ```chart ```` fence in an answer: the interactive
 * chart when the spec validates, the reason plus the raw code when it does
 * not.
 */
export default function ChartBlock({ source }: { source: string }) {
  const parsed = useMemo(() => parseChartSpec(source), [source]);
  if (!parsed.ok) {
    return <ChartSpecFallback source={source} reason={parsed.reason} />;
  }
  return <ChartView spec={parsed.spec} source={source} />;
}
