/**
 * The interactive chart a valid ```` ```chart ```` fence becomes in the
 * widget: a bar or line chart drawn as SVG (no chart library — the widget
 * stays dependency-light), with hover values, the host's theme, and a PNG
 * download. Mirrors the app's `frontend/src/conversation/ChartBlock.tsx`,
 * which renders the same spec with Chart.js.
 */
import React, { useRef, useState } from 'react';
import styled, { useTheme } from 'styled-components';

import { useMessages } from '../locale/context';
import type { ChartSpec } from '../utils/chartSpec';
import { fonts, radii } from './tokens';
import { Download } from './icons';

/** The SVG's coordinate space; it scales to the frame's width. */
const WIDTH = 560;
const HEIGHT = 240;
const PAD = { top: 16, right: 16, bottom: 30, left: 44 };
const GRID_LINES = 4;

/** The file the download button writes. */
const DOWNLOAD_NAME = 'chart.png';

const Frame = styled.figure`
  margin: 0;
  border: 1px solid ${(props) => props.theme.border};
  border-radius: ${radii.xl};
  overflow: hidden;
  background-color: ${(props) => props.theme.card};
`;

const Header = styled.figcaption`
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 4px 8px;
  background-color: ${(props) => props.theme.answerSurface};
  color: ${(props) => props.theme.foreground};
  font-size: 12px;
  font-weight: 500;
`;

const DownloadButton = styled.button`
  display: inline-flex;
  align-items: center;
  gap: 4px;
  border: none;
  background: transparent;
  color: ${(props) => props.theme.mutedForeground};
  font-size: 12px;
  padding: 2px 6px;
  border-radius: ${radii.sm};
  cursor: pointer;

  &:hover {
    background-color: ${(props) => props.theme.controlHover};
    color: ${(props) => props.theme.foreground};
  }
`;

const Body = styled.div`
  position: relative;
  padding: 8px;
`;

const Tooltip = styled.div<{ $x: number; $y: number }>`
  position: absolute;
  left: ${(props) => props.$x}%;
  top: ${(props) => props.$y}%;
  transform: translate(-50%, calc(-100% - 8px));
  background-color: ${(props) => props.theme.foreground};
  color: ${(props) => props.theme.background};
  font-size: 12px;
  line-height: 1.4;
  padding: 4px 8px;
  border-radius: ${radii.sm};
  white-space: nowrap;
  pointer-events: none;
  z-index: 1;
`;

/** Round the axis top up to a 1/2/2.5/5 step, so the grid reads cleanly. */
const niceMax = (max: number): number => {
  if (max <= 0) return 1;
  const pow = Math.pow(10, Math.floor(Math.log10(max)));
  const n = max / pow;
  const nice = n <= 1 ? 1 : n <= 2 ? 2 : n <= 2.5 ? 2.5 : n <= 5 ? 5 : 10;
  return nice * pow;
};

const tickFormat = new Intl.NumberFormat(undefined, {
  maximumFractionDigits: 1,
});

const formatTick = (value: number): string =>
  Math.abs(value) >= 10000
    ? new Intl.NumberFormat(undefined, {
        notation: 'compact',
        maximumFractionDigits: 1,
      }).format(value)
    : tickFormat.format(value);

const formatValue = (value: number): string =>
  new Intl.NumberFormat(undefined, { maximumFractionDigits: 2 }).format(value);

type Geometry = {
  /** Band centre per point, in viewBox units. */
  xs: number[];
  /** Maps a value to its y, in viewBox units. */
  y: (value: number) => number;
  /** Gridline values, bottom to top. */
  ticks: number[];
  plotTop: number;
  plotHeight: number;
  band: number;
};

const useGeometry = (spec: ChartSpec): Geometry => {
  const plotWidth = WIDTH - PAD.left - PAD.right;
  const plotHeight = HEIGHT - PAD.top - PAD.bottom;
  const band = plotWidth / spec.labels.length;
  const rawMax = Math.max(0, ...spec.values);
  const rawMin = Math.min(0, ...spec.values);
  const yMax = niceMax(rawMax);
  const yMin = rawMin < 0 ? -niceMax(-rawMin) : 0;
  const span = yMax - yMin;
  const y = (value: number) =>
    PAD.top + plotHeight * (1 - (value - yMin) / span);
  const ticks = Array.from(
    { length: GRID_LINES + 1 },
    (_, i) => yMin + (span * i) / GRID_LINES,
  );
  const xs = spec.labels.map((_, i) => PAD.left + band * (i + 0.5));
  return { xs, y, ticks, plotTop: PAD.top, plotHeight, band };
};

/** Serialises the SVG and offers it as a PNG download, themed background. */
const downloadPng = (svg: SVGSVGElement | null, background: string) => {
  if (!svg) return;
  const xml = new XMLSerializer().serializeToString(svg);
  const url = `data:image/svg+xml;base64,${btoa(
    unescape(encodeURIComponent(xml)),
  )}`;
  const img = new Image();
  img.onload = () => {
    const canvas = document.createElement('canvas');
    // Twice the coordinate space, so the PNG stays sharp on dense screens.
    canvas.width = WIDTH * 2;
    canvas.height = HEIGHT * 2;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.fillStyle = background;
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
    const link = document.createElement('a');
    link.download = DOWNLOAD_NAME;
    link.href = canvas.toDataURL('image/png');
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };
  img.src = url;
};

export default function ChartBlock({ spec }: { spec: ChartSpec }) {
  const theme = useTheme();
  const { t } = useMessages();
  const svgRef = useRef<SVGSVGElement>(null);
  const [hover, setHover] = useState<number | null>(null);
  const { xs, y, ticks, plotTop, plotHeight, band } = useGeometry(spec);

  const title = spec.title ?? t('chartTitle');
  const zero = y(0);
  const barWidth = Math.min(band * 0.6, 48);

  return (
    <Frame>
      <Header>
        <span>{title}</span>
        <DownloadButton
          type="button"
          aria-label={t('chartDownload')}
          title={t('chartDownload')}
          onClick={() => downloadPng(svgRef.current, theme.card)}
        >
          <Download size={14} />
        </DownloadButton>
      </Header>
      <Body>
        <svg
          ref={svgRef}
          viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
          width={WIDTH}
          height={HEIGHT}
          style={{ width: '100%', height: 'auto', display: 'block' }}
          role="img"
          aria-label={title}
          fontFamily={fonts.sans}
        >
          {ticks.map((tick) => (
            <g key={tick}>
              <line
                x1={PAD.left}
                x2={WIDTH - PAD.right}
                y1={y(tick)}
                y2={y(tick)}
                stroke={theme.border}
                strokeWidth={1}
              />
              <text
                x={PAD.left - 6}
                y={y(tick)}
                textAnchor="end"
                dominantBaseline="middle"
                fontSize={11}
                fill={theme.mutedForeground}
              >
                {formatTick(tick)}
              </text>
            </g>
          ))}
          {spec.type === 'bar'
            ? spec.values.map((value, i) => (
                <rect
                  key={i}
                  x={xs[i] - barWidth / 2}
                  y={Math.min(y(value), zero)}
                  width={barWidth}
                  height={Math.max(1, Math.abs(zero - y(value)))}
                  rx={3}
                  fill={theme.primary}
                  opacity={hover === null || hover === i ? 1 : 0.55}
                />
              ))
            : null}
          {spec.type === 'line' ? (
            <>
              <polyline
                points={spec.values
                  .map((value, i) => `${xs[i]},${y(value)}`)
                  .join(' ')}
                fill="none"
                stroke={theme.primary}
                strokeWidth={2}
                strokeLinejoin="round"
                strokeLinecap="round"
              />
              {spec.values.map((value, i) => (
                <circle
                  key={i}
                  cx={xs[i]}
                  cy={y(value)}
                  r={hover === i ? 5 : 3.5}
                  fill={theme.primary}
                  stroke={theme.card}
                  strokeWidth={1.5}
                />
              ))}
            </>
          ) : null}
          {spec.labels.map((label, i) => (
            <text
              key={i}
              x={xs[i]}
              y={HEIGHT - PAD.bottom + 16}
              textAnchor="middle"
              fontSize={11}
              fill={theme.mutedForeground}
            >
              {label}
            </text>
          ))}
          {/* One full-height hit band per point, so the hover value is easy
              to reach; last, so it sits above the marks. */}
          {spec.labels.map((label, i) => (
            <rect
              key={i}
              x={PAD.left + band * i}
              y={plotTop}
              width={band}
              height={plotHeight}
              fill="transparent"
              tabIndex={0}
              aria-label={`${label}: ${formatValue(spec.values[i])}${
                spec.unit ? ` ${spec.unit}` : ''
              }`}
              onMouseEnter={() => setHover(i)}
              onMouseLeave={() => setHover(null)}
              onFocus={() => setHover(i)}
              onBlur={() => setHover(null)}
            />
          ))}
        </svg>
        {hover !== null && (
          <Tooltip
            $x={(xs[hover] / WIDTH) * 100}
            $y={(y(spec.values[hover]) / HEIGHT) * 100}
          >
            {`${spec.labels[hover]}: ${formatValue(spec.values[hover])}${
              spec.unit ? ` ${spec.unit}` : ''
            }`}
          </Tooltip>
        )}
      </Body>
    </Frame>
  );
}
