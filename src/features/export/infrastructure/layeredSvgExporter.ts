import maplibregl from "maplibre-gl";
import type { Map as MaplibreMap } from "maplibre-gl";
import type {
  MarkerIconDefinition,
  MarkerItem,
} from "@/features/markers/domain/types";
import { drawMarkersOnCanvas } from "@/features/markers/infrastructure/rendering";
import type { Route } from "@/features/routes/domain/types";
import { drawRoutesOnCanvas } from "@/features/routes/infrastructure/rendering";
import { routeEndpointMarkerItems } from "@/features/routes/infrastructure/helpers";
import type { ResolvedTheme } from "@/features/theme/domain/types";
import { formatCoordinates } from "@/shared/geo/posterBounds";
import { APP_CREDIT_URL } from "@/core/config";
import {
  TEXT_DIMENSION_REFERENCE_PX,
  TEXT_CITY_Y_RATIO,
  TEXT_DIVIDER_Y_RATIO,
  TEXT_COUNTRY_Y_RATIO,
  TEXT_COORDS_Y_RATIO,
  TEXT_EDGE_MARGIN_RATIO,
  CITY_FONT_BASE_PX,
  COUNTRY_FONT_BASE_PX,
  COORDS_FONT_BASE_PX,
  ATTRIBUTION_FONT_BASE_PX,
  formatCityLabel,
  computeCityFontScale,
  computeAttributionColor,
} from "@/features/poster/domain/textLayout";
import {
  waitForMapIdle,
  createOffscreenContainer,
  resolveExportRenderParams,
} from "./exportUtils";

interface LayeredSvgOptions {
  map: MaplibreMap;
  exportWidth: number;
  exportHeight: number;
  theme: ResolvedTheme;
  center: { lat: number; lon: number };
  displayCity: string;
  displayCountry: string;
  fontFamily?: string;
  showPosterText: boolean;
  showOverlay: boolean;
  includeCredits: boolean;
  markers: MarkerItem[];
  markerIcons: MarkerIconDefinition[];
  routes?: Route[];
}

/** Coordinate precision: 0.1px is invisible at 300 dpi and keeps files small. */
function num(value: number): string {
  return value.toFixed(1).replace(/\.0$/, "");
}

function esc(text: string): string {
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function sanitizeLayerId(id: string): string {
  return id.replace(/[^a-zA-Z0-9_-]/g, "-");
}

/**
 * Evaluates the paint property shapes produced by generateMapStyle at a fixed
 * zoom: literal numbers/strings/arrays and
 * ["interpolate", ["linear"], ["zoom"], z0, v0, z1, v1, ...] expressions.
 */
function evaluateAtZoom(value: unknown, zoom: number): unknown {
  if (value == null) return undefined;
  if (typeof value === "number" || typeof value === "string") return value;
  if (!Array.isArray(value)) return undefined;

  if (value[0] === "interpolate") {
    const stops: [number, number][] = [];
    for (let i = 3; i + 1 < value.length; i += 2) {
      stops.push([Number(value[i]), Number(value[i + 1])]);
    }
    if (stops.length === 0) return undefined;
    if (zoom <= stops[0][0]) return stops[0][1];
    const last = stops[stops.length - 1];
    if (zoom >= last[0]) return last[1];
    for (let i = 0; i < stops.length - 1; i++) {
      const [z0, v0] = stops[i];
      const [z1, v1] = stops[i + 1];
      if (zoom >= z0 && zoom <= z1) {
        return z1 === z0 ? v1 : v0 + ((zoom - z0) / (z1 - z0)) * (v1 - v0);
      }
    }
    return last[1];
  }

  if (value.every((entry) => typeof entry === "number")) {
    return value as number[];
  }
  return undefined;
}

type ProjectFn = (lngLat: [number, number]) => { x: number; y: number };

/** Minimum on-screen distance between consecutive emitted points. */
const POINT_THINNING_PX = 0.35;

function lineStringToPath(
  coordinates: [number, number][],
  project: ProjectFn,
  close: boolean,
): string {
  if (coordinates.length < 2) return "";
  const parts: string[] = [];
  let prevX = Number.NaN;
  let prevY = Number.NaN;
  for (let i = 0; i < coordinates.length; i++) {
    const point = project(coordinates[i]);
    const isEndpoint = i === 0 || i === coordinates.length - 1;
    if (
      !isEndpoint &&
      Math.abs(point.x - prevX) < POINT_THINNING_PX &&
      Math.abs(point.y - prevY) < POINT_THINNING_PX
    ) {
      continue;
    }
    parts.push(`${parts.length === 0 ? "M" : "L"}${num(point.x)} ${num(point.y)}`);
    prevX = point.x;
    prevY = point.y;
  }
  if (parts.length < 2) return "";
  return parts.join("") + (close ? "Z" : "");
}

function featureToPathData(
  geometry: GeoJSON.Geometry,
  project: ProjectFn,
): string {
  switch (geometry.type) {
    case "LineString":
      return lineStringToPath(
        geometry.coordinates as [number, number][],
        project,
        false,
      );
    case "MultiLineString":
      return (geometry.coordinates as [number, number][][])
        .map((line) => lineStringToPath(line, project, false))
        .filter(Boolean)
        .join("");
    case "Polygon":
      return (geometry.coordinates as [number, number][][])
        .map((ring) => lineStringToPath(ring, project, true))
        .filter(Boolean)
        .join("");
    case "MultiPolygon":
      return (geometry.coordinates as [number, number][][][])
        .map((polygon) =>
          polygon
            .map((ring) => lineStringToPath(ring, project, true))
            .filter(Boolean)
            .join(""),
        )
        .filter(Boolean)
        .join("");
    default:
      return "";
  }
}

/**
 * Vector tiles return one fragment per tile, and tile buffers duplicate
 * geometry near tile edges. Skip exact repeats (same feature id, point count
 * and endpoints); genuine per-tile fragments differ and are kept.
 */
function featureDedupKey(
  feature: GeoJSON.Feature & { id?: string | number },
  pathData: string,
): string {
  return `${feature.id ?? "?"}|${pathData.length}|${pathData.slice(0, 24)}|${pathData.slice(-24)}`;
}

function buildVectorMapLayers(
  exportMap: MaplibreMap,
  project: ProjectFn,
  exportWidth: number,
  exportHeight: number,
): string {
  const zoom = exportMap.getZoom();
  const layers = exportMap.getStyle().layers ?? [];
  const groups: string[] = [];

  for (const layer of layers) {
    const layout = (layer as { layout?: Record<string, unknown> }).layout ?? {};
    if (layout["visibility"] === "none") continue;
    const paint = (layer as { paint?: Record<string, unknown> }).paint ?? {};
    const groupId = `map-layer-${sanitizeLayerId(layer.id)}`;

    if (layer.type === "background") {
      const color = String(paint["background-color"] ?? "#ffffff");
      groups.push(
        `<g id="${groupId}"><rect width="${exportWidth}" height="${exportHeight}" fill="${color}" /></g>`,
      );
      continue;
    }

    if (layer.type !== "fill" && layer.type !== "line") continue;

    const features = exportMap.queryRenderedFeatures({
      layers: [layer.id],
    });
    if (features.length === 0) continue;

    const seen = new Set<string>();
    const pathParts: string[] = [];
    for (const feature of features) {
      const pathData = featureToPathData(feature.geometry, project);
      if (!pathData) continue;
      const key = featureDedupKey(feature, pathData);
      if (seen.has(key)) continue;
      seen.add(key);
      pathParts.push(pathData);
    }
    if (pathParts.length === 0) continue;
    const d = pathParts.join("");

    if (layer.type === "fill") {
      const color = String(paint["fill-color"] ?? "#000000");
      const opacity = Number(evaluateAtZoom(paint["fill-opacity"], zoom) ?? 1);
      if (opacity <= 0) continue;
      const opacityAttr = opacity < 1 ? ` fill-opacity="${opacity}"` : "";
      groups.push(
        `<g id="${groupId}"><path d="${d}" fill="${color}"${opacityAttr} /></g>`,
      );
      continue;
    }

    const color = String(paint["line-color"] ?? "#000000");
    const width = Number(evaluateAtZoom(paint["line-width"], zoom) ?? 1);
    const opacity = Number(evaluateAtZoom(paint["line-opacity"], zoom) ?? 1);
    if (width <= 0 || opacity <= 0) continue;
    const cap = String(layout["line-cap"] ?? "butt");
    const join = String(layout["line-join"] ?? "miter");
    const dashValues = evaluateAtZoom(paint["line-dasharray"], zoom);
    // MapLibre dash lengths are multiples of the line width; SVG uses px.
    const dashAttr = Array.isArray(dashValues)
      ? ` stroke-dasharray="${dashValues.map((v) => num(Number(v) * width)).join(" ")}"`
      : "";
    const opacityAttr = opacity < 1 ? ` stroke-opacity="${opacity}"` : "";
    groups.push(
      `<g id="${groupId}"><path d="${d}" fill="none" stroke="${color}" stroke-width="${num(width)}" stroke-linecap="${cap}" stroke-linejoin="${join}"${dashAttr}${opacityAttr} /></g>`,
    );
  }

  return groups.join("\n");
}

/** SVG twin of applyFades: top/bottom gradient fades into the poster bg. */
function buildFadesLayer(
  exportWidth: number,
  exportHeight: number,
  color: string,
): { defs: string; group: string } {
  const defs = `<linearGradient id="fade-top" x1="0" y1="0" x2="0" y2="1">
  <stop offset="0" stop-color="${color}" stop-opacity="1" />
  <stop offset="1" stop-color="${color}" stop-opacity="0" />
</linearGradient>
<linearGradient id="fade-bottom" x1="0" y1="1" x2="0" y2="0">
  <stop offset="0" stop-color="${color}" stop-opacity="1" />
  <stop offset="1" stop-color="${color}" stop-opacity="0" />
</linearGradient>`;
  const group = `<g id="overlay-layer-fades">
  <rect x="0" y="0" width="${exportWidth}" height="${num(exportHeight * 0.25)}" fill="url(#fade-top)" />
  <rect x="0" y="${num(exportHeight * 0.75)}" width="${exportWidth}" height="${num(exportHeight * 0.25)}" fill="url(#fade-bottom)" />
</g>`;
  return { defs, group };
}

/**
 * SVG twin of drawPosterText: emits real, editable <text> elements using the
 * same layout constants as the canvas renderer. Canvas middle/bottom text
 * baselines are approximated with em-based dy offsets so the output renders
 * consistently in browsers and design tools.
 */
function buildTextLayer(
  width: number,
  height: number,
  theme: ResolvedTheme,
  center: { lat: number; lon: number },
  city: string,
  country: string,
  fontFamily: string | undefined,
  showPosterText: boolean,
  showOverlay: boolean,
  includeCredits: boolean,
): string {
  const textColor = theme.ui?.text || "#111111";
  const landColor = theme.map?.land || "#808080";
  const attributionColor = computeAttributionColor(
    textColor,
    landColor,
    showOverlay,
  );
  const attributionOpacity = showOverlay ? 0.55 : 0.9;
  const titleFontFamily = fontFamily
    ? `'${fontFamily}', 'Space Grotesk', sans-serif`
    : "'Space Grotesk', sans-serif";
  const bodyFontFamily = fontFamily
    ? `'${fontFamily}', 'IBM Plex Mono', monospace`
    : "'IBM Plex Mono', monospace";

  const dimScale = Math.max(
    0.45,
    Math.min(width, height) / TEXT_DIMENSION_REFERENCE_PX,
  );
  const attributionFontSize = ATTRIBUTION_FONT_BASE_PX * dimScale;

  const elements: string[] = [];

  if (showPosterText) {
    const cityLabel = formatCityLabel(city);
    const cityFontSize =
      CITY_FONT_BASE_PX * dimScale * computeCityFontScale(city);
    const countryFontSize = COUNTRY_FONT_BASE_PX * dimScale;
    const coordinateFontSize = COORDS_FONT_BASE_PX * dimScale;

    elements.push(
      `<text id="poster-city" x="${num(width * 0.5)}" y="${num(height * TEXT_CITY_Y_RATIO)}" dy="0.35em" text-anchor="middle" font-family="${esc(titleFontFamily)}" font-weight="700" font-size="${num(cityFontSize)}" fill="${textColor}">${esc(cityLabel)}</text>`,
      `<line id="poster-divider" x1="${num(width * 0.4)}" y1="${num(height * TEXT_DIVIDER_Y_RATIO)}" x2="${num(width * 0.6)}" y2="${num(height * TEXT_DIVIDER_Y_RATIO)}" stroke="${textColor}" stroke-width="${num(3 * dimScale)}" />`,
      `<text id="poster-country" x="${num(width * 0.5)}" y="${num(height * TEXT_COUNTRY_Y_RATIO)}" dy="0.35em" text-anchor="middle" font-family="${esc(titleFontFamily)}" font-weight="300" font-size="${num(countryFontSize)}" fill="${textColor}">${esc(country.toUpperCase())}</text>`,
      `<text id="poster-coords" x="${num(width * 0.5)}" y="${num(height * TEXT_COORDS_Y_RATIO)}" dy="0.35em" text-anchor="middle" font-family="${esc(bodyFontFamily)}" font-weight="400" font-size="${num(coordinateFontSize)}" fill="${textColor}" opacity="0.75">${esc(formatCoordinates(center.lat, center.lon))}</text>`,
    );
  }

  if (includeCredits) {
    elements.push(
      `<text id="poster-attribution" x="${num(width * (1 - TEXT_EDGE_MARGIN_RATIO))}" y="${num(height * (1 - TEXT_EDGE_MARGIN_RATIO))}" dy="-0.2em" text-anchor="end" font-family="${esc(bodyFontFamily)}" font-weight="300" font-size="${num(attributionFontSize)}" fill="${attributionColor}" opacity="${attributionOpacity}">© OpenStreetMap contributors</text>`,
      `<text id="poster-credits" x="${num(width * TEXT_EDGE_MARGIN_RATIO)}" y="${num(height * (1 - TEXT_EDGE_MARGIN_RATIO))}" dy="-0.2em" text-anchor="start" font-family="${esc(bodyFontFamily)}" font-weight="300" font-size="${num(attributionFontSize)}" fill="${attributionColor}" opacity="${attributionOpacity}">© ${esc(APP_CREDIT_URL)}</text>`,
    );
  }

  if (elements.length === 0) return "";
  return `<g id="overlay-layer-text">\n${elements.join("\n")}\n</g>`;
}

function rasterOverlayGroup(
  id: string,
  dataUrl: string,
  exportWidth: number,
  exportHeight: number,
): string {
  return `<g id="overlay-layer-${sanitizeLayerId(id)}">
  <image href="${dataUrl}" width="${exportWidth}" height="${exportHeight}" preserveAspectRatio="none" />
</g>`;
}

/**
 * Builds a layered SVG poster where map layers are true vector paths
 * (editable in Figma/Illustrator), fades and poster text are native SVG
 * gradients and text, and only marker/route overlays remain raster images.
 */
export async function createLayeredSvgBlobFromMap({
  map,
  exportWidth,
  exportHeight,
  theme,
  center,
  displayCity,
  displayCountry,
  fontFamily,
  showPosterText,
  showOverlay,
  includeCredits,
  markers,
  markerIcons,
  routes = [],
}: LayeredSvgOptions): Promise<Blob> {
  await waitForMapIdle(map);

  const {
    center: mapCenter,
    zoom,
    pitch,
    bearing,
    style,
    renderWidth,
    renderHeight,
    pixelRatio,
    markerProjection,
    markerScaleX,
    markerScaleY,
    markerSizeScale,
  } = resolveExportRenderParams(map, exportWidth, exportHeight);

  const offscreenContainer = createOffscreenContainer(renderWidth, renderHeight);
  document.body.appendChild(offscreenContainer);

  const exportMap = new maplibregl.Map({
    container: offscreenContainer,
    style,
    center: [mapCenter.lng, mapCenter.lat],
    zoom,
    pitch,
    bearing,
    interactive: false,
    attributionControl: false,
    pixelRatio,
    canvasContextAttributes: { preserveDrawingBuffer: true },
  });

  try {
    await waitForMapIdle(exportMap);

    const project: ProjectFn = (lngLat) => {
      const point = exportMap.project(lngLat);
      return { x: point.x * markerScaleX, y: point.y * markerScaleY };
    };

    const mapLayerGroups = buildVectorMapLayers(
      exportMap,
      project,
      exportWidth,
      exportHeight,
    );

    let defs = "";
    const overlayGroups: string[] = [];

    if (showOverlay) {
      const fades = buildFadesLayer(exportWidth, exportHeight, theme.ui.bg);
      defs = fades.defs;
      overlayGroups.push(fades.group);
    }

    if (routes.length > 0) {
      const routesCanvas = document.createElement("canvas");
      routesCanvas.width = exportWidth;
      routesCanvas.height = exportHeight;
      const routesCtx = routesCanvas.getContext("2d");
      if (routesCtx) {
        drawRoutesOnCanvas(
          routesCtx,
          routes,
          markerProjection,
          markerScaleX,
          markerScaleY,
          markerSizeScale,
        );
        overlayGroups.push(
          rasterOverlayGroup(
            "routes",
            routesCanvas.toDataURL("image/png"),
            exportWidth,
            exportHeight,
          ),
        );
      }
    }

    if (routes.length > 0 && markerIcons.length > 0) {
      const endpointItems = routeEndpointMarkerItems(routes);
      if (endpointItems.length > 0) {
        const endpointsCanvas = document.createElement("canvas");
        endpointsCanvas.width = exportWidth;
        endpointsCanvas.height = exportHeight;
        const endpointsCtx = endpointsCanvas.getContext("2d");
        if (endpointsCtx) {
          await drawMarkersOnCanvas(
            endpointsCtx,
            endpointItems,
            markerIcons,
            markerProjection,
            markerScaleX,
            markerScaleY,
            markerSizeScale,
          );
          overlayGroups.push(
            rasterOverlayGroup(
              "route-endpoints",
              endpointsCanvas.toDataURL("image/png"),
              exportWidth,
              exportHeight,
            ),
          );
        }
      }
    }

    if (markers.length > 0 && markerIcons.length > 0) {
      const markersCanvas = document.createElement("canvas");
      markersCanvas.width = exportWidth;
      markersCanvas.height = exportHeight;
      const markersCtx = markersCanvas.getContext("2d");
      if (markersCtx) {
        await drawMarkersOnCanvas(
          markersCtx,
          markers,
          markerIcons,
          markerProjection,
          markerScaleX,
          markerScaleY,
          markerSizeScale,
        );
        overlayGroups.push(
          rasterOverlayGroup(
            "markers",
            markersCanvas.toDataURL("image/png"),
            exportWidth,
            exportHeight,
          ),
        );
      }
    }

    const textLayer = buildTextLayer(
      exportWidth,
      exportHeight,
      theme,
      center,
      displayCity,
      displayCountry,
      fontFamily,
      showPosterText,
      showOverlay,
      includeCredits,
    );
    if (textLayer) overlayGroups.push(textLayer);

    const svg = `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="${exportWidth}" height="${exportHeight}" viewBox="0 0 ${exportWidth} ${exportHeight}">
${defs ? `<defs>\n${defs}\n</defs>\n` : ""}${mapLayerGroups}
${overlayGroups.join("\n")}
</svg>`;

    return new Blob([svg], { type: "image/svg+xml;charset=utf-8" });
  } finally {
    exportMap.remove();
    offscreenContainer.remove();
  }
}
