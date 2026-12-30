import { MAP_SCALE } from "./map-config.js";
// Both map views use the same projection; the static site rounds path coordinates.
export const MapGeometry = (() => {
  const paths = new WeakMap();
  const staticMap = Boolean(document.querySelector('meta[name="map-snapshot"]'));
  const project = ([longitude, latitude]) => [
    (MAP_SCALE * longitude * Math.PI) / 180,
    -MAP_SCALE * Math.log(Math.tan(Math.PI / 4 + (latitude * Math.PI) / 360)),
  ];

  return {
    path(geometry) {
      if (paths.has(geometry)) return paths.get(geometry);
      const polygons =
        geometry.type === "Polygon"
          ? [geometry.coordinates]
          : geometry.type === "MultiPolygon"
            ? geometry.coordinates
            : [];
      const path = polygons
        .flatMap((polygon) => polygon)
        .map((ring) => {
          const points = ring.map(project);
          return points.length > 3
            ? `M${points.map(([x, y]) => (staticMap ? `${Math.round(x * 1000) / 1000},${Math.round(y * 1000) / 1000}` : `${x},${y}`)).join("L")}Z`
            : "";
        })
        .join("");
      paths.set(geometry, path);
      return path;
    },
  };
})();

// Shared viewport math keeps zoom behavior consistent across both maps.
export function zoomView(view, factor, minWidth, maxWidth, point) {
  const width = Math.max(minWidth, Math.min(maxWidth, view.w * factor));
  const ratio = width / view.w;
  const center = point || { x: view.x + view.w / 2, y: view.y + view.h / 2 };
  return {
    x: center.x - (center.x - view.x) * ratio,
    y: center.y - (center.y - view.y) * ratio,
    w: width,
    h: view.h * ratio,
  };
}

export function svgPoint(event, inverse) {
  return new DOMPoint(event.clientX, event.clientY).matrixTransform(inverse);
}
