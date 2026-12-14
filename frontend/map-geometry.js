import { MAP_SCALE } from "./map-config.js";
// Both map views use the same projection and unsimplified source coordinates.
export const MapGeometry = (() => {
  const paths = new WeakMap();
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
          return points.length > 3 ? `M${points.map(([x, y]) => `${x},${y}`).join("L")}Z` : "";
        })
        .join("");
      paths.set(geometry, path);
      return path;
    },
  };
})();
