import { loadMapMetadata, loadMapBoundaries } from "../shared/data.js?v=mobile-05";
import { MapGeometry } from "./map-geometry.js";
import { makeSVG } from "../shared/ui.js";
import {
  MAP_SCALE,
  GEOMETRY_BATCH_SIZE,
  DRAW_PROGRESS_START,
  DRAW_PROGRESS_RANGE,
} from "./map-config.js";

export async function loadRegions({ onProgress }) {
  await onProgress(30, "Loading region names…");
  const regionData = await loadMapMetadata();
  const metadata = new Map(regionData.regions.map((region) => [region.id, region]));
  await onProgress(40, "Downloading detailed map boundaries…");
  const data = await loadMapBoundaries();
  if (data.projection_scale != null && data.projection_scale !== MAP_SCALE)
    throw new Error("Map projection changed; regenerate the phone boundaries.");
  const regions = [];
  const fragment = document.createDocumentFragment();
  // Preprojected paths are cheap to prepare, so phones can draw more per frame.
  const batchSize = data.projection_scale != null ? GEOMETRY_BATCH_SIZE * 4 : GEOMETRY_BATCH_SIZE;
  let completed = 0;
  await onProgress(DRAW_PROGRESS_START, "Drawing region boundaries…");
  for (const feature of data.features) {
    if (completed++ % batchSize === 0)
      await onProgress(
        DRAW_PROGRESS_START + Math.round((DRAW_PROGRESS_RANGE * completed) / data.features.length),
        `Drawing regions · ${completed} / ${data.features.length}`,
      );
    const d = typeof feature.path === "string" ? feature.path : MapGeometry.path(feature.geometry);
    if (!d) continue;
    const id = feature.properties.NUTS_ID;
    const element = makeSVG("path", {
      d,
      class: "raw-boundary",
      "data-raw-region": id,
      role: "button",
      tabindex: -1,
    });
    fragment.append(element);
    const region = metadata.get(id);
    regions.push({
      id,
      element,
      name: region?.name || feature.properties.NUTS_NAME || id,
      countryName: region?.countryName || feature.properties.CNTR_CODE || "",
      level: null,
    });
  }
  return { fragment, regions };
}
