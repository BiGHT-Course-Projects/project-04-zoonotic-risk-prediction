import { loadMapMetadata, loadMapBoundaries } from "../shared/data.js?v=mobile-04";
import { MapGeometry } from "./map-geometry.js";
import { makeSVG } from "../shared/ui.js";
import { GEOMETRY_BATCH_SIZE, DRAW_PROGRESS_START, DRAW_PROGRESS_RANGE } from "./map-config.js";

export async function loadRegions({ onProgress }) {
  await onProgress(30, "Loading region names…");
  const regionData = await loadMapMetadata();
  const metadata = new Map(regionData.regions.map((region) => [region.id, region]));
  await onProgress(40, "Downloading detailed map boundaries…");
  const data = await loadMapBoundaries();
  const regions = [];
  const fragment = document.createDocumentFragment();
  let completed = 0;
  await onProgress(DRAW_PROGRESS_START, "Drawing region boundaries…");
  for (const feature of data.features) {
    if (completed++ % GEOMETRY_BATCH_SIZE === 0)
      await onProgress(
        DRAW_PROGRESS_START + Math.round((DRAW_PROGRESS_RANGE * completed) / data.features.length),
        `Drawing regions · ${completed} / ${data.features.length}`,
      );
    const d = MapGeometry.path(feature.geometry);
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
