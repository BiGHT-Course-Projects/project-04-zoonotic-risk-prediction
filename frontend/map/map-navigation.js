import { $ } from "../shared/ui.js";
import { svgPoint, zoomView } from "./map-geometry.js";
import {
  INITIAL_VIEW,
  MIN_VIEW_WIDTH,
  MAX_VIEW_WIDTH,
  REGION_FIT_PADDING,
  MIN_REGION_VIEW_WIDTH,
  CENTER_ANIMATION_MS,
  DRAG_THRESHOLD,
  WHEEL_ZOOM_STEP,
  ZOOM_STEP,
  TOOLTIP_GAP_PX,
  TOOLTIP_MARGIN_PX,
} from "./map-config.js";

// One keyboard handler per map avoids attaching listeners to every region.
export function setupMapKeyboard({ map, getAreas, getSelectedId, selector, attribute, onSelect }) {
  // Keep the last focused area in the tab order, including when focus comes
  // from assistive technology rather than an arrow-key event.
  map.addEventListener("focusin", (event) => {
    const focused = event.target.closest(selector);
    if (!focused || !map.contains(focused)) return;
    const previous = map.querySelector(`${selector}[tabindex="0"]`);
    if (previous && previous !== focused) previous.setAttribute("tabindex", "-1");
    focused.setAttribute("tabindex", "0");
  });
  map.addEventListener("keydown", (event) => {
    const areas = getAreas();
    if (!areas.length) return;
    const focused = event.target.closest(selector)?.getAttribute(attribute);
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      const id = focused || getSelectedId() || areas[0].id;
      onSelect(id);
      return;
    }
    if (!["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"].includes(event.key)) return;
    event.preventDefault();
    const direction = ["ArrowLeft", "ArrowUp"].includes(event.key) ? -1 : 1;
    const current = areas.findIndex((area) => area.id === (focused || getSelectedId()));
    const next =
      current < 0
        ? direction > 0
          ? 0
          : areas.length - 1
        : (current + direction + areas.length) % areas.length;
    areas[next].element.focus();
  });
}

export function createMapNavigation({ mapSvg, mapState, onSelect, tooltipContent }) {
  let mapPointer = null;
  // Map navigation
  function applyMapView() {
    const { x, y, w, h } = mapState.view;
    mapSvg.setAttribute("viewBox", `${x} ${y} ${w} ${h}`);
    mapSvg.style.setProperty(
      "--highlight-scale",
      Math.min(1, Math.max(0.35, INITIAL_VIEW.w / w / 3)),
    );
  }

  function mapPoint(event, inverse = mapSvg.getScreenCTM()?.inverse()) {
    return inverse ? svgPoint(event, inverse) : { x: 0, y: 0 };
  }

  function zoomMap(factor, point) {
    stopCenterAnimation();
    mapState.view = zoomView(mapState.view, factor, MIN_VIEW_WIDTH, MAX_VIEW_WIDTH, point);
    applyMapView();
  }

  function zoomToSelected() {
    stopCenterAnimation();
    const region = mapState.selected;
    if (!region) return;
    const bounds = region.element.getBBox();
    const viewport = mapSvg.getBoundingClientRect();
    if (!bounds.width || !bounds.height || !viewport.width || !viewport.height) return;
    const aspect = viewport.width / viewport.height;
    // Fit the entire region with breathing room, including multipart geometry.
    const width = Math.max(
      bounds.width * REGION_FIT_PADDING,
      bounds.height * REGION_FIT_PADDING * aspect,
      MIN_REGION_VIEW_WIDTH,
    );
    const height = width / aspect;
    mapState.view = {
      x: bounds.x + bounds.width / 2 - width / 2,
      y: bounds.y + bounds.height / 2 - height / 2,
      w: width,
      h: height,
    };
    $("#raw-map-tooltip").hidden = true;
    applyMapView();
  }
  // Smooth centering without changing zoom
  let centerAnimation = null;
  function stopCenterAnimation() {
    if (centerAnimation !== null) cancelAnimationFrame(centerAnimation);
    centerAnimation = null;
  }
  function centerRegion(region) {
    stopCenterAnimation();
    const bounds = region.element.getBBox();
    const start = { ...mapState.view };
    const target = {
      x: bounds.x + bounds.width / 2 - start.w / 2,
      y: bounds.y + bounds.height / 2 - start.h / 2,
    };
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      Object.assign(mapState.view, target);
      applyMapView();
      return;
    }
    const began = performance.now();
    function animate(now) {
      const progress = Math.min(1, (now - began) / CENTER_ANIMATION_MS);
      const eased = 1 - Math.pow(1 - progress, 3);
      mapState.view.x = start.x + (target.x - start.x) * eased;
      mapState.view.y = start.y + (target.y - start.y) * eased;
      applyMapView();
      centerAnimation = progress < 1 ? requestAnimationFrame(animate) : null;
    }
    centerAnimation = requestAnimationFrame(animate);
  }

  setupMapKeyboard({
    map: mapSvg,
    getAreas: () => mapState.regions,
    getSelectedId: () => mapState.selected?.id,
    selector: "[data-raw-region]",
    attribute: "data-raw-region",
    onSelect,
  });

  // Pointer controls: click to select, drag to pan, scroll to zoom
  mapSvg.addEventListener("pointerdown", (event) => {
    if (event.button !== 0) return;
    stopCenterAnimation();
    const inverse = mapSvg.getScreenCTM().inverse();
    mapPointer = {
      start: mapPoint(event, inverse),
      view: { ...mapState.view },
      inverse,
      moved: false,
      region: event.target.closest("[data-raw-region]")?.dataset.rawRegion,
    };
    mapSvg.setPointerCapture(event.pointerId);
  });
  mapSvg.addEventListener("pointermove", (event) => {
    if (mapPointer) {
      const current = mapPoint(event, mapPointer.inverse);
      const dx = current.x - mapPointer.start.x;
      const dy = current.y - mapPointer.start.y;
      if (Math.abs(dx) + Math.abs(dy) > (DRAG_THRESHOLD * mapState.view.w) / INITIAL_VIEW.w)
        mapPointer.moved = true;
      if (mapPointer.moved) {
        mapState.view.x = mapPointer.view.x - dx;
        mapState.view.y = mapPointer.view.y - dy;
        mapSvg.classList.add("dragging");
        applyMapView();
      }
      $("#raw-map-tooltip").hidden = true;
      return;
    }
    const id = event.target.closest("[data-raw-region]")?.dataset.rawRegion;
    const region = mapState.regions.find((item) => item.id === id);
    const tooltip = $("#raw-map-tooltip");
    if (!region) {
      tooltip.hidden = true;
      return;
    }
    tooltip.innerHTML = tooltipContent(region);
    tooltip.hidden = false;
    const bounds = $(".raw-map-viewport").getBoundingClientRect();
    const x = event.clientX - bounds.left;
    const y = event.clientY - bounds.top;
    const width = tooltip.offsetWidth;
    const height = tooltip.offsetHeight;
    const left =
      x + TOOLTIP_GAP_PX + width <= bounds.width - TOOLTIP_MARGIN_PX
        ? x + TOOLTIP_GAP_PX
        : x - width - TOOLTIP_GAP_PX;
    const top =
      y - height - TOOLTIP_GAP_PX >= TOOLTIP_MARGIN_PX
        ? y - height - TOOLTIP_GAP_PX
        : y + TOOLTIP_GAP_PX;
    tooltip.style.left = `${Math.max(TOOLTIP_MARGIN_PX, Math.min(bounds.width - width - TOOLTIP_MARGIN_PX, left))}px`;
    tooltip.style.top = `${Math.max(TOOLTIP_MARGIN_PX, Math.min(bounds.height - height - TOOLTIP_MARGIN_PX, top))}px`;
  });
  mapSvg.addEventListener("pointerup", (event) => {
    if (mapPointer && !mapPointer.moved && mapPointer.region) onSelect(mapPointer.region);
    mapPointer = null;
    mapSvg.classList.remove("dragging");
    if (mapSvg.hasPointerCapture(event.pointerId)) mapSvg.releasePointerCapture(event.pointerId);
  });
  mapSvg.addEventListener("pointercancel", () => {
    mapPointer = null;
    mapSvg.classList.remove("dragging");
  });
  mapSvg.addEventListener("pointerleave", () => {
    $("#raw-map-tooltip").hidden = true;
  });
  mapSvg.addEventListener(
    "wheel",
    (event) => {
      event.preventDefault();
      zoomMap(event.deltaY > 0 ? WHEEL_ZOOM_STEP : 1 / WHEEL_ZOOM_STEP, mapPoint(event));
      $("#raw-map-tooltip").hidden = true;
    },
    { passive: false },
  );
  $("#raw-zoom-in").onclick = () => zoomMap(ZOOM_STEP);
  $("#raw-zoom-out").onclick = () => zoomMap(1 / ZOOM_STEP);
  $("#raw-reset-view").onclick = () => {
    stopCenterAnimation();
    mapState.view = { ...INITIAL_VIEW };
    applyMapView();
  };

  applyMapView();
  return { centerRegion, zoomToSelected };
}
