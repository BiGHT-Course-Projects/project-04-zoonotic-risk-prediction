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
  let pinch = null;
  let pendingFrame = null;
  const pointers = new Map();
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

  function scheduleMapView() {
    if (pendingFrame !== null) return;
    pendingFrame = requestAnimationFrame(() => {
      pendingFrame = null;
      applyMapView();
    });
  }

  function finishMapView() {
    if (pendingFrame === null) return;
    cancelAnimationFrame(pendingFrame);
    pendingFrame = null;
    applyMapView();
  }

  const midpoint = (a, b) => ({
    clientX: (a.clientX + b.clientX) / 2,
    clientY: (a.clientY + b.clientY) / 2,
  });
  const distance = (a, b) => Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY);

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
    if (pointers.size >= 2) return;
    stopCenterAnimation();
    finishMapView();
    pointers.set(event.pointerId, { clientX: event.clientX, clientY: event.clientY });
    const inverse = mapSvg.getScreenCTM().inverse();
    if (pointers.size === 2) {
      const [first, second] = pointers.values();
      pinch = {
        view: { ...mapState.view },
        inverse,
        center: mapPoint(midpoint(first, second), inverse),
        distance: distance(first, second),
      };
      if (mapPointer) mapPointer.moved = true;
      mapSvg.classList.add("dragging");
      mapSvg.setPointerCapture(event.pointerId);
      return;
    }
    mapPointer = {
      id: event.pointerId,
      start: mapPoint(event, inverse),
      view: { ...mapState.view },
      inverse,
      moved: false,
      region: event.target.closest("[data-raw-region]")?.dataset.rawRegion,
    };
    mapSvg.setPointerCapture(event.pointerId);
  });
  mapSvg.addEventListener("pointermove", (event) => {
    if (pinch && !pointers.has(event.pointerId)) return;
    if (pointers.has(event.pointerId)) {
      pointers.set(event.pointerId, { clientX: event.clientX, clientY: event.clientY });
    }
    if (pinch && pointers.size >= 2) {
      const [first, second] = pointers.values();
      const currentDistance = distance(first, second);
      if (currentDistance > 0 && pinch.distance > 0) {
        const currentCenter = mapPoint(midpoint(first, second), pinch.inverse);
        const view = zoomView(
          pinch.view,
          pinch.distance / currentDistance,
          MIN_VIEW_WIDTH,
          MAX_VIEW_WIDTH,
          pinch.center,
        );
        const ratio = view.w / pinch.view.w;
        view.x -= (currentCenter.x - pinch.center.x) * ratio;
        view.y -= (currentCenter.y - pinch.center.y) * ratio;
        mapState.view = view;
        scheduleMapView();
      }
      $("#raw-map-tooltip").hidden = true;
      return;
    }
    if (mapPointer) {
      if (event.pointerId !== mapPointer.id) return;
      const current = mapPoint(event, mapPointer.inverse);
      const dx = current.x - mapPointer.start.x;
      const dy = current.y - mapPointer.start.y;
      if (Math.abs(dx) + Math.abs(dy) > (DRAG_THRESHOLD * mapState.view.w) / INITIAL_VIEW.w)
        mapPointer.moved = true;
      if (mapPointer.moved) {
        mapState.view.x = mapPointer.view.x - dx;
        mapState.view.y = mapPointer.view.y - dy;
        mapSvg.classList.add("dragging");
        scheduleMapView();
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
  function endPointer(event, cancelled = false) {
    if (!pointers.has(event.pointerId)) return;
    finishMapView();
    const wasPinching = Boolean(pinch);
    pointers.delete(event.pointerId);
    if (
      !cancelled &&
      !wasPinching &&
      mapPointer?.id === event.pointerId &&
      !mapPointer.moved &&
      mapPointer.region
    )
      onSelect(mapPointer.region);
    pinch = null;
    if (pointers.size === 1 && wasPinching) {
      const [id, point] = pointers.entries().next().value;
      const inverse = mapSvg.getScreenCTM().inverse();
      mapPointer = {
        id,
        start: mapPoint(point, inverse),
        view: { ...mapState.view },
        inverse,
        moved: true,
        region: null,
      };
    } else if (!pointers.size) {
      mapPointer = null;
      mapSvg.classList.remove("dragging");
    }
    if (mapSvg.hasPointerCapture(event.pointerId)) mapSvg.releasePointerCapture(event.pointerId);
  }
  mapSvg.addEventListener("pointerup", (event) => endPointer(event));
  mapSvg.addEventListener("pointercancel", (event) => endPointer(event, true));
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
