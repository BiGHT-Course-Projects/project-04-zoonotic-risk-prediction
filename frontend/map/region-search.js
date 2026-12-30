import { $, escapeHTML } from "../shared/ui.js";
import { SEARCH_RESULT_LIMIT } from "./map-config.js";

export function setupRegionSearch({ getRegions, onSelect }) {
  // Search by NUTS code, region name, or country, ignoring accents.
  const normalizeRegionSearch = (value) =>
    value
      .normalize("NFD")
      .replace(/[\u0300-\u036f]/g, "")
      .toLowerCase()
      .trim();
  let regionSearchMatches = [];
  function searchRegions() {
    const query = normalizeRegionSearch($("#region-search-input").value);
    const results = $("#region-search-results");
    results.hidden = !query;
    regionSearchMatches = query
      ? getRegions()
          .filter((region) =>
            normalizeRegionSearch(`${region.id} ${region.name} ${region.countryName}`).includes(
              query,
            ),
          )
          // Exact NUTS codes come first; other matches stay alphabetical.
          .sort(
            (a, b) =>
              Number(normalizeRegionSearch(b.id) === query) -
                Number(normalizeRegionSearch(a.id) === query) || a.name.localeCompare(b.name),
          )
          .slice(0, SEARCH_RESULT_LIMIT)
      : [];
    results.innerHTML = regionSearchMatches.length
      ? regionSearchMatches
          .map(
            (region) =>
              `<button type="button" data-search-region="${escapeHTML(region.id)}">
                <strong>${escapeHTML(region.name)}</strong>
                <small>${escapeHTML(region.id)} · ${escapeHTML(region.countryName)}</small>
              </button>`,
          )
          .join("")
      : "<p>No matching regions</p>";
  }
  function chooseSearchRegion(id) {
    onSelect(id);
    $("#region-search-input").value = "";
    $("#region-search-results").hidden = true;
  }
  $("#region-search-input").addEventListener("input", searchRegions);
  $("#region-search-input").addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      event.stopPropagation();
      event.currentTarget.value = "";
      searchRegions();
    }
  });
  $("#region-search-form").addEventListener("submit", (event) => {
    event.preventDefault();
    if (regionSearchMatches.length && $("#region-search-input").value.trim())
      chooseSearchRegion(regionSearchMatches[0].id);
  });
  $("#region-search-results").addEventListener("click", (event) => {
    const button = event.target.closest("[data-search-region]");
    if (button) chooseSearchRegion(button.dataset.searchRegion);
  });
}
