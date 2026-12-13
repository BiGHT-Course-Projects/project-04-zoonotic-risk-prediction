"use strict";

// Shared navigation stays independent of each page's controls and data.
(() => {
  const views = Array.from(
    document.querySelectorAll(".workspace-nav [aria-controls]"),
    (button) => ({
      button,
      panel: document.getElementById(button.getAttribute("aria-controls")),
    }),
  );

  for (const view of views) {
    view.button.addEventListener("click", () => {
      for (const { button, panel } of views) {
        const selected = button === view.button;
        button.setAttribute("aria-pressed", String(selected));
        panel.hidden = !selected;
      }
      document.body.classList.toggle("manual-view-active", view.panel.id !== "map-view");
      if (view.panel.id !== "video-view") {
        document.getElementById("tutorial-video")?.pause();
      }
    });
  }
})();
