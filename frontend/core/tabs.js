// Generic 4-way tab switcher (Library / Develop / Edit / Release) - stays
// tab-agnostic on purpose so it never needs to import from tabs/*. The one
// tab-specific behavior (re-observing thumbnail cells when Library becomes
// active, since IntersectionObserver readings taken while display:none are
// invalid) is exposed as a registration hook instead of a direct import.
// Scoped to #tab-bar specifically, not a bare ".tab-btn" - Release's
// Digital/Physical sub-tabs reuse the same .tab-btn class for styling (see
// tabs/release.js) but must NOT be picked up here, or clicking one would
// call switchTab(undefined) and hide every view.
const tabButtons = Array.from(document.querySelectorAll("#tab-bar .tab-btn"));
const views = {
  library: document.getElementById("library-view"),
  develop: document.getElementById("develop-view"),
  edit: document.getElementById("edit-view"),
  release: document.getElementById("release-view"),
};

let onLibraryActivated = null;

export function registerOnLibraryTabActivated(fn) {
  onLibraryActivated = fn;
}

export function switchTab(name) {
  tabButtons.forEach(b => b.classList.toggle("active", b.dataset.tab === name));
  Object.entries(views).forEach(([key, view]) => view.classList.toggle("active", key === name));
  if (name === "library" && onLibraryActivated) onLibraryActivated();
}

tabButtons.forEach(btn => btn.addEventListener("click", () => switchTab(btn.dataset.tab)));
