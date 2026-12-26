// Tabs
document.querySelectorAll(".tab").forEach((tab) => {
  tab.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((other) => {
      other.classList.toggle("active", other === tab);
      other.setAttribute("aria-current", other === tab ? "page" : "false");
    });
    document.querySelectorAll(".panel").forEach((panel) => {
      panel.classList.toggle("active", panel.id === `panel-${tab.dataset.tab}`);
    });
    searchTurn++;
    clearResults();
  });
});

// Results
const resultsEl    = document.getElementById("results");
const resultsTitle = document.getElementById("results-title");
const pile         = document.getElementById("pile");
const album        = document.getElementById("album");
const filmRolls    = document.getElementById("film-rolls");
const examplesEl   = document.getElementById("examples");

// Grows with every search and tab change, so that a late response can be told apart.
let searchTurn = 0;
let foundPhotos = [];
let foundQuery = "";

// Centre, width and tilt of the best photos on a 1280 by 900 sheet, in rank order.
// The spots are fixed by hand because a random pile would hide ranks and captions.
const PILE_SPOTS = [
  { kind: "print",  x: 560,  y: 215, w: 430, tilt: -4, tape: "butter", lead: true },
  { kind: "glossy", x: 968,  y: 150, w: 370, tilt: 5,  stamp: true },
  { kind: "print",  x: 192,  y: 268, w: 300, tilt: -9, ink: "black" },
  { kind: "film",   x: 1130, y: 425, w: 236, tilt: 8,  frames: 3 },
  { kind: "print",  x: 845,  y: 448, w: 300, tilt: 6,  tape: "green" },
  { kind: "glossy", x: 478,  y: 535, w: 310, tilt: -7 },
  { kind: "print",  x: 180,  y: 575, w: 290, tilt: 6 },
  { kind: "print",  x: 420,  y: 800, w: 320, tilt: -4, ink: "black" },
  { kind: "glossy", x: 770,  y: 830, w: 340, tilt: 4,  stamp: true },
  { kind: "print",  x: 1090, y: 790, w: 300, tilt: -6 },
];
const WORD_SLIP_SPOT = { x: 690, y: 655, w: 250, tilt: -3 };
const ALBUM_PRINT = { kind: "print" };
// The same condition as the narrow layout in style.css.
const narrowScreen = window.matchMedia("(max-width: 900px), (orientation: portrait)");

// Pocket cameras print the day in the corner. Flickr30k has no dates, so this is today.
const today = new Date();
const stampText = "'" + [today.getFullYear() % 100, today.getMonth() + 1, today.getDate()]
  .map((part) => String(part).padStart(2, "0")).join(" ");
document.querySelectorAll(".stamp").forEach((stamp) => { stamp.textContent = stampText; });

// Captions come from uploads, so they must never reach innerHTML unescaped.
function escapeHtml(text) {
  const entities = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
  return String(text).replace(/[&<>"']/g, (char) => entities[char]);
}

// Flickr30k separates punctuation with spaces, as in "a dog , running ."
function tidyCaption(caption) {
  return (caption || "").replace(/\s+([.,!?;:]|'s\b|n't\b)/g, "$1");
}

const noteTexts = new Map();
document.querySelectorAll(".note").forEach((note) => noteTexts.set(note, note.textContent));

// Writes under the form of the open tab.
function setNote(message, type = "") {
  const note = document.querySelector(".panel.active .note");
  note.textContent = message;
  note.className = `note ${type}`;
}

function clearResults() {
  resultsEl.classList.add("hidden");
  filmRolls.classList.remove("hidden");
  examplesEl.classList.remove("hidden");
  pile.innerHTML = "";
  album.innerHTML = "";
  noteTexts.forEach((text, note) => {
    note.textContent = text;
    note.className = "note";
  });
}

// Returns the JSON of a successful response, or throws a message for the user.
async function readResponse(response) {
  if (response.status === 429) throw new Error("Too many requests. Try again in a minute");
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(typeof body.detail === "string" ? body.detail : "Something went wrong. Try again");
  }
  return body;
}

function placeOnPile(element, spot, layer) {
  element.classList.add("pile-item", "just-dropped");
  const styles = { x: spot.x, y: spot.y, w: spot.w, tilt: `${spot.tilt}deg`, z: layer };
  Object.entries(styles).forEach(([name, value]) => element.style.setProperty(`--${name}`, value));
  return element;
}

// Portrait photos get a narrower and taller print, so that heads are not cut off.
// Only the album has room for photos of any shape.
function fitToPhoto(element, img) {
  const shape = img.naturalWidth / img.naturalHeight;
  const ratio = element.closest(".album") ? shape : Math.min(1.6, Math.max(0.8, shape));
  element.style.setProperty("--ratio", ratio);
  element.style.setProperty("--fit", Math.sqrt(ratio / 1.5));
}

function renderPhoto(photo, number, spot) {
  const caption = tidyCaption(photo.caption);
  const element = document.createElement("button");
  element.className = `${spot.kind} ${spot.lead ? "lead" : ""}`;
  element.setAttribute("aria-label", `Photo ${number}: ${caption}`);
  element.innerHTML = `
    ${spot.tape ? `<span class="tape ${spot.tape}"></span>` : ""}
    <span class="shot"><img src="${escapeHtml(photo.image_url)}" alt="" /><span class="rank">${number}</span>${spot.stamp ? `<span class="stamp">${stampText}</span>` : ""}</span>
    ${spot.kind === "print" ? `<span class="handwriting ${spot.ink || ""}">${escapeHtml(caption)}</span>` : ""}`;
  const img = element.querySelector("img");
  img.addEventListener("load", () => fitToPhoto(element, img));
  element.addEventListener("click", () => openViewer(photo.image_url, caption, number));
  return element;
}

function renderFilm(photos, firstNumber) {
  const film = document.createElement("div");
  film.className = "film";
  photos.forEach((photo, index) => {
    const caption = tidyCaption(photo.caption);
    const number = firstNumber + index;
    const frame = document.createElement("button");
    frame.className = "film-frame";
    frame.dataset.number = number;
    frame.setAttribute("aria-label", `Photo ${number}: ${caption}`);
    frame.innerHTML = `<img src="${escapeHtml(photo.image_url)}" alt="" />`;
    frame.addEventListener("click", () => openViewer(photo.image_url, caption, number));
    film.appendChild(frame);
  });
  return film;
}

// Photos higher on the sheet lie on top, which keeps the captions below them uncovered.
function layerOf(spot) {
  const above = PILE_SPOTS.filter((other) => other.y < spot.y).length;
  return (spot.lead ? 320 : 300) - above;
}

// Shows the best photos as a pile and returns how many it holds.
function renderPile(photos) {
  const sheet = document.createElement("div");
  sheet.className = "pile-sheet";
  let shown = 0;
  PILE_SPOTS.forEach((spot, turn) => {
    const onSpot = photos.slice(shown, shown + (spot.frames || 1));
    if (!onSpot.length) return;
    const element = spot.kind === "film"
      ? renderFilm(onSpot, shown + 1)
      : renderPhoto(onSpot[0], shown + 1, spot);
    placeOnPile(element, spot, layerOf(spot));
    element.style.setProperty("--turn", turn);
    sheet.appendChild(element);
    shown += onSpot.length;
  });
  const slip = renderWordSlip(photos);
  if (slip) sheet.appendChild(placeOnPile(slip, WORD_SLIP_SPOT, 310));
  pile.replaceChildren(sheet);
  return shown;
}

// Deals the photos to the columns in turn, so that ranks read from left to right.
function renderAlbum(photos, firstNumber) {
  const columns = Array.from({ length: narrowScreen.matches ? 2 : 4 }, () => {
    const column = document.createElement("div");
    column.className = "album-column";
    return column;
  });
  photos.forEach((photo, index) => {
    columns[index % columns.length].appendChild(renderPhoto(photo, firstNumber + index, ALBUM_PRINT));
  });
  album.replaceChildren(...columns);
}

function renderPhotos() {
  const inPile = renderPile(foundPhotos);
  renderAlbum(foundPhotos.slice(inPile), inPile + 1);
}

narrowScreen.addEventListener("change", () => {
  if (!resultsEl.classList.contains("hidden")) renderPhotos();
});

function showResults(found, title, elapsed) {
  if (found.results.length === 0) {
    clearResults();
    setNote("No photos found. Try describing it another way");
    return;
  }
  filmRolls.classList.add("hidden");
  examplesEl.classList.add("hidden");
  resultsEl.classList.remove("hidden");
  resultsTitle.textContent = title;
  // The search box already shows the words of a text search.
  resultsTitle.classList.toggle("visually-hidden", title === found.query);
  foundPhotos = found.results;
  foundQuery = found.query;
  renderPhotos();
  setNote(`${found.results.length} photos in ${(elapsed / 1000).toFixed(1)} s, 1 is the best match`);
}

const STOP = new Set([
  "a","an","the","is","are","was","were","in","on","at","to","of","and","or",
  "for","with","by","from","up","as","it","its","that","this","has","have",
  "had","be","been","being","not","no","but","if","so","into","over","after",
  "before","between","through","during","while","out","off","down","then",
  "there","here","where","when","what","who","which","how","all","each",
  "every","both","few","more","most","other","some","such","only","own",
  "same","also","back","he","she","they","him","her","his","their","them",
  "we","our","you","your","one","two","three","wearing","near","front",
  "looking","appears","next","another",
]);

function renderWordSlip(photos) {
  const queryWords = new Set(foundQuery.toLowerCase().split(/\s+/));
  const counts = {};
  for (const { caption } of photos) {
    const words = new Set((caption || "").toLowerCase().replace(/[.,!?;:'"()]/g, "").split(/\s+/));
    for (const word of words) {
      if (word.length < 3 || STOP.has(word) || queryWords.has(word)) continue;
      counts[word] = (counts[word] || 0) + 1;
    }
  }
  const common = Object.entries(counts).sort((a, b) => b[1] - a[1]).slice(0, 6);
  if (!common.length) return null;

  const slip = document.createElement("div");
  slip.className = "word-slip";
  slip.innerHTML = `<p>Common in these photos</p><div>${common
    .map(([word]) => `<button class="related-word handwriting">${escapeHtml(word)}</button>`)
    .join("")}</div>`;
  slip.querySelectorAll(".related-word").forEach((word) => {
    word.addEventListener("click", () => searchFor(word.textContent));
  });
  return slip;
}

// Photo viewer
const viewer        = document.getElementById("viewer");
const viewerPhoto   = document.getElementById("viewer-photo");
const viewerCaption = document.getElementById("viewer-caption");
const viewerNumber  = document.getElementById("viewer-number");

function openViewer(url, caption, number) {
  viewerPhoto.src = url;
  viewerPhoto.alt = caption;
  viewerCaption.textContent = caption;
  viewerNumber.textContent = number;
  viewer.showModal();
}

document.getElementById("viewer-close").addEventListener("click", () => viewer.close());
// The backdrop belongs to the dialog element, so its clicks are told apart by position.
viewer.addEventListener("click", (event) => {
  const box = viewer.getBoundingClientRect();
  const inside = event.clientX >= box.left && event.clientX <= box.right
    && event.clientY >= box.top && event.clientY <= box.bottom;
  if (event.target === viewer && !inside) viewer.close();
});

// Drop zones
function setupDropZone(dropId, fileInputId, previewId, placeholderId, clearBtnId, onFile, onClear) {
  const drop        = document.getElementById(dropId);
  const fileInput   = document.getElementById(fileInputId);
  const preview     = document.getElementById(previewId);
  const placeholder = document.getElementById(placeholderId);
  const clearBtn    = document.getElementById(clearBtnId);

  function loadFile(file) {
    if (!file || !file.type.startsWith("image/")) return;
    const url = URL.createObjectURL(file);
    preview.src = url;
    preview.classList.remove("hidden");
    placeholder.classList.add("hidden");
    clearBtn.classList.remove("hidden");
    onFile(file);
  }

  function reset() {
    preview.src = "";
    preview.classList.add("hidden");
    placeholder.classList.remove("hidden");
    clearBtn.classList.add("hidden");
    fileInput.value = "";
    onClear();
  }

  clearBtn.addEventListener("click", (e) => { e.stopPropagation(); reset(); });

  drop.addEventListener("dragover",  (e) => { e.preventDefault(); drop.classList.add("drag-over"); });
  drop.addEventListener("dragleave", ()  => drop.classList.remove("drag-over"));
  drop.addEventListener("drop", (e) => {
    e.preventDefault();
    drop.classList.remove("drag-over");
    loadFile(e.dataTransfer.files[0]);
  });

  fileInput.addEventListener("change", () => loadFile(fileInput.files[0]));
  return reset;
}

// Photo search
let searchFile = null;
const imageBtnEl = document.getElementById("image-btn");

setupDropZone("search-drop", "search-file", "search-preview", "search-placeholder", "search-clear", (file) => {
  searchFile = file;
  imageBtnEl.disabled = false;
}, () => {
  searchFile = null;
  imageBtnEl.disabled = true;
});

imageBtnEl.addEventListener("click", async () => {
  if (!searchFile) return;
  imageBtnEl.disabled = true;
  const turn = ++searchTurn;
  setNote("Looking for similar photos");

  const form = new FormData();
  form.append("image", searchFile);
  form.append("top_k", 36);

  const started = Date.now();
  try {
    const found = await readResponse(await fetch("/api/search/image", { method: "POST", body: form }));
    if (turn !== searchTurn) return;
    showResults(found, "Similar to your photo", Date.now() - started);
    resultsEl.scrollIntoView({ block: "start" });
  } catch (error) {
    if (turn === searchTurn) setNote(error.message, "error");
  } finally {
    imageBtnEl.disabled = !searchFile;
  }
});

// Text search
const textBtnEl   = document.getElementById("text-btn");
const textQueryEl = document.getElementById("text-query");

async function runTextSearch() {
  const query = textQueryEl.value.trim();
  if (!query) return;
  textBtnEl.disabled = true;
  const turn = ++searchTurn;
  setNote("Searching");

  const started = Date.now();
  try {
    const found = await readResponse(await fetch("/api/search/text", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, top_k: 36 }),
    }));
    if (turn !== searchTurn) return;
    showResults(found, query, Date.now() - started);
    window.scrollTo({ top: 0 });
  } catch (error) {
    if (turn === searchTurn) setNote(error.message, "error");
  } finally {
    textBtnEl.disabled = false;
  }
}

function searchFor(query) {
  closeAutocomplete();
  textQueryEl.value = query;
  // Related words also appear under photo searches, where the text tab is closed.
  const textTab = document.querySelector('.tab[data-tab="text"]');
  if (!textTab.classList.contains("active")) textTab.click();
  runTextSearch();
}

examplesEl.querySelectorAll(".example").forEach((example) => {
  example.addEventListener("click", () => searchFor(example.dataset.query));
});

textBtnEl.addEventListener("click", () => { closeAutocomplete(); runTextSearch(); });
textQueryEl.addEventListener("keydown", (e) => {
  if (e.key === "Enter") { closeAutocomplete(); runTextSearch(); }
  else if (e.key === "ArrowDown") { e.preventDefault(); navigateAutocomplete(1); }
  else if (e.key === "ArrowUp") { e.preventDefault(); navigateAutocomplete(-1); }
  else if (e.key === "Escape") { closeAutocomplete(); }
});

// Autocomplete
const acList = document.getElementById("autocomplete-list");
let acIndex = -1;
let acDebounce = null;

function closeAutocomplete() {
  clearTimeout(acDebounce);
  acDebounce = null;
  acList.classList.add("hidden");
  acList.innerHTML = "";
  acIndex = -1;
}

function navigateAutocomplete(dir) {
  const items = acList.querySelectorAll(".autocomplete-item");
  if (!items.length) return;
  items[acIndex]?.classList.remove("active");
  acIndex = Math.max(-1, Math.min(items.length - 1, acIndex + dir));
  if (acIndex >= 0) {
    items[acIndex].classList.add("active");
    textQueryEl.value = items[acIndex].textContent;
  }
}

textQueryEl.addEventListener("input", () => {
  clearTimeout(acDebounce);
  const q = textQueryEl.value.trim();
  if (q.length < 2) { closeAutocomplete(); return; }
  const request = setTimeout(async () => {
    try {
      const res = await fetch(`/api/search/autocomplete?q=${encodeURIComponent(q)}`);
      const data = await res.json();
      // A search or newer typing has replaced this request.
      if (acDebounce !== request) return;
      if (!data.results.length) { closeAutocomplete(); return; }
      acList.innerHTML = data.results
        .map((t) => `<div class="autocomplete-item">${escapeHtml(t)}</div>`)
        .join("");
      acList.classList.remove("hidden");
      acIndex = -1;
      acList.querySelectorAll(".autocomplete-item").forEach((item) => {
        item.addEventListener("click", () => {
          textQueryEl.value = item.textContent;
          closeAutocomplete();
          runTextSearch();
        });
      });
    } catch (e) { closeAutocomplete(); }
  }, 150);
  acDebounce = request;
});

document.addEventListener("click", (e) => {
  if (!e.target.closest(".search-dock")) closeAutocomplete();
});

// Upload
let uploadFile = null;
const uploadBtnEl = document.getElementById("upload-btn");
const uploadCaptionEl = document.getElementById("upload-caption");

const resetUpload = setupDropZone("upload-drop", "upload-file", "upload-preview", "upload-placeholder", "upload-clear", (file) => {
  uploadFile = file;
  uploadBtnEl.disabled = false;
}, () => {
  uploadFile = null;
  uploadBtnEl.disabled = true;
});

uploadBtnEl.addEventListener("click", async () => {
  if (!uploadFile) return;
  const caption = uploadCaptionEl.value.trim();
  if (!caption) { setNote("Write a caption first", "error"); return; }

  uploadBtnEl.disabled = true;
  setNote("Uploading");

  const form = new FormData();
  form.append("image", uploadFile);
  form.append("caption", caption);

  try {
    await readResponse(await fetch("/api/upload/image", { method: "POST", body: form }));
    uploadCaptionEl.value = "";
    resetUpload();
    setNote("Photo added. You can search for it now", "success");
  } catch (error) {
    setNote(error.message, "error");
  } finally {
    uploadBtnEl.disabled = !uploadFile;
  }
});
