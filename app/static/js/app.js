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
    clearResults();
    examplesEl.classList.remove("hidden");
  });
});

// Results
const PAGE_SIZE = 12;
const statusEl     = document.getElementById("status");
const resultsEl    = document.getElementById("results");
const resultsTitle = document.getElementById("results-title");
const resultsCount = document.getElementById("results-count");
const resultsTime  = document.getElementById("results-time");
const grid         = document.getElementById("grid");
const relatedEl    = document.getElementById("related-searches");
const relatedWords = document.getElementById("related-words");
const spinner      = document.getElementById("spinner");
const loadMoreBtn  = document.getElementById("load-more-btn");
const examplesEl   = document.getElementById("examples");

let allResults = [];
let displayedCount = 0;

// Captions come from uploads, so they must never reach innerHTML unescaped.
function escapeHtml(text) {
  const entities = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
  return String(text).replace(/[&<>"']/g, (char) => entities[char]);
}

// Flickr30k separates punctuation with spaces, as in "a dog , running ."
function tidyCaption(caption) {
  return (caption || "").replace(/\s+([.,!?;:]|'s\b|n't\b)/g, "$1");
}

function showSpinner(message) {
  spinner.querySelector(".spinner-text").textContent = message;
  spinner.classList.remove("hidden");
}

function hideSpinner() { spinner.classList.add("hidden"); }

function setStatus(message, type = "") {
  statusEl.textContent = message;
  statusEl.className = `status ${type}`;
}

function clearResults() {
  resultsEl.classList.add("hidden");
  relatedEl.classList.add("hidden");
  statusEl.classList.add("hidden");
  grid.innerHTML = "";
  allResults = [];
  displayedCount = 0;
  hideSpinner();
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

function renderResult(photo, number) {
  const caption = tidyCaption(photo.caption);
  const frame = document.createElement("button");
  frame.className = "frame result";
  frame.innerHTML = `
    <span class="photo-area"><img src="${escapeHtml(photo.image_url)}" alt="" /></span>
    <span class="frame-text"><span class="frame-number">${number}</span><span class="frame-caption">${escapeHtml(caption)}</span></span>`;
  frame.addEventListener("click", () => openViewer(photo.image_url, caption, number));
  return frame;
}

function showResults(found, title, elapsed) {
  hideSpinner();
  allResults = found.results;
  if (allResults.length === 0) {
    setStatus("No photos found");
    return;
  }
  resultsTitle.textContent = title;
  resultsTime.textContent = `${(elapsed / 1000).toFixed(1)} s`;
  resultsEl.classList.remove("hidden");
  showRelated(allResults, found.query);
  showNextPage();
}

function showNextPage() {
  const end = Math.min(displayedCount + PAGE_SIZE, allResults.length);
  for (let i = displayedCount; i < end; i++) {
    grid.appendChild(renderResult(allResults[i], i + 1));
  }
  displayedCount = end;
  resultsCount.textContent = `${displayedCount} of ${allResults.length} photos`;
  loadMoreBtn.classList.toggle("hidden", displayedCount === allResults.length);
}

loadMoreBtn.addEventListener("click", showNextPage);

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

function showRelated(results, query) {
  const queryWords = new Set(query.toLowerCase().split(/\s+/));
  const counts = {};
  for (const { caption } of results) {
    const words = new Set((caption || "").toLowerCase().replace(/[.,!?;:'"()]/g, "").split(/\s+/));
    for (const word of words) {
      if (word.length < 3 || STOP.has(word) || queryWords.has(word)) continue;
      counts[word] = (counts[word] || 0) + 1;
    }
  }
  const common = Object.entries(counts).sort((a, b) => b[1] - a[1]).slice(0, 8);
  if (!common.length) return;

  relatedWords.innerHTML = common
    .map(([word]) => `<button class="related-word">${escapeHtml(word)}</button>`)
    .join("");
  relatedEl.classList.remove("hidden");
  relatedWords.querySelectorAll(".related-word").forEach((word) => {
    word.addEventListener("click", () => searchFor(word.textContent));
  });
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
  clearResults();
  showSpinner("Looking for similar photos");

  const form = new FormData();
  form.append("image", searchFile);
  form.append("top_k", 36);

  const started = Date.now();
  try {
    const found = await readResponse(await fetch("/api/search/image", { method: "POST", body: form }));
    showResults(found, "Similar to your photo", Date.now() - started);
  } catch (error) {
    hideSpinner();
    setStatus(error.message, "error");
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
  clearResults();
  examplesEl.classList.add("hidden");
  showSpinner("Searching");

  const started = Date.now();
  try {
    const found = await readResponse(await fetch("/api/search/text", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, top_k: 36 }),
    }));
    showResults(found, query, Date.now() - started);
  } catch (error) {
    hideSpinner();
    setStatus(error.message, "error");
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
  window.scrollTo({ top: 0 });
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
  if (!e.target.closest(".search-wrap")) closeAutocomplete();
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
  if (!caption) { setStatus("Add a caption first", "error"); return; }

  uploadBtnEl.disabled = true;
  statusEl.classList.add("hidden");
  showSpinner("Uploading");

  const form = new FormData();
  form.append("image", uploadFile);
  form.append("caption", caption);

  try {
    await readResponse(await fetch("/api/upload/image", { method: "POST", body: form }));
    uploadCaptionEl.value = "";
    resetUpload();
    setStatus("Photo added. You can search for it now", "success");
  } catch (error) {
    setStatus(error.message, "error");
  } finally {
    hideSpinner();
    uploadBtnEl.disabled = !uploadFile;
  }
});
