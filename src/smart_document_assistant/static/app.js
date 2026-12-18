"use strict";

const uploadForm = document.querySelector("#upload-form");
const documentFileInput = document.querySelector("#document-file");
const uploadButton = document.querySelector("#upload-button");
const documentList = document.querySelector("#document-list");
const documentCount = document.querySelector("#document-count");
const documentStatus = document.querySelector("#document-status");
const questionForm = document.querySelector("#question-form");
const questionInput = document.querySelector("#question-input");
const topKInput = document.querySelector("#top-k");
const searchButton = document.querySelector("#search-button");
const answerButton = document.querySelector("#answer-button");
const answerPanel = document.querySelector("#answer-panel");

function setMessage(element, message, kind = "info") {
  element.textContent = message;
  element.dataset.kind = kind;
}

function textElement(tagName, className, text) {
  const element = document.createElement(tagName);
  if (className) {
    element.className = className;
  }
  if (["answer-text", "passage-text"].includes(className)) {
    element.dir = "auto";
  }
  element.textContent = text;
  return element;
}

async function requestJson(path, options = {}) {
  const headers = { ...(options.headers || {}) };
  if (!(options.body instanceof FormData) && !headers["Content-Type"]) {
    headers["Content-Type"] = "application/json";
  }
  const response = await fetch(path, {
    ...options,
    headers,
  });

  const payload = await response.json();
  if (!response.ok) {
    const detail = payload.detail;
    const message = Array.isArray(detail)
      ? detail.map((item) => item.msg).join("; ")
      : detail || `Request failed with status ${response.status}.`;
    throw new Error(message);
  }
  return payload;
}

function formatBytes(size) {
  if (size < 1024) {
    return `${size} bytes`;
  }
  return `${(size / 1024).toFixed(1)} KB`;
}

function renderDocuments(documents) {
  documentList.replaceChildren();
  documentCount.textContent = String(documents.length);

  if (documents.length === 0) {
    documentList.append(
      textElement(
        "li",
        "empty-list",
        "No documents yet. Add an .md, .txt, .csv, .tsv, .pdf, .docx, .xls, or .xlsx file above.",
      ),
    );
    return;
  }

  for (const documentInfo of documents) {
    const row = document.createElement("li");
    row.className = "document-row";

    const details = document.createElement("div");
    details.append(textElement("span", "document-name", documentInfo.filename));
    details.append(
      textElement("span", "document-size", formatBytes(documentInfo.size_bytes)),
    );

    const deleteButton = textElement("button", "delete-button", "Remove");
    deleteButton.type = "button";
    deleteButton.setAttribute("aria-label", `Remove ${documentInfo.filename}`);
    deleteButton.addEventListener("click", () => removeDocument(documentInfo));

    row.append(details, deleteButton);
    documentList.append(row);
  }
}

async function refreshDocuments() {
  const documents = await requestJson("/documents");
  renderDocuments(documents);
}

async function removeDocument(documentInfo) {
  const shouldRemove = window.confirm(`Remove ${documentInfo.filename}?`);
  if (!shouldRemove) {
    return;
  }

  setMessage(documentStatus, `Removing ${documentInfo.filename}…`);
  try {
    await requestJson(`/documents/${encodeURIComponent(documentInfo.document_id)}`, {
      method: "DELETE",
    });
    await refreshDocuments();
    setMessage(documentStatus, `${documentInfo.filename} was removed.`, "success");
  } catch (error) {
    setMessage(documentStatus, error.message, "error");
  }
}

uploadForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const file = documentFileInput.files[0];
  if (!file) {
    setMessage(documentStatus, "Choose a supported document first.", "error");
    return;
  }
  if (file.size > 1_000_000) {
    setMessage(documentStatus, "The file must be no larger than 1 MB.", "error");
    return;
  }

  uploadButton.disabled = true;
  setMessage(documentStatus, `Adding ${file.name}…`);
  try {
    const formData = new FormData();
    formData.append("file", file);
    await requestJson("/documents/upload", {
      method: "POST",
      body: formData,
    });
    await refreshDocuments();
    uploadForm.reset();
    setMessage(documentStatus, `${file.name} was added and indexed.`, "success");
  } catch (error) {
    setMessage(documentStatus, error.message, "error");
  } finally {
    uploadButton.disabled = false;
  }
});

function setQuestionButtonsDisabled(disabled) {
  searchButton.disabled = disabled;
  answerButton.disabled = disabled;
}

function showPanelMessage(message, kind = "info") {
  answerPanel.replaceChildren(textElement("p", `answer-text ${kind}`, message));
}

function renderSources(sources) {
  if (sources.length === 0) {
    return null;
  }

  const list = document.createElement("ul");
  list.className = "source-list";
  for (const source of sources) {
    const item = document.createElement("li");
    item.className = "source-item";
    item.append(
      textElement(
        "div",
        "source-meta",
        `${source.source} · chunk ${source.chunk_index} · ${source.chunk_id}`,
      ),
    );
    if (source.text) {
      item.append(textElement("p", "passage-text", source.text));
    }
    list.append(item);
  }
  return list;
}

function renderSearchResults(result) {
  answerPanel.replaceChildren();
  if (!result.has_matches) {
    answerPanel.append(
      textElement("h3", "result-heading", "No matching passages"),
      textElement(
        "p",
        "answer-text",
        "Try a different wording or add a document that covers this topic.",
      ),
    );
    return;
  }

  answerPanel.append(
    textElement("h3", "result-heading", `${result.matches.length} matching passage(s)`),
  );
  const sources = result.matches.map((match) => ({
    ...match,
    text: match.text,
  }));
  answerPanel.append(renderSources(sources));
}

function renderAnswer(result) {
  answerPanel.replaceChildren(
    textElement("h3", "result-heading", "Grounded answer"),
    textElement("p", "answer-text", result.answer),
  );
  const sources = renderSources(result.sources);
  if (sources) {
    answerPanel.append(textElement("h3", "result-heading", "Sources"), sources);
  }
}

async function submitQuestion(endpoint, onSuccess) {
  const question = questionInput.value.trim();
  if (!question) {
    showPanelMessage("Enter a question first.", "error");
    questionInput.focus();
    return;
  }

  setQuestionButtonsDisabled(true);
  answerPanel.setAttribute("aria-busy", "true");
  showPanelMessage(endpoint.endsWith("answer") ? "Generating answer…" : "Searching documents…");
  try {
    const result = await requestJson(endpoint, {
      method: "POST",
      body: JSON.stringify({ question, top_k: Number(topKInput.value) }),
    });
    onSuccess(result);
  } catch (error) {
    showPanelMessage(error.message, "error");
  } finally {
    setQuestionButtonsDisabled(false);
    answerPanel.setAttribute("aria-busy", "false");
  }
}

questionForm.addEventListener("submit", (event) => {
  event.preventDefault();
  submitQuestion("/questions/ask", renderSearchResults);
});

answerButton.addEventListener("click", () => {
  submitQuestion("/questions/answer", renderAnswer);
});

refreshDocuments().catch((error) => {
  setMessage(documentStatus, error.message, "error");
});
