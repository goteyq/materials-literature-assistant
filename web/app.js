const state = {
  running: false,
  runStartedAt: 0,
  timerId: null,
};

const elements = {
  form: document.getElementById("chat-form"),
  input: document.getElementById("chat-input"),
  sendButton: document.getElementById("send-button"),
  messages: document.getElementById("messages"),
  emptyState: document.getElementById("empty-state"),
  statusStrip: document.getElementById("status-strip"),
  runState: document.getElementById("run-state"),
  elapsedTime: document.getElementById("elapsed-time"),
  conversationScroll: document.getElementById("conversation-scroll"),
  messageTemplate: document.getElementById("message-template"),
};

function setRunState(running, label) {
  state.running = running;
  elements.sendButton.disabled = running;
  elements.input.disabled = running;
  elements.runState.textContent = label;

  if (running) {
    state.runStartedAt = Date.now();
    state.timerId = window.setInterval(updateElapsedTime, 1000);
    updateElapsedTime();
  } else {
    if (state.timerId) {
      window.clearInterval(state.timerId);
      state.timerId = null;
    }
    elements.elapsedTime.textContent = "";
  }
}

function updateElapsedTime() {
  if (!state.running) {
    elements.elapsedTime.textContent = "";
    return;
  }
  const seconds = Math.max(0, Math.floor((Date.now() - state.runStartedAt) / 1000));
  const minutes = Math.floor(seconds / 60);
  const remaining = seconds % 60;
  elements.elapsedTime.textContent = `${minutes}:${String(remaining).padStart(2, "0")}`;
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

function nl2br(value) {
  return escapeHtml(value).replaceAll("\n", "<br>");
}

function artifactLabel(key) {
  const labels = {
    selected_archive_csv: "Download selected archive CSV",
    selected_archive_json: "Download selected archive JSON",
    filtered_records_csv: "Download screened candidate pool CSV",
    filtered_records_json: "Download screened candidate pool JSON",
    rejected_records_json: "Download rejected records JSON",
    query_plan: "Download retrieval plan",
    report_markdown: "Download run report Markdown",
    report_json: "Download run report JSON",
  };
  return labels[key] || key;
}

function artifactLink(pathValue, label) {
  const item = document.createElement("li");
  const link = document.createElement("a");
  link.href = `/api/artifact?path=${encodeURIComponent(pathValue)}`;
  link.target = "_blank";
  link.rel = "noreferrer";
  link.textContent = label;
  item.appendChild(link);
  return item;
}

function appendMessage(role, text, payload = null) {
  elements.emptyState.style.display = "none";
  const fragment = elements.messageTemplate.content.cloneNode(true);
  const row = fragment.querySelector(".message-row");
  const roleNode = fragment.querySelector(".message-role");
  const textNode = fragment.querySelector(".message-text");
  const detailsNode = fragment.querySelector(".message-details");
  const artifactList = fragment.querySelector(".artifact-list");
  const messageBubble = fragment.querySelector(".message-bubble");
  const sourceList = document.createElement("ul");
  sourceList.className = "source-list";

  row.classList.add(role);
  roleNode.textContent = role === "user" ? "You" : "Assistant";
  textNode.innerHTML = nl2br(text);

  if (!payload || role === "user") {
    detailsNode.remove();
  } else {
    const artifacts = payload.artifacts || {};
    const reports = payload.reports || {};
    const diagnostics = payload.diagnostics || {};
    const sourceReferences = diagnostics.source_references || [];
    const stage1Preview = diagnostics.selected_archive_preview || [];
    const downloadableArtifacts = { ...artifacts };
    if (reports.markdown) {
      downloadableArtifacts.report_markdown = reports.markdown;
    }
    if (reports.json) {
      downloadableArtifacts.report_json = reports.json;
    }

    const prominentArtifactKeys =
      payload.mode === "stage1"
        ? [
            "selected_archive_csv",
            "selected_archive_json",
            "filtered_records_csv",
            "filtered_records_json",
            "query_plan",
            "report_markdown",
            "report_json",
          ]
        : [];

    if (Object.keys(downloadableArtifacts).length > 0) {
      for (const [key, value] of Object.entries(downloadableArtifacts)) {
        artifactList.appendChild(artifactLink(value, artifactLabel(key)));
      }
    }

    if (prominentArtifactKeys.length > 0) {
      const quickBlock = document.createElement("div");
      quickBlock.className = "artifact-quick-block";
      for (const key of prominentArtifactKeys) {
        if (!downloadableArtifacts[key]) {
          continue;
        }
        const link = document.createElement("a");
        link.className = "artifact-quick-link";
        link.href = `/api/artifact?path=${encodeURIComponent(downloadableArtifacts[key])}`;
        link.target = "_blank";
        link.rel = "noreferrer";
        link.textContent = artifactLabel(key);
        quickBlock.appendChild(link);
      }
      if (quickBlock.children.length > 0) {
        messageBubble.insertBefore(quickBlock, detailsNode);
      }
    }

    if (payload.mode === "stage1" && stage1Preview.length > 0) {
      const previewCard = document.createElement("div");
      previewCard.className = "stage1-preview-card";
      const title = document.createElement("div");
      title.className = "stage1-preview-title";
      title.textContent = `Selected archive preview (${diagnostics.selected_archive_count || stage1Preview.length})`;
      previewCard.appendChild(title);

      const table = document.createElement("table");
      table.className = "stage1-preview-table";
      table.innerHTML =
        "<thead><tr><th>Paper ID</th><th>Title</th><th>Year</th><th>Journal</th></tr></thead>";
      const tbody = document.createElement("tbody");
      for (const row of stage1Preview) {
        const tr = document.createElement("tr");
        tr.innerHTML = `
          <td>${escapeHtml(row.paper_id || "")}</td>
          <td>${escapeHtml(row.title || "")}</td>
          <td>${escapeHtml(row.year || "")}</td>
          <td>${escapeHtml(row.journal || "")}</td>
        `;
        tbody.appendChild(tr);
      }
      table.appendChild(tbody);
      previewCard.appendChild(table);
      messageBubble.insertBefore(previewCard, detailsNode);
    }

    const sourceBlock = document.createElement("div");
    sourceBlock.className = "details-block";
    sourceBlock.innerHTML = "<h3>Sources</h3>";
    if (sourceReferences.length === 0) {
      sourceBlock.innerHTML += "<ul class=\"source-list\"><li>none</li></ul>";
    } else {
      for (const value of sourceReferences) {
        const item = document.createElement("li");
        item.textContent = value;
        sourceList.appendChild(item);
      }
      sourceBlock.appendChild(sourceList);
    }
    detailsNode.insertBefore(sourceBlock, detailsNode.querySelector(".details-block"));

    if (payload.mode === "stage1" && stage1Preview.length > 0) {
      const previewBlock = document.createElement("div");
      previewBlock.className = "details-block";
      previewBlock.innerHTML = "<h3>Archived Paper Preview</h3>";
      const list = document.createElement("ul");
      list.className = "source-list";
      for (const row of stage1Preview) {
        const item = document.createElement("li");
        const bits = [
          row.paper_id || "",
          row.title || "",
          row.year || "",
          row.journal || "",
        ].filter(Boolean);
        item.textContent = bits.join(" | ");
        list.appendChild(item);
      }
      previewBlock.appendChild(list);
      detailsNode.insertBefore(previewBlock, detailsNode.querySelector(".details-block"));
    }

    if (sourceReferences.length === 0 && Object.keys(downloadableArtifacts).length === 0 && stage1Preview.length === 0) {
      detailsNode.remove();
    }
  }

  elements.messages.appendChild(fragment);
  elements.conversationScroll.scrollTop = elements.conversationScroll.scrollHeight;
}

function renderStatus(payload) {
  const llm = payload.llm_status || {};
  const parts = [];

  parts.push(
    `<span class="status-pill ${llm.available ? "status-good" : "status-warn"}">LLM <strong>${llm.available ? "online" : "offline"}</strong></span>`
  );

  elements.statusStrip.innerHTML = parts.join("");
}

async function fetchStatus() {
  try {
    const response = await fetch("/api/status");
    const payload = await response.json();
    if (payload.ok) {
      renderStatus(payload);
    } else {
      elements.statusStrip.innerHTML = `<span class="status-pill status-warn">Status unavailable</span>`;
    }
  } catch (error) {
    elements.statusStrip.innerHTML = `<span class="status-pill status-warn">Status unavailable</span>`;
  }
}

async function runMessage(message) {
  appendMessage("user", message);
  setRunState(true, "Working...");
  appendMessage("assistant", "Working on it.");

  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message, mode: "auto" }),
    });
    const payload = await response.json();
    elements.messages.lastElementChild.remove();

    if (!response.ok || !payload.ok) {
      appendMessage(
        "assistant",
        `${payload.error || "The workflow failed."}\n${payload.details || ""}`.trim()
      );
      return;
    }

    appendMessage("assistant", payload.response_text || "", payload);
    fetchStatus();
  } catch (error) {
    elements.messages.lastElementChild.remove();
    appendMessage("assistant", `The workflow failed.\n${error.message}`);
  } finally {
    setRunState(false, "Ready");
    elements.input.value = "";
    autoResize();
    elements.input.focus();
  }
}

function autoResize() {
  elements.input.style.height = "auto";
  elements.input.style.height = `${Math.min(elements.input.scrollHeight, 180)}px`;
}

elements.input.addEventListener("input", autoResize);

elements.form.addEventListener("submit", (event) => {
  event.preventDefault();
  const message = elements.input.value.trim();
  if (!message || state.running) {
    return;
  }
  runMessage(message);
});

for (const button of document.querySelectorAll(".prompt-chip")) {
  button.addEventListener("click", () => {
    const prompt = button.dataset.prompt || "";
    elements.input.value = prompt;
    autoResize();
    elements.input.focus();
  });
}

fetchStatus();
elements.input.focus();
