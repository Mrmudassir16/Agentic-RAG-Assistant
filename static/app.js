// ==========================================================================
// Frontend JavaScript Controller for AI Knowledge Hub
// Handles dynamic model listing, file management, sessions, and thought logs.
// ==========================================================================

document.addEventListener("DOMContentLoaded", () => {
    // Model Presets per Provider
    const modelPresets = {
        gemini: ["gemini-2.5-flash", "gemini-2.5-pro"],
        groq: ["llama-3.3-70b-specdec", "gemma2-9b-it", "mixtral-8x7b-32768"],
        openrouter: ["meta-llama/llama-3-8b-instruct:free", "google/gemma-2-9b-it:free", "mistralai/mistral-7b-instruct:free"]
    };

    // State Variables
    let activeSessionId = localStorage.getItem("active_session_id") || "";
    let selectedFiles = [];
    let currentCitations = {};

    // DOM Elements
    const providerSelect = document.getElementById("providerSelect");
    const modelSelect = document.getElementById("modelSelect");
    const activeModelLabel = document.getElementById("activeModelLabel");
    const sessionList = document.getElementById("sessionList");
    const newSessionBtn = document.getElementById("newSessionBtn");
    
    const dropzone = document.getElementById("dropzone");
    const fileInput = document.getElementById("fileInput");
    const fileUploadList = document.getElementById("fileUploadList");
    const uploadBtn = document.getElementById("uploadBtn");
    const clearBtn = document.getElementById("clearBtn");
    const documentInventory = document.getElementById("documentInventory");
    const inventoryCount = document.getElementById("inventoryCount");
    const storeState = document.getElementById("storeState");
    const statusIndicator = document.getElementById("statusIndicator");
    
    const chatForm = document.getElementById("chatForm");
    const userInput = document.getElementById("userInput");
    const chatFeed = document.getElementById("chatFeed");
    const thinkingIndicator = document.getElementById("thinkingIndicator");
    const thinkingText = document.getElementById("thinkingText");
    
    const inspector = document.getElementById("inspector");
    const inspectorContent = document.getElementById("inspectorContent");
    const closeInspectorBtn = document.getElementById("closeInspectorBtn");

    // Initialize Page
    initProviderModels();
    loadSessions();
    loadDocuments();
    updateStatus();

    // --- Provider and Model Handling ---
    providerSelect.addEventListener("change", () => {
        initProviderModels();
    });

    async function initProviderModels() {
        const provider = providerSelect.value;
        modelSelect.innerHTML = "";
        activeModelLabel.textContent = providerSelect.options[providerSelect.selectedIndex].text;

        if (provider === "ollama") {
            // Fetch installed local models from backend
            modelSelect.innerHTML = `<option value="">Loading local models...</option>`;
            modelSelect.disabled = true;
            
            try {
                const response = await fetch("/ollama/models");
                const data = await response.json();
                modelSelect.innerHTML = "";
                modelSelect.disabled = false;
                
                if (data.status === "success" && data.models.length > 0) {
                    data.models.forEach(model => {
                        const opt = document.createElement("option");
                        opt.value = model;
                        opt.textContent = model;
                        modelSelect.appendChild(opt);
                    });
                } else {
                    // Fallback defaults
                    const fallbacks = ["llama3", "mistral", "gemma2"];
                    fallbacks.forEach(m => {
                        const opt = document.createElement("option");
                        opt.value = m;
                        opt.textContent = `${m} (local fallback)`;
                        modelSelect.appendChild(opt);
                    });
                    appendSystemMessage("⚠️ Local Ollama is offline or has no models installed. Check your local service.");
                }
            } catch (err) {
                console.error("Failed to load Ollama models:", err);
                modelSelect.disabled = false;
                modelSelect.innerHTML = `<option value="llama3">llama3 (offline)</option>`;
            }
        } else {
            modelSelect.disabled = false;
            const models = modelPresets[provider] || [];
            models.forEach(model => {
                const opt = document.createElement("option");
                opt.value = model;
                opt.textContent = model;
                modelSelect.appendChild(opt);
            });
        }
    }

    // --- Session History Handling ---
    newSessionBtn.addEventListener("click", createNewSession);

    async function createNewSession() {
        try {
            const response = await fetch("/sessions", { method: "POST" });
            const data = await response.json();
            if (data.status === "success") {
                activeSessionId = data.session_id;
                localStorage.setItem("active_session_id", activeSessionId);
                await loadSessions();
                clearChatUI();
                appendSystemMessage("Starting a new chat session. Select parameters and prompt anything.");
            }
        } catch (error) {
            console.error("Failed to create session:", error);
        }
    }

    async function loadSessions() {
        try {
            const response = await fetch("/sessions");
            const sessions = await response.json();
            
            sessionList.innerHTML = "";
            if (sessions.length === 0) {
                createNewSession();
                return;
            }

            // Ensure we have an active session
            if (!activeSessionId || !sessions.includes(activeSessionId)) {
                activeSessionId = sessions[0];
                localStorage.setItem("active_session_id", activeSessionId);
            }

            sessions.forEach(sid => {
                const item = document.createElement("div");
                item.className = `session-item ${sid === activeSessionId ? 'active' : ''}`;
                
                const titleSpan = document.createElement("span");
                titleSpan.className = "session-title";
                titleSpan.textContent = `Conversation ${sid.replace("session_", "").substring(0, 6)}`;
                titleSpan.addEventListener("click", () => switchSession(sid));
                
                const delBtn = document.createElement("button");
                delBtn.className = "session-del-btn";
                delBtn.innerHTML = "&times;";
                delBtn.addEventListener("click", (e) => {
                    e.stopPropagation();
                    deleteSession(sid);
                });

                item.appendChild(titleSpan);
                item.appendChild(delBtn);
                sessionList.appendChild(item);
            });
        } catch (error) {
            console.error("Failed to load sessions:", error);
        }
    }

    async function switchSession(sessionId) {
        activeSessionId = sessionId;
        localStorage.setItem("active_session_id", activeSessionId);
        document.querySelectorAll(".session-item").forEach(item => {
            item.classList.remove("active");
        });
        await loadSessions();
        
        // Fetch session history from backend
        clearChatUI();
        thinkingIndicator.classList.remove("hidden");
        thinkingText.textContent = "Loading chat history...";
        
        try {
            const response = await fetch(`/sessions/${sessionId}`);
            thinkingIndicator.classList.add("hidden");
            thinkingText.textContent = "Assistant is thinking...";
            
            if (response.ok) {
                const history = await response.json();
                if (history && history.length > 0) {
                    history.forEach(msg => {
                        if (msg.role === "user") {
                            appendUserMessage(msg.content);
                        } else {
                            appendBotMessage(msg.content, []); // we don't have citations saved in history endpoint
                        }
                    });
                } else {
                    appendSystemMessage("Chat thread is empty.");
                }
            } else {
                appendSystemMessage("Switched to chat session.");
            }
        } catch (error) {
            thinkingIndicator.classList.add("hidden");
            appendSystemMessage("Switched session.");
        }
    }

    async function deleteSession(sessionId) {
        if (!confirm("Delete this conversation?")) return;
        try {
            const response = await fetch(`/sessions/${sessionId}`, { method: "DELETE" });
            if (response.ok) {
                if (activeSessionId === sessionId) {
                    activeSessionId = "";
                    localStorage.removeItem("active_session_id");
                }
                loadSessions();
            }
        } catch (error) {
            console.error("Failed to delete session:", error);
        }
    }

    function clearChatUI() {
        chatFeed.innerHTML = "";
        currentCitations = {};
    }

    // --- Document Inventory Management ---
    async function loadDocuments() {
        try {
            const response = await fetch("/documents");
            const docs = await response.json();
            
            documentInventory.innerHTML = "";
            const keys = Object.keys(docs);
            inventoryCount.textContent = keys.length;

            if (keys.length === 0) {
                documentInventory.innerHTML = `<div class="inventory-empty">No documents indexed yet.</div>`;
                storeState.textContent = "Empty";
                return;
            }

            storeState.textContent = `${keys.length} File(s) Indexed`;

            keys.forEach(key => {
                const doc = docs[key];
                const sizeKB = (doc.file_size / 1024).toFixed(1);
                
                const item = document.createElement("div");
                item.className = "inventory-item animate-fade-in";
                item.innerHTML = `
                    <div class="inventory-item-details">
                        <span class="file-name" title="${doc.file_name}">${doc.file_name}</span>
                        <span class="file-meta">${sizeKB} KB • ${doc.chunk_count} Chunks</span>
                    </div>
                    <button class="inventory-del-btn" data-filename="${doc.file_name}" title="Delete document">
                        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                            <polyline points="3 6 5 6 21 6" />
                            <path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2" />
                        </svg>
                    </button>
                `;
                documentInventory.appendChild(item);
            });

            // Delete item listener
            document.querySelectorAll(".inventory-del-btn").forEach(btn => {
                btn.addEventListener("click", async (e) => {
                    const filename = e.currentTarget.getAttribute("data-filename");
                    if (confirm(`Are you sure you want to delete ${filename}? This rebuilds the search index immediately.`)) {
                        e.currentTarget.disabled = true;
                        try {
                            const res = await fetch(`/documents/${encodeURIComponent(filename)}`, { method: "DELETE" });
                            if (res.ok) {
                                appendSystemMessage(`Rebuilding index... deleted: ${filename}`);
                                loadDocuments();
                            } else {
                                alert("Failed to delete document.");
                            }
                        } catch (err) {
                            console.error(err);
                        }
                    }
                });
            });
        } catch (error) {
            console.error("Failed to load documents:", error);
        }
    }

    // --- Drag and Drop Uploads ---
    dropzone.addEventListener("click", () => fileInput.click());

    dropzone.addEventListener("dragover", (e) => {
        e.preventDefault();
        dropzone.classList.add("dragover");
    });

    dropzone.addEventListener("dragleave", () => {
        dropzone.classList.remove("dragover");
    });

    dropzone.addEventListener("drop", (e) => {
        e.preventDefault();
        dropzone.classList.remove("dragover");
        if (e.dataTransfer.files.length > 0) {
            handleFileSelection(e.dataTransfer.files);
        }
    });

    fileInput.addEventListener("change", () => {
        if (fileInput.files.length > 0) {
            handleFileSelection(fileInput.files);
        }
    });

    function handleFileSelection(files) {
        for (let file of files) {
            if (!selectedFiles.some(f => f.name === file.name)) {
                selectedFiles.push(file);
            }
        }
        renderFileList();
    }

    function renderFileList() {
        fileUploadList.innerHTML = "";
        selectedFiles.forEach((file, index) => {
            const item = document.createElement("div");
            item.className = "file-item animate-fade-in";
            item.innerHTML = `
                <span class="file-name" title="${file.name}">${file.name}</span>
                <button class="remove-file-btn" data-index="${index}">&times;</button>
            `;
            fileUploadList.appendChild(item);
        });

        document.querySelectorAll(".remove-file-btn").forEach(btn => {
            btn.addEventListener("click", (e) => {
                const idx = parseInt(e.target.getAttribute("data-index"));
                selectedFiles.splice(idx, 1);
                renderFileList();
            });
        });

        uploadBtn.disabled = selectedFiles.length === 0;
    }

    uploadBtn.addEventListener("click", async () => {
        if (selectedFiles.length === 0) return;

        uploadBtn.disabled = true;
        const originalText = uploadBtn.textContent;
        uploadBtn.textContent = "Indexing...";
        
        const formData = new FormData();
        selectedFiles.forEach(file => {
            formData.append("files", file);
        });

        try {
            const response = await fetch("/upload", {
                method: "POST",
                body: formData
            });

            const data = await response.json();
            if (response.ok) {
                let msg = "";
                if (data.processed_files && data.processed_files.length > 0) {
                    msg += `Successfully indexed files:<br>${data.processed_files.join("<br>")}<br>`;
                }
                if (data.failed_files && data.failed_files.length > 0) {
                    msg += `<span style="color: #fca5a5; font-weight: 500;">Failed:</span><br>`;
                    data.failed_files.forEach(f => {
                        msg += `⚠️ ${f.file_name}: ${f.reason}<br>`;
                    });
                }
                appendSystemMessage(msg || "No files were processed.");
                selectedFiles = [];
                renderFileList();
                loadDocuments();
            } else {
                appendSystemMessage(`Upload failed: ${data.detail || "Unknown error"}`);
            }
        } catch (error) {
            console.error(error);
            appendSystemMessage(`Upload error: Failed to connect to server.`);
        } finally {
            uploadBtn.textContent = originalText;
            uploadBtn.disabled = selectedFiles.length === 0;
        }
    });

    // --- Status Indicator ---
    async function updateStatus() {
        try {
            const response = await fetch("/health");
            const data = await response.json();
            if (response.ok && data.status === "healthy") {
                statusIndicator.className = "status-indicator online";
            } else {
                statusIndicator.className = "status-indicator offline";
            }
        } catch (error) {
            statusIndicator.className = "status-indicator offline";
        }
    }

    // --- Clear All Database ---
    clearBtn.addEventListener("click", async () => {
        if (!confirm("Are you sure you want to reset the database? This deletes all files, vectors, and chat history.")) {
            return;
        }

        try {
            const response = await fetch("/clear", { method: "POST" });
            if (response.ok) {
                appendSystemMessage("Database cleared successfully.");
                loadDocuments();
                clearChatUI();
                loadSessions();
            }
        } catch (error) {
            console.error(error);
            appendSystemMessage("Failed to clear database.");
        }
    });

    // --- Submit Chat ---
    chatForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        const text = userInput.value.trim();
        if (!text) return;

        appendUserMessage(text);
        userInput.value = "";
        
        thinkingIndicator.classList.remove("hidden");
        chatFeed.scrollTop = chatFeed.scrollHeight;

        const mode = document.querySelector('input[name="agentMode"]:checked').value;
        const provider = providerSelect.value;
        const model = modelSelect.value;

        try {
            const response = await fetch("/chat", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    message: text,
                    session_id: activeSessionId,
                    mode: mode,
                    provider: provider,
                    model: model
                })
            });

            const data = await response.json();
            thinkingIndicator.classList.add("hidden");

            if (response.ok) {
                appendBotMessage(data.answer, data.citations, data.intermediate_steps);
            } else {
                appendBotMessage(`Error: ${data.detail || "Server error"}`);
            }
        } catch (error) {
            thinkingIndicator.classList.add("hidden");
            console.error(error);
            appendBotMessage("Error: Failed to fetch response.");
        }
    });

    // --- HTML Rendering Helpers ---
    function appendUserMessage(text) {
        const msgDiv = document.createElement("div");
        msgDiv.className = "message user-message";
        msgDiv.innerHTML = `<div class="msg-bubble">${escapeHtml(text)}</div>`;
        chatFeed.appendChild(msgDiv);
        chatFeed.scrollTop = chatFeed.scrollHeight;
    }

    function appendSystemMessage(text) {
        const msgDiv = document.createElement("div");
        msgDiv.className = "message system-message";
        msgDiv.innerHTML = `<div class="msg-bubble">${text}</div>`;
        chatFeed.appendChild(msgDiv);
        chatFeed.scrollTop = chatFeed.scrollHeight;
    }

    function appendBotMessage(text, citations = [], steps = []) {
        const msgDiv = document.createElement("div");
        msgDiv.className = "message bot-message";

        let bubbleHTML = `<div class="msg-bubble">`;

        // 1. Render Intermediate Reasoning Steps if available
        if (steps && steps.length > 0) {
            bubbleHTML += `
                <div class="thoughts-accordion">
                    <div class="thoughts-header">
                        <span class="thoughts-icon">🧠</span>
                        <span>View Agent Reasoning Loop (${steps.length} Steps)</span>
                        <span class="thoughts-chevron">▼</span>
                    </div>
                    <div class="thoughts-body hidden">
            `;
            steps.forEach((step, idx) => {
                bubbleHTML += `
                    <div class="thought-step">
                        <div class="step-num">Step ${idx + 1}</div>
                        <div class="step-thought"><strong>Thought:</strong> ${escapeHtml(step.thought)}</div>
                        <div class="step-action"><strong>Action:</strong> ${escapeHtml(step.tool)} (${escapeHtml(step.tool_input)})</div>
                        <div class="step-obs"><strong>Observation:</strong> <pre>${escapeHtml(step.observation)}</pre></div>
                    </div>
                `;
            });
            bubbleHTML += `
                    </div>
                </div>
            `;
        }

        // 2. Render Bot Answer Text
        let formattedText = escapeHtml(text);
        formattedText = formattedText.replace(/\[Source\s+(\d+)\]/g, (match, refId) => {
            return `<span class="citation-link" data-ref-id="${refId}">[Source ${refId}]</span>`;
        });
        formattedText = formattedText.replace(/\n/g, "<br>");
        
        bubbleHTML += `<div class="answer-text">${formattedText}</div>`;

        // 3. Render Citations footer
        if (citations && citations.length > 0) {
            bubbleHTML += `<div class="citations-footer">`;
            citations.forEach(cit => {
                bubbleHTML += `
                    <span class="citation-tag" data-ref-id="${cit.ref_id}">
                        📄 Source ${cit.ref_id}: ${escapeHtml(cit.file_name)}
                    </span>
                `;
            });
            bubbleHTML += `</div>`;
        }

        bubbleHTML += `</div>`;
        msgDiv.innerHTML = bubbleHTML;
        chatFeed.appendChild(msgDiv);

        // Save citations mapping
        citations.forEach(cit => {
            currentCitations[cit.ref_id] = cit;
        });

        // Add event listeners on citations
        msgDiv.querySelectorAll(".citation-link, .citation-tag").forEach(element => {
            element.addEventListener("click", (e) => {
                const refId = e.currentTarget.getAttribute("data-ref-id");
                showCitationDetails(refId);
            });
        });

        // Add event listeners on thought accordions
        const thoughtsHeader = msgDiv.querySelector(".thoughts-header");
        if (thoughtsHeader) {
            thoughtsHeader.addEventListener("click", () => {
                const body = thoughtsHeader.nextElementSibling;
                const chevron = thoughtsHeader.querySelector(".thoughts-chevron");
                body.classList.toggle("hidden");
                if (body.classList.contains("hidden")) {
                    chevron.textContent = "▼";
                } else {
                    chevron.textContent = "▲";
                }
            });
        }

        chatFeed.scrollTop = chatFeed.scrollHeight;
    }

    function showCitationDetails(refId) {
        const citation = currentCitations[refId];
        if (!citation) return;

        inspectorContent.innerHTML = `
            <div class="source-detail-card">
                <div class="source-meta">
                    <span class="file">📄 File: ${escapeHtml(citation.file_name)}</span>
                    <span class="page">📖 Page: ${citation.page_number}</span>
                </div>
                <div class="source-text">${escapeHtml(citation.chunk_text)}</div>
            </div>
        `;
        inspector.classList.remove("hidden");
    }

    closeInspectorBtn.addEventListener("click", () => {
        inspector.classList.add("hidden");
    });

    function escapeHtml(text) {
        if (!text) return "";
        return text
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;")
            .replace(/'/g, "&#039;");
    }
});
