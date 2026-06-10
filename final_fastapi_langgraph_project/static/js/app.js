let sessionId = new Date().toISOString().replace(/[-:.TZ]/g, "").slice(0, 14);
let lastApprovalData = null;

function userId() {
    return document.getElementById("user_id").value.trim() || "user1";
}

function threadId() {
    return document.getElementById("thread_id").value.trim() || "chat1";
}

function setStatus(text) {
    document.getElementById("status").textContent = text;
}

function addBubble(text, type = "system") {
    const chat = document.getElementById("chat");
    const div = document.createElement("div");
    div.className = type + "-bubble";
    div.textContent = text;
    chat.appendChild(div);
    chat.scrollTop = chat.scrollHeight;
    return div;
}

function clearScreen() {
    document.getElementById("chat").innerHTML = "";
}

function setPrompt(text) {
    document.getElementById("message").value = text;
}

function setAgentActive(name) {
    const ids = ["safety", "retriever", "analyst", "writer"];

    for (const id of ids) {
        document.getElementById("agent-" + id).classList.remove("active");
    }

    if (name) {
        document.getElementById("agent-" + name).classList.add("active");
    }
}

async function typeIntoBubble(text, bubble) {
    bubble.textContent = "";

    const words = text.split(" ");

    for (const word of words) {
        bubble.textContent += word + " ";
        bubble.scrollIntoView({block: "end"});
        await new Promise(resolve => setTimeout(resolve, 18));
    }
}

async function fakeAgentProgress() {
    setAgentActive("safety");
    setStatus("Safety check");
    await new Promise(resolve => setTimeout(resolve, 350));

    setAgentActive("retriever");
    setStatus("Retrieving");
    await new Promise(resolve => setTimeout(resolve, 350));

    setAgentActive("analyst");
    setStatus("Analyzing");
    await new Promise(resolve => setTimeout(resolve, 350));

    setAgentActive("writer");
    setStatus("Writing");
    await new Promise(resolve => setTimeout(resolve, 350));

    setAgentActive(null);
    setStatus("Ready");
}

async function sendMessage() {
    const messageInput = document.getElementById("message");
    const message = messageInput.value.trim();

    if (!message) {
        return;
    }

    addBubble(message, "user");
    messageInput.value = "";

    const progressBubble = addBubble("Graph is running: Safety → Retrieval → Analysis → Writing...", "system");

    fakeAgentProgress();

    try {
        const res = await fetch("/api/chat", {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify({
                user_id: userId(),
                thread_id: threadId(),
                session_id: sessionId,
                message: message
            })
        });

        const data = await res.json();

        progressBubble.textContent = "Graph finished.";

        if (data.approval_required) {
            lastApprovalData = data;
            showApprovalModal(data);
            return;
        }

        const answerBubble = addBubble("", "bot");
        await typeIntoBubble(data.final_answer || "No answer returned.", answerBubble);

        if (data.sources && data.sources.length > 0) {
            addBubble("Sources: " + data.sources.join(", "), "system");
        }

    } catch (error) {
        progressBubble.textContent = "Error: " + error;
        setStatus("Error");
    }
}

function showApprovalModal(data) {
    document.getElementById("approval-action").textContent =
        data.proposed_action || "High-stakes action detected.";

    document.getElementById("approval-content").value =
        data.final_answer || "";

    document.getElementById("approval-modal").classList.remove("hidden");
}

async function submitApproval(decision) {
    const editText = document.getElementById("approval-content").value;

    document.getElementById("approval-modal").classList.add("hidden");

    addBubble("Human decision: " + decision, "system");

    const res = await fetch("/api/approve", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({
            user_id: userId(),
            thread_id: threadId(),
            session_id: sessionId,
            decision: decision,
            edit_text: editText
        })
    });

    const data = await res.json();

    const answerBubble = addBubble("", "bot");
    await typeIntoBubble(data.final_answer || "No answer returned.", answerBubble);

    if (data.execution_result) {
        addBubble("Execution result: " + data.execution_result, "system");
    }
}

async function uploadFile() {
    const fileInput = document.getElementById("file_input");

    if (!fileInput.files.length) {
        addBubble("Please select a file first.", "system");
        return;
    }

    const formData = new FormData();
    formData.append("file", fileInput.files[0]);

    setStatus("Uploading");

    const res = await fetch("/api/upload", {
        method: "POST",
        body: formData
    });

    const data = await res.json();

    addBubble(data.message, "system");
    setStatus("Ready");
}

async function reindex() {
    setStatus("Reindexing");
    addBubble("Rebuilding Chroma vector store...", "system");

    const res = await fetch("/api/reindex", {method: "POST"});
    const data = await res.json();

    addBubble(data.message, "system");
    setStatus("Ready");
}

async function showMemories() {
    const res = await fetch("/api/memories", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({user_id: userId()})
    });

    const data = await res.json();
    addBubble("Long-term memories:\n" + data.memories, "system");
}

async function showHistory() {
    const res = await fetch("/api/history", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({
            user_id: userId(),
            thread_id: threadId()
        })
    });

    const data = await res.json();
    addBubble("Short-term memory:\n" + data.history, "system");
}

async function endSession() {
    const res = await fetch("/api/end_session", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({session_id: sessionId})
    });

    const data = await res.json();
    addBubble("Session report saved to:\n" + data.report_file, "system");
}
