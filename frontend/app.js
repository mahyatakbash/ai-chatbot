const API_BASE = "http://127.0.0.1:8000";

// ---------------- Tabs ----------------
document.querySelectorAll(".tab").forEach(btn => {
    btn.addEventListener("click", () => {
        document.querySelectorAll(".tab").forEach(b => b.classList.remove("active"));
        btn.classList.add("active");

        document.querySelectorAll(".tab-content").forEach(c => c.classList.remove("active"));
        document.getElementById(btn.dataset.tab).classList.add("active");
    });
});

// ---------------- Chat ----------------
async function sendChat() {
    const text = document.getElementById("chat-input-text").value;
    if (!text) return;

    const box = document.getElementById("chat-box");

    box.innerHTML += `<div class="chat-msg user">${text}</div>`;
    document.getElementById("chat-input-text").value = "";

    const res = await fetch(`${API_BASE}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
            user_id: "mahya-ui",
            message: text
        })
    });

    const data = await res.json();

    box.innerHTML += `<div class="chat-msg">${data.response}</div>`;
    box.scrollTop = box.scrollHeight;
}

// ---------------- Caption ----------------
async function sendCaption() {
    const file = document.getElementById("caption-file").files[0];
    if (!file) return alert("image doesn't select");

    const form = new FormData();
    form.append("file", file);

    document.getElementById("caption-result").innerHTML =
        "⏳ processing...";

    const res = await fetch(`${API_BASE}/image-caption`, {
        method: "POST",
        body: form
    });

    const data = await res.json();

    document.getElementById("caption-result").innerHTML =
        `<b>image description</b><br>${data.caption}`;
}

// ---------------- Image QA ----------------
async function sendQA() {
    const file = document.getElementById("qa-file").files[0];
    const question = document.getElementById("qa-question").value;

    if (!file || !question) return alert("import image and query.");

    const form = new FormData();
    form.append("file", file);
    form.append("question", question);

    document.getElementById("qa-result").innerHTML =
        "⏳ processing...";

    const res = await fetch(`${API_BASE}/image-qa`, {
        method: "POST",
        body: form
    });

    const data = await res.json();

    document.getElementById("qa-result").innerHTML = `
        <b>description:</b> ${data.caption}<br><br>
        <b>question:</b> ${data.question}<br><br>
        <b>answer:</b> ${data.answer}
    `;
}
