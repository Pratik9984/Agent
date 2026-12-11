document.addEventListener("DOMContentLoaded", () => {
    const navButtons = document.querySelectorAll(".nav-btn");
    const tabContents = document.querySelectorAll(".tab-content");
    const tabTitle = document.getElementById("tab-title");

    const tabSubtitles = {
        dashboard: "Real-time CPU/RAM/Battery metrics, neural router cascade & voice state",
        perception: "Live desktop screenshot capture & CNN computer vision preview",
        windows: "Inspect and manage active running desktop applications",
        learned: "Inspect and manage Q&A response patterns learned via auto-distillation",
        memory: "Manage personalized user facts and RAG memories",
        logs: "Inspect recent desktop command execution attempts and status logs",
        coderunner: "Execute AST-safe Python code and replay desktop GUI macros",
        terminal: "Interactive neural chat and tool execution console with past history"
    };

    function escapeHtml(raw) {
        const str = String(raw ?? "");
        return str
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;")
            .replace(/'/g, "&#039;");
    }

    function updateTierInspector(tierText, latencyMs) {
        const valTierBadge = document.getElementById("val-tier-badge");
        const valLatency = document.getElementById("val-latency");
        if (valTierBadge && tierText) valTierBadge.textContent = tierText;
        if (valLatency && latencyMs !== undefined) valLatency.textContent = `${latencyMs} ms`;

        const steps = document.querySelectorAll(".tier-step");
        steps.forEach(s => s.classList.remove("active"));
        const t = (tierText || "").toLowerCase();
        if (t.includes("tier 1")) document.querySelector(".tier-step.tier-1")?.classList.add("active");
        else if (t.includes("tier 2")) document.querySelector(".tier-step.tier-2")?.classList.add("active");
        else if (t.includes("tier 3")) document.querySelector(".tier-step.tier-3")?.classList.add("active");
        else if (t.includes("tier 4")) document.querySelector(".tier-step.tier-4")?.classList.add("active");
    }

    navButtons.forEach(btn => {
        btn.addEventListener("click", () => {
            const targetTab = btn.getAttribute("data-tab");
            navButtons.forEach(b => b.classList.remove("active"));
            tabContents.forEach(c => c.classList.remove("active"));

            btn.classList.add("active");
            document.getElementById(`tab-${targetTab}`).classList.add("active");

            tabTitle.textContent = btn.textContent.trim();
            document.getElementById("tab-subtitle").textContent = tabSubtitles[targetTab] || "";

            if (targetTab === "perception") loadScreenshot();
            if (targetTab === "windows") loadWindows();
            if (targetTab === "learned") loadLearned();
            if (targetTab === "memory") loadFacts();
            if (targetTab === "logs") loadCommandLogs();
            if (targetTab === "coderunner") loadMacros();
            if (targetTab === "terminal") loadHistory();
            if (targetTab === "dashboard") loadMetrics();
        });
    });

    const ctx = document.getElementById("telemetryChart").getContext("2d");
    const chartData = {
        labels: [],
        datasets: [
            {
                label: "CPU %",
                borderColor: "#3b82f6",
                backgroundColor: "rgba(59, 130, 246, 0.1)",
                data: [],
                fill: true,
                tension: 0.4
            },
            {
                label: "RAM %",
                borderColor: "#8b5cf6",
                backgroundColor: "rgba(139, 92, 246, 0.1)",
                data: [],
                fill: true,
                tension: 0.4
            },
            {
                label: "Battery %",
                borderColor: "#10b981",
                backgroundColor: "rgba(16, 185, 129, 0.1)",
                data: [],
                fill: true,
                tension: 0.4
            }
        ]
    };

    const telemetryChart = new Chart(ctx, {
        type: "line",
        data: chartData,
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                y: {
                    min: 0,
                    max: 100,
                    grid: { color: "rgba(255, 255, 255, 0.05)" },
                    ticks: { color: "#9ca3af" }
                },
                x: {
                    grid: { color: "rgba(255, 255, 255, 0.05)" },
                    ticks: { color: "#9ca3af" }
                }
            },
            plugins: {
                legend: { labels: { color: "#f3f4f6" } }
            }
        }
    });

    function addTelemetryData(cpu, ram, battery) {
        const timeLabel = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
        if (chartData.labels.length >= 15) {
            chartData.labels.shift();
            chartData.datasets[0].data.shift();
            chartData.datasets[1].data.shift();
            chartData.datasets[2].data.shift();
        }
        chartData.labels.push(timeLabel);
        chartData.datasets[0].data.push(cpu);
        chartData.datasets[1].data.push(ram);
        chartData.datasets[2].data.push(battery);
        telemetryChart.update();
    }

    const btnVoiceListen = document.getElementById("btn-voice-listen");
    const btnChatVoice = document.getElementById("btn-chat-voice");
    const orbVoiceMetrics = document.getElementById("orb-voice-metrics");

    async function triggerVoiceCommand() {
        if (!btnVoiceListen || btnVoiceListen.disabled) return;
        const origHeaderText = btnVoiceListen.textContent;
        btnVoiceListen.disabled = true;
        btnVoiceListen.textContent = "🎙 Listening...";
        if (btnChatVoice) btnChatVoice.disabled = true;

        try {
            const res = await fetch("/api/voice/listen", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ speak_reply: true })
            });
            const data = await res.json();
            if (data.status === "ok" && data.tier) {
                updateTierInspector(data.tier, data.latency_ms || 4);
            } else if (data.status === "no_speech") {
                btnVoiceListen.textContent = "No speech detected";
                await new Promise(r => setTimeout(r, 900));
            }
        } catch (e) {
            console.error("Voice listen error", e);
        } finally {
            btnVoiceListen.disabled = false;
            btnVoiceListen.textContent = origHeaderText;
            if (btnChatVoice) btnChatVoice.disabled = false;
        }
    }

    btnVoiceListen?.addEventListener("click", triggerVoiceCommand);
    btnChatVoice?.addEventListener("click", triggerVoiceCommand);

    document.getElementById("btn-stop-speech").addEventListener("click", async () => {
        try { await fetch("/api/stop_speech", { method: "POST" }); } catch (e) { console.error(e); }
    });

    document.getElementById("btn-stop-execution")?.addEventListener("click", async () => {
        try { await fetch("/api/stop_execution", { method: "POST" }); } catch (e) { console.error(e); }
    });

    const orb = document.getElementById("voice-orb");
    const orbStateLabel = document.getElementById("orb-state-label");
    const connectionState = document.getElementById("connection-state");
    const valBattery = document.getElementById("val-battery");
    const barBattery = document.getElementById("bar-battery");
    const valCpu = document.getElementById("val-cpu");
    const barCpu = document.getElementById("bar-cpu");
    const valRam = document.getElementById("val-ram");
    const barRam = document.getElementById("bar-ram");

    let isSendingLocalChat = false;

    const wsProtocol = window.location.protocol === "https:" ? "wss:" : "ws:";
    const wsUrl = `${wsProtocol}//${window.location.host}/ws`;

    function connectWebSocket() {
        const ws = new WebSocket(wsUrl);

        ws.onopen = () => {
            connectionState.textContent = "WebSocket Connected";
            connectionState.style.color = "#10b981";
        };

        ws.onmessage = (event) => {
            const data = JSON.parse(event.data);
            if (data.type === "state_update") {
                const state = (data.state || "idle").toLowerCase();
                orb.className = `voice-orb ${state}`;
                orbStateLabel.textContent = `Agent State: ${state.toUpperCase()}`;

                if (data.battery !== undefined) {
                    valBattery.textContent = `${data.battery}%`;
                    barBattery.style.width = `${data.battery}%`;
                }
                if (data.cpu !== undefined) {
                    valCpu.textContent = `${data.cpu}%`;
                    barCpu.style.width = `${data.cpu}%`;
                }
                if (data.ram !== undefined) {
                    valRam.textContent = `${data.ram}%`;
                    barRam.style.width = `${data.ram}%`;
                }
                if (data.voice && orbVoiceMetrics) {
                    const m = data.voice;
                    const parts = [`Whisper ${m.active_whisper_model || "base"}`];
                    if (m.last_asr_ms > 0) parts.push(`ASR ${Math.round(m.last_asr_ms)}ms`);
                    if (m.last_tts_ttfa_ms > 0) parts.push(`TTS ${Math.round(m.last_tts_ttfa_ms)}ms`);
                    orbVoiceMetrics.textContent = parts.join(" · ");
                }
                addTelemetryData(data.cpu || 0, data.ram || 0, data.battery || 100);
            } else if (data.type === "chat") {
                if (data.tier) {
                    updateTierInspector(data.tier, data.latency_ms || 4);
                }
                if (!isSendingLocalChat) {
                    appendChatMessage(data.speaker, data.text);
                }
            }
        };

        ws.onclose = () => {
            connectionState.textContent = "WebSocket Reconnecting...";
            connectionState.style.color = "#ef4444";
            setTimeout(connectWebSocket, 3000);
        };
    }

    connectWebSocket();

    async function loadMetrics() {
        try {
            const res = await fetch("/api/metrics");
            const data = await res.json();
            if (data.disk !== undefined) {
                document.getElementById("val-disk").textContent = `${data.disk}%`;
                document.getElementById("bar-disk").style.width = `${data.disk}%`;
            }
        } catch (e) { console.error("Failed to load metrics", e); }
    }

    async function loadHistory() {
        const chatMessages = document.getElementById("chat-messages");
        try {
            const res = await fetch("/api/history");
            const data = await res.json();
            if (!data.history || data.history.length === 0) {
                chatMessages.innerHTML = `
                    <div class="chat-msg agent">
                        <div class="avatar">🤖</div>
                        <div class="bubble">Hello! I am Baburao, your neural desktop AI agent. How can I help you today?</div>
                    </div>
                `;
                return;
            }
            chatMessages.innerHTML = "";
            data.history.forEach(item => appendChatMessage(item.speaker, item.text));
        } catch (e) { console.error("Failed to load conversation history", e); }
    }

    async function loadLearned() {
        const learnedList = document.getElementById("learned-list");
        try {
            const res = await fetch("/api/learned");
            const data = await res.json();
            if (!data.learned || data.learned.length === 0) {
                learnedList.innerHTML = "<li class='loading'>No Q&A response patterns learned yet.</li>";
                return;
            }
            learnedList.innerHTML = "";
            data.learned.forEach(item => {
                const li = document.createElement("li");
                li.innerHTML = `
                    <div>
                        <strong>User:</strong> "${escapeHtml(item.input)}"<br>
                        <small style="color:#60a5fa;"><strong>Learned Reply:</strong> "${escapeHtml(item.response)}"</small>
                    </div>
                    <button class="btn-del" data-id="${escapeHtml(item.id)}">🗑️</button>
                `;
                learnedList.appendChild(li);
            });
            document.querySelectorAll("#learned-list .btn-del").forEach(btn => {
                btn.addEventListener("click", async () => {
                    const id = btn.getAttribute("data-id");
                    await fetch(`/api/learned/${id}`, { method: "DELETE" });
                    loadLearned();
                });
            });
        } catch (e) {
            learnedList.innerHTML = "<li class='loading'>Error loading learned Q&A patterns.</li>";
        }
    }

    document.getElementById("btn-refresh-learned")?.addEventListener("click", loadLearned);

    async function loadCommandLogs() {
        const logsElem = document.getElementById("command-logs-list");
        try {
            const res = await fetch("/api/command_logs");
            const data = await res.json();
            if (!data.logs || data.logs.length === 0) {
                logsElem.textContent = "No command logs recorded yet.";
                return;
            }
            logsElem.textContent = data.logs.map(l => {
                const status = l.success ? "SUCCESS" : "FAILED";
                return `[${l.timestamp}] [${status}] Input: "${l.input}" -> Executed: "${l.action}"`;
            }).join("\n");
        } catch (e) {
            logsElem.textContent = "Error loading command logs.";
        }
    }

    document.getElementById("btn-refresh-logs")?.addEventListener("click", loadCommandLogs);

    async function loadScreenshot() {
        document.getElementById("screenshot-img").src = `/api/screenshot?t=${Date.now()}`;
    }

    document.getElementById("btn-refresh-screenshot").addEventListener("click", loadScreenshot);

    async function loadWindows() {
        const winList = document.getElementById("windows-list");
        try {
            const res = await fetch("/api/windows");
            const data = await res.json();
            winList.textContent = data.windows || "No open windows listed.";
        } catch (e) {
            winList.textContent = "Error loading open windows.";
        }
    }

    document.getElementById("btn-refresh-windows").addEventListener("click", loadWindows);

    document.getElementById("btn-run-code").addEventListener("click", async () => {
        const code = document.getElementById("code-input").value.trim();
        const output = document.getElementById("code-output");
        if (!code) return;
        output.textContent = "Executing Python code in AST sandbox...";
        try {
            const res = await fetch("/api/run_code", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ code })
            });
            const data = await res.json();
            output.textContent = data.output || "Execution completed with no output.";
        } catch (e) {
            output.textContent = "Error executing code in sandbox.";
        }
    });

    async function loadMacros() {
        const macrosList = document.getElementById("macros-list");
        if (!macrosList) return;
        try {
            const res = await fetch("/api/macros");
            const data = await res.json();
            if (!data.macros || data.macros.length === 0) {
                macrosList.innerHTML = "<li class='loading'>No macros recorded yet. Ask Baburao to record a macro workflow!</li>";
                return;
            }
            macrosList.innerHTML = "";
            data.macros.forEach(name => {
                const li = document.createElement("li");
                li.innerHTML = `
                    <span>⚡ <strong>${escapeHtml(name)}</strong></span>
                    <button class="btn btn-primary btn-play-macro" data-name="${escapeHtml(name)}">▶ Play</button>
                `;
                macrosList.appendChild(li);
            });
            document.querySelectorAll(".btn-play-macro").forEach(btn => {
                btn.addEventListener("click", async () => {
                    const macro_name = btn.getAttribute("data-name");
                    const output = document.getElementById("code-output");
                    output.textContent = `Running macro '${macro_name}'...`;
                    const res = await fetch("/api/macros/play", {
                        method: "POST",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify({ macro_name })
                    });
                    const d = await res.json();
                    output.textContent = d.output || "Macro finished.";
                });
            });
        } catch (e) {
            macrosList.innerHTML = "<li class='loading'>Error loading macros.</li>";
        }
    }

    document.getElementById("btn-refresh-macros")?.addEventListener("click", loadMacros);

    async function loadFacts() {
        const factsList = document.getElementById("facts-list");
        try {
            const res = await fetch("/api/facts");
            const data = await res.json();
            if (!data.facts || data.facts.length === 0) {
                factsList.innerHTML = "<li class='loading'>No facts stored yet.</li>";
                return;
            }
            factsList.innerHTML = "";
            data.facts.forEach(f => {
                const li = document.createElement("li");
                li.innerHTML = `
                    <span>${escapeHtml(f.fact)}</span>
                    <button class="btn-del" data-id="${escapeHtml(f.id)}">🗑️</button>
                `;
                factsList.appendChild(li);
            });
            document.querySelectorAll("#facts-list .btn-del").forEach(btn => {
                btn.addEventListener("click", async () => {
                    const id = btn.getAttribute("data-id");
                    await fetch(`/api/facts/${id}`, { method: "DELETE" });
                    loadFacts();
                });
            });
        } catch (e) {
            factsList.innerHTML = "<li class='loading'>Error loading facts.</li>";
        }
    }

    document.getElementById("btn-add-fact").addEventListener("click", async () => {
        const input = document.getElementById("fact-input");
        const fact = input.value.trim();
        if (!fact) return;
        await fetch("/api/facts", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ fact })
        });
        input.value = "";
        loadFacts();
    });

    const chatInput = document.getElementById("chat-input");
    const btnSendChat = document.getElementById("btn-send-chat");
    const chatMessages = document.getElementById("chat-messages");

    function appendChatMessage(speaker, text) {
        const msgDiv = document.createElement("div");
        const isUser = speaker.toLowerCase() === "user";
        msgDiv.className = `chat-msg ${isUser ? "user" : "agent"}`;
        msgDiv.innerHTML = `
            <div class="avatar">${isUser ? "👤" : "🤖"}</div>
            <div class="bubble">${escapeHtml(text)}</div>
        `;
        chatMessages.appendChild(msgDiv);
        chatMessages.scrollTop = chatMessages.scrollHeight;
    }

    async function sendChat() {
        const text = chatInput.value.trim();
        if (!text) return;

        isSendingLocalChat = true;
        appendChatMessage("user", text);
        chatInput.value = "";

        try {
            const res = await fetch("/api/chat", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ text })
            });
            const data = await res.json();
            if (data.reply) {
                appendChatMessage("agent", data.reply);
                if (data.tier) {
                    updateTierInspector(data.tier, data.latency_ms || 4);
                }
            }
        } catch (e) {
            appendChatMessage("agent", "Error communicating with server.");
        } finally {
            setTimeout(() => { isSendingLocalChat = false; }, 200);
        }
    }

    btnSendChat.addEventListener("click", sendChat);
    chatInput.addEventListener("keypress", (e) => {
        if (e.key === "Enter") sendChat();
    });

    loadMetrics();
    loadHistory();
});
