const socket = io();
const canvas = document.getElementById("cityCanvas");
const ctx = canvas.getContext("2d");
const turnInfo = document.getElementById("turnInfo");

// ===== Dynamic square-cell canvas sizing with gaps =====
let CELL = 20;    // 单个方格边长（CSS像素，运行时计算）
let GAP = 2;     // 方格间距（CSS像素）
let CSS_W = 0, CSS_H = 0;
let DPR = window.devicePixelRatio || 1;
let lastSocialUSeen = null;
let lastTurnSeen = -1;
let isLoggedIn = false;
let studentId = null;
let simulationEnabled = false;
let messageBoardEnabled = false;
let onlineUsers = 0;
let clientQueue = [];
let currentTurnIndex = 0;

socket.on("user_queue_status", data => {
    onlineUsers = data.active_count;
    clientQueue = data.clients;
    currentTurnIndex = data.turn_index;

    updateUserQueueDisplay();
    // updateWaitingInfo();
});

function updateUserQueueDisplay() {
    if (!isLoggedIn || !studentId) return;

    const panel = document.getElementById("userLabel");
    const myIndex = clientQueue.indexOf(studentId);

    let rankText = "";
    // if (myIndex >= 0) {
    //     rankText = ` | 排位：第 ${myIndex + 1} 位`;
    // }

    panel.textContent = `${I18N[currentLang].ui.loggedInAs}: ${studentId} | 在线人数：${onlineUsers}${rankText}`;
}

function updateWaitingInfo() {
    if (!isLoggedIn || myTurn || !studentId) return;

    const myIndex = clientQueue.indexOf(studentId);
    if (myIndex === -1) return;

    // turn_index 表示 agent_order 的位置，但 owner 顺序与 clients 对齐
    const currentOwner = clientQueue[currentTurnIndex];
    const currentOwnerIndex = currentTurnIndex;

    let remaining = 0;
    if (myIndex >= currentOwnerIndex) {
        remaining = myIndex - currentOwnerIndex;
    } else {
        remaining = myIndex + clientQueue.length - currentOwnerIndex;
    }

    const original = turnInfo.innerText.split("\n")[0];
    const waitText = currentLang === "zh"
        ? `距离轮到你还有：${remaining} 位用户`
        : `People before your turn: ${remaining}`;

    turnInfo.innerText = `${original}\n${waitText}`;
}

socket.on("simulation_status", (data) => {
    simulationEnabled = data.enabled;
    const statusLabel = document.getElementById("simStatus");
    if (statusLabel) {
        statusLabel.textContent = simulationEnabled ? "🟢 Simulation Active" : "🔴 Simulation Locked";
    }
});

socket.on("message_board_status", (data) => {
    const input = document.getElementById("messageInput");
    const sendBtn = document.getElementById("sendMessageBtn");
    messageBoardEnabled = data.enabled; // ✅ 新增
    if (data.enabled) {
        input.disabled = false;
        sendBtn.disabled = false;
        input.placeholder = I18N[currentLang].ui.msgPlaceholder;
    } else {
        input.disabled = true;
        sendBtn.disabled = true;
        input.placeholder = "留言板已关闭 (Message board disabled)";
    }
});

socket.on("simulation_locked", () => {
    alert(I18N[currentLang].ui.simLockedAlert);
});

socket.on("simulation_unlocked", () => {
    alert(I18N[currentLang].ui.simUnlockedAlert);
});

let localPostQuota = 0;
let localLikeQuota = 0;

function updateMessagePlaceholder() {
    const input = document.getElementById("messageInput");
    if (!input) return;

    // ✅ 如果留言板关闭，则保持禁用状态与“已关闭”提示
    if (!messageBoardEnabled) {
        input.disabled = true;
        input.placeholder = "留言板已关闭 (Message board disabled)";
        return;
    }

    // 国际化显示
    if (currentLang === "zh") {
        input.placeholder =
            `留言机会：${localPostQuota > 0 ? "✅ 可用" : "❌ 用完"}　|　点赞机会：${localLikeQuota > 0 ? "✅ 可用" : "❌ 用完"}`;
    } else {
        input.placeholder =
            `Post chance: ${localPostQuota > 0 ? "✅ available" : "❌ used"}  |  Like chance: ${localLikeQuota > 0 ? "✅ available" : "❌ used"}`;
    }
}

// document.addEventListener("DOMContentLoaded", () => {
//     const loginBtn = document.getElementById("loginBtn");
//     const logoutBtn = document.getElementById("logoutBtn");
//     const userLabel = document.getElementById("userLabel");

//     loginBtn.addEventListener("click", () => {
//         if (isLoggedIn) return;
//         const inputId = prompt("Enter your name or student ID:");
//         if (!inputId) return;
//         studentId = inputId.trim();
//         socket.emit("login", { student_id: studentId });
//     });

//     logoutBtn.addEventListener("click", () => {
//         if (!isLoggedIn) return;
//         socket.emit("logout", { student_id: studentId });
//         studentId = null;
//         isLoggedIn = false;
//         userLabel.textContent = "Not logged in";
//     });
// });

socket.on("login_success", (data) => {
    isLoggedIn = true;
    studentId = data.student_id;
    localStorage.setItem("student_id", studentId);
    document.getElementById("userLabel").textContent =
        `${I18N[currentLang].ui.loggedInAs}: ${studentId}`;
    alert(t("ui.welcome", { name: studentId }));
});

socket.on("logout_success", () => {
    isLoggedIn = false;
    studentId = null;
    localStorage.removeItem("student_id");
    document.getElementById("userLabel").textContent = I18N[currentLang].ui.notLoggedIn;
    alert(I18N[currentLang].ui.leftSim);
});

socket.on("login_failed", (data) => {
    alert(data?.reason || "Login failed");
});

const I18N = {
    en: {
        summary: "How to read this simulation",
        howHtml: `
      <h3 style="margin: 0 0 6px;">Understanding the Visualization</h3>
      <p style="margin: 0 0 8px;">Each square (block) is divided into three horizontal bands:</p>
      <ul style="margin: 0 0 8px 18px; padding: 0;">
        <li><b>Top band — Density (ρ):</b> how crowded the block is.</li>
        <li><b>Middle band — Private gain (Δu):</b> the change in this agent’s utility if they move to this block.</li>
        <li><b>Bottom band — Social gain (ΔU):</b> the change in total social welfare (the sum of all agents’ utilities) if this agent moves here.</li>
      </ul>
      <p style="margin: 0 0 8px;"><b>Color depth</b> represents magnitude within each metric (rank-equalized), and a <b>red outline</b> highlights your current block during your turn.</p>

      <h3 style="margin: 12px 0 6px;">How to Interact</h3>
      <p style="margin: 0 0 8px;">
        When it’s your turn, click any block to choose it as your destination.
        Clicking the same block means “stay”; clicking a different one means you move there.
        The system will update both your personal utility and the overall social welfare.
      </p>

      <h3 style="margin: 12px 0 6px;">Message Board</h3>
      <p style="margin: 0 0 8px;">
        On the right, you can share your thoughts or reflections using the <b>Message Board</b>.
        You can like or unlike each message at most once. Messages are shown in descending order of likes.
      </p>

      <h3 style="margin: 12px 0 6px;">Interpretation</h3>
      <p style="margin: 0 0 8px;">
        Imagine you are a resident of this city. Your preference over block density is shown on the right.
        All other citizens share the same preference structure, and the total social welfare (the sum of everyone’s utilities) is also tracked over time.
      </p>
    `,
        ui: {
            title: "Interactive City Simulation",
            totalAgents: "Total agents",
            connecting: "Connecting...",
            yourTurn: "Your Turn!",
            waitingFor: "Waiting for user {name}(agent {agentid})...",
            waiting: "Waiting...",
            msgBoard: "Message Board",
            msgPlaceholder: "Type your message...",
            send: "Send",
            noMessages: "No messages yet. Be the first to post!",
            utilityTitle: "Utility Function u(ρ)",
            socialTitle: "Social Welfare Over Time",
            xRho: "ρ",
            yU: "u(ρ)",
            xTurn: "Turn",
            ySocial: "U = Σρ⋅u(ρ)",
            like: "Like",
            unlike: "Unlike",
            language: "Language",
            panel: "User control",
            login: "Log In",
            logout: "Log Out",
            loggedInAs: "Logged in as",
            notLoggedIn: "Not logged in",
            simLockedAlert: "The simulation is currently locked by the administrator.\nYou can log in/out but cannot move.",
            simUnlockedAlert: "The simulation has been unlocked by the administrator.\nYou may now participate in the next turn.",
            resetAlert: "The model has been reset. Everything has been cleared.",
            pleaseLoginToPost: "Please log in before sending messages.",
            pleaseLoginToLike: "Please log in before liking messages.",
            welcome: "Welcome, {name}! You are now part of the simulation.",
            leftSim: "You have left the simulation.",
            yourTurnHint: "Agent {id} | Current utility: {u}"
        }
    },
    zh: {
        summary: "如何理解这个模拟",
        howHtml: `
      <h3 style="margin: 12px 0 6px;">情景代入</h3>
      <p style="margin: 0 0 8px;">
        想象你是一座城市中的居民。
        你对不同密度街区有不同的偏好（具体的偏好程度见右边的图表(个体收益与街区密度的关系)），具体来说，你最喜欢密度适中(密度为0.5)的街区；相较于空旷的街区，你会更倾向于拥挤些的街区。
        其他所有市民拥有相同的偏好函数，你们的决策将共同影响城市的整体社会收益，整体社会收益在右侧中间的图中会显示（当实验开始后，你会看到具体的变化曲线）。
      </p>
      
      <h3 style="margin: 12px 0 6px;">如何互动</h3>
      <p style="margin: 0 0 8px;">
        轮到你时，点击任意街区作为目的地。
        点击当前高亮的同一街区表示“停留”，点击其他街区表示“移动”。
        系统会自动更新个体收益以及整体社会收益。
      </p>
      <h3 style="margin: 0 0 6px;">可视化说明</h3>
      <p style="margin: 0 0 8px;">每个街区（block）被分成三条水平带：</p>
      <ul style="margin: 0 0 8px 18px; padding: 0;">
        <li><b>上带 — 密度（ρ）：</b> 表示该街区的拥挤程度。</li>
        <li><b>中带 — 个体收益变化（Δu）：</b> 若该居民移动到此街区，其个体收益的变化。</li>
        <li><b>下带 — 社会收益变化（ΔU）：</b> 若该居民移动到此街区，总社会收益（所有居民个体收益之和）的变化。</li>
      </ul>
      <p style="margin: 0 0 8px;"><b>颜色深浅</b>表示数值大小(颜色越深代表数值越大，颜色越浅代表数值越小)，轮到你时，你所扮演的居民当前所在的街区会用<b>红色描边</b>高亮。</p>
  
      <h3 style="margin: 12px 0 6px;">留言板</h3>
      <p style="margin: 0 0 8px;">
        你可以与右侧的“留言板”互动。
        在你的两个回合之间，你将拥有一次点赞机会与一次留言机会，再次到你的回合时，机会将重置。
        若想发布一条新留言，请在文本框中输入你的留言内容，并点击发送。
        若想点赞已有留言，请点击“❤️”。
        你也可以选择不进行任何操作。
        所有居民都能看到并参与互动“留言板”上的所有留言。
      </p>
    `,
        ui: {
            title: "交互式城市模拟",
            totalAgents: "总人数",
            connecting: "连接中…",
            yourTurn: "轮到你了！",
            waitingFor: "等待 用户{name}(居民{agentid})…",
            waiting: "等待中…",
            msgBoard: "留言板",
            // todo
            msgPlaceholder: "在你的两个回合之间，你拥有一次留言机会与一次点赞机会",
            send: "发送",
            noMessages: "在你的两个回合之间，你拥有一次留言机会与一次点赞机会。",
            utilityTitle: "个体收益与街区密度的关系 u(ρ)",
            socialTitle: "社会收益随时间变化",
            xRho: "ρ",
            yU: "u(ρ)",
            xTurn: "回合",
            ySocial: "U = Σρ⋅u(ρ)",
            like: "赞",
            unlike: "取消赞",
            language: "语言",
            colorLegend: "色彩图例",
            density: "密度",
            lowToHigh: "低 → 高",
            smallToLarge: "小 → 大",
            panel: "用户面板",
            login: "登录",
            logout: "登出",
            loggedInAs: "当前登录",
            notLoggedIn: "未登录",
            simLockedAlert: "🚫 管理员已锁定模拟，目前只能登录/登出，不能移动。",
            simUnlockedAlert: "✅ 管理员已解锁模拟，你可以参与下一轮回合。",
            resetAlert: "🔁 模型已重置，页面内容已清空并刷新为新初始状态。",
            pleaseLoginToPost: "请先登录再发送留言。",
            pleaseLoginToLike: "请先登录再点赞。",
            welcome: "欢迎，{name}！你已加入模拟。",
            leftSim: "你已退出模拟。",
            yourTurnHint: "居民 {id} 当前个体收益: {u}"
        }
    }
};

function detectLang() {
    const saved = localStorage.getItem("lang");
    if (saved) return saved;
    return "zh";  // 默认中文
}

let currentLang = detectLang();

function t(path, vars = {}) {
    const segs = path.split(".");
    let node = I18N[currentLang];
    for (const s of segs) {
        node = node?.[s];
    }
    if (typeof node !== "string") return "";
    return node.replace(/\{(\w+)\}/g, (_, k) => (vars[k] ?? ""));
}

// 应用到页面
function applyI18N() {
    document.documentElement.lang = currentLang;
    document.getElementById("title").textContent = I18N[currentLang].ui.title;
    document.getElementById("pageTitle").textContent = I18N[currentLang].ui.title;
    document.getElementById("langLabel").textContent = I18N[currentLang].ui.language;
    const userPanel = document.getElementById("userPanel");
    const h3 = userPanel?.querySelector("h3");
    if (h3) h3.textContent = I18N[currentLang].ui.panel;
    document.getElementById("how-summary").textContent = I18N[currentLang].summary;
    document.getElementById("how-html").innerHTML = I18N[currentLang].howHtml;

    document.querySelector("#messageBoard h3").textContent = I18N[currentLang].ui.msgBoard;

    const utilH3 = document.querySelector('div.panel h3:has(+ .chart-wrap #utilityChart)');
    if (utilH3) utilH3.textContent = I18N[currentLang].ui.utilityTitle;

    const socialH3 = document.querySelector('div.panel h3:has(+ .chart-wrap #socialUtilityChart)');
    if (socialH3) socialH3.textContent = I18N[currentLang].ui.socialTitle;

    const input = document.getElementById("messageInput");
    input.placeholder = I18N[currentLang].ui.msgPlaceholder;
    document.getElementById("sendMessageBtn").textContent = I18N[currentLang].ui.send;

    document.getElementById("turnInfo").textContent = I18N[currentLang].ui.connecting;

    document.querySelector("#color-legend div").textContent =
        I18N[currentLang].ui.colorLegend;

    const spans = document.querySelectorAll("#color-legend span");
    if (spans.length >= 5) {
        spans[0].textContent = `${I18N[currentLang].ui.density}:`;
        spans[2].textContent = I18N[currentLang].ui.smallToLarge;
        spans[4].textContent = I18N[currentLang].ui.smallToLarge;
    }

    const select = document.getElementById("langSwitcher");
    select.value = currentLang;

    // 登录/登出按钮与登录状态的本地化
    const loginBtnEl = document.getElementById("loginBtn");
    const logoutBtnEl = document.getElementById("logoutBtn");
    const userLabelEl = document.getElementById("userLabel");
    if (loginBtnEl) loginBtnEl.textContent = I18N[currentLang].ui.login;
    if (logoutBtnEl) logoutBtnEl.textContent = I18N[currentLang].ui.logout;
    if (userLabelEl) {
        userLabelEl.textContent = isLoggedIn
            ? `${I18N[currentLang].ui.loggedInAs}: ${studentId}`
            : I18N[currentLang].ui.notLoggedIn;
    }

    updateChartsLocale();
    updateColorLegendTexts();
    updateMessagePlaceholder();
}

// === 更新颜色图例文本（中英文切换） ===
function updateColorLegendTexts() {
    const colorLegend = document.getElementById("color-legend");
    if (!colorLegend) return;

    // 找出每一行 (Density, Δu, ΔU)
    const rows = colorLegend.querySelectorAll(".legend-row");
    rows.forEach(row => {
        const labelSpan = row.querySelector(".label");
        const arrowSpan = row.querySelector(".arrow");

        if (!labelSpan || !arrowSpan) return;

        const labelText = labelSpan.getAttribute("data-key"); // density / du / dU
        if (labelText === "density") {
            labelSpan.textContent = `${I18N[currentLang].ui.density} (ρ):`;
            arrowSpan.textContent = I18N[currentLang].ui.lowToHigh;
        } else {
            labelSpan.textContent = labelText === "du" ? "Δu:" : "ΔU:";
            arrowSpan.textContent = I18N[currentLang].ui.smallToLarge;
        }
    });

    // 更新标题
    const legendTitle = colorLegend.querySelector("div > b");
    if (legendTitle) legendTitle.textContent = I18N[currentLang].ui.colorLegend;
}

function updateChartsLocale() {
    if (utilityChart) {
        utilityChart.data.datasets[0].label = I18N[currentLang].ui.utilityTitle;
        utilityChart.options.scales.x.title.text = I18N[currentLang].ui.xRho;
        utilityChart.options.scales.y.title.text = I18N[currentLang].ui.yU;
        utilityChart.update("none");
    }
    if (socialUtilityChart) {
        socialUtilityChart.data.datasets[0].label = I18N[currentLang].ui.socialTitle;
        socialUtilityChart.options.scales.x.title.text = I18N[currentLang].ui.xTurn;
        socialUtilityChart.options.scales.y.title.text = I18N[currentLang].ui.ySocial;
        socialUtilityChart.update("none");
    }
}

document.addEventListener("DOMContentLoaded", () => {
    // 1️⃣ 获取登录相关元素
    const loginBtn = document.getElementById("loginBtn");
    const logoutBtn = document.getElementById("logoutBtn");
    const userLabel = document.getElementById("userLabel");

    // 2️⃣ 自动登录逻辑
    const savedId = localStorage.getItem("student_id");
    if (savedId) {
        studentId = savedId;
        isLoggedIn = true;
        socket.emit("login", { student_id: studentId });
        userLabel.textContent = `Logged in as: ${studentId}`;
    } else {
        userLabel.textContent = "Not logged in";
    }

    // 3️⃣ 手动登录事件
    if (loginBtn) {
        loginBtn.addEventListener("click", () => {
            if (isLoggedIn) return;
            const inputId = prompt("Enter your name or student ID:");
            if (!inputId) return;
            studentId = inputId.trim();
            socket.emit("login", { student_id: studentId });
        });
    }

    // 4️⃣ 登出事件
    if (logoutBtn) {
        logoutBtn.addEventListener("click", () => {
            if (!isLoggedIn) return;
            socket.emit("logout", { student_id: studentId });
            studentId = null;
            isLoggedIn = false;
            localStorage.removeItem("student_id");
            userLabel.textContent = "Not logged in";
        });
    }

    // 5️⃣ 语言切换
    const select = document.getElementById("langSwitcher");
    if (select) {
        select.value = currentLang;
        select.addEventListener("change", () => {
            currentLang = select.value;
            localStorage.setItem("lang", currentLang);
            applyI18N();
        });
    }

    // 6️⃣ 应用语言和初始化图例
    applyI18N();
    drawGradientLegend("legendRho", 210, 90, 80, 35);
    drawGradientLegend("legendDu", 0, 90, 80, 35);
    drawGradientLegend("legendDU", 140, 85, 80, 35);
});

function resizeCanvasForGrid(rows, cols, {
    maxWidth = (canvas.parentElement ? canvas.parentElement.clientWidth : 760),
    maxHeight = 760,
    minCell = 16,
    gap = 2
} = {}) {
    GAP = gap;
    const maxCellW = Math.floor((maxWidth - (cols - 1) * GAP) / Math.max(1, cols));
    const maxCellH = Math.floor((maxHeight - (rows - 1) * GAP) / Math.max(1, rows));
    CELL = Math.max(minCell, Math.min(maxCellW, maxCellH));
    CSS_W = cols * CELL + Math.max(0, (cols - 1)) * GAP;
    CSS_H = rows * CELL + Math.max(0, (rows - 1)) * GAP;
    canvas.style.width = CSS_W + "px";
    canvas.style.height = CSS_H + "px";
    canvas.width = Math.max(1, Math.round(CSS_W * DPR));
    canvas.height = Math.max(1, Math.round(CSS_H * DPR));
    ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
}

function resizeForCurrentState() {
    const rows = (state && state.rows != null) ? state.rows : (state && state.N != null ? state.N : 0);
    const cols = (state && state.cols != null) ? state.cols : (state && state.M != null ? state.M : (state && state.N != null ? state.N : 0));
    if (!rows || !cols) return;
    const maxW = (canvas.parentElement ? canvas.parentElement.clientWidth : 760);
    const maxH = 760;
    resizeCanvasForGrid(rows, cols, { maxWidth: maxW, maxHeight: maxH, minCell: 18, gap: 2 });
    const gridInfo = document.getElementById("gridInfo");
    if (gridInfo) gridInfo.textContent = ` | Grid: ${rows} × ${cols}`;
}

let state = null;
let socialUtilityChart = null;
let socialUtilityHistory = [];
let myTurn = false;
let fromIdx = null;

let utilityParams = null;
let utilityChart = null;

socket.on("utility_config", (data) => {
    utilityParams = data;
    const uFunc = makeUtilityFunction(utilityParams);
    utilityChart = drawUtilityFunctionChart(uFunc);
});

socket.on("total_agents", (data) => {
    document.getElementById("totalInfo").innerText =
        `${I18N[currentLang].ui.totalAgents}: ${data.total_agents}`;
});

socket.on("connect", () => {
    console.log("Connected to server");
    document.getElementById("turnInfo").textContent = I18N[currentLang].ui.connecting;

    if (isLoggedIn && studentId) {
        socket.emit("login", { student_id: studentId });
    }

    socket.emit("request_simulation_status");
    socket.emit("request_messages");

    // ✅ 新增：请求留言板状态
    socket.emit("request_message_board_status");
});

socket.on("request_identity", () => {
    if (isLoggedIn && studentId) {
        socket.emit("login", { student_id: studentId });
    }
});

socket.on("state_update", (data) => {
    state = data;
    resizeForCurrentState();
    drawCity();
    updateSocialUtilityChart(data.social_utility, data.time); // （3）修复：使用后端带回的 turn
});

socket.on("your_turn", (data) => {
    if (!data.student_id || data.student_id === studentId) {
        myTurn = true;
        fromIdx = data.from_idx;
        state = data.city;
        resizeForCurrentState();

        if (typeof data.post_quota === "number") localPostQuota = data.post_quota;
        else localPostQuota = 1; // 兜底

        if (typeof data.like_quota === "number") localLikeQuota = data.like_quota;
        else localLikeQuota = 1; // 兜底
        updateMessagePlaceholder();

        const agentId = data.agent_id ?? "—";
        const currentU = typeof data.current_u === "number" ? data.current_u.toFixed(3) : "—";

        highlightPointOnUtilityChart(state.densities[fromIdx]);
        // 🔽 新增：动态提示文字
        const line1 = I18N[currentLang].ui.yourTurn;
        const line2 = t("ui.yourTurnHint", { id: agentId, u: currentU });

        // ✅ 如果留言板开启，则附加当前配额状态
        let quotaLine = "";
        if (messageBoardEnabled) {
            const postMsg = localPostQuota > 0 ? "✅" : "❌";
            const likeMsg = localLikeQuota > 0 ? "✅" : "❌";
            quotaLine =
                currentLang === "zh"
                    ? `留言机会：${postMsg}　点赞机会：${likeMsg}`
                    : `Post: ${postMsg} | Like: ${likeMsg}`;
        }
        turnInfo.innerText = `${line1}\n${line2}\n${quotaLine}`;
        updateUserQueueDisplay();

        drawCity();
    } else {
        myTurn = false;
        fromIdx = null;
        clearUtilityHighlight();
        const line1 = `你所扮演的居民编号为：${data.client_agents[studentId]}`;
        const line2 = t("ui.waitingFor", { name: data.student_id, agentid: data.agent_id });
        turnInfo.innerText = `${line1}\n${line2}`;
        // 🔽 同样在等待提示中附加（仅留言板开启）
        if (messageBoardEnabled) {
            const postMsg = localPostQuota > 0 ? "✅" : "❌";
            const likeMsg = localLikeQuota > 0 ? "✅" : "❌";
            const quotaText =
                currentLang === "zh"
                    ? `（你的留言机会：${postMsg}　点赞机会：${likeMsg}）`
                    : `(Your post: ${postMsg}, like: ${likeMsg})`;
            turnInfo.innerText += `\n${quotaText}`;
        }

        state = data.city;
        resizeForCurrentState();
        drawCity();
        updateMessagePlaceholder();
        // updateWaitingInfo();
    }
});

socket.on("quota_update", (data) => {
    if (typeof data.post_quota === "number") localPostQuota = data.post_quota;
    if (typeof data.like_quota === "number") localLikeQuota = data.like_quota;
    updateMessagePlaceholder();
});

// === Message Board ===
const messageInput = document.getElementById("messageInput");
const sendMessageBtn = document.getElementById("sendMessageBtn");
const messagesList = document.getElementById("messagesList");

// 本地记录用户点赞过的消息（msg.id 集合，仅用于前端图标状态，不影响服务端约束）
// let likedMessages = new Set();

messagesList.innerHTML = "<em>Loading messages...</em>";

socket.on("connect", () => {
    socket.emit("request_messages");
});

socket.on("update_messages", (messages) => {
    messagesList.innerHTML = "";
    if (!messages || messages.length === 0) {
        messagesList.innerHTML = `<em>${I18N[currentLang].ui.noMessages}</em>`;
        return;
    }

    // 按点赞数排序（从多到少）
    messages.sort((a, b) => b.likes - a.likes);

    messages.forEach((msg) => {
        // 创建容器
        const div = document.createElement("div");

        // 心形固定为 ❤️（不再区分取消赞）
        const heart = "❤️";

        div.innerHTML = `
            <div>${msg.text}</div>
            <div class="like-btn" style="color:red; cursor:pointer;" onclick="likeMessage(${msg.id})">
                ${heart} ${msg.likes}
            </div>
        `;
        messagesList.appendChild(div);
    });
});

sendMessageBtn.addEventListener("click", () => {
    if (!isLoggedIn) {
        alert(I18N[currentLang].ui.pleaseLoginToPost);
        return;
    }
    const text = messageInput.value.trim();
    if (!text) return;
    socket.emit("new_message", { user: studentId, text });
    messageInput.value = "";
});

// function toggleLike(msgId) {
//     if (!isLoggedIn) {
//         alert("Please log in before liking messages.");
//         return;
//     }
//     if (likedMessages.has(msgId)) {
//         likedMessages.delete(msgId);
//     } else {
//         likedMessages.add(msgId);
//     }
//     socket.emit("like_message", { index: msgId, user: studentId });
// }

function likeMessage(msgId) {
    if (!isLoggedIn) {
        alert(I18N[currentLang].ui.pleaseLoginToLike);
        return;
    }
    // 向后端发送点赞事件
    socket.emit("like_message", { index: msgId, user: studentId });
}

socket.on("reset_done", () => {
    alert(I18N[currentLang].ui.resetAlert);

    // 清空本地社会福利曲线 & 状态
    socialUtilityHistory = [];
    lastTurnSeen = -1;
    lastSocialUSeen = null;

    if (socialUtilityChart) {
        socialUtilityChart.destroy();
        socialUtilityChart = null;
    }

    // 让右上角 turn 文案回到“连接中…/Connecting…”
    document.getElementById("turnInfo").textContent = I18N[currentLang].ui.connecting;

    // 清一下效用曲线的红点
    clearUtilityHighlight();
    localPostQuota = 0;
    localLikeQuota = 0;
    updateMessagePlaceholder();
});

// 接收重置后的初始社会福利值（确保图表从 U0 开始）
socket.on("social_reset", (data) => {
    socialUtilityHistory = [];
    lastTurnSeen = -1; // 很关键：保证下行能写入 turn=0 的点
    updateSocialUtilityChart(data.social_utility, data.time || 0);
});

canvas.addEventListener("click", (e) => {
    if (!isLoggedIn) {
        // alert("You must log in to join the simulation.");
        alert(I18N[currentLang].ui.notLoggedIn);
        return;
    }
    if (!simulationEnabled) {
        // alert("The simulation is currently locked by the admin.");
        alert(I18N[currentLang].ui.simLockedAlert);
        return;
    }
    if (!myTurn || !state || fromIdx === null) return;

    const rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;

    const rows = (state && state.rows != null) ? state.rows : (state && state.N != null ? state.N : 0);
    const cols = (state && state.cols != null) ? state.cols : (state && state.M != null ? state.M : (state && state.N != null ? state.N : 0));
    if (!rows || !cols) return;

    const stepX = CELL + GAP;
    const stepY = CELL + GAP;

    let col = Math.floor(x / stepX);
    let row = Math.floor(y / stepY);
    if (col < 0 || col >= cols || row < 0 || row >= rows) return;

    const offX = x - col * stepX;
    const offY = y - row * stepY;
    if (offX > CELL || offY > CELL) return;

    const toIdx = row * cols + col;

    // 读取对应目标格的 Δu、ΔU（停留则设为 0）
    let du = 0, dU = 0;
    if (toIdx !== fromIdx) {
        du = Number(state.delta_us?.[toIdx] ?? 0);
        dU = Number(state.delta_Us?.[toIdx] ?? 0);
    }

    socket.emit("move", {
        student_id: studentId,
        from_idx: fromIdx,
        to_idx: toIdx,
        du: du,
        dU: dU
    });
    myTurn = false;
    turnInfo.innerText = I18N[currentLang].ui.waiting;
});

function drawCity() {
    const rows = (state && state.rows != null) ? state.rows : (state && state.N != null ? state.N : 0);
    const cols = (state && state.cols != null) ? state.cols : (state && state.M != null ? state.M : (state && state.N != null ? state.N : 0));
    if (!rows || !cols) return;

    const densities = state.densities || [];
    const deltaUs = state.delta_Us || [];
    const deltaus = state.delta_us || [];

    const colorRho = createMonoHueEqualizedScale(densities, {
        hue: 210, saturation: 90, lightnessLight: 80, lightnessDark: 35, gamma: 0.7, pad: 0.02
    });

    // （9）他人回合时，中/下带不展示真实 Δ 值，避免误解：改成灰色与 “—”
    const showDeltas = !!myTurn;

    const colorDu = showDeltas
        ? createMonoHueEqualizedScale(deltaus, { hue: 0, saturation: 90, lightnessLight: 80, lightnessDark: 35, gamma: 0.7, pad: 0.02 })
        : (() => "#ddd"); // 固定浅灰

    const colorDU = showDeltas
        ? createMonoHueEqualizedScale(deltaUs, { hue: 140, saturation: 85, lightnessLight: 80, lightnessDark: 35, gamma: 0.7, pad: 0.02 })
        : (() => "#ddd");

    ctx.clearRect(0, 0, CSS_W, CSS_H);

    const fontPx = Math.max(10, Math.floor(CELL / 6));
    ctx.font = `${fontPx}px Arial`;

    const stepX = CELL + GAP;
    const stepY = CELL + GAP;
    const bandH = CELL / 3;

    for (let i = 0; i < rows * cols; i++) {
        const row = Math.floor(i / cols);
        const col = i % cols;
        const x = col * stepX;
        const y = row * stepY;

        const rho = densities?.[i] ?? 0;
        const du = deltaus?.[i] ?? 0;
        const dU = deltaUs?.[i] ?? 0;

        // ======== 决定显示内容 ========
        let labelDu, labelDU;
        let colorMid, colorBot;

        if (!showDeltas) {
            // 他人回合
            labelDu = "Δu=—";
            labelDU = "ΔU=—";
            colorMid = colorBot = "#ddd";
        } else if (i === fromIdx) {
            // 当前 agent 所在格
            labelDu = "Δu=0.00";
            labelDU = "ΔU=0.00";
            colorMid = colorDu(du);
            colorBot = colorDU(dU);
        } else if (rho >= 0.9999) {
            // 目标街区已满（但不是自己所在格）
            labelDu = "Δu=--";
            labelDU = "ΔU=--";
            colorMid = colorBot = "#888"; // 深灰色标记禁止迁入
        } else {
            // 正常情况
            labelDu = `Δu=${Number(du).toFixed(2)}`;
            labelDU = `ΔU=${Number(dU).toFixed(2)}`;
            colorMid = colorDu(du);
            colorBot = colorDU(dU);
        }

        // ======== 三带绘制 ========
        const colors = [
            colorRho(rho),
            colorMid,
            colorBot
        ];
        const labels = [
            `ρ=${Number(rho).toFixed(2)}`,
            labelDu,
            labelDU
        ];

        for (let k = 0; k < 3; k++) {
            const yk = y + k * bandH;
            ctx.fillStyle = colors[k];
            ctx.fillRect(x, yk, CELL, bandH);
            ctx.strokeStyle = "#999";
            ctx.strokeRect(x, yk, CELL, bandH);
            ctx.fillStyle = textColorFor(colors[k]);
            ctx.fillText(labels[k], x + 2, yk + Math.min(bandH - 2, fontPx + 1));
        }

        // ======== 当前格红框加粗高亮 ========
        if (myTurn && fromIdx === i) {
            ctx.strokeStyle = "red";
            ctx.lineWidth = 10; // 粗边框
            ctx.strokeRect(x - 1, y - 1, CELL + 2, CELL + 2);
            ctx.lineWidth = 1;
        }
    }
}

// 单色相直方图均衡色尺
function createMonoHueEqualizedScale(values, opts = {}) {
    if (typeof values === "function") return values;
    const {
        hue = 210, saturation = 90,
        lightnessLight = 78, lightnessDark = 35,
        gamma = 0.7, pad = 0.02
    } = opts;

    const arr = [...values];
    arr.sort((a, b) => a - b);
    const n = Math.max(arr.length, 2);

    function midRank(x) {
        let l = 0, r = n - 1, first = n;
        while (l <= r) {
            const m = (l + r) >> 1;
            if (arr[m] >= x) { first = m; r = m - 1; } else { l = m + 1; }
        }
        l = 0; r = n - 1; let last = -1;
        while (l <= r) {
            const m = (l + r) >> 1;
            if (arr[m] <= x) { last = m; l = m + 1; } else { r = m - 1; }
        }
        if (first === n) first = n - 1;
        if (last === -1) last = 0;
        return 0.5 * (first + last);
    }
    const clamp01 = v => Math.max(0, Math.min(1, v));

    return function colorOf(v) {
        let t = midRank(v) / (n - 1);
        t = clamp01(t);
        t = Math.pow(t, gamma);
        if (pad > 0) {
            const s = 1 - 2 * pad;
            t = pad + t * s;
            t = clamp01(t);
        }
        const L = lightnessLight + (lightnessDark - lightnessLight) * t;
        return `hsl(${hue}, ${saturation}%, ${L}%)`;
    };
}

function textColorFor(hslString) {
    const m = /hsl\(\s*[\d.]+,\s*[\d.]+%?,\s*([\d.]+)%\s*\)/i.exec(hslString);
    const L = m ? parseFloat(m[1]) : 50;
    return L > 55 ? "black" : "white";
}

function drawUtilityFunctionChart(utilityFn) {
    const ctx = document.getElementById("utilityChart").getContext("2d");
    const xs = [];
    const ys = [];
    for (let i = 0; i <= 100; i++) {
        const rho = i / 100;
        xs.push(rho.toFixed(2));
        ys.push(utilityFn(rho));
    }
    if (utilityChart) {
        utilityChart.destroy();
        utilityChart = null;
    }
    utilityChart = new Chart(ctx, {
        type: "line",
        data: {
            labels: xs,
            datasets: [{
                label: "Utility Function u(ρ)",
                data: ys,
                borderColor: "blue",
                fill: false,
                pointRadius: 3,
                pointHoverRadius: 4,
                pointBackgroundColor: ys.map(() => "rgba(54,162,235,1)"),
                pointBorderColor: ys.map(() => "rgba(54,162,235,1)")
            }]
        },
        options: {
            responsive: false,
            animation: false,
            maintainAspectRatio: false,
            scales: {
                x: { title: { display: true, text: "ρ" } },
                y: { title: { display: true, text: "u(ρ)" } }
            },
            plugins: {
                legend: { display: false }
            }
        }
    });
    return utilityChart;
}

function clearUtilityHighlight() {
    if (!utilityChart) return;
    const ds = utilityChart.data.datasets[0];
    ds.pointBackgroundColor = ds.data.map(() => "rgba(54,162,235,1)");
    ds.pointBorderColor = ds.data.map(() => "rgba(54,162,235,1)");
    if (!Array.isArray(ds.pointRadius)) {
        ds.pointRadius = ds.data.map(() => 3);
    } else {
        ds.pointRadius = ds.pointRadius.map(() => 3);
    }
    utilityChart.update("none");
}

function highlightPointOnUtilityChart(rhoStar) {
    if (!utilityChart) return;
    const ds = utilityChart.data.datasets[0];
    const labels = utilityChart.data.labels;
    ds.pointBackgroundColor = ds.data.map(() => "rgba(54,162,235,1)");
    ds.pointBorderColor = ds.data.map(() => "rgba(54,162,235,1)");
    let closestIndex = 0;
    let minDiff = Infinity;
    for (let i = 0; i < labels.length; i++) {
        const x = parseFloat(labels[i]);
        const diff = Math.abs(x - rhoStar);
        if (diff < minDiff) {
            minDiff = diff;
            closestIndex = i;
        }
    }
    if (!Array.isArray(ds.pointRadius)) {
        ds.pointRadius = ds.data.map(() => 3);
    } else {
        ds.pointRadius = ds.pointRadius.map(() => 3);
    }
    ds.pointBackgroundColor[closestIndex] = "red";
    ds.pointBorderColor[closestIndex] = "darkred";
    ds.pointRadius[closestIndex] = 6;
    utilityChart.update("none");
}

function updateSocialUtilityChart(currentU, turn = null) {
    if (typeof turn === "number") {
        if (turn === lastTurnSeen) return;
        lastTurnSeen = turn;
    } else {
        if (socialUtilityHistory.length > 0 &&
            socialUtilityHistory[socialUtilityHistory.length - 1] === currentU) {
            return;
        }
    }

    socialUtilityHistory.push(currentU);

    if (!socialUtilityChart) {
        const ctx = document.getElementById("socialUtilityChart").getContext("2d");
        socialUtilityChart = new Chart(ctx, {
            type: "line",
            data: {
                labels: socialUtilityHistory.map((_, i) => i),
                datasets: [{
                    label: "Social Welfare Over Time",
                    data: [...socialUtilityHistory],
                    borderColor: "green",
                    fill: false
                }]
            },
            options: {
                responsive: false,
                animation: false,
                maintainAspectRatio: false,
                scales: {
                    x: { title: { display: true, text: "Turn" } },
                    y: { title: { display: true, text: "U = Σρ⋅u(ρ)" } }
                },
                plugins: {
                    legend: { display: false }
                }
            }
        });
    } else {
        socialUtilityChart.data.labels = socialUtilityHistory.map((_, i) => i);
        socialUtilityChart.data.datasets[0].data = [...socialUtilityHistory];
        socialUtilityChart.update("none");
    }
    lastSocialUSeen = currentU;
}

function makeUtilityFunction(utilityParams) {
    if (!utilityParams) return (rho) => 0;
    const { type, params } = utilityParams;
    if (type === "piecewise_linear") {
        const m = params.m;
        return function (rho) {
            rho = Math.min(0.999999, Math.max(0.000001, rho));
            return rho <= 0.5
                ? 2 * rho
                : m + 2 * (1 - m) * (1 - rho);
        };
    }
    return (rho) => 0;
}

function drawGradientLegend(canvasId, hue, saturation, lightnessLight, lightnessDark) {
    const canvas = document.getElementById(canvasId);
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const width = canvas.width;
    const height = canvas.height;

    const grad = ctx.createLinearGradient(0, 0, width, 0);
    grad.addColorStop(0, `hsl(${hue}, ${saturation}%, ${lightnessLight}%)`);
    grad.addColorStop(1, `hsl(${hue}, ${saturation}%, ${lightnessDark}%)`);

    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, width, height);
}

window.addEventListener("DOMContentLoaded", () => {
    drawGradientLegend("legendRho", 210, 90, 80, 35);
    drawGradientLegend("legendDu", 0, 90, 80, 35);
    drawGradientLegend("legendDU", 140, 85, 80, 35);
});