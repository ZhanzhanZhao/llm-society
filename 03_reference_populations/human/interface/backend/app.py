from flask import Flask, request, send_from_directory
from flask_socketio import SocketIO, emit
from state import CityState
from gevent import monkey
from datetime import datetime
import csv
import os
import numpy as np
import random
import threading
import time
import json
from collections import defaultdict

# ========== 模型参数和日志 ==========
N = 3
M = 3
H = 20
rho0 = 0.5
m = 0.5
init_var = 0.2
simulation_enabled = False  # 默认禁止模拟操作

# ========== 留言板开关 ==========
message_enabled = False  # 默认允许留言和点赞

# ========== 打补丁，支持 gevent ==========
monkey.patch_all()

# ========== 设置静态资源路径 ==========
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FRONTEND_DIR = os.path.join(BASE_DIR, "../frontend")

app = Flask(__name__, static_folder=FRONTEND_DIR, static_url_path='')
socketio = SocketIO(app, cors_allowed_origins="*")
# 留言与点赞日志
MESSAGE_LOG_FILE = "/data/message_log.csv"
LIKE_LOG_FILE = "/data/like_log.csv"

# === 自动终止设定 ===
STABLE_THRESHOLD = 0.1   # 社会福利变化阈值
STABLE_MOVES = 90          # 连续稳定步数上限
recent_welfares = []       # 记录最近社会福利值

# 创建目录和文件头
os.makedirs(os.path.dirname(MESSAGE_LOG_FILE), exist_ok=True)
os.makedirs(os.path.dirname(LIKE_LOG_FILE), exist_ok=True)

def broadcast_user_queue_status():
    # 获取当前轮到谁（根据 agent_order 和 turn_index）
    if agent_order:
        current_owner, _ = agent_order[turn_index % len(agent_order)]
        current_owner_index = clients.index(current_owner)
    else:
        current_owner_index = 0

    socketio.emit("user_queue_status", {
        "clients": clients,
        "active_count": len(active_users),
        "turn_index": current_owner_index    # ✅ 修正
    })

if not os.path.exists(MESSAGE_LOG_FILE):
    with open(MESSAGE_LOG_FILE, "w", newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp", "student_id", "message_id", "text", "likes_after_post"])

if not os.path.exists(LIKE_LOG_FILE):
    with open(LIKE_LOG_FILE, "w", newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp", "student_id", "message_id", "likes_before", "likes_after"])
# ========== 提供前端页面 ==========
@app.route('/')
def serve_index():
    return send_from_directory(app.static_folder, 'index.html')

@app.route('/<path:path>')
def serve_static_files(path):
    return send_from_directory(app.static_folder, path)

# ========== 初始化城市模型 ==========
city = CityState(N=N, M=M, H=H, rho0=rho0, m=m, init_var=init_var)

# ========== 客户端身份/轮转/配额 ==========
active_users = {}   # {sid: student_id}
id_to_sid = {}      # {student_id: sid}
clients = []        # 参与轮转的 client（按登录顺序）
known_ids = set()   # enable 时被冻结
client_agents = defaultdict(list)

agents = []         # [{'id': int, 'owner': str, 'block': int}]
agent_order = []    # [(client_id, agent_id)] 线性轮转表
turn_index = 0      # 当前轮到的 agent_order 下标

# 发帖/点赞配额：现在是“每次轮到自己（一个 agent）时重置为 1”
post_quota = defaultdict(int)  # user_id -> 0/1
like_quota = defaultdict(int)  # user_id -> 0/1

counts = [0 for _ in range(9)]

# ========== 日志 ==========
LOG_FILE = "/data/move_log.csv"
os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
if not os.path.exists(LOG_FILE):
    with open(LOG_FILE, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            "timestamp",
            "student_id",
            "agent_id",
            "u",
            "U",
            "from_idx",
            "to_idx",
            "occupied",
            "densities",
            "delta_us",
            "delta_Us",
            "turn" 
        ])

# ========== 留言板 ==========
MESSAGES_FILE = "/data/messages.json"
os.makedirs(os.path.dirname(MESSAGES_FILE), exist_ok=True)
if not os.path.exists(MESSAGES_FILE):
    with open(MESSAGES_FILE, "w") as f:
        json.dump([], f)
like_records = {}  # msg_id -> set(user_ids that liked) （仅内存）

# ========== 工具函数 ==========
def build_agent_blocks_from_city():
    """根据当前 city.occupied 展开为每个 agent 的起始 block 序列，并打乱"""
    blocks = []
    for b, k in enumerate(city.occupied.tolist()):
        blocks.extend([b] * int(k))
    random.shuffle(blocks)
    return blocks

def freeze_clients_set():
    """enable 时冻结当前 clients 列表为允许登录 ID 集合"""
    global known_ids
    known_ids = set(clients)

def is_logged_in(student_id):
    """判断该 student_id 当前是否在线"""
    return student_id in id_to_sid

@socketio.on("request_simulation_status")
def handle_request_simulation_status():
    emit("simulation_status", {"enabled": simulation_enabled})



def resend_turn_for_current(to_sid=None):
    """仅把当前回合定向发给指定 socket，不重置配额、不推进轮次"""
    if not simulation_enabled or not agent_order:
        return
    idx = turn_index % len(agent_order)
    client_id, agent_id = agent_order[idx]
    ag = agents[agent_id]
    payload = {
        "student_id": client_id,
        "agent_id": agent_id,
        "from_idx": ag["block"],
        "current_u": float(city.u(city.occupied[ag["block"]] / city.H)),
        "city": city.to_dict(ag["block"]),
        "post_quota": int(post_quota.get(client_id, 0)),
        "like_quota": int(like_quota.get(client_id, 0)),
    }
    # 如果指定了接收者，只发给这个 socket；否则和之前一样全局发（一般不需要）
    if to_sid:
        socketio.emit("your_turn", payload, room=to_sid)
    else:
        socketio.emit("your_turn", payload)

def emit_turn_for_current():
    """按照 turn_index 发出当前回合给前端，并重置该 client 的配额"""
    global turn_index
    if not simulation_enabled or not agent_order:
        return
    turn_index %= len(agent_order)

    client_id, agent_id = agent_order[turn_index]
    ag = agents[agent_id]

    # 每次轮到该 client，重置配额
    post_quota[client_id] = 1
    like_quota[client_id] = 1

    socketio.emit("your_turn", {
    "student_id": client_id,
    "agent_id": agent_id,
    "from_idx": ag["block"],
    "current_u": float(city.u(float(city.occupied[ag["block"]] / city.H))),
    "city": city.to_dict(ag["block"]),
    "post_quota": int(post_quota.get(client_id, 1)),
    "like_quota": int(like_quota.get(client_id, 1)),
    "client_agents": client_agents
    })

def advance_to_next_turn():
    """推进到下一个 agent；跳过已登出的用户"""
    global turn_index
    if not agent_order:
        return

    for _ in range(len(agent_order)):  # 最多循环一圈
        turn_index = (turn_index + 1) % len(agent_order)
        client_id, _ = agent_order[turn_index]
        if is_logged_in(client_id):
            break
    else:
        print("⚠️ No active clients logged in.")

    # 完整一轮后增加回合数
    if turn_index == 0:
        city.turn += 1

    emit_turn_for_current()
    broadcast_user_queue_status()


# ========== 管理员文件监听 ==========
def admin_file_watcher():
    global simulation_enabled, N, M, H, rho0, m, city, message_enabled, client_agents, clients
    global agents, agent_order, turn_index, counts
    while True:
        try:
            if os.path.exists("/app/admin.txt"):
                with open("/app/admin.txt", "r") as f:
                    cmd = f.read().strip()

                if cmd == "enable":
                    simulation_enabled = True
                    print("✅ Simulation unlocked: users can now take turns.")
                    socketio.emit("simulation_status", {"enabled": True})

                    # 冻结已知 ID
                    freeze_clients_set()

                    # 分配 agents 并构建线性轮转表
                    total_agents = int(np.sum(city.occupied))
                    agents.clear()
                    agent_order.clear()
                    client_agents.clear()
                    if len(clients) == 0 or total_agents == 0:
                        print("⚠️ No clients or no agents; waiting for users.")
                    else:
                        blocks = build_agent_blocks_from_city()
                        clients = sorted(clients)
                        for i in range(total_agents):
                            owner = clients[i % len(clients)]  # 交替分配
                            client_agents[owner].append(i)
                            ag = {"id": i, "owner": owner, "block": blocks[i]}
                            agents.append(ag)
                            agent_order.append((owner, i))
                        turn_index = 0
                        emit_turn_for_current()

                elif cmd == "disable":
                    simulation_enabled = False
                    total_move = sum(counts)
                    for i in range(len(counts)):
                        counts[i] /= total_move
                    print(f"results:{counts[0]}\t{counts[1]}\t{counts[2]}\n{counts[3]}\t{counts[4]}\t{counts[5]}\n{counts[6]}\t{counts[7]}\t{counts[8]}")
                    print("🚫 Simulation locked: users can only log in/out.")
                    socketio.emit("simulation_status", {"enabled": False})

                elif cmd.startswith("reset"):
                    try:
                        parts = cmd.split()
                        if len(parts) == 7:
                            _, n, m_, h, rho, mval, var = parts
                            N, M, H = int(n), int(m_), int(h)
                            rho0, m, init_var = float(rho), float(mval), float(var)
                            city = CityState(N=N, M=M, H=H, rho0=rho0, m=m, init_var=init_var)
                            print(f"♻️ Model reset with variance-controlled init_var={init_var}")
                        elif len(parts) == 6:
                            _, n, m_, h, rho, mval = parts
                            N, M, H = int(n), int(m_), int(h)
                            rho0, m = float(rho), float(mval)
                            print("🎲 No init_var specified → using completely random initialization")
                            city = CityState(N=N, M=M, H=H, rho0=rho0, m=m, init_var=-1)  # -1 表示随机初始化
                        elif len(parts) == 2:
                            _, group = parts
                            N, M, H, rho0, m = 3, 3, 22, 0.5, 0.5
                            if group == "1":
                                city = CityState(N=3, M=3, H=22, rho0=0.5, m=0.5, init_var=-1)
                                city.occupied = np.array([9, 11, 12, 15, 11, 11, 9, 13, 8])
                            elif group == "2":
                                city = CityState(N=3, M=3, H=22, rho0=0.5, m=0.5, init_var=-1)
                                city.occupied = np.array([4, 7, 4, 14, 15, 15, 11, 22, 7])
                        else:
                            print("Usage: reset N M H rho0 m [init_var]")
                            continue

                        # 1) 重建模型
                        counts = [0 for _ in range(9)]
                        # city = CityState(N=N, M=M, H=H, rho0=rho0, m=m, init_var=init_var)
                        # print(f"♻️ Model reset with N={N}, M={M}, H={H}, rho0={rho0}, m={m}, init_var={init_var}")

                        # 2) 清空留言
                        try:
                            with open(MESSAGES_FILE, "w") as f:
                                json.dump([], f)
                        except Exception as e:
                            print("❌ Error clearing messages:", e)

                        # 3) 清空轮转/配额状态
                        agents.clear()
                        agent_order.clear()
                        like_records.clear()
                        post_quota.clear()
                        like_quota.clear()
                        turn_index = 0
                        simulation_enabled = False

                        # 4) 广播新状态
                        total = int(N * M * H * rho0)
                        socketio.emit("total_agents", {"total_agents": total})
                        socketio.emit("update_messages", [])
                        socketio.emit("state_update", city.to_dict())
                        socketio.emit("social_reset", {
                            "social_utility": city.H * np.sum(city.occupied / city.H * city.u(city.occupied / city.H)),
                            "turn": 0
                        })

                        with open(MESSAGE_LOG_FILE, "a", newline='') as f:
                            writer = csv.writer(f)
                            writer.writerow([datetime.now().isoformat(), "SYSTEM_RESET", "-", "-", "-"])

                        # 5) 通知前端刷新
                        socketio.emit("reset_done", {"ok": True})
                        print("✅ Ready for next round. Use 'enable' to start again.")
                        try:
                            with open(LOG_FILE, mode='a', newline='') as f:
                                writer = csv.writer(f)
                                writer.writerow([
                                    datetime.now().isoformat(),
                                    "SYSTEM_RESET",     # student_id
                                    "-",                # agent_id
                                    "-",
                                    city.H * np.sum(city.occupied / city.H * city.u(city.occupied / city.H)),
                                    "-",                # from_idx
                                    "-",                # to_idx
                                    city.occupied.tolist(),  # 当前每个 block 的占用人数
                                    city.occupied / city.H,
                                    [0.0] * (N*M),      # delta_us 空值
                                    [0.0] * (N*M),      # delta_Us 空值
                                    0                   # turn = 0
                                ])
                            print("📝 Initial city state logged after reset.")
                        except Exception as e:
                            print("❌ Error writing initial move_log:", e)
                    except Exception as e:
                        print("Error resetting model:", e)

                elif cmd == "status":
                    print(f"Simulation enabled = {simulation_enabled}")
                elif cmd.startswith("logout"):
                    parts = cmd.split()
                    if len(parts) == 1:
                        print("Usage: logout all | logout <student_id>")
                    elif parts[1] == "all":
                        print("🔒 Logging out all active users...")
                        for sid, student_id in list(active_users.items()):
                            try:
                                socketio.emit("force_logout", {"reason": "Admin logout all"}, room=sid)
                                id_to_sid.pop(student_id, None)
                                active_users.pop(sid, None)
                                if student_id in clients:
                                    clients.remove(student_id)
                                print(f" - Logged out {student_id}")
                                current_owner, _ = agent_order[turn_index] if agent_order else (None, None)
                                if current_owner and current_owner not in id_to_sid:
                                    print(f"⏭ Current player {current_owner} was logged out by admin, advancing turn.")
                                    advance_to_next_turn()
                            except Exception as e:
                                print(f"❌ Error logging out {student_id}: {e}")
                        print("✅ All users logged out.")
                    else:
                        target_id = parts[1]
                        sid = id_to_sid.get(target_id)
                        if sid:
                            socketio.emit("force_logout", {"reason": "Admin forced logout"}, room=sid)
                            id_to_sid.pop(target_id, None)
                            active_users.pop(sid, None)
                            if target_id in clients:
                                clients.remove(target_id)
                            print(f"✅ Forced logout for user {target_id}.")
                            current_owner, _ = agent_order[turn_index] if agent_order else (None, None)
                            if current_owner and current_owner not in id_to_sid:
                                print(f"⏭ Current player {current_owner} was logged out by admin, advancing turn.")
                                advance_to_next_turn()
                        else:
                            print(f"⚠️ No active session for user {target_id}.")
                elif cmd.startswith("msg"):
                    parts = cmd.split()
                    if len(parts) == 1:
                        print("Usage: msg on | msg off | msg status")
                    elif parts[1] == "on":
                        message_enabled = True
                        print("💬 Message board ENABLED")
                        socketio.emit("message_board_status", {"enabled": True})
                    elif parts[1] == "off":
                        message_enabled = False
                        print("🚫 Message board DISABLED")
                        socketio.emit("message_board_status", {"enabled": False})
                    elif parts[1] == "status":
                        print(f"💭 Message board enabled = {message_enabled}")
                    else:
                        print("Usage: msg on | msg off | msg status")

                elif cmd == "exit":
                    print("Stopping admin console.")

                else:
                    if cmd:
                        print("Commands: enable | disable | reset N M H rho0 m | status | exit")

                # 清空命令
                open("/app/admin.txt", "w").close()
        except Exception as e:
            print("Admin command error:", e)
        time.sleep(2)

# ========== Socket 事件 ==========
@socketio.on("connect")
def handle_connect():
    # 初始连上就下发：效用配置 + 总人数 + 当前城市
    emit("utility_config", {
        "type": "piecewise_linear",
        "params": {"m": city.m}
    }, room=request.sid)

    emit("total_agents", {
        "total_agents": int(N * M * H * rho0)
    }, room=request.sid)

    emit("state_update", city.to_dict(), room=request.sid)

    # 要求客户端回传身份（用于断线重连）
    emit("request_identity", room=request.sid)

@socketio.on("request_message_board_status")
def handle_request_message_board_status():
    emit("message_board_status", {"enabled": message_enabled})

@socketio.on("login")
def handle_login(data):
    sid = request.sid
    student_id = (data.get("student_id") or "").strip()

    if not student_id:
        emit("login_failed", {"reason": "No ID provided."})
        return

    # 同一 ID 不可在两处活跃登录
    if student_id in id_to_sid and id_to_sid[student_id] != sid:
        emit("login_failed", {"reason": "This ID is already logged in elsewhere."})
        return

    # enable 之后不允许新 ID
    if simulation_enabled and known_ids and (student_id not in known_ids):
        emit("login_failed", {"reason": "New IDs are not allowed after ENABLE."})
        return

    # 登记
    active_users[sid] = student_id
    id_to_sid[student_id] = sid

    # 进入轮转 clients
    if student_id not in clients:
        clients.append(student_id)
    known_ids.add(student_id)

    emit("login_success", {"student_id": student_id})
    print(f"[LOGIN] {student_id} joined simulation.")
    if not simulation_enabled:
        print(f"👥 Current active users: {len(active_users)}")

    # 若enable状态下重新登录，恢复控制自己原来的agent
    if simulation_enabled and student_id in known_ids:
        print(f"🔁 {student_id} rejoined; restoring control of their agents.")
    
        # 若当前已在进行（simulation_enabled），且轮到该用户：定向重发一次 your_turn（不重置配额）
    if simulation_enabled and agent_order:
        idx = turn_index % len(agent_order)
        owner_now, _ = agent_order[idx]
        if owner_now == student_id:
            sid_now = id_to_sid.get(student_id)
            if sid_now:
                print(f"🔁 Resend current turn to {student_id} after reconnect.")
                resend_turn_for_current(to_sid=sid_now)
    
    broadcast_user_queue_status()

@socketio.on("logout")
def handle_logout(data):
    sid = request.sid
    student_id = active_users.pop(sid, None)
    if not student_id:
        emit("logout_success")
        print(f"[LOGOUT] {student_id} left simulation.")

        # 若当前轮到该client，则立刻跳到下一个活跃的client
        current_owner, _ = agent_order[turn_index] if agent_order else (None, None)
        if simulation_enabled and student_id == current_owner:
            print(f"⏭ {student_id} logged out during their turn, skipping to next active client.")
            advance_to_next_turn()

    # 清除活跃会话映射
    id_to_sid.pop(student_id, None)

    # 从 clients 中移除（已生成的 agent_order 不变）
    if student_id in clients:
        clients.remove(student_id)

    emit("logout_success")
    print(f"[LOGOUT] {student_id} left simulation.")
    if not simulation_enabled:
        print(f"👥 Current active users: {len(active_users)}")
    broadcast_user_queue_status()
    advance_to_next_turn()

@socketio.on("disconnect")
def handle_disconnect():
    sid = request.sid
    student_id = active_users.pop(sid, None)
    if student_id:
        id_to_sid.pop(student_id, None)
        print(f"[DISCONNECT] {student_id} disconnected (kept known for reconnection).")
        broadcast_user_queue_status()


@socketio.on("request_state")
def handle_state():
    emit("state_update", city.to_dict())

@socketio.on("move")
def handle_move(data):
    global simulation_enabled, counts

    """只允许当前轮到的 client 操作；移动后立刻进入下一个回合"""
    if not simulation_enabled:
        emit("action_denied", {"reason": "Simulation not started by admin."})
        return
    if request.sid not in active_users:
        emit("action_denied", {"reason": "Please log in first."})
        return
    if not agent_order:
        emit("action_denied", {"reason": "No agents to move."})
        return

    student_id = data.get("student_id")
    from_idx = int(data.get("from_idx"))
    to_idx = int(data.get("to_idx"))
    du = float(data.get("du"))
    dU = float(data.get("dU"))

    # 当前应当行动的 client/agent
    client_now, agent_now = agent_order[turn_index]
    if student_id != client_now:
        emit("action_denied", {"reason": "Not your turn."})
        return
    
    
    if to_idx != from_idx and city.occupied[to_idx] >= city.H:
        emit("action_denied", {"reason": "Target block is full. Please choose another block."})
        emit_turn_for_current()
        return
    
    # 记录日志（turn 为完整轮计数）
    with open(LOG_FILE, mode='a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            datetime.now().isoformat(),
            student_id,
            agent_now,
            city.u(city.occupied / city.H)[from_idx],
            city.H * np.sum(city.occupied / city.H * city.u(city.occupied / city.H)),
            from_idx,
            to_idx,
            city.occupied,
            city.occupied / city.H,
            city.delta_us,
            city.delta_Us,
            city.turn
        ])

        # 执行移动
    city.move(from_idx, to_idx)

    if from_idx != to_idx:
        if dU > 0:
            x = 0
        elif dU == 0:
            x = 1
        else:
            x = 2
        if du > 0:
            y = 0
        elif du == 0:
            y = 1
        else:
            y = 2
        count_idx = 3 * y + x
        counts[count_idx] += 1

    # 更新该 agent 的当前位置
    agents[agent_now]["block"] = to_idx

    # === 自动稳定检测 ===
    current_welfare = float(city.H * np.sum(city.occupied / city.H * city.u(city.occupied / city.H)))
    recent_welfares.append(current_welfare)
    if len(recent_welfares) > STABLE_MOVES:
        recent_welfares.pop(0)

        # 检查波动幅度
        diff = max(recent_welfares) - min(recent_welfares)
        if diff < STABLE_THRESHOLD:
            print(f"⚖️ Welfare stabilized (Δ={diff:.5f}) over last {STABLE_MOVES} moves → disabling simulation.")
            total_move = sum(counts)
            for i in range(len(counts)):
                counts[i] /= total_move
            print(f"results:{counts[0]}\t{counts[1]}\t{counts[2]}\n{counts[3]}\t{counts[4]}\t{counts[5]}\n{counts[6]}\t{counts[7]}\t{counts[8]}")
                    
            simulation_enabled = False
            socketio.emit("simulation_status", {"enabled": False})
            return


    # 广播城市状态（包含 turn）
    socketio.emit("state_update", city.to_dict())

    # 进入下个回合（并在必要时 turn+1），立即通知
    advance_to_next_turn()

# ========== 留言板 ==========
@socketio.on("new_message")
def handle_new_message(data):
    """每次轮到自己时配额置 1；本次窗口最多 1 条"""
    global message_enabled
    if not message_enabled:
        emit("action_denied", {"reason": "Message board is currently disabled by admin."})
        return
    sid = request.sid
    if sid not in active_users:
        emit("action_denied", {"reason": "Please log in first."})
        return
    user = active_users[sid]

    if post_quota[user] <= 0:
        emit("action_denied", {"reason": "You can post at most 1 message in your current window."})
        return

    with open(MESSAGES_FILE, "r") as f:
        messages = json.load(f)

    text = (data.get("text") or "").strip()
    if not text:
        emit("action_denied", {"reason": "Empty message."})
        return
    new_message = {
        "id": int(datetime.now().timestamp() * 1000),
        "text": text,
        "likes": 0
    }
    messages.append(new_message)
    messages.sort(key=lambda x: x["likes"], reverse=True)

    with open(MESSAGES_FILE, "w") as f:
        json.dump(messages, f)

    # 消耗配额
    post_quota[user] -= 1
    

    socketio.emit("update_messages", messages)
    emit("quota_update", {
        "post_quota": int(post_quota.get(user, 0)),
        "like_quota": int(like_quota.get(user, 0)),
    }, room=sid)
    # 写入 message_log.csv
    try:
        with open(MESSAGE_LOG_FILE, "a", newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                datetime.now().isoformat(),
                user,
                new_message["id"],
                text,
                new_message["likes"]
            ])
    except Exception as e:
        print("❌ Error writing to message_log:", e)

@socketio.on("like_message")
def handle_like_message(data):
    """取消点赞限制：允许用户多次点赞不同消息，不能取消点赞"""
    global message_enabled
    if not message_enabled:
        emit("action_denied", {"reason": "Message board is currently disabled by admin."})
        return
    sid = request.sid
    if sid not in active_users:
        emit("action_denied", {"reason": "Please log in first."})
        return
    user = active_users[sid]
    if like_quota[user] <= 0:
        emit("action_denied", {"reason": "You can like at most 1 message between your rounds."})
        return
    msg_id = data.get("index")
    if not isinstance(msg_id, int):
        return

    with open(MESSAGES_FILE, "r") as f:
        messages = json.load(f)

    target = next((m for m in messages if m["id"] == msg_id), None)
    if not target:
        return

    target["likes"] += 1
    like_quota[user] -= 1

    with open(MESSAGES_FILE, "w") as f:
        json.dump(messages, f)

    messages.sort(key=lambda m: m["likes"], reverse=True)
    socketio.emit("update_messages", messages)
    emit("quota_update", {
        "post_quota": int(post_quota.get(user, 0)),
        "like_quota": int(like_quota.get(user, 0)),
    }, room=sid)
    # 写入 like_log.csv
    try:
        with open(LIKE_LOG_FILE, "a", newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                datetime.now().isoformat(),
                user,
                msg_id,
                target["likes"] - 1,   # 点赞前
                target["likes"]        # 点赞后
            ])
    except Exception as e:
        print("❌ Error writing to like_log:", e)

@socketio.on("request_messages")
def handle_request_messages():
    with open(MESSAGES_FILE, "r") as f:
        messages = json.load(f)
    messages.sort(key=lambda x: x["likes"], reverse=True)
    emit("update_messages", messages)

# ========== 主启动 ==========
if __name__ == "__main__":
    threading.Thread(target=admin_file_watcher, daemon=True).start()
    socketio.run(app, host="0.0.0.0", port=8080)