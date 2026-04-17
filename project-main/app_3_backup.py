import os
import sqlite3
import random
from collections import defaultdict
from datetime import datetime, timedelta

from flask import Flask, jsonify, render_template, g, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATABASE = os.path.join(BASE_DIR, "biorhythm.db")

app = Flask(__name__, template_folder="templates")

# 依 spec：少於 10 筆視為 cold start
COLD_START_THRESHOLD = 10

# Demo 模式：每次啟動都重建 mock data，避免舊資料庫殘留造成混亂
RESET_DEMO_DATA_ON_START = True

DAYS_LABEL = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"]


# ─────────────────────────────────────────────────────────────
# DB Helpers
# ─────────────────────────────────────────────────────────────
def get_db():
    db = getattr(g, "_database", None)
    if db is None:
        db = g._database = sqlite3.connect(DATABASE)
        db.row_factory = sqlite3.Row
    return db


@app.teardown_appcontext
def close_connection(exception):
    db = getattr(g, "_database", None)
    if db is not None:
        db.close()


def query_db(query, args=(), one=False):
    cur = get_db().execute(query, args)
    rows = cur.fetchall()
    cur.close()
    return rows[0] if one and rows else (None if one else rows)


# ─────────────────────────────────────────────────────────────
# Schema
# ─────────────────────────────────────────────────────────────
def init_db(reset=False):
    with sqlite3.connect(DATABASE) as conn:
        cur = conn.cursor()

        if reset:
            cur.executescript("""
            DROP TABLE IF EXISTS BranchAverageAggregates;
            DROP TABLE IF EXISTS HourlyBioAggregates;
            DROP TABLE IF EXISTS SprintSessions;
            DROP TABLE IF EXISTS QuizAttempts;
            DROP TABLE IF EXISTS ModuleDifficultyBaseline;
            DROP TABLE IF EXISTS AgentProfiles;
            DROP TABLE IF EXISTS Teams;
            DROP TABLE IF EXISTS Branches;
            """)

        cur.executescript("""
        CREATE TABLE IF NOT EXISTS Branches (
            branch_id   INTEGER PRIMARY KEY,
            branch_name TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS Teams (
            team_id     INTEGER PRIMARY KEY,
            branch_id   INTEGER NOT NULL,
            team_name   TEXT NOT NULL,
            FOREIGN KEY(branch_id) REFERENCES Branches(branch_id)
        );

        CREATE TABLE IF NOT EXISTS AgentProfiles (
            agent_id                INTEGER PRIMARY KEY,
            team_id                 INTEGER NOT NULL,
            branch_id               INTEGER NOT NULL,
            agent_name              TEXT NOT NULL,
            profile_type            TEXT NOT NULL,
            calculated_peak_hour    INTEGER DEFAULT NULL,
            calculated_peak_day     INTEGER DEFAULT NULL,
            total_modules_completed INTEGER DEFAULT 0,
            FOREIGN KEY(team_id) REFERENCES Teams(team_id),
            FOREIGN KEY(branch_id) REFERENCES Branches(branch_id)
        );

        CREATE TABLE IF NOT EXISTS ModuleDifficultyBaseline (
            module_id               INTEGER PRIMARY KEY,
            module_name             TEXT NOT NULL,
            average_completion_time REAL NOT NULL,
            average_pass_rate       REAL NOT NULL
        );

        CREATE TABLE IF NOT EXISTS QuizAttempts (
            attempt_id       INTEGER PRIMARY KEY AUTOINCREMENT,
            session_key      TEXT NOT NULL,
            agent_id         INTEGER NOT NULL,
            module_id        INTEGER NOT NULL,
            score            REAL NOT NULL,
            attempted_at     TEXT NOT NULL,
            tab_switches     INTEGER DEFAULT 0,
            FOREIGN KEY(agent_id) REFERENCES AgentProfiles(agent_id),
            FOREIGN KEY(module_id) REFERENCES ModuleDifficultyBaseline(module_id)
        );

        CREATE TABLE IF NOT EXISTS SprintSessions (
            session_id             INTEGER PRIMARY KEY AUTOINCREMENT,
            session_key            TEXT NOT NULL,
            agent_id               INTEGER NOT NULL,
            module_id              INTEGER NOT NULL,
            completion_time_sec    INTEGER NOT NULL,
            started_at             TEXT NOT NULL,
            FOREIGN KEY(agent_id) REFERENCES AgentProfiles(agent_id),
            FOREIGN KEY(module_id) REFERENCES ModuleDifficultyBaseline(module_id)
        );

        CREATE TABLE IF NOT EXISTS HourlyBioAggregates (
            aggregate_id        INTEGER PRIMARY KEY AUTOINCREMENT,
            agent_id            INTEGER NOT NULL,
            day_of_week         INTEGER NOT NULL,
            hour_of_day         INTEGER NOT NULL,
            composite_bio_score REAL NOT NULL,
            data_points_count   INTEGER NOT NULL,
            UNIQUE(agent_id, day_of_week, hour_of_day),
            FOREIGN KEY(agent_id) REFERENCES AgentProfiles(agent_id)
        );

        CREATE TABLE IF NOT EXISTS BranchAverageAggregates (
            branch_id           INTEGER NOT NULL,
            day_of_week         INTEGER NOT NULL,
            hour_of_day         INTEGER NOT NULL,
            composite_bio_score REAL NOT NULL,
            data_points_count   INTEGER NOT NULL,
            PRIMARY KEY(branch_id, day_of_week, hour_of_day),
            FOREIGN KEY(branch_id) REFERENCES Branches(branch_id)
        );
        """)

        conn.commit()


# ─────────────────────────────────────────────────────────────
# Bio-Score Algorithm
# 題目要求考慮：測驗分數、完成時間、分頁切換次數
# ─────────────────────────────────────────────────────────────
ACCURACY_WEIGHT = 0.55
SPEED_WEIGHT = 0.30
FOCUS_WEIGHT = 0.15


def clamp(value, low, high):
    return max(low, min(high, value))


def compute_bio_score(score, completion_time_sec, module_avg_time, tab_switches):
    """
    回傳 0~100 的 composite bio score

    1) accuracy: 測驗分數 / 100
    2) speed: 模組平均時間 / 實際完成時間
       - 太快或太慢都需要限制在合理範圍，因此做 clamp
    3) focus: tab_switches 越多越扣分
    """
    normalized_accuracy = clamp(score / 100.0, 0.0, 1.0)

    # 速度比率 > 1 代表比平均更快；做上限避免極端值扭曲
    raw_speed_ratio = module_avg_time / max(completion_time_sec, 1)
    normalized_speed = clamp(raw_speed_ratio, 0.35, 1.25)
    # 重新映射到 0~1
    normalized_speed = (normalized_speed - 0.35) / (1.25 - 0.35)

    # 每次 tab switch 扣 0.14，最低不低於 0
    focus_factor = clamp(1.0 - (tab_switches * 0.14), 0.0, 1.0)

    bio_score = (
        ACCURACY_WEIGHT * normalized_accuracy +
        SPEED_WEIGHT * normalized_speed +
        FOCUS_WEIGHT * focus_factor
    ) * 100

    return round(bio_score, 2)


# ─────────────────────────────────────────────────────────────
# Mock Data
# 需求：
# 1. 至少 2 branches
# 2. 每 branch 至少 2 teams
# 3. 每 team 至少 3–5 agents
# 4. 有 morning / afternoon / stable / volatile / cold start 差異
# ─────────────────────────────────────────────────────────────
def seed_demo_data(reset=False):
    with sqlite3.connect(DATABASE) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()

        if reset:
            cur.executescript("""
            DELETE FROM BranchAverageAggregates;
            DELETE FROM HourlyBioAggregates;
            DELETE FROM SprintSessions;
            DELETE FROM QuizAttempts;
            DELETE FROM ModuleDifficultyBaseline;
            DELETE FROM AgentProfiles;
            DELETE FROM Teams;
            DELETE FROM Branches;
            """)

        cur.execute("SELECT COUNT(*) AS cnt FROM Branches")
        if cur.fetchone()["cnt"] > 0:
            return

        branches = [
            (1, "Taipei HQ"),
            (2, "Kaohsiung Branch"),
        ]
        cur.executemany("INSERT INTO Branches VALUES (?, ?)", branches)

        teams = [
            (1, 1, "Alpha Team"),
            (2, 1, "Beta Team"),
            (3, 2, "Harbor Team"),
            (4, 2, "Growth Team"),
        ]
        cur.executemany("INSERT INTO Teams VALUES (?, ?, ?)", teams)

        modules = [
            (1, "Term Life Basics", 240, 0.86),
            (2, "ULIP Regulations", 420, 0.62),
            (3, "FSC Compliance Update", 360, 0.71),
            (4, "Cross-Selling Framework", 300, 0.79),
            (5, "Investment-Linked Products", 480, 0.58),
        ]
        cur.executemany(
            "INSERT INTO ModuleDifficultyBaseline VALUES (?, ?, ?, ?)",
            modules
        )

        # profile_type:
        # morning_peak / afternoon_peak / stable / volatile / cold_start
        agents = [
            # Taipei HQ / Alpha Team
            (1, 1, 1, "Lin Wei-Chen", "morning_peak"),
            (2, 1, 1, "Chen Mei-Ling", "stable"),
            (3, 1, 1, "Kuo Jia-En", "cold_start"),

            # Taipei HQ / Beta Team
            (4, 2, 1, "Wang Da-Wei", "volatile"),
            (5, 2, 1, "Liu Hsin-Yi", "morning_peak"),
            (6, 2, 1, "Tsai Yu-Jie", "stable"),

            # Kaohsiung / Harbor Team
            (7, 3, 2, "Huang Jia-Hao", "afternoon_peak"),
            (8, 3, 2, "Wu Ting-Yu", "stable"),
            (9, 3, 2, "Yang Shu-Fen", "cold_start"),

            # Kaohsiung / Growth Team
            (10, 4, 2, "Chou I-Chen", "afternoon_peak"),
            (11, 4, 2, "Lo Pei-Han", "volatile"),
            (12, 4, 2, "Hsiao Yu-Ting", "stable"),
        ]

        cur.executemany("""
            INSERT INTO AgentProfiles
            (agent_id, team_id, branch_id, agent_name, profile_type)
            VALUES (?, ?, ?, ?, ?)
        """, agents)

        conn.commit()

        random.seed(42)
        now = datetime.now()

        branch_patterns = {
            1: {  # Taipei HQ：整體早上較強
                "peak_hours": {8, 9, 10},
                "peak_days": {2, 3, 4},   # Tue Wed Thu
                "score_bonus": 6,
                "speed_bonus": 0.10,
            },
            2: {  # Kaohsiung：整體下午較強
                "peak_hours": {14, 15, 16},
                "peak_days": {3, 4, 5},   # Wed Thu Fri
                "score_bonus": 6,
                "speed_bonus": 0.10,
            }
        }

        team_patterns = {
            1: {  # Alpha
                "peak_hours": {9, 10},
                "peak_days": {2, 4},
                "score_bonus": 8,
                "speed_bonus": 0.12,
            },
            2: {  # Beta
                "peak_hours": {10, 11, 13},
                "peak_days": {1, 2, 3, 4, 5},
                "score_bonus": 4,
                "speed_bonus": 0.05,
                "bad_hours": {8, 17},
                "bad_days": {1, 5},
            },
            3: {  # Harbor
                "peak_hours": {15, 16},
                "peak_days": {3, 5},
                "score_bonus": 8,
                "speed_bonus": 0.12,
            },
            4: {  # Growth
                "peak_hours": {14, 15},
                "peak_days": {4},
                "score_bonus": 7,
                "speed_bonus": 0.10,
                "bad_hours": {9},
                "bad_days": {1},
            }
        }

        profile_configs = {
            "morning_peak": {
                "peak_hours": {8, 9, 10},
                "peak_days": {2, 4},
                "base_score_shift": 6,
                "speed_bonus": 0.16,
                "focus_bonus": 0.20,
            },
            "afternoon_peak": {
                "peak_hours": {14, 15, 16},
                "peak_days": {3, 4},
                "base_score_shift": 6,
                "speed_bonus": 0.16,
                "focus_bonus": 0.20,
            },
            "stable": {
                "peak_hours": {9, 10, 11, 14},
                "peak_days": {1, 2, 3, 4, 5},
                "base_score_shift": 2,
                "speed_bonus": 0.05,
                "focus_bonus": 0.10,
            },
            "volatile": {
                "peak_hours": {9, 15},
                "peak_days": {2, 4},
                "base_score_shift": 0,
                "speed_bonus": 0.12,
                "focus_bonus": 0.08,
            },
            "cold_start": {
                "peak_hours": {9, 14},
                "peak_days": {2, 4},
                "base_score_shift": 0,
                "speed_bonus": 0.05,
                "focus_bonus": 0.05,
            }
        }

        agent_map = {}
        cur.execute("SELECT * FROM AgentProfiles ORDER BY agent_id")
        for row in cur.fetchall():
            agent_map[row["agent_id"]] = dict(row)

        module_map = {}
        cur.execute("SELECT * FROM ModuleDifficultyBaseline")
        for row in cur.fetchall():
            module_map[row["module_id"]] = dict(row)

        quiz_rows = []
        session_rows = []

        # 一般 agent 28 天，cold start 只給很少筆數
        for agent_id, agent in agent_map.items():
            profile_type = agent["profile_type"]
            profile_cfg = profile_configs[profile_type]
            branch_cfg = branch_patterns[agent["branch_id"]]
            team_cfg = team_patterns[agent["team_id"]]

            if profile_type == "cold_start":
                active_days = 4
            else:
                active_days = 28

            day_offsets = list(range(active_days if profile_type == "cold_start" else 35))

            for day_offset in day_offsets:
                base_date = now - timedelta(days=day_offset)
                weekday_mon0 = base_date.weekday()  # Mon=0
                if weekday_mon0 > 4:
                    continue

                # SQLite strftime('%w'): Sun=0, Mon=1 ... Sat=6
                sqlite_dow = ((weekday_mon0 + 1) % 7)

                # 每天幾個模組
                if profile_type == "cold_start":
                    session_count = random.randint(1, 2)
                else:
                    session_count = random.randint(2, 4)

                for idx in range(session_count):
                    module_id = random.randint(1, 5)
                    module = module_map[module_id]

                    # 先決定 hour：讓 agent 類型有明顯模式
                    if profile_type == "morning_peak":
                        candidate_hours = [8, 9, 10, 11, 14, 15]
                    elif profile_type == "afternoon_peak":
                        candidate_hours = [9, 10, 14, 15, 16, 17]
                    elif profile_type == "stable":
                        candidate_hours = [9, 10, 11, 13, 14, 15]
                    elif profile_type == "volatile":
                        candidate_hours = [8, 9, 10, 14, 15, 16, 17]
                    else:
                        candidate_hours = [9, 10, 14, 15]

                    hour = random.choice(candidate_hours)

                    # 強弱視窗判斷
                    in_profile_peak = hour in profile_cfg["peak_hours"] and sqlite_dow in profile_cfg["peak_days"]
                    in_branch_peak = hour in branch_cfg["peak_hours"] and sqlite_dow in branch_cfg["peak_days"]
                    in_team_peak = hour in team_cfg["peak_hours"] and sqlite_dow in team_cfg["peak_days"]

                    in_team_bad = (
                        "bad_hours" in team_cfg and "bad_days" in team_cfg and
                        hour in team_cfg["bad_hours"] and sqlite_dow in team_cfg["bad_days"]
                    )

                    # volatile 類型：某些時段特別好、某些時段特別差
                    volatile_good = profile_type == "volatile" and sqlite_dow in {2, 4} and hour in {9, 15}
                    volatile_bad = profile_type == "volatile" and sqlite_dow in {1, 5} and hour in {8, 17}

                    pass_rate = module["average_pass_rate"] * 100
                    avg_time = module["average_completion_time"]

                    score_mean = pass_rate + profile_cfg["base_score_shift"]
                    speed_multiplier = 1.0
                    tab_base = 2.2

                    if in_profile_peak:
                        score_mean += 11
                        speed_multiplier += profile_cfg["speed_bonus"]
                        tab_base -= profile_cfg["focus_bonus"]

                    if in_branch_peak:
                        score_mean += branch_cfg["score_bonus"]
                        speed_multiplier += branch_cfg["speed_bonus"]
                        tab_base -= 0.12

                    if in_team_peak:
                        score_mean += team_cfg["score_bonus"]
                        speed_multiplier += team_cfg["speed_bonus"]
                        tab_base -= 0.15

                    if in_team_bad:
                        score_mean -= 10
                        speed_multiplier -= 0.15
                        tab_base += 1.2

                    if volatile_good:
                        score_mean += 12
                        speed_multiplier += 0.12
                        tab_base -= 0.20

                    if volatile_bad:
                        score_mean -= 18
                        speed_multiplier -= 0.20
                        tab_base += 1.8

                    # 離峰時段自然弱一些
                    if hour in {7, 18, 19, 20}:
                        score_mean -= 8
                        speed_multiplier -= 0.12
                        tab_base += 0.8

                    score = clamp(round(random.gauss(score_mean, 7), 1), 35, 100)
                    completion_time = int(max(60, random.gauss(avg_time / max(speed_multiplier, 0.55), avg_time * 0.12)))
                    tab_switches = int(max(0, round(random.gauss(tab_base, 1.0))))

                    minute = random.randint(0, 55)
                    ts = base_date.replace(hour=hour, minute=minute, second=0, microsecond=0)
                    ts_str = ts.strftime("%Y-%m-%dT%H:%M:%S")

                    session_key = f"A{agent_id}-{ts.strftime('%Y%m%d%H%M')}-{idx}"

                    session_rows.append((
                        session_key, agent_id, module_id, completion_time, ts_str
                    ))
                    quiz_rows.append((
                        session_key, agent_id, module_id, score, ts_str, tab_switches
                    ))

        cur.executemany("""
            INSERT INTO SprintSessions
            (session_key, agent_id, module_id, completion_time_sec, started_at)
            VALUES (?, ?, ?, ?, ?)
        """, session_rows)

        cur.executemany("""
            INSERT INTO QuizAttempts
            (session_key, agent_id, module_id, score, attempted_at, tab_switches)
            VALUES (?, ?, ?, ?, ?, ?)
        """, quiz_rows)

        conn.commit()


# ─────────────────────────────────────────────────────────────
# Batch Aggregation
# 由 raw logs 產生 HourlyBioAggregates 與 BranchAverageAggregates
# ─────────────────────────────────────────────────────────────
def run_batch_job():
    with sqlite3.connect(DATABASE) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()

        cur.execute("DELETE FROM HourlyBioAggregates")
        cur.execute("DELETE FROM BranchAverageAggregates")

        cur.execute("""
            SELECT
                qa.agent_id,
                CAST(strftime('%w', qa.attempted_at) AS INTEGER) AS day_of_week,
                CAST(strftime('%H', qa.attempted_at) AS INTEGER) AS hour_of_day,
                qa.score,
                qa.tab_switches,
                ss.completion_time_sec,
                mdb.average_completion_time
            FROM QuizAttempts qa
            JOIN SprintSessions ss
              ON qa.session_key = ss.session_key
            JOIN ModuleDifficultyBaseline mdb
              ON qa.module_id = mdb.module_id
        """)
        rows = cur.fetchall()

        agent_hourly = defaultdict(list)

        for r in rows:
            bio = compute_bio_score(
                score=r["score"],
                completion_time_sec=r["completion_time_sec"],
                module_avg_time=r["average_completion_time"],
                tab_switches=r["tab_switches"]
            )
            key = (r["agent_id"], r["day_of_week"], r["hour_of_day"])
            agent_hourly[key].append(bio)

        for (agent_id, dow, hod), scores in agent_hourly.items():
            avg_score = round(sum(scores) / len(scores), 2)
            cur.execute("""
                INSERT INTO HourlyBioAggregates
                (agent_id, day_of_week, hour_of_day, composite_bio_score, data_points_count)
                VALUES (?, ?, ?, ?, ?)
            """, (agent_id, dow, hod, avg_score, len(scores)))

        # 更新每位 agent 的 total_modules_completed 與 peak window
        cur.execute("SELECT agent_id FROM AgentProfiles")
        agent_ids = [r["agent_id"] for r in cur.fetchall()]

        for agent_id in agent_ids:
            cur.execute("""
                SELECT COUNT(*) AS cnt
                FROM SprintSessions
                WHERE agent_id = ?
            """, (agent_id,))
            total_modules = cur.fetchone()["cnt"]

            cur.execute("""
                SELECT day_of_week, hour_of_day, composite_bio_score
                FROM HourlyBioAggregates
                WHERE agent_id = ?
                ORDER BY composite_bio_score DESC, data_points_count DESC
                LIMIT 1
            """, (agent_id,))
            peak = cur.fetchone()

            cur.execute("""
                UPDATE AgentProfiles
                SET total_modules_completed = ?,
                    calculated_peak_day = ?,
                    calculated_peak_hour = ?
                WHERE agent_id = ?
            """, (
                total_modules,
                peak["day_of_week"] if peak else None,
                peak["hour_of_day"] if peak else None,
                agent_id
            ))

        # Branch average aggregates（供 cold start 使用）
        cur.execute("SELECT branch_id FROM Branches")
        branch_ids = [r["branch_id"] for r in cur.fetchall()]

        for branch_id in branch_ids:
            cur.execute("""
                SELECT
                    h.day_of_week,
                    h.hour_of_day,
                    ROUND(AVG(h.composite_bio_score), 2) AS composite_bio_score,
                    SUM(h.data_points_count) AS data_points_count
                FROM HourlyBioAggregates h
                JOIN AgentProfiles a
                  ON h.agent_id = a.agent_id
                WHERE a.branch_id = ?
                GROUP BY h.day_of_week, h.hour_of_day
            """, (branch_id,))
            branch_rows = cur.fetchall()

            for r in branch_rows:
                cur.execute("""
                    INSERT INTO BranchAverageAggregates
                    (branch_id, day_of_week, hour_of_day, composite_bio_score, data_points_count)
                    VALUES (?, ?, ?, ?, ?)
                """, (
                    branch_id,
                    r["day_of_week"],
                    r["hour_of_day"],
                    r["composite_bio_score"],
                    r["data_points_count"]
                ))

        conn.commit()


# ─────────────────────────────────────────────────────────────
# Insight Helpers
# ─────────────────────────────────────────────────────────────
def best_window(rows):
    if not rows:
        return None
    return max(rows, key=lambda r: r["composite_bio_score"])


def worst_window(rows):
    if not rows:
        return None
    return min(rows, key=lambda r: r["composite_bio_score"])


def heatmap_dict(rows):
    return {
        f"{r['day_of_week']}-{r['hour_of_day']}": dict(r)
        for r in rows
    }


def generate_insight(scope, scope_id, rows, is_cold_start=False, agent=None):
    if not rows:
        return "Insufficient data to generate insights."

    top = best_window(rows)
    bottom = worst_window(rows)

    if scope == "agent" and agent:
        if is_cold_start:
            return (
                f"🆕 Cold Start Protocol Active: {agent['agent_name']} has fewer than "
                f"{COLD_START_THRESHOLD} completed modules, so the dashboard is using "
                f"branch-average performance. Current branch peak is "
                f"{DAYS_LABEL[top['day_of_week']]} {top['hour_of_day']:02d}:00–{top['hour_of_day'] + 1:02d}:00."
            )

        return (
            f"📊 {agent['agent_name']}'s peak cognitive window is "
            f"{DAYS_LABEL[top['day_of_week']]} {top['hour_of_day']:02d}:00–{top['hour_of_day'] + 1:02d}:00 "
            f"(Bio-Score {top['composite_bio_score']:.1f}). "
            f"Recommend scheduling harder ULIP / compliance modules during this slot. "
            f"Performance is weakest at {DAYS_LABEL[bottom['day_of_week']]} {bottom['hour_of_day']:02d}:00, "
            f"which is better suited for light review or recall quizzes."
        )

    if scope == "team":
        team = query_db("SELECT team_name FROM Teams WHERE team_id = ?", (scope_id,), one=True)
        team_name = team["team_name"] if team else f"Team {scope_id}"
        return (
            f"👥 {team_name} performs best at "
            f"{DAYS_LABEL[top['day_of_week']]} {top['hour_of_day']:02d}:00–{top['hour_of_day'] + 1:02d}:00. "
            f"This is the best slot for group training or difficult team-based modules."
        )

    branch = query_db("SELECT branch_name FROM Branches WHERE branch_id = ?", (scope_id,), one=True)
    branch_name = branch["branch_name"] if branch else f"Branch {scope_id}"
    return (
        f"🏢 {branch_name} shows the strongest learning performance at "
        f"{DAYS_LABEL[top['day_of_week']]} {top['hour_of_day']:02d}:00–{top['hour_of_day'] + 1:02d}:00. "
        f"Use this window for mandatory compliance training. "
        f"Avoid critical assessments at {DAYS_LABEL[bottom['day_of_week']]} {bottom['hour_of_day']:02d}:00."
    )


# ─────────────────────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/filters")
def get_filters():
    branches = query_db("""
        SELECT branch_id, branch_name
        FROM Branches
        ORDER BY branch_id
    """)
    teams = query_db("""
        SELECT team_id, branch_id, team_name
        FROM Teams
        ORDER BY branch_id, team_id
    """)
    agents = query_db("""
        SELECT agent_id, branch_id, team_id, agent_name, total_modules_completed, profile_type
        FROM AgentProfiles
        ORDER BY branch_id, team_id, agent_name
    """)

    return jsonify({
        "branches": [dict(r) for r in branches],
        "teams": [dict(r) for r in teams],
        "agents": [dict(r) for r in agents],
    })


@app.route("/api/heatmap")
def get_heatmap():
    scope = request.args.get("scope", "branch")
    scope_id = request.args.get("id", type=int)

    if scope == "agent" and scope_id:
        agent = query_db("""
            SELECT *
            FROM AgentProfiles
            WHERE agent_id = ?
        """, (scope_id,), one=True)

        if not agent:
            return jsonify({"error": "Agent not found"}), 404

        is_cold_start = agent["total_modules_completed"] < COLD_START_THRESHOLD

        if is_cold_start:
            rows = query_db("""
                SELECT day_of_week, hour_of_day, composite_bio_score, data_points_count
                FROM BranchAverageAggregates
                WHERE branch_id = ?
            """, (agent["branch_id"],))
            peak = best_window(rows)
        else:
            rows = query_db("""
                SELECT day_of_week, hour_of_day, composite_bio_score, data_points_count
                FROM HourlyBioAggregates
                WHERE agent_id = ?
            """, (scope_id,))
            peak = {
                "day_of_week": agent["calculated_peak_day"],
                "hour_of_day": agent["calculated_peak_hour"],
                "composite_bio_score": 0
            } if agent["calculated_peak_day"] is not None else None

        return jsonify({
            "heatmap": heatmap_dict(rows),
            "peak_day": peak["day_of_week"] if peak else None,
            "peak_hour": peak["hour_of_day"] if peak else None,
            "is_cold_start": is_cold_start,
            "insight": generate_insight("agent", scope_id, rows, is_cold_start, agent),
        })

    if scope == "team" and scope_id:
        rows = query_db("""
            SELECT
                h.day_of_week,
                h.hour_of_day,
                ROUND(AVG(h.composite_bio_score), 2) AS composite_bio_score,
                SUM(h.data_points_count) AS data_points_count
            FROM HourlyBioAggregates h
            JOIN AgentProfiles a
              ON h.agent_id = a.agent_id
            WHERE a.team_id = ?
            GROUP BY h.day_of_week, h.hour_of_day
        """, (scope_id,))
        peak = best_window(rows)

        return jsonify({
            "heatmap": heatmap_dict(rows),
            "peak_day": peak["day_of_week"] if peak else None,
            "peak_hour": peak["hour_of_day"] if peak else None,
            "is_cold_start": False,
            "insight": generate_insight("team", scope_id, rows),
        })

    # default = branch
    branch_id = scope_id or 1
    rows = query_db("""
        SELECT
            day_of_week,
            hour_of_day,
            composite_bio_score,
            data_points_count
        FROM BranchAverageAggregates
        WHERE branch_id = ?
    """, (branch_id,))
    peak = best_window(rows)

    return jsonify({
        "heatmap": heatmap_dict(rows),
        "peak_day": peak["day_of_week"] if peak else None,
        "peak_hour": peak["hour_of_day"] if peak else None,
        "is_cold_start": False,
        "insight": generate_insight("branch", branch_id, rows),
    })


@app.route("/api/run_batch", methods=["POST"])
def trigger_batch():
    run_batch_job()
    return jsonify({
        "status": "ok",
        "message": "Batch job completed successfully."
    })


@app.route("/api/agent_stats/<int:agent_id>")
def agent_stats(agent_id):
    agent = query_db("""
        SELECT *
        FROM AgentProfiles
        WHERE agent_id = ?
    """, (agent_id,), one=True)

    if not agent:
        return jsonify({"error": "Not found"}), 404

    top_rows = query_db("""
        SELECT day_of_week, hour_of_day, composite_bio_score, data_points_count
        FROM HourlyBioAggregates
        WHERE agent_id = ?
        ORDER BY composite_bio_score DESC, data_points_count DESC
        LIMIT 5
    """, (agent_id,))

    recent_rows = query_db("""
        SELECT
            qa.score,
            qa.tab_switches,
            qa.attempted_at,
            ss.completion_time_sec,
            mdb.module_name
        FROM QuizAttempts qa
        JOIN SprintSessions ss
          ON qa.session_key = ss.session_key
        JOIN ModuleDifficultyBaseline mdb
          ON qa.module_id = mdb.module_id
        WHERE qa.agent_id = ?
        ORDER BY qa.attempted_at DESC
        LIMIT 8
    """, (agent_id,))

    return jsonify({
        "agent": dict(agent),
        "top_windows": [dict(r) for r in top_rows],
        "recent_attempts": [dict(r) for r in recent_rows],
    })


if __name__ == "__main__":
    init_db(reset=RESET_DEMO_DATA_ON_START)
    seed_demo_data(reset=RESET_DEMO_DATA_ON_START)
    run_batch_job()
    app.run(debug=True, port=5050)
