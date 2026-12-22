import json
import random
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri"]
TIMES = ["9:00", "11:00", "14:00", "16:00"]
SLOTS = len(DAYS) * len(TIMES)
ROOMS = [("Room A", 120), ("Room B", 80), ("Room C", 45), ("Room D", 30)]
LIMIT = 20000  # most assignments a search may try before giving up

METHODS = {
    "plain": "Plain backtracking",
    "mrv": "+ MRV and degree",
    "fc": "+ forward checking",
    "lcv": "+ least constraining value",
    "minconf": "Min-conflicts (local search)",
}


def make_problem(fill, seed):
    """Random but always solvable: courses are built around a hidden timetable."""
    rng = random.Random(seed)
    count = round(SLOTS * len(ROOMS) * fill / 100)
    cells = rng.sample([(s, r) for s in range(SLOTS) for r in range(len(ROOMS))], count)
    teachers, groups = max(6, count // 6), max(5, count // 8)
    busy_t, busy_g, courses = set(), set(), []
    for slot, room in cells:
        free_t = [t for t in range(teachers) if (slot, t) not in busy_t]
        free_g = [g for g in range(groups) if (slot, g) not in busy_g]
        if not free_t or not free_g:
            continue
        t, g = rng.choice(free_t), rng.choice(free_g)
        busy_t.add((slot, t))
        busy_g.add((slot, g))
        size = rng.randint(int(ROOMS[room][1] * 0.6), ROOMS[room][1])
        courses.append({"name": f"C{len(courses) + 1:02d}", "teacher": t, "group": g, "size": size})
    away = {t: set() for t in range(teachers)}
    for t in away:
        free = [s for s in range(SLOTS) if (s, t) not in busy_t]
        away[t] = set(rng.sample(free, min(6, len(free))))
    return courses, away


def domains_of(courses, away):
    return [[(s, r) for s in range(SLOTS) for r in range(len(ROOMS))
             if ROOMS[r][1] >= c["size"] and s not in away[c["teacher"]]]
            for c in courses]


def clash(c1, v1, c2, v2):
    """True if these two courses cannot both have these values."""
    return v1[0] == v2[0] and (
        v1[1] == v2[1] or c1["teacher"] == c2["teacher"] or c1["group"] == c2["group"])


def backtracking(courses, domains, method):
    use_mrv = method in ("mrv", "fc", "lcv")
    use_fc = method in ("fc", "lcv")
    use_lcv = method == "lcv"
    n = len(courses)
    degree = [sum(a["teacher"] == b["teacher"] or a["group"] == b["group"]
                  for b in courses) for a in courses]
    assigned, stats = {}, {"tried": 0, "backtracks": 0}

    def consistent(i, v):
        return all(not clash(courses[i], v, courses[j], w) for j, w in assigned.items())

    def solve(doms):
        if len(assigned) == n:
            return True
        free = [i for i in range(n) if i not in assigned]
        if use_mrv:  # hardest course first: fewest legal values, then most neighbours
            legal = {i: len(doms[i]) if use_fc else sum(consistent(i, v) for v in doms[i])
                     for i in free}
            var = min(free, key=lambda i: (legal[i], -degree[i]))
        else:
            var = free[0]
        values = doms[var]
        if use_lcv:  # try the value that rules out the fewest options for others
            values = sorted(values, key=lambda v: sum(
                clash(courses[var], v, courses[j], w)
                for j in free if j != var for w in doms[j]))
        for v in values:
            if stats["tried"] >= LIMIT:
                return False
            if not use_fc and not consistent(var, v):
                continue
            stats["tried"] += 1
            assigned[var] = v
            new, alive = doms, True
            if use_fc:  # remove clashing values now, stop early if a course has none left
                new = list(doms)
                for j in free:
                    if j != var:
                        new[j] = [w for w in doms[j] if not clash(courses[var], v, courses[j], w)]
                        if not new[j]:
                            alive = False
                            break
            if alive and solve(new):
                return True
            del assigned[var]
            stats["backtracks"] += 1
        return False

    solved = solve(domains)
    return (dict(assigned) if solved else None), stats


def min_conflicts(courses, domains, seed):
    """Start with a random timetable, then keep moving a clashing course."""
    rng = random.Random(seed)
    current = [rng.choice(d) for d in domains]
    n = len(courses)

    def conflicts(i, v):
        return sum(clash(courses[i], v, courses[j], current[j]) for j in range(n) if j != i)

    for step in range(LIMIT):
        bad = [i for i in range(n) if conflicts(i, current[i])]
        if not bad:
            return dict(enumerate(current)), {"tried": step, "backtracks": 0}
        i = rng.choice(bad)
        if rng.random() < 0.02:  # small random move to escape dead ends
            current[i] = rng.choice(domains[i])
        else:
            scores = [conflicts(i, v) for v in domains[i]]
            best = min(scores)
            current[i] = rng.choice([v for v, s in zip(domains[i], scores) if s == best])
    return None, {"tried": LIMIT, "backtracks": 0}


def is_valid(courses, away, answer):
    """Independent check of every constraint."""
    if answer is None or len(answer) != len(courses):
        return False
    for i, (slot, room) in answer.items():
        if ROOMS[room][1] < courses[i]["size"] or slot in away[courses[i]["teacher"]]:
            return False
        if any(clash(courses[i], (slot, room), courses[j], answer[j]) for j in answer if j != i):
            return False
    return True


def run(courses, away, method, seed):
    domains = domains_of(courses, away)
    start = time.perf_counter()
    if method == "minconf":
        answer, stats = min_conflicts(courses, domains, seed)
    else:
        answer, stats = backtracking(courses, domains, method)
    stats["ms"] = round((time.perf_counter() - start) * 1000, 1)
    stats["solved"] = is_valid(courses, away, answer)
    return answer, stats


def experiment(fill, trials=10):
    """Average every method over the same set of problems."""
    rows = []
    problems = [make_problem(fill, s) for s in range(1, trials + 1)]
    for key, name in METHODS.items():
        results = [run(c, a, key, i)[1] for i, (c, a) in enumerate(problems)]
        rows.append({"name": name,
                     "solved": f"{sum(r['solved'] for r in results)}/{trials}",
                     **{k: round(sum(r[k] for r in results) / trials, 1)
                        for k in ("tried", "backtracks", "ms")}})
    return rows


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Smart Timetable</title>
<style>
body{font-family:system-ui,sans-serif;max-width:1000px;margin:auto;padding:20px;background:#f6f7f9;color:#1c2430}
.box{background:#fff;border:1px solid #dfe3e8;border-radius:10px;padding:14px;margin:12px 0;overflow-x:auto}
table{border-collapse:collapse;width:100%}td,th{border:1px solid #dfe3e8;padding:6px;vertical-align:top;text-align:left}
button{background:#2846a6;color:#fff;border:0;border-radius:6px;padding:8px 14px;cursor:pointer}
.c{border-radius:6px;padding:3px 6px;margin:2px 0;font-size:13px}
</style></head><body>
<h1>Smart Timetable</h1><p>University scheduling solved as a Constraint Satisfaction Problem.</p>
<div class="box">
 <label>How full is the week? <b id="fv">70</b>% <input id="fill" type="range" min="30" max="95" value="70"></label><br><br>
 <label>Method <select id="method"></select></label>
 <label> Problem number <input id="seed" type="number" value="1" min="1" style="width:70px"></label>
 <button id="solve">Build timetable</button> <button id="exp">Compare all methods</button>
</div>
<div class="box" id="info">Press a button to start.</div>
<div class="box" id="out"></div>
<script>
const $=id=>document.getElementById(id), METHODS=__METHODS__;
for(const [k,v] of Object.entries(METHODS)) $("method").add(new Option(v,k));
$("method").value="lcv";
$("fill").oninput=()=>$("fv").textContent=$("fill").value;
const get=async u=>(await fetch(u)).json();
$("solve").onclick=async()=>{
 $("info").textContent="Searching...";
 const d=await get(`/solve?fill=${$("fill").value}&seed=${$("seed").value}&method=${$("method").value}`);
 $("info").innerHTML=`<b>${d.stats.solved?"Valid timetable found":"No solution within the search limit"}</b>:
 ${d.count} courses, ${d.stats.tried} assignments tried, ${d.stats.backtracks} backtracks, ${d.stats.ms} ms`;
 let h="<table><tr><th>Time</th>"+d.days.map(x=>`<th>${x}</th>`).join("")+"</tr>";
 d.times.forEach((t,p)=>{h+=`<tr><th>${t}</th>`;d.days.forEach((_,day)=>{
  h+="<td>"+d.lessons.filter(l=>l.slot===day*d.times.length+p).map(l=>
  `<div class="c" style="background:hsl(${l.group*47},70%,88%)"><b>${l.name}</b> ${l.room}<br>T${l.teacher+1} · G${l.group+1} · ${l.size}</div>`).join("")+"</td>";});h+="</tr>";});
 $("out").innerHTML=d.stats.solved?h+"</table><p>T = teacher, G = student group (colour), last number = students</p>":"";
};
$("exp").onclick=async()=>{
 $("info").textContent="Running 10 problems with every method. This can take a while...";
 const rows=await get(`/experiment?fill=${$("fill").value}`);
 $("info").textContent="Averages over the same 10 problems (search limit 20,000 assignments).";
 $("out").innerHTML="<table><tr><th>Method</th><th>Solved</th><th>Assignments tried</th><th>Backtracks</th><th>Time (ms)</th></tr>"+
 rows.map(r=>`<tr><td>${r.name}</td><td>${r.solved}</td><td>${r.tried}</td><td>${r.backtracks}</td><td>${r.ms}</td></tr>`).join("")+"</table>";
};
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def send(self, body, kind="application/json", status=200):
        data = body.encode()
        self.send_response(status)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            fill = min(95, max(30, int(q.get("fill", 70))))
            if url.path == "/":
                self.send(PAGE.replace("__METHODS__", json.dumps(METHODS)), "text/html")
            elif url.path == "/experiment":
                self.send(json.dumps(experiment(fill)))
            elif url.path == "/solve":
                seed = int(q.get("seed", 1))
                method = q.get("method", "lcv")
                if method not in METHODS:
                    raise ValueError("unknown method")
                courses, away = make_problem(fill, seed)
                answer, stats = run(courses, away, method, seed)
                lessons = [dict(courses[i], slot=s, room=ROOMS[r][0])
                           for i, (s, r) in (answer or {}).items()]
                self.send(json.dumps({"count": len(courses), "stats": stats, "lessons": lessons,
                                      "days": DAYS, "times": TIMES}))
            else:
                self.send("not found", "text/plain", 404)
        except ValueError:
            self.send("bad request", "text/plain", 400)


if __name__ == "__main__":
    print("Open http://localhost:8000  (Ctrl+C to stop)")
    ThreadingHTTPServer(("127.0.0.1", 8000), Handler).serve_forever()
