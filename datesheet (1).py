"""
MT3001 Graph Theory - Assignment 1: Examination date sheet via graph colouring.
Run:  python datesheet.py  [path_to_Data.csv]
Outputs (CSV/XLSX/PNG/JSON) are written to ../files/
"""
import sys, json, math, random, collections
import numpy as np, pandas as pd, networkx as nx

CSV = sys.argv[1] if len(sys.argv) > 1 else "/mnt/user-data/uploads/Data.csv"
OUT = "/mnt/user-data/outputs/files/"
NSLOTS, CAP = 20, 550
random.seed(7); np.random.seed(7)

# ---------------------------------------------------------------- Part A
df = pd.read_csv(CSV)
df.columns = ["student", "course"]
df = df.drop_duplicates()
courses = sorted(df.course.unique())
cidx = {c: i for i, c in enumerate(courses)}
students = sorted(df.student.unique())
sidx = {s: i for i, s in enumerate(students)}
N, S = len(courses), len(students)
enroll = df.groupby("course").size().reindex(courses).values
members = [[] for _ in range(N)]                    # course -> student indices
for s, c in zip(df.student, df.course):
    members[cidx[c]].append(sidx[s])
members = [np.array(m) for m in members]
stud_courses = [[] for _ in range(S)]
for s, c in zip(df.student, df.course):
    stud_courses[sidx[s]].append(cidx[c])

G = nx.Graph(); G.add_nodes_from(range(N))
shared = collections.Counter()
for sc in stud_courses:
    for i in range(len(sc)):
        for j in range(i + 1, len(sc)):
            a, b = sorted((sc[i], sc[j])); shared[(a, b)] += 1
for (a, b), w in shared.items():
    G.add_edge(a, b, weight=w)
nbrs = [set(G[v]) for v in range(N)]

# ---------------------------------------------------------------- Part B
def dsatur_capacity(nslots, cap, rng=None, balanced=False):
    """DSATUR colouring: pick uncoloured vertex with most distinct neighbour
    colours (ties: higher degree, then larger enrolment); give it the lowest slot
    that has no neighbour AND has room (load+enrol<=cap).  Returns slot list or None."""
    slot = [-1] * N; load = [0] * nslots
    sat = [set() for _ in range(N)]
    todo = set(range(N))
    while todo:
        key = lambda v: (len(sat[v]), len(nbrs[v]), enroll[v], rng.random() if rng else 0)
        v = max(todo, key=key); todo.remove(v)
        ok = [t for t in range(nslots) if t not in sat[v] and load[t] + enroll[v] <= cap]
        if not ok: return None
        t = min(ok, key=lambda t: (load[t], t)) if (rng or balanced) else ok[0]
        slot[v] = t; load[t] += enroll[v]
        for u in nbrs[v]: sat[u].add(t)
    return slot

def validate(slot, nslots=NSLOTS, cap=CAP):
    res = {}
    res["every course assigned exactly once"] = (len(slot) == N and all(s is not None for s in slot))
    res["all slots within T1-T%d" % nslots] = all(0 <= s < nslots for s in slot)
    clash = [(a, b) for a, b in G.edges if slot[a] == slot[b]]
    res["course-pair clashes (edges with same slot)"] = len(clash)
    stud_clash = sum(len(sc) != len({slot[c] for c in sc}) for sc in stud_courses)
    res["students with two exams in same slot"] = stud_clash
    load = np.zeros(nslots, int)
    for c in range(N): load[slot[c]] += enroll[c]
    res["max slot occupancy"] = int(load.max())
    res["slots over capacity"] = int((load > cap).sum())
    res["ALL HARD CONSTRAINTS SATISFIED"] = (res["course-pair clashes (edges with same slot)"] == 0 and
        stud_clash == 0 and res["slots over capacity"] == 0 and res["all slots within T1-T%d" % nslots])
    return res, load

# ---------------------------------------------------------------- Part C
def stats(slot, nslots=NSLOTS):
    runs = []
    for sc in stud_courses:
        ts = sorted({slot[c] for c in sc}); best = cur = 1
        for a, b in zip(ts, ts[1:]):
            cur = cur + 1 if b == a + 1 else 1; best = max(best, cur)
        runs.append(best)
    cnt = collections.Counter(runs)
    cats = {"No consecutive examinations": cnt[1], "2": cnt[2], "3": cnt[3], "4": cnt[4], "5": cnt[5],
            "More than 5": sum(v for k, v in cnt.items() if k > 5)}
    aff = S - cnt[1]
    return cats, aff, 100 * aff / S, np.array(runs)

# ---------------------------------------------------------------- Part D  (simulated annealing)
def pair_cost(slot, nslots):
    M = np.zeros((S, nslots + 2), np.int8)
    for c in range(N): M[members[c], slot[c] + 1] = 1
    return int((M[:, :-1] * M[:, 1:]).sum())

def anneal(slot0, nslots=NSLOTS, cap=CAP, iters=400000, T0=3.0, T1=0.05, seed=1, w3=1.0):
    """Minimise  (#consecutive adjacent exam pairs) + w3*(#triples)  s.t. all hard constraints.
    Moves: relocate a course to another slot, or swap the slots of two courses."""
    rnd = random.Random(seed)
    slot = list(slot0)
    M = np.zeros((S, nslots + 4), np.int8)            # padded: slot t -> column t+2
    for c in range(N): M[members[c], slot[c] + 2] = 1
    load = [0] * nslots
    for c in range(N): load[slot[c]] += enroll[c]
    cnt = np.zeros((N, nslots), int)                  # cnt[c][t] = neighbours of c in slot t
    for c in range(N):
        for u in nbrs[c]: cnt[c, slot[u]] += 1
    def local(idx, t):                                # cost of placing students idx into slot t (column t+2)
        c = t + 2
        p = M[idx, c - 1].sum() + M[idx, c + 1].sum()
        tr = (M[idx, c - 1] * M[idx, c - 2]).sum() + (M[idx, c + 1] * M[idx, c + 2]).sum() \
             + (M[idx, c - 1] * M[idx, c + 1]).sum()
        return p + w3 * tr
    def total():
        P = int((M[:, :-1] * M[:, 1:]).sum()); T3 = int((M[:, :-2] * M[:, 1:-1] * M[:, 2:]).sum())
        return P + w3 * T3
    cur = total(); best = cur; bestslot = slot[:]
    for it in range(iters):
        T = T0 * (T1 / T0) ** (it / iters)
        if rnd.random() < 0.6:                        # relocate
            c = rnd.randrange(N); a = slot[c]; b = rnd.randrange(nslots)
            if a == b or cnt[c, b] or load[b] + enroll[c] > cap: continue
            idx = members[c]
            M[idx, a + 2] = 0; d = local(idx, b) - local(idx, a)
            if d <= 0 or rnd.random() < math.exp(-d / T):
                M[idx, b + 2] = 1; slot[c] = b; cur += d
                load[a] -= enroll[c]; load[b] += enroll[c]
                for u in nbrs[c]: cnt[u, a] -= 1; cnt[u, b] += 1
            else: M[idx, a + 2] = 1
        else:                                         # swap two courses
            c1, c2 = rnd.randrange(N), rnd.randrange(N); a, b = slot[c1], slot[c2]
            if a == b or c1 == c2 or c2 in nbrs[c1]: continue
            if cnt[c1, b] - (c2 in nbrs[c1]) or cnt[c2, a]: continue
            if load[a] - enroll[c1] + enroll[c2] > cap or load[b] - enroll[c2] + enroll[c1] > cap: continue
            i1, i2 = members[c1], members[c2]
            before = cur
            M[i1, a + 2] = 0; M[i2, b + 2] = 0; M[i1, b + 2] = 1; M[i2, a + 2] = 1
            new = total(); d = new - before
            if d <= 0 or rnd.random() < math.exp(-d / T):
                slot[c1], slot[c2] = b, a; cur = new
                load[a] += enroll[c2] - enroll[c1]; load[b] += enroll[c1] - enroll[c2]
                for u in nbrs[c1]: cnt[u, a] -= 1; cnt[u, b] += 1
                for u in nbrs[c2]: cnt[u, b] -= 1; cnt[u, a] += 1
            else:
                M[i1, b + 2] = 0; M[i2, a + 2] = 0; M[i1, a + 2] = 1; M[i2, b + 2] = 1
        if cur < best: best, bestslot = cur, slot[:]
    return bestslot

def contributions(slot, nslots=NSLOTS):
    """courses/slots contributing to consecutive exams: for every student who has two
    exams in adjacent slots, credit both courses (and both slots)."""
    cc = collections.Counter(); ss = collections.Counter()
    for sc in stud_courses:
        by = {slot[c]: c for c in sc}
        for t in by:
            if t + 1 in by:
                cc[by[t]] += 1; cc[by[t + 1]] += 1; ss[t] += 1; ss[t + 1] += 1
    return cc, ss

def report_slot_table(slot, nslots):
    rows = []
    for t in range(nslots):
        cs = [c for c in range(N) if slot[c] == t]
        rows.append({"Slot": f"T{t+1}", "Courses": len(cs), "Students": int(sum(enroll[c] for c in cs)),
                     "Capacity left": CAP - int(sum(enroll[c] for c in cs))})
    return pd.DataFrame(rows)

def save_sheet(slot, name, nslots):
    d = pd.DataFrame({"Course": courses, "Enrollment": enroll, "Slot": [f"T{s+1}" for s in slot],
                      "SlotNo": [s + 1 for s in slot]}).sort_values(["SlotNo", "Course"]).drop(columns="SlotNo")
    return d

# ============================================================ run everything
if __name__ == "__main__":
    R = {"N_courses": N, "N_students": S, "N_registrations": int(len(df)), "N_edges": G.number_of_edges(),
         "density": nx.density(G), "max_degree": max(d for _, d in G.degree()),
         "clique_lb": max(len(c) for c in nx.find_cliques(G)),
         "max_enroll": int(enroll.max()), "total_enroll": int(enroll.sum())}
    # baseline
    firstfit_ok = dsatur_capacity(NSLOTS, CAP) is not None        # plain first-fit DSATUR (fails)
    base = dsatur_capacity(NSLOTS, CAP, balanced=True)              # capacity-aware DSATUR (works)
    assert base is not None
    v0, load0 = validate(base); c0, a0, p0, _ = stats(base)
    R["base"] = dict(valid=v0, load=load0.tolist(), cats=c0, aff=a0, pct=p0, colours_used=len(set(base)),
                     pairs=pair_cost(base, NSLOTS))
    cc0, ss0 = contributions(base)
    # improved
    imp = anneal(base, iters=int(sys.argv[2]) if len(sys.argv) > 2 else 400000)
    v1, load1 = validate(imp); c1, a1, p1, _ = stats(imp)
    R["imp"] = dict(valid=v1, load=load1.tolist(), cats=c1, aff=a1, pct=p1, pairs=pair_cost(imp, NSLOTS))
    cc1, ss1 = contributions(imp)
    # ---------------- Part E experiments
    E = {"firstfit_20_ok": firstfit_ok,
         "firstfit_min_slots": next(k for k in range(14, 40) if dsatur_capacity(k, CAP) is not None),
         "balanced_min_slots": next(k for k in range(14, 40) if dsatur_capacity(k, CAP, balanced=True) is not None)}
    # (i) minimum number of slots / capacity achievable by DSATUR+capacity (algorithm evidence)
    minslots = next(k for k in range(R["clique_lb"], 40) if any(dsatur_capacity(k, CAP, random.Random(r)) for r in range(30)))
    E["min_slots_found_cap550"] = minslots
    mincap = None
    for cap in range(CAP, 400, -5):
        ok = any(dsatur_capacity(NSLOTS, cap, random.Random(r)) for r in range(40))
        if not ok: break
        mincap = cap
    E["min_cap_found_20slots"] = mincap
    E["lb_cap_20slots"] = math.ceil(R["total_enroll"] / NSLOTS)
    E["lb_slots_cap550"] = max(R["clique_lb"], math.ceil(R["total_enroll"] / CAP))
    # (ii) scenarios for quality
    scen = {}
    for name, ns, cap in [("20 slots / 550 (baseline problem)", 20, 550), ("24 slots / 550", 24, 550),
                          ("20 slots / 650", 20, 650), ("24 slots / 650", 24, 650)]:
        b = dsatur_capacity(ns, cap, balanced=True); 
        sol = anneal(b, nslots=ns, cap=cap, iters=300000, seed=3)
        cb, ab, pb, _ = stats(b, ns); ci, ai, pi, _ = stats(sol, ns)
        vv, ll = validate(sol, ns, cap)
        scen[name] = dict(base_aff=ab, base_pct=pb, imp_aff=ai, imp_pct=pi, imp_cats=ci,
                          valid=vv["ALL HARD CONSTRAINTS SATISFIED"], maxload=int(ll.max()))
        if name.startswith("24 slots / 550"): sol24 = sol
    E["scenarios"] = scen
    # (iii) tightened-capacity stress test: does the improved sheet remain feasible?
    R["E"] = E
    # ---------------- save
    json.dump(R, open(OUT + "results.json", "w"), indent=1, default=str)
    with pd.ExcelWriter(OUT + "DateSheet.xlsx") as xw:
        save_sheet(base, "orig", 20).to_excel(xw, sheet_name="Original_DateSheet", index=False)
        report_slot_table(base, 20).to_excel(xw, sheet_name="Original_Occupancy", index=False)
        save_sheet(imp, "imp", 20).to_excel(xw, sheet_name="Improved_DateSheet", index=False)
        report_slot_table(imp, 20).to_excel(xw, sheet_name="Improved_Occupancy", index=False)
        save_sheet(sol24, "24", 24).to_excel(xw, sheet_name="24Slot_DateSheet", index=False)
        pd.DataFrame({"Course": courses, "Enrollment": enroll, "Degree": [G.degree(i) for i in range(N)]}) \
            .to_excel(xw, sheet_name="Course_Enrollment", index=False)
        pd.DataFrame([(courses[a], courses[b], w) for a, b, w in G.edges(data="weight")],
                     columns=["Course_1", "Course_2", "Shared_students"]).to_excel(xw, sheet_name="Conflict_Edges", index=False)
    # tables for report
    top0 = [(courses[c], enroll[c], base[c] + 1, n) for c, n in cc0.most_common(10)]
    top1 = [(courses[c], enroll[c], imp[c] + 1, n) for c, n in cc1.most_common(10)]
    json.dump({"top0": top0, "top1": top1, "slots0": {int(k) + 1: v for k, v in sorted(ss0.items())},
               "slots1": {int(k) + 1: v for k, v in sorted(ss1.items())},
               "sheet0": {courses[c]: int(base[c]) + 1 for c in range(N)},
               "sheet1": {courses[c]: int(imp[c]) + 1 for c in range(N)}},
              open(OUT + "tables.json", "w"), indent=1, default=int)
    np.save(OUT + "base.npy", base); np.save(OUT + "imp.npy", imp)
    print(json.dumps(R, indent=1, default=str))
