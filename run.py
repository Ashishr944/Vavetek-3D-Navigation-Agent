#!/usr/bin/env python3
"""Tool-using 3D navigation agent for the Vavetek assignment."""
import argparse
from functools import cmp_to_key
import json
import math
import os
import random
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MAX_ATTEMPTS = 12
EPS = 1e-6

def load_dotenv():
    envfile=ROOT/".env"
    if not envfile.exists(): return
    for line in envfile.read_text(encoding="utf-8").splitlines():
        line=line.strip()
        if not line or line.startswith("#") or "=" not in line: continue
        key,value=line.split("=",1)
        os.environ.setdefault(key.strip(),value.strip().strip("\"'"))

load_dotenv()


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def log_event(event, **data):
    logdir = ROOT / "logs"
    logdir.mkdir(exist_ok=True)
    with (logdir / "agent.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"event": event, **data}, separators=(",", ":")) + "\n")


def distance(a, b):
    return math.sqrt(sum((x-y)**2 for x, y in zip(a, b)))


def point_box_distance(p, box):
    return math.sqrt(sum(max(lo-x, 0.0, x-hi)**2 for x, lo, hi in zip(p, box["min"], box["max"])))


def segment_box_distance(a, b, box):
    # Convex squared distance along a segment; ternary search is stable and
    # deterministic, including degenerate segments and box-face tangency.
    def at(t):
        p = [x + t*(y-x) for x, y in zip(a, b)]
        return point_box_distance(p, box)
    lo, hi = 0.0, 1.0
    for _ in range(70):
        m1, m2 = (2*lo+hi)/3, (lo+2*hi)/3
        if at(m1) <= at(m2): hi = m2
        else: lo = m1
    return min(at(0), at(1), at((lo+hi)/2))


def validate_route(waypoints, scene, constraints):
    failed = []
    if not isinstance(waypoints, list) or not 2 <= len(waypoints) <= 30:
        return {"failed_checks": ["bounds"], "length": 0, "clearance": 0}
    if any(not isinstance(p, list) or len(p) != 3 or any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in p) for p in waypoints):
        return {"failed_checks": ["bounds"], "length": 0, "clearance": 0}
    if distance(waypoints[0], constraints["start"]) > EPS or distance(waypoints[-1], constraints["goal"]) > EPS:
        failed.append("bounds")
    bmin, bmax = scene["bounds"]["min"], scene["bounds"]["max"]
    points_inside = all(all(lo-EPS <= v <= hi+EPS for v, lo, hi in zip(p, bmin, bmax)) for p in waypoints)
    # A segment between in-bounds points remains in this convex box.
    if not points_inside: failed.append("bounds")
    if any(max(a[2], b[2]) > constraints["max_altitude"]+EPS for a,b in zip(waypoints, waypoints[1:])):
        failed.append("altitude")
    length = sum(distance(a,b) for a,b in zip(waypoints,waypoints[1:]))
    if length > constraints["max_distance"]+EPS: failed.append("distance")
    obstacles = [o for o in scene["obstacles"] if o["id"] in constraints["obstacle_ids"]]
    # The schema requires finite JSON numbers. With no obstacles, use the
    # operating-space diagonal as the finite upper bound on useful clearance.
    bounds=scene["bounds"]
    empty_scene_clearance=distance(bounds["min"],bounds["max"])
    clearance = min((segment_box_distance(a,b,o) for a,b in zip(waypoints,waypoints[1:]) for o in obstacles), default=empty_scene_clearance)
    if clearance < constraints["clearance"]-EPS: failed.append("obstacle_clearance")
    return {"failed_checks": sorted(set(failed)), "length": length, "clearance": clearance}


def route_is_distinct(candidate, others):
    # Samples every 0.02 m per spec; enforce separation in both directions.
    def samples(path):
        out = []
        for a,b in zip(path,path[1:]):
            n=max(1, math.ceil(distance(a,b)/0.02))
            out.extend([[a[k]+(b[k]-a[k])*i/n for k in range(3)] for i in range(n)])
        out.append(path[-1]); return out[1:-1]
    a=samples(candidate)
    def has_separated_sample(source, target):
        for p in source:
            separated=True
            for q in target:
                if sum((x-y)**2 for x,y in zip(p,q)) < 1.5**2:
                    separated=False; break
            if separated: return True
        return False
    for other in others:
        b=samples(other)
        if not a or not b or not has_separated_sample(a,b) or not has_separated_sample(b,a):
            return False
    return True


STRATEGIES = ("positive_y", "negative_y", "overflight", "randomized")


def _candidate_paths(scene, constraints, strategy="positive_y", seed=0):
    """Deterministic route tool: lateral corridors and altitude corridors."""
    start, goal = constraints["start"], constraints["goal"]
    obstacles = [o for o in scene["obstacles"] if o["id"] in constraints["obstacle_ids"]]
    xmin, ymin, zmin = scene["bounds"]["min"]
    xmax, ymax, zmax = scene["bounds"]["max"]
    c = constraints["clearance"]
    xpad = c + 0.01
    # Corridor candidates are generated from obstacle extents, never case IDs.
    ys = set()
    for o in obstacles:
        ys.update([o["min"][1]-c, o["max"][1]+c])
    ys.update([ymin+c, ymax-c])
    paths=[]
    mid_y=(start[1]+goal[1])/2
    for y in sorted(ys, key=lambda v: abs(v-(start[1]+goal[1])/2)):
        if strategy == "positive_y" and y < mid_y: continue
        if strategy == "negative_y" and y > mid_y: continue
        if strategy in ("overflight", "randomized"): continue
        if not ymin <= y <= ymax: continue
        # route crosses the obstacle band at the selected side; use x staging
        # points so corners do not cut the expanded obstacle.
        relevant=[o for o in obstacles if o["min"][1]-c-EPS <= y <= o["max"][1]+c+EPS and o["max"][0] >= min(start[0],goal[0]) and o["min"][0] <= max(start[0],goal[0])]
        if not relevant: continue
        left=min(o["min"][0] for o in relevant)-xpad
        right=max(o["max"][0] for o in relevant)+xpad
        if left <= xmin or right >= xmax: continue
        for z in sorted(set([start[2], min(constraints["max_altitude"],start[2]+1.7), min(constraints["max_altitude"],start[2]+3.2)])):
            if z < zmin or z > constraints["max_altitude"]: continue
            paths.append([start,[left,start[1],start[2]],[left,y,z],[right,y,z],[right,goal[1],goal[2]],goal])
    # Overflight candidates where altitude permits.
    top=max((o["max"][2] for o in obstacles), default=0)+xpad
    if strategy in ("overflight", "randomized") and top <= constraints["max_altitude"] and top <= zmax:
        left=min((o["min"][0] for o in obstacles), default=start[0])-xpad
        right=max((o["max"][0] for o in obstacles), default=goal[0])+xpad
        if xmin < left < right < xmax:
            paths.append([start,[left,start[1],top],[right,goal[1],top],goal])
    # A deterministic pseudo-random family is an additional planning strategy.
    rng=random.Random(json.dumps([scene["id"],constraints,strategy,seed],sort_keys=True))
    for _ in range(24 if strategy == "randomized" else 0):
        y=rng.uniform(ymin,ymax); z=rng.uniform(zmin,min(zmax,constraints["max_altitude"]))
        paths.append([start,[max(xmin+0.05,min(xmax-0.05,start[0]+2)),y,z],[max(xmin+0.05,min(xmax-0.05,goal[0]-2)),y,z],goal])
    if strategy == "overflight" and not paths:
        # If altitude cannot clear obstacle tops, still try a different 3D
        # side corridor above the obstacle when there is usable headroom.
        for y in sorted(ys,reverse=True):
            if y < mid_y or not ymin <= y <= ymax: continue
            relevant=[o for o in obstacles if o["min"][1]-c-EPS <= y <= o["max"][1]+c+EPS]
            if not relevant: continue
            left=min(o["min"][0] for o in relevant)-xpad
            right=max(o["max"][0] for o in relevant)+xpad
            z=min(constraints["max_altitude"],zmax)
            if xmin < left < right < xmax and z >= zmin:
                paths.append([start,[left,start[1],start[2]],[left,y,z],[right,y,z],[right,goal[1],goal[2]],goal])
                break
    return paths


def tool_call(name, args, scene, constraints):
    if name == "generate_routes": return _candidate_paths(scene,constraints,args.get("strategy","positive_y"),args.get("seed",0))
    if name == "validate_route": return validate_route(args["waypoints"],scene,constraints)
    raise ValueError("Unknown tool: "+name)


def llm_generate(scene, constraints, request, remaining, failures, attempt, previous_attempts=None, accepted_routes=None):
    provider=os.getenv("LLM_PROVIDER","stub").lower()
    # The offline stub selects the same documented tool contract and supports
    # exercising invalid tool output without credentials.
    if provider == "stub":
        if os.getenv("SIMULATE_TOOL_FAILURE"):
            raise RuntimeError("simulated tool failure")
        if os.getenv("SIMULATE_INVALID_ROUTE") and attempt == 1:
            return {"tool":"validate_route","arguments":{"waypoints":[constraints["start"],constraints["goal"]]}}
        strategy_order=("randomized","positive_y","negative_y","overflight") if constraints["preference"]=="clearance" else STRATEGIES
        return {"tool":"generate_routes","arguments":{"strategy":strategy_order[(attempt-1)%len(strategy_order)],"seed":attempt}}
    model=os.getenv("LLM_MODEL", "")
    key=os.getenv("LLM_API_KEY", "")
    base=os.getenv("LLM_BASE_URL", "")
    if provider == "ollama": base=base or "http://localhost:11434/v1"; key=key or "ollama"
    if provider not in ("openai","openai_compatible","ollama") or not model or not base:
        raise RuntimeError("Configure LLM_PROVIDER, LLM_MODEL, LLM_BASE_URL and LLM_API_KEY (or choose ollama/stub).")
    body={"model":model,"messages":[{"role":"system","content":"You are an autonomous navigation planner. Interpret the natural-language request and use the supplied constraints, previous strategies, accepted routes, and validation results to choose a deterministic planning tool. Choose a different strategy after failure and avoid routes already accepted. Route generation and every metric/check are computed by tools, never by you. Return a tool call only."},{"role":"user","content":json.dumps({"request":request,"scene_id":scene["id"],"bounds":scene["bounds"],"obstacles":scene["obstacles"],"constraints":constraints,"remaining_attempts":remaining,"prior_failures":failures,"previous_attempts":previous_attempts or [],"accepted_routes":accepted_routes or [],"strategies":STRATEGIES})}],"tools":[{"type":"function","function":{"name":"generate_routes","description":"Generate deterministic route candidates with a selected strategy.","parameters":{"type":"object","properties":{"strategy":{"type":"string","enum":list(STRATEGIES)},"seed":{"type":"integer"}},"required":["strategy"]}}},{"type":"function","function":{"name":"validate_route","description":"Validate a candidate route deterministically.","parameters":{"type":"object","properties":{"waypoints":{"type":"array"}},"required":["waypoints"]}}}],"tool_choice":"required"}
    req=urllib.request.Request(base.rstrip("/")+"/chat/completions",data=json.dumps(body).encode(),headers={"Content-Type":"application/json","Authorization":"Bearer "+key},method="POST")
    with urllib.request.urlopen(req,timeout=30) as response: data=json.load(response)
    call=data["choices"][0]["message"].get("tool_calls",[{}])[0].get("function",{})
    if not call: raise RuntimeError("LLM returned no tool selection")
    return {"tool":call["name"],"arguments":json.loads(call.get("arguments") or "{}")}


def interpret_request(request, scene, state, dataset_dir=None):
    c=state or {"start":scene["start"],"goal":scene["goal"],"max_altitude":scene["max_altitude"],"max_distance":scene["max_distance"],"clearance":scene["clearance"],"obstacle_ids":[o["id"] for o in scene["obstacles"]],"obstacles":scene["obstacles"],"preference":scene.get("preference","shortest"),"scene_id":scene["id"]}
    low=request.lower().replace("_", " ")
    if any(s in low for s in ("greatest clearance","maximum clearance","most clearance","highest clearance","greater clearance","safest","more clearance","clearance route")): c["preference"]="clearance"
    if any(s in low for s in ("shortest","shorter route","minimum distance")): c["preference"]="shortest"
    num=r"(-?\d+(?:\.\d+)?)\s*(?:m(?:et(?:er|re)s?)?)?"
    m=re.search(r"(?:altitude|height)(?:\s+(?:cap|limit|to|of|under|below))?\s*(?:of\s*)?"+num,low)
    if m: c["max_altitude"]=float(m.group(1))
    m=re.search(r"(?:max(?:imum)?\s+distance|distance\s+(?:limit|of|to)|travel\s+no\s+more\s+than)\s*(?:of\s*)?"+num,low)
    if m: c["max_distance"]=float(m.group(1))
    m=re.search(r"(?:minimum\s+)?clearance\s*(?:of|at least|to|minimum)?\s*"+num,low)
    if m and not any(s in low for s in ("greatest clearance","maximum clearance","most clearance")): c["clearance"]=float(m.group(1))
    m=re.search(r"case\s*([a-z0-9_-]+)\b",low)
    if m:
        case=m.group(1).upper(); casefile=Path(dataset_dir or ROOT/"datasets")/f"case_{case.lower()}.json"
        if casefile.exists():
            other=load_json(casefile); c["obstacle_ids"]=[o["id"] for o in other["obstacles"]]; c["obstacles"]=other["obstacles"]; c["scene_id"]=other["id"]
            if "altitude" not in low and "height" not in low: c["max_altitude"]=other["max_altitude"]
        else:
            raise ValueError(f"Case {case} was not found beside the selected scene file.")
    coords=r"\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)"
    for point_name in ("start","goal"):
        p=re.search(rf"{point_name}\s+(?:point\s+)?(?:at|to|=)?\s*{coords}",low)
        if p: c[point_name]=[float(p.group(i)) for i in range(1,4)]
    added=re.search(rf"(?:add|new|introduce)\s+obstacle\s+([a-z0-9_-]+).*?{coords}.*?{coords}",low)
    if added:
        oid=added.group(1).upper(); values=[float(added.group(i)) for i in range(2,8)]
        new_obstacle={"id":oid,"min":values[:3],"max":values[3:]}
        c["obstacles"]=[o for o in c["obstacles"] if o["id"]!=oid]+[new_obstacle]
        c["obstacle_ids"]=[o["id"] for o in c["obstacles"]]
    removed=re.search(r"(?:remove|ignore|drop)\s+obstacle\s+([a-z0-9_-]+)",low)
    if removed:
        oid=removed.group(1).upper(); c["obstacles"]=[o for o in c["obstacles"] if o["id"]!=oid]; c["obstacle_ids"]=[o["id"] for o in c["obstacles"]]
    return c


def llm_interpret_request(request, scene, constraints, dataset_dir=None):
    """Let a configured model extract request changes into a structured tool call."""
    provider=os.getenv("LLM_PROVIDER","stub").lower()
    if provider == "stub": return constraints
    model=os.getenv("LLM_MODEL",""); key=os.getenv("LLM_API_KEY",""); base=os.getenv("LLM_BASE_URL","")
    if provider == "ollama": base=base or "http://localhost:11434/v1"; key=key or "ollama"
    if provider not in ("openai","openai_compatible","ollama") or not model or not base:
        raise RuntimeError("Configure LLM_PROVIDER, LLM_MODEL, LLM_BASE_URL and LLM_API_KEY (or choose ollama/stub).")
    cases=sorted(p.stem.removeprefix("case_").upper() for p in Path(dataset_dir or ROOT/"datasets").glob("case_*.json"))
    obstacle_item={"type":"object","required":["id","min","max"],"properties":{"id":{"type":"string"},"min":{"type":"array","items":{"type":"number"},"minItems":3,"maxItems":3},"max":{"type":"array","items":{"type":"number"},"minItems":3,"maxItems":3}}}
    tool={"type":"function","function":{"name":"update_constraints","description":"Extract only the constraint changes requested in natural language. Omit fields the user did not change.","parameters":{"type":"object","properties":{"case_id":{"type":"string","enum":cases},"max_altitude":{"type":"number"},"max_distance":{"type":"number"},"clearance":{"type":"number"},"preference":{"type":"string","enum":["shortest","clearance"]},"start":{"type":"array","items":{"type":"number"},"minItems":3,"maxItems":3},"goal":{"type":"array","items":{"type":"number"},"minItems":3,"maxItems":3},"obstacles":{"type":"array","items":obstacle_item}},"additionalProperties":False}}}
    body={"model":model,"messages":[{"role":"system","content":"Interpret the user's navigation request. Extract only explicit changes, preserving all omitted state. Do not invent constraints."},{"role":"user","content":json.dumps({"request":request,"current_constraints":constraints,"available_cases":cases})}],"tools":[tool],"tool_choice":{"type":"function","function":{"name":"update_constraints"}}}
    updates=None
    for attempt in range(1,5):
        try:
            req=urllib.request.Request(base.rstrip("/")+"/chat/completions",data=json.dumps(body).encode(),headers={"Content-Type":"application/json","Authorization":"Bearer "+key},method="POST")
            with urllib.request.urlopen(req,timeout=30) as response: data=json.load(response)
            fn=data["choices"][0]["message"].get("tool_calls",[{}])[0].get("function",{})
            if fn.get("name")!="update_constraints": raise RuntimeError("LLM returned no constraint update")
            updates=json.loads(fn.get("arguments") or "{}")
            log_event("tool_call",scene=scene["id"],attempt=attempt,tool="interpret_request",arguments=updates)
            break
        except Exception as e:
            log_event("tool_failure",scene=scene["id"],attempt=attempt,tool="interpret_request",message=str(e))
            if attempt<=3: log_event("retry",scene=scene["id"],attempt=attempt,next_attempt=attempt+1,tool="interpret_request",reason=str(e))
            if attempt==4: raise RuntimeError(f"LLM constraint interpretation failed after three retries: {e}") from e
    case_id=updates.pop("case_id",None)
    if case_id:
        other=load_json(Path(dataset_dir or ROOT/"datasets")/f"case_{case_id.lower()}.json")
        constraints.update(scene_id=other["id"],obstacles=other["obstacles"],obstacle_ids=[o["id"] for o in other["obstacles"]])
        if "max_altitude" not in updates: constraints["max_altitude"]=other["max_altitude"]
    if "obstacles" in updates:
        constraints["obstacles"]=updates.pop("obstacles")
        constraints["obstacle_ids"]=[o["id"] for o in constraints["obstacles"]]
    constraints.update(updates)
    return constraints


def result_error(scene_id, request, code, message, attempts=0):
    return {"schema_version":"1.0","scene_id":scene_id,"request":request,"status":"error","preference":None,"constraints_applied":None,"routes":[],"recommended_route_id":None,"attempts":min(attempts,MAX_ATTEMPTS),"max_attempts":MAX_ATTEMPTS,"error":{"code":code,"message":message},"explanation":message}


def wall_infeasibility(scene, constraints):
    """Return a sound separator proof for an inflated wall across usable Y/Z."""
    bmin,bmax=scene["bounds"]["min"],scene["bounds"]["max"]
    c=constraints["clearance"]
    sx,gx=constraints["start"][0],constraints["goal"][0]
    for o in scene["obstacles"]:
        if o["id"] not in constraints["obstacle_ids"]: continue
        sep_x=(min(sx,gx) < o["min"][0]-c-EPS and max(sx,gx) > o["max"][0]+c+EPS)
        spans_y=o["min"][1]-c <= bmin[1]+EPS and o["max"][1]+c >= bmax[1]-EPS
        spans_z=o["min"][2]-c <= bmin[2]+EPS and o["max"][2]+c >= min(bmax[2],constraints["max_altitude"])+0-EPS
        if sep_x and spans_y and spans_z:
            return {"kind":"proven","code":"WALL_SEPARATES_START_GOAL","reason":f"Obstacle {o['id']} expanded by the required {c:g} m clearance spans the complete usable Y/Z cross-section between start and goal."},o["id"]
    return None


def validate_result_schema(result):
    """Validate emitted result objects against the assignment schema's rules.

    Use jsonschema when installed; the stdlib fallback enforces the schema's
    required fields, conditional status rules, and route field constraints.
    """
    schema=load_json(ROOT/"schema"/"result.schema.json")
    try:
        import jsonschema
        jsonschema.validate(result,schema)
        return
    except ImportError:
        pass
    required=set(schema["required"])
    if not isinstance(result,dict) or not required.issubset(result): raise ValueError("Result is missing schema-required fields")
    if result["schema_version"]!="1.0" or result["max_attempts"]!=12 or not 0<=result["attempts"]<=12: raise ValueError("Invalid schema version or attempt count")
    if result["status"] not in ("ok","partial","infeasible","not_found","error"): raise ValueError("Invalid result status")
    if not isinstance(result["scene_id"],str) or not result["scene_id"] or not isinstance(result["request"],str) or not isinstance(result["explanation"],str) or not result["explanation"]: raise ValueError("Invalid result text fields")
    routes=result["routes"]
    if not isinstance(routes,list) or len(routes)>3: raise ValueError("Invalid route collection")
    if result["status"]=="ok" and len(routes)!=3: raise ValueError("ok requires three routes")
    if result["status"]=="partial" and not 1<=len(routes)<=2: raise ValueError("partial requires one or two routes")
    if result["status"] in ("infeasible","not_found","error") and routes: raise ValueError("Failure statuses cannot contain routes")
    if result["status"]=="error":
        if result.get("preference") is not None or result.get("constraints_applied") is not None or result.get("recommended_route_id") is not None or not {"code","message"}.issubset(result.get("error",{})) or result["error"]["code"] not in ("MALFORMED_INPUT","TOOL_FAILURE","LLM_FAILURE","OTHER") or not isinstance(result["error"]["message"],str) or not result["error"]["message"]: raise ValueError("Invalid error result")
    else:
        c=result["constraints_applied"]
        if not isinstance(c,dict) or not {"start","goal","max_altitude","max_distance","clearance","obstacle_ids"}.issubset(c): raise ValueError("Invalid applied constraints")
        if not isinstance(c["obstacle_ids"],list) or any(not isinstance(v,(int,float)) or not math.isfinite(v) for v in (c["max_altitude"],c["max_distance"],c["clearance"])) or c["max_distance"]<=0 or c["clearance"]<0: raise ValueError("Invalid numeric or obstacle constraints")
        for key in ("start","goal"):
            if not isinstance(c[key],list) or len(c[key])!=3 or any(not isinstance(v,(int,float)) or not math.isfinite(v) for v in c[key]): raise ValueError(f"Invalid {key} point")
        if result["preference"] not in ("shortest","clearance"): raise ValueError("Invalid preference")
        if result["status"]=="ok" and not isinstance(result["recommended_route_id"],str): raise ValueError("ok result requires a recommendation")
        if result["status"] in ("infeasible","not_found") and result["recommended_route_id"] is not None: raise ValueError("Failure result cannot recommend a route")
        for i,r in enumerate(routes,1):
            if r.get("rank")!=i or not isinstance(r.get("waypoints"),list) or not 2<=len(r["waypoints"])<=30: raise ValueError("Invalid route rank or waypoints")
            if any(not isinstance(p,list) or len(p)!=3 or any(not isinstance(v,(int,float)) or not math.isfinite(v) for v in p) for p in r["waypoints"]): raise ValueError("Invalid route point")
            if not all(isinstance(v,(int,float)) and math.isfinite(v) for v in (r.get("length_m"),r.get("min_clearance_m"))): raise ValueError("Route metrics must be finite numbers")
            if r["length_m"]<0 or r["min_clearance_m"]<0 or not isinstance(r.get("id"),str) or not r["id"]: raise ValueError("Invalid route identity or metrics")
            if r.get("validation",{}).get("status")!="valid" or not all(r["validation"].get("checks",{}).get(k) is True for k in ("obstacle_clearance","bounds","altitude","distance")): raise ValueError("Unvalidated route in output")
        if routes and result["recommended_route_id"]!=routes[0]["id"]: raise ValueError("Recommended route must rank first")
    if result["status"] in ("partial","infeasible","not_found") and not {"kind","code","reason"}.issubset(result.get("shortfall",{})): raise ValueError("Missing shortfall details")
    if result["status"] in ("partial","infeasible","not_found") and (not isinstance(result["shortfall"]["reason"],str) or len(result["shortfall"]["reason"])<10): raise ValueError("Shortfall reason is too short")
    if result["status"] in ("partial","infeasible","not_found") and result["shortfall"]["code"] not in ("WALL_SEPARATES_START_GOAL","START_OR_GOAL_INVALID","DISTANCE_LIMIT","FEWER_DISTINCT_ROUTES_EXIST","SEARCH_BUDGET_EXHAUSTED","OTHER"): raise ValueError("Invalid shortfall code")
    for item in result.get("rejected_routes",[]):
        if not isinstance(item.get("waypoints"),list) or not 2<=len(item["waypoints"])<=30 or any(not isinstance(p,list) or len(p)!=3 or any(not isinstance(v,(int,float)) or not math.isfinite(v) for v in p) for p in item["waypoints"]) or not item.get("failed_checks") or any(x not in ("obstacle_clearance","bounds","altitude","distance") for x in item["failed_checks"]): raise ValueError("Invalid rejected route record")
    if result["status"]=="infeasible" and result["shortfall"]["kind"]!="proven": raise ValueError("Infeasible requires a proof")
    if result["status"]=="not_found" and result["shortfall"]["kind"]!="budget_exhausted": raise ValueError("not_found requires an exhausted search")
    if result["status"]=="partial" and result["shortfall"]["kind"] not in ("proven","budget_exhausted"): raise ValueError("Invalid partial shortfall")


def validate_scene_input(scene):
    required=("id","bounds","start","goal","max_altitude","max_distance","clearance","obstacles")
    if not isinstance(scene,dict) or not all(k in scene for k in required): raise ValueError("Scene is missing required fields")
    if not isinstance(scene["id"],str) or not scene["id"]: raise ValueError("Scene id must be non-empty text")
    def point(value,label):
        if not isinstance(value,list) or len(value)!=3 or any(not isinstance(v,(int,float)) or not math.isfinite(v) for v in value): raise ValueError(f"{label} must contain three finite numbers")
    try: point(scene["bounds"]["min"],"bounds.min"); point(scene["bounds"]["max"],"bounds.max")
    except (TypeError,KeyError): raise ValueError("Scene bounds must contain min and max points")
    if any(a>=b for a,b in zip(scene["bounds"]["min"],scene["bounds"]["max"])): raise ValueError("Each scene bound must have min less than max")
    point(scene["start"],"start"); point(scene["goal"],"goal")
    for k in ("max_altitude","max_distance","clearance"):
        if not isinstance(scene[k],(int,float)) or not math.isfinite(scene[k]): raise ValueError(f"{k} must be finite")
    if scene["max_distance"]<=0 or scene["clearance"]<0: raise ValueError("max_distance must be positive and clearance nonnegative")
    if not isinstance(scene["obstacles"],list): raise ValueError("obstacles must be an array")
    seen=set()
    for o in scene["obstacles"]:
        if not isinstance(o,dict) or not isinstance(o.get("id"),str) or not o["id"]: raise ValueError("Every obstacle requires a non-empty id")
        if o["id"] in seen: raise ValueError("Obstacle IDs must be unique")
        seen.add(o["id"]); point(o.get("min"),f"obstacle {o['id']} min"); point(o.get("max"),f"obstacle {o['id']} max")
        if any(a>b for a,b in zip(o["min"],o["max"])): raise ValueError(f"Obstacle {o['id']} min exceeds max")


def run(scene, request, session_path=None, dataset_dir=None):
    session={}
    if session_path and Path(session_path).exists():
        try: session=load_json(session_path)
        except Exception: session={}
    state=session.get("constraints",{})
    history=session.get("attempt_history",[])
    route_history=session.get("route_history",[])
    constraints=interpret_request(request,scene,state,dataset_dir)
    try: constraints=llm_interpret_request(request,scene,constraints,dataset_dir)
    except Exception as e:
        error=result_error(scene.get("id","unknown"),request,"LLM_FAILURE",str(e))
        log_event("decision_summary",scene=scene.get("id"),status="error",message=str(e))
        return error
    try:
        validate_scene_input({**scene,"obstacles":constraints.get("obstacles",scene["obstacles"])})
        for name in ("start","goal"): 
            if not isinstance(constraints.get(name),list) or len(constraints[name])!=3 or any(not isinstance(v,(int,float)) or not math.isfinite(v) for v in constraints[name]): raise ValueError(f"{name} must contain three finite numbers")
        for name in ("max_altitude","max_distance","clearance"):
            if not isinstance(constraints.get(name),(int,float)) or not math.isfinite(constraints[name]): raise ValueError(f"{name} must be finite")
        if constraints["max_distance"]<=0 or constraints["clearance"]<0: raise ValueError("Distance must be positive and clearance nonnegative")
        if not set(constraints.get("obstacle_ids",[])).issubset({o["id"] for o in constraints.get("obstacles",scene["obstacles"])}): raise ValueError("Constraint references an unknown obstacle")
    except Exception as e:
        return result_error(scene.get("id","unknown"),request,"MALFORMED_INPUT",str(e))
    scene=dict(scene)
    scene["id"]=constraints.get("scene_id",scene["id"])
    scene["obstacles"]=constraints.get("obstacles",scene["obstacles"])
    def save_session():
        if session_path:
            Path(session_path).parent.mkdir(parents=True,exist_ok=True)
            Path(session_path).write_text(json.dumps({"scene_id":scene["id"],"constraints":constraints,"attempt_history":history,"route_history":route_history},indent=2),encoding="utf-8")
    save_session()
    base={"schema_version":"1.0","scene_id":scene["id"],"request":request,"preference":constraints["preference"],"constraints_applied":{k:constraints[k] for k in ("start","goal","max_altitude","max_distance","clearance","obstacle_ids")},"routes":[],"recommended_route_id":None,"attempts":0,"max_attempts":MAX_ATTEMPTS}
    # Reject malformed constraints before the planner or geometric tools run.
    try:
        if constraints["max_altitude"]<scene["bounds"]["min"][2]: raise ValueError("Altitude cap cannot be below the scene minimum altitude.")
        if not isinstance(scene["obstacles"],list): raise ValueError("Scene obstacles must be a list")
    except Exception as e:
        return result_error(scene["id"],request,"MALFORMED_INPUT",str(e))
    # Invalid start/goal is a proof of infeasibility.
    for label,p in (("start",constraints["start"]),("goal",constraints["goal"])):
        if not isinstance(p,list) or len(p)!=3 or any(not isinstance(v,(int,float)) or not math.isfinite(v) for v in p) or any(v<lo-EPS or v>hi+EPS for v,lo,hi in zip(p,scene["bounds"]["min"],scene["bounds"]["max"])) or p[2]>constraints["max_altitude"]+EPS:
            base.update(status="infeasible",shortfall={"kind":"proven","code":"START_OR_GOAL_INVALID","reason":f"The {label} point violates the operating bounds or altitude cap."},explanation=f"No route is possible because the {label} point is invalid.")
            log_event("decision_summary",scene=scene["id"],status="infeasible",reason=base["shortfall"]["reason"])
            return base
        for obstacle in scene["obstacles"]:
            if obstacle["id"] in constraints["obstacle_ids"] and point_box_distance(p,obstacle)<constraints["clearance"]-EPS:
                reason=f"The {label} point is less than the required clearance from obstacle {obstacle['id']}."
                base.update(status="infeasible",shortfall={"kind":"proven","code":"START_OR_GOAL_INVALID","reason":reason},explanation=reason)
                log_event("decision_summary",scene=scene["id"],status="infeasible",reason=reason)
                return base
    if distance(constraints["start"],constraints["goal"])>constraints["max_distance"]+EPS:
        reason="The Euclidean distance between start and goal exceeds the maximum travel distance."
        base.update(status="infeasible",shortfall={"kind":"proven","code":"DISTANCE_LIMIT","reason":reason},explanation=reason)
        log_event("decision_summary",scene=scene["id"],status="infeasible",reason=reason)
        return base
    proof=wall_infeasibility(scene,constraints)
    if proof:
        base.update(status="infeasible",shortfall=proof[0],explanation=f"No valid route exists: obstacle {proof[1]} separates start and goal across the usable space.")
        log_event("decision_summary",scene=scene["id"],status="infeasible",reason=proof[0]["reason"])
        save_session()
        return base
    candidates=[]; rejected=[]; failures=[]; failed_tool_calls=0
    # Agent tool selection and deterministic tool execution; candidate batches
    # count as one planner call, each candidate receives independent validation.
    for attempt in range(1,MAX_ATTEMPTS+1):
        base["attempts"]=attempt
        try:
            prior=[h for h in history if h.get("request")==request][-MAX_ATTEMPTS:]
            choice=llm_generate(scene,constraints,request,MAX_ATTEMPTS-attempt+1,failures,attempt,prior,[x["waypoints"] for x in candidates])
            log_event("tool_call",scene=scene["id"],attempt=attempt,tool=choice["tool"],arguments=choice["arguments"])
            if choice["tool"]=="generate_routes": proposed=tool_call(choice["tool"],choice["arguments"],scene,constraints)
            elif choice["tool"]=="validate_route": proposed=[choice["arguments"]["waypoints"]]
            else: raise ValueError("Unknown tool selection")
            for candidate_index,path in enumerate(proposed,1):
                log_event("tool_call",scene=scene["id"],attempt=attempt,tool="validate_route",arguments={"candidate_index":candidate_index,"waypoints":path})
                verdict=tool_call("validate_route",{"waypoints":path},scene,constraints)
                log_event("validation",scene=scene["id"],attempt=attempt,valid=not verdict["failed_checks"],failed_checks=verdict["failed_checks"])
                record={"request":request,"attempt":attempt,"strategy":choice.get("arguments",{}).get("strategy"),"waypoints":path,"validation":verdict}
                route_history.append(record)
                if verdict["failed_checks"]:
                    rejected.append({"id":f"X{len(rejected)+1}","waypoints":path,"failed_checks":verdict["failed_checks"]}); failures.append(verdict["failed_checks"])
                    log_event("retry",scene=scene["id"],attempt=attempt,next_attempt=attempt+1,reason=verdict["failed_checks"],strategy=choice.get("arguments",{}).get("strategy"))
                    continue
                if not route_is_distinct(path,[x["waypoints"] for x in candidates]):
                    record["distinct"]=False
                    failures.append(["not_distinct"])
                    log_event("retry",scene=scene["id"],attempt=attempt,next_attempt=attempt+1,reason="candidate is not distinct from accepted routes",strategy=choice.get("arguments",{}).get("strategy"))
                    continue
                record["distinct"]=True
                candidates.append({"waypoints":path,"length_m":round(verdict["length"],3),"min_clearance_m":round(verdict["clearance"],3)})
            history.append({"request":request,"attempt":attempt,"tool":choice["tool"],"arguments":choice["arguments"],"candidate_count":len(proposed),"accepted_count":len(candidates),"failures":failures[-10:]})
            save_session()
            if len(candidates)>=3: break
            if attempt<MAX_ATTEMPTS:
                log_event("retry",scene=scene["id"],attempt=attempt,next_attempt=attempt+1,reason="need more distinct valid routes",strategy=choice.get("arguments",{}).get("strategy"))
        except Exception as e:
            log_event("tool_failure",scene=scene["id"],attempt=attempt,message=str(e)); failures.append(str(e)); failed_tool_calls+=1
            if failed_tool_calls<=3: log_event("retry",scene=scene["id"],attempt=attempt,next_attempt=attempt+1,reason=str(e),retry_count=failed_tool_calls)
            history.append({"request":request,"attempt":attempt,"tool":"tool_failure","message":str(e)})
            save_session()
            if failed_tool_calls>3: break
    if candidates:
        pref=constraints["preference"]
        def compare(a,b):
            primary_a,primary_b=(a["length_m"],b["length_m"]) if pref=="shortest" else (-a["min_clearance_m"],-b["min_clearance_m"])
            if abs(primary_a-primary_b)>0.001: return -1 if primary_a<primary_b else 1
            secondary_a,secondary_b=(-a["min_clearance_m"],-b["min_clearance_m"]) if pref=="shortest" else (a["length_m"],b["length_m"])
            if abs(secondary_a-secondary_b)>0.001: return -1 if secondary_a<secondary_b else 1
            if len(a["waypoints"])!=len(b["waypoints"]): return -1 if len(a["waypoints"])<len(b["waypoints"]) else 1
            wa,wb=tuple(tuple(p) for p in a["waypoints"]),tuple(tuple(p) for p in b["waypoints"])
            return (wa>wb)-(wa<wb)
        candidates.sort(key=cmp_to_key(compare))
        routes=[]
        for i,r in enumerate(candidates[:3],1):
            routes.append({"id":f"R{i}","rank":i,**r,"validation":{"status":"valid","checks":{"obstacle_clearance":True,"bounds":True,"altitude":True,"distance":True}}})
        base.update(status="ok" if len(routes)==3 else "partial",routes=routes,recommended_route_id=routes[0]["id"],explanation=f"{routes[0]['id']} is the {pref} of {len(routes)} distinct validated route(s): {routes[0]['length_m']:.3f} m with {routes[0]['min_clearance_m']:.3f} m minimum clearance.")
        if rejected: base["rejected_routes"]=rejected
        if len(routes)<3:
            reason=("The planning tool failed after three retries before three distinct routes were found." if failed_tool_calls else "The planner reached its 12-attempt limit before finding three distinct valid routes.")
            base["shortfall"]={"kind":"budget_exhausted","code":"SEARCH_BUDGET_EXHAUSTED","reason":reason}
        log_event("decision_summary",scene=scene["id"],status=base["status"],attempts=base["attempts"],routes=len(routes),recommended=base["recommended_route_id"],reason=base["explanation"])
        save_session()
        return base
    if failed_tool_calls>=3 and not candidates:
        out=result_error(scene["id"],request,"TOOL_FAILURE",f"Tool call failed after three retries: {failures[-1]}",base["attempts"])
        log_event("decision_summary",scene=scene["id"],status="error",attempts=base["attempts"],reason=out["error"]["message"])
        save_session(); return out
    base.update(status="not_found",shortfall={"kind":"budget_exhausted","code":"SEARCH_BUDGET_EXHAUSTED","reason":"No valid route was found within 12 planning attempts; infeasibility was not proven."},explanation="No validated route was found within the planning attempt budget.")
    if rejected: base["rejected_routes"]=rejected
    log_event("decision_summary",scene=scene["id"],status="not_found",attempts=base["attempts"],routes=0,reason=base["explanation"])
    save_session()
    return base


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--scene",required=True); parser.add_argument("--request",required=True); parser.add_argument("--out",required=True); parser.add_argument("--session")
    args=parser.parse_args()
    try:
        scene=load_json(args.scene)
        validate_scene_input(scene)
        result=run(scene,args.request,args.session,Path(args.scene).resolve().parent)
    except (OSError,json.JSONDecodeError,ValueError,TypeError) as e:
        result=result_error(Path(args.scene).stem,str(args.request),"MALFORMED_INPUT",str(e))
    try:
        validate_result_schema(result)
    except Exception as e:
        result=result_error(result.get("scene_id",Path(args.scene).stem),str(args.request),"TOOL_FAILURE",f"Generated result failed schema validation: {e}",result.get("attempts",0))
        validate_result_schema(result)
    out=Path(args.out); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(f"{result['status']}: wrote {out}")
    return 0

if __name__=="__main__": sys.exit(main())
