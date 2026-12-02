import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STARTER = "exercise.py"
TIMEOUT = 60
SKIP = {"checker", "solutions", "docs", "images"}


def color(text, code):
    if not sys.stdout.isatty() or os.environ.get("NO_COLOR"):
        return text
    return f"\033[{code}m{text}\033[0m"


def stages():
    found = []
    for name in sorted(os.listdir(ROOT)):
        path = os.path.join(ROOT, name)
        if name in SKIP or name.startswith(".") or not os.path.isdir(path):
            continue
        if any(os.path.isfile(os.path.join(path, item, "cases.json")) for item in os.listdir(path)):
            found.append(name)
    return found


def exercises(stage):
    base = os.path.join(ROOT, stage)
    return sorted(item for item in os.listdir(base) if os.path.isfile(os.path.join(base, item, "cases.json")))


def everything():
    return [(stage, name) for stage in stages() for name in exercises(stage)]


def spec(stage, name):
    with open(os.path.join(ROOT, stage, name, "cases.json")) as handle:
        return json.load(handle)


def label(stage):
    text = stage.split("_", 1)[1].replace("_", " ")
    return text


def select(token):
    token = token.strip("/")
    items = everything()
    if "/" in token:
        token = token.split("/")[-1]
    for stage, name in items:
        if name == token or name.split("_")[0] == token.zfill(2) or name.split("_", 1)[1] == token:
            return [(stage, name)]
    in_stage = [(stage, name) for stage, name in items if stage == token or stage.split("_")[0] == token or token.lower() in label(stage).lower()]
    if in_stage:
        return in_stage
    partial = [(stage, name) for stage, name in items if token.lower() in name]
    if len(partial) == 1:
        return partial
    if partial:
        raise SystemExit(f"'{token}' matches more than one exercise: " + ", ".join(name for _, name in partial))
    raise SystemExit(f"no exercise or stage matches '{token}'. Run python3 check.py list to see them all.")


def source_for(stage, name, solutions):
    if solutions:
        path = os.path.join(solutions, stage, name, STARTER)
        return path if os.path.exists(path) else None
    return os.path.join(ROOT, stage, name, STARTER)


def run(stage, name, solutions=None):
    source = source_for(stage, name, solutions)
    if source is None:
        return {"status": "skipped"}
    command = [sys.executable, "-m", "checker.run_one", os.path.join(ROOT, stage, name), source]
    try:
        done = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=TIMEOUT)
    except subprocess.TimeoutExpired:
        return {"status": "error", "message": f"timed out after {TIMEOUT} seconds. A loop probably never ends."}
    marker = done.stdout.rfind("@@RESULT@@")
    if marker < 0:
        tail = (done.stderr or done.stdout).strip().splitlines()[-6:]
        if any("No module named 'torch'" in line or "No module named 'numpy'" in line for line in tail):
            return {"status": "error", "message": "this exercise needs a package that is not installed. Run: pip install -r requirements.txt"}
        return {"status": "error", "message": "the checker could not finish:\n" + "\n".join(tail)}
    result = json.loads(done.stdout[marker + len("@@RESULT@@"):])
    result["printed"] = done.stdout[:marker].strip()
    return result


def passed(result):
    return result["status"] == "ok" and all(case["passed"] for case in result["cases"])


def untouched(stage, name):
    with open(os.path.join(ROOT, stage, name, STARTER)) as handle:
        return "TODO" in handle.read()


def report(stage, name, result):
    meta = spec(stage, name)
    print(color(f"{stage}/{name}", "1") + f"  {meta['title']}")
    if result.get("printed"):
        print(result["printed"])
    if result["status"] == "error":
        print("  " + color("ERROR", "31") + "  " + result["message"].replace("\n", "\n         "))
        return
    for case in result["cases"]:
        tag = color("PASS", "32") if case["passed"] else color("FAIL", "31")
        print(f"  {tag}  {case['name']}" + (color(f"   [{case['info']}]", "2") if case["passed"] else ""))
        if not case["passed"]:
            print("        " + str(case["message"]).replace("\n", "\n        "))
    good = sum(case["passed"] for case in result["cases"])
    print(f"  {good} of {len(result['cases'])} cases passed")
    if passed(result):
        print(f"  Now submit it against the hidden tests: {meta['site']}")


def overview(items, solutions):
    total = solved = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda item: run(item[0], item[1], solutions), items))
    current = None
    for (stage, name), result in zip(items, results):
        if result["status"] == "skipped":
            continue
        if stage != current:
            if current is not None:
                print()
            print(color(f"Stage {int(stage.split('_')[0])}: {label(stage)}", "1"))
            current = stage
        total += 1
        if passed(result):
            solved += 1
            tag = color("PASS", "32")
        elif not solutions and untouched(stage, name):
            tag = color("TODO", "33")
        else:
            tag = color("FAIL", "31")
        print(f"  {tag}  {name:<38} {spec(stage, name)['title']}")
    print()
    print(f"{solved} of {total} exercises solved")
    return total > 0 and solved == total


def main():
    parser = argparse.ArgumentParser(prog="check.py", description="Check your build-an-LLM exercises on a laptop CPU. No GPU needed.")
    parser.add_argument("target", nargs="?", help="an exercise number such as 07, a name, a stage such as attention, or list")
    parser.add_argument("--solutions", action="store_true", help="check the files under solutions/ (or under the folder named by EXERCISE_SOLUTIONS) instead of your files")
    options = parser.parse_args()
    solutions = None
    if options.solutions:
        solutions = os.environ.get("EXERCISE_SOLUTIONS", os.path.join(ROOT, "solutions"))
    if options.target == "list":
        for stage, name in everything():
            print(f"{stage + '/' + name:<70} {spec(stage, name)['title']}")
        return
    if options.target is None:
        sys.exit(0 if overview(everything(), solutions) else 1)
    items = select(options.target)
    if len(items) > 1:
        sys.exit(0 if overview(items, solutions) else 1)
    stage, name = items[0]
    result = run(stage, name, solutions)
    if result["status"] == "skipped":
        raise SystemExit("this exercise has no reference solution in the repo")
    report(stage, name, result)
    sys.exit(0 if passed(result) else 1)
