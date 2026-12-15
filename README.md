# Vavetek 3D Navigation Agent

A portable Python command-line agent that plans routes for a point drone in a bounded 3D scene. It reads scene files containing start and goal coordinates, axis-aligned box obstacles, a maximum altitude, a distance limit, and a clearance requirement. It returns up to three validated routes, their lengths and clearances, and a recommendation.

The project can run in offline `stub` mode without an API account. With a configured model, it uses LLM tool calls to interpret natural-language constraint changes and choose route-planning strategies. Python code generates routes, validates complete segments, computes metrics, ranks results, and writes JSON.

## Requirements

- Python 3.10 or newer
- `pip` (included with most Python installations)
- Packages listed in `requirements.txt` (`jsonschema` is used to validate output files)
- For live LLM mode only: an OpenAI-compatible endpoint or a local Ollama service, plus a tool-calling model

The route planner itself uses only the Python standard library. No Node.js, database, browser, or GPU is required. The offline stub works on Windows, macOS, and Linux.

## Set up on another computer

Copy the complete `Vavetek_Assignment` folder to the new computer. Open a terminal in that folder and create a virtual environment.

### macOS or Linux

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp .env.example .env
```

### Windows PowerShell

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

If PowerShell blocks virtual-environment activation, run the commands with `.\.venv\Scripts\python.exe` instead of activating it. Python packages install into that environment.

The copied `.env` selects `LLM_PROVIDER=stub`, so no credentials or network access are needed to run the assignment examples. The program loads `.env` from the project folder automatically. Keep personal API keys in `.env`; it is excluded by `.gitignore` and should not be shared.

## Run the required cases

Run these commands from the project folder. The first three share a session so Case B changes the obstacle set and altitude while retaining the other constraints.

```sh
python run.py --scene datasets/case_a.json --request "Find three routes and recommend the shortest." --out results/result_A.json --session results/session.json
python run.py --scene datasets/case_a.json --request "Use case B obstacles and limit altitude to 4 m." --out results/result_B.json --session results/session.json
python run.py --scene datasets/case_a.json --request "Now find the route with the greatest clearance among the feasible routes." --out results/result_B_clearance.json --session results/session.json
python run.py --scene datasets/case_c.json --request "Find three routes and recommend the shortest." --out results/result_C.json
```

On Windows, use the same commands after environment activation. Without activation, replace `python` with `.\.venv\Scripts\python.exe`.

The command always exits successfully after writing a result file, including for `infeasible`, `not_found`, or `error` outcomes. Use `--session path/to/session.json` to preserve constraints, attempted strategies, routes, and validation history between requests. A Case name is resolved to `case_<name>.json` beside the selected scene file.

## Run a scene of your own

Create a JSON file matching this shape, then point `--scene` to it:

```json
{
  "id": "my-scene",
  "bounds": {"min": [0, 0, 0], "max": [20, 20, 12]},
  "start": [1, 2, 2],
  "goal": [18, 17, 2],
  "max_altitude": 10,
  "max_distance": 60,
  "clearance": 0.5,
  "obstacles": [
    {"id": "box-1", "min": [7, 5, 0], "max": [11, 12, 6]}
  ],
  "preference": "shortest"
}
```

```sh
python run.py --scene scenes/my_scene.json --request "Find three routes and recommend the shortest." --out results/my_result.json
```

Request text can change altitude, distance, clearance, preference, start or goal coordinates, and can add or remove a named obstacle with its minimum and maximum corners. Case files let you swap to a scene’s obstacle set. Unchanged session constraints are retained.

## Configure a live model (optional)

Edit `.env` and select one provider. The configured endpoint and model must support OpenAI-style chat completions with function/tool calls.

### OpenAI-compatible service

```dotenv
LLM_PROVIDER=openai_compatible
LLM_BASE_URL=https://your-service.example/v1
LLM_MODEL=your-tool-capable-model
LLM_API_KEY=your-key
```

### Ollama

Install and start Ollama separately, then use a model available on that machine:

```dotenv
LLM_PROVIDER=ollama
LLM_BASE_URL=http://localhost:11434/v1
LLM_MODEL=qwen2.5:7b
LLM_API_KEY=ollama
```

The Ollama service and model are external runtime requirements; `pip install` does not install them. For another computer, install Ollama there and download the selected model before running in this mode. Return to offline mode by setting `LLM_PROVIDER=stub`.

## Tests

From the project folder, run the complete offline test suite:

```sh
python -m unittest -v
```

The tests cover a successful plan, an invalid route followed by a different strategy, infeasibility, malformed input, simulated tool failure and its bounded retries, constraint/session updates, schema rules, and mocked OpenAI-compatible and Ollama tool calls. The provider tests use mocked responses and do not contact a live service.

## Project files

```text
Vavetek_Assignment/
├── datasets/       Public example scenes
├── examples/       Reference output example
├── logs/           JSON Lines tool, validation, retry, and decision events
├── results/        Required result files and session state
├── schema/         Output JSON Schema
├── run.py          CLI, request interpretation, planner, and validator
├── test_run.py     Offline test suite
├── requirements.txt
└── .env.example
```

## How the agent works

```mermaid
flowchart TD
  A[Scene JSON and request] --> B[Interpret request and restore session]
  B --> C[LLM selects a deterministic route strategy]
  C --> D[Generate route candidates]
  D --> E[Validate every complete segment]
  E --> F[Save route and validation history]
  F -->|invalid or fewer than three routes| G[Log reason and retry another strategy]
  G --> C
  F -->|complete or attempt limit| H[Rank routes and explain recommendation]
  H --> I[Validate result JSON and write output]
```

The route validator checks bounds, altitude, total Euclidean path length, and the minimum distance between each segment and every obstacle box. It samples route interiors every 0.02 m to enforce distinctness. Results report route lengths and minimum clearances to three decimal places. The supplied JSON Schema is checked with `jsonschema`; a standard-library fallback enforces required fields and status/route conditions if the package is unavailable.

## Assumptions and limitations

- The drone is a point. Scenes are static, bounded 3D spaces with axis-aligned rectangular obstacles.
- Segments are straight between waypoints; routes contain at most 30 points.
- The generator uses scene-driven lateral, overflight, and randomized strategies. It is a heuristic, not a complete geometric search. If it cannot find a route within 12 attempts and cannot prove infeasibility, it reports `not_found` rather than claiming a proof.
- The infeasibility proof covers invalid start/goal points, an impossible straight-line distance limit, and separating obstacles that span the usable cross-section. Other unproven failures are reported as `not_found`.
- Failed tool calls receive at most three retries. Invalid candidates are logged and the planner requests a different strategy.
