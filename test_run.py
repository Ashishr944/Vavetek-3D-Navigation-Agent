"""Offline assignment checks: python3 -m unittest -v"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
import io
from pathlib import Path

ROOT=Path(__file__).resolve().parent

class AgentChecks(unittest.TestCase):
    def setUp(self):
        os.environ["LLM_PROVIDER"]="stub"
        os.environ.pop("SIMULATE_TOOL_FAILURE",None)
        os.environ.pop("SIMULATE_INVALID_ROUTE",None)

    def scene(self,name):
        return json.loads((ROOT/"datasets"/f"case_{name}.json").read_text())

    def test_successful_run(self):
        from run import run, validate_result_schema
        result=run(self.scene("a"),"Find three routes and recommend the shortest.")
        self.assertEqual(result["status"],"ok")
        self.assertEqual(len(result["routes"]),3)
        self.assertEqual(result["recommended_route_id"],"R1")
        validate_result_schema(result)

    def test_invalid_route_is_rejected(self):
        from run import run, validate_result_schema
        os.environ["SIMULATE_INVALID_ROUTE"]="1"
        with tempfile.TemporaryDirectory() as tmp:
            session=Path(tmp)/"session.json"
            result=run(self.scene("a"),"Find three routes.",session)
            saved=json.loads(session.read_text())
        self.assertGreater(len(result.get("rejected_routes",[])),0)
        self.assertEqual(result["status"],"ok")
        self.assertGreaterEqual(result["attempts"],2)
        self.assertEqual(saved["attempt_history"][0]["tool"],"validate_route")
        self.assertNotEqual(saved["attempt_history"][0].get("arguments",{}).get("strategy"),saved["attempt_history"][1]["arguments"].get("strategy"))
        self.assertTrue(saved["route_history"])
        validate_result_schema(result)

    def test_infeasible_wall(self):
        from run import run, validate_result_schema
        result=run(self.scene("c"),"Find three routes.")
        self.assertEqual(result["status"],"infeasible")
        self.assertEqual(result["shortfall"]["code"],"WALL_SEPARATES_START_GOAL")
        self.assertEqual(result["attempts"],0)
        validate_result_schema(result)

    def test_malformed_input_writes_error_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/"bad.json"
            proc=subprocess.run([sys.executable,str(ROOT/"run.py"),"--scene",str(Path(tmp)/"absent.json"),"--request","Go","--out",str(out)],capture_output=True,text=True)
            self.assertEqual(proc.returncode,0)
            result=json.loads(out.read_text())
            self.assertEqual(result["error"]["code"],"MALFORMED_INPUT")
            from run import validate_result_schema
            validate_result_schema(result)

    def test_simulated_tool_failure_retries_then_errors(self):
        import run as agent
        os.environ["SIMULATE_TOOL_FAILURE"]="1"
        from unittest.mock import patch
        with patch.object(agent,"log_event") as logger:
            result=agent.run(self.scene("a"),"Find a route.")
        self.assertEqual(result["status"],"error")
        self.assertEqual(result["error"]["code"],"TOOL_FAILURE")
        self.assertEqual(result["attempts"],4)
        retries=sum(1 for call in logger.call_args_list if call.args and call.args[0]=="retry")
        self.assertEqual(retries,3)

    def test_session_keeps_constraints_and_validation_history(self):
        from run import run
        with tempfile.TemporaryDirectory() as tmp:
            session=Path(tmp)/"session.json"
            run(self.scene("a"),"Find three routes and recommend the shortest.",session)
            run(self.scene("a"),"Use case B obstacles and limit altitude to 4 m.",session)
            saved=json.loads(session.read_text())
        self.assertEqual(saved["constraints"]["obstacle_ids"],["O1","O2"])
        self.assertEqual(saved["constraints"]["max_altitude"],4)
        self.assertEqual(saved["constraints"]["max_distance"],30)
        self.assertEqual(saved["constraints"]["clearance"],0.5)
        self.assertTrue(saved["attempt_history"])
        self.assertTrue(saved["route_history"])

    def test_natural_language_adds_and_removes_an_obstacle(self):
        from run import interpret_request
        scene=self.scene("a")
        initial=interpret_request("Find a route.",scene,{})
        changed=interpret_request("Add obstacle O2 from (4, 0, 0) to (6, 2, 9).",scene,initial)
        self.assertEqual(changed["obstacle_ids"],["O1","O2"])
        self.assertEqual(changed["obstacles"][-1]["min"],[4.0,0.0,0.0])
        removed=interpret_request("Remove obstacle O1.",scene,changed)
        self.assertEqual(removed["obstacle_ids"],["O2"])

    def test_case_resolution_is_scene_directory_driven(self):
        from run import run
        with tempfile.TemporaryDirectory() as tmp:
            case=self.scene("a"); case["id"]="Z"
            (Path(tmp)/"case_z.json").write_text(json.dumps(case))
            result=run(self.scene("a"),"Use case Z obstacles and limit altitude to 9 m.",dataset_dir=tmp)
        self.assertEqual(result["scene_id"],"Z")
        self.assertEqual(result["constraints_applied"]["obstacle_ids"],["O1"])

    def test_openai_compatible_and_ollama_tool_calls(self):
        import run as agent
        from unittest.mock import patch
        def fake_urlopen(req,timeout=30):
            body=json.loads(req.data)
            is_interpreter=body.get("tools",[{}])[0].get("function",{}).get("name")=="update_constraints"
            fn="update_constraints" if is_interpreter else "generate_routes"
            args={} if is_interpreter else {"strategy":"positive_y","seed":1}
            payload={"choices":[{"message":{"tool_calls":[{"function":{"name":fn,"arguments":json.dumps(args)}}]}}]}
            return io.BytesIO(json.dumps(payload).encode())
        with patch("urllib.request.urlopen",side_effect=fake_urlopen):
            for provider in ("openai_compatible","ollama"):
                with patch.dict(os.environ,{"LLM_PROVIDER":provider,"LLM_MODEL":"offline-test-model","LLM_BASE_URL":"http://localhost:9999/v1","LLM_API_KEY":"offline"},clear=False):
                    result=agent.run(self.scene("a"),"Find three routes and recommend the shortest.")
                    self.assertEqual(result["status"],"ok")
                    self.assertEqual(len(result["routes"]),3)

if __name__=="__main__": unittest.main()
