import base64
import hashlib
import json
import sys
import unittest
from unittest import mock

import run_interactive as live
from check_run import Inconclusive

RUN = "smoke-01234"
SLUG = "example/private-model"
OP = "operations/create-kernel-session/123"
CREATED = {"name": OP, "metadata": {"kernelSessionId": 123}}
RECORD = dict(record_id="a" * 32, session_id="123", notebook=SLUG, operation=OP, state="submitted")
CONNECTION = {"jupyterUrl": "https://test.kaggle.net/private/",
              "tokenizedJupyterUrl": "https://test.kaggle.net/private/?token=test-token"}


def encoded(run=RUN, verdict=True, size=0):
    data = json.dumps(dict(run_id=run, success=verdict, filler="x" * size)).encode()
    digest = hashlib.sha256(data).hexdigest()
    return data, f"RESULT {RUN} {verdict} {digest} {len(data)}\nREPORT:" + base64.b64encode(data).decode()


class InteractiveTest(unittest.TestCase):
    def setUp(self):
        self.job, self.create = live.plan("e5-tpu", SLUG, RUN)

    def test_preflight_checks_all_inputs_and_quota(self):
        self.assertEqual(self.create["machineShapeNullable"], "TpuV5E8")
        self.assertIs(self.create["enableInternetNullable"], False)
        metadata = dict(id=SLUG, is_private=True, language="python", kernel_type="script",
                        model_sources=[self.job["model_sources"][0].replace("transformers", "Transformers")])
        quota = dict(time_used="120.5s", time_reserved="0s", total_time_allowed="72000s")
        with mock.patch.object(live, "call") as call:
            call.side_effect = [None, metadata, dict(tpu_quota=quota)]
            self.assertEqual(live.preflight(self.job, self.create),
                             dict(time_used=120.5, time_reserved=0, total_time_allowed=72000))
            for responses in [[{"receipt": {}}], [None, dict(metadata, is_private=False)],
                              [None, dict(metadata, id="other/script")], [None, dict(metadata, model_sources=[])],
                              [None, dict(metadata, dataset_sources=["another/data"])],
                              [None, metadata, dict(tpu_quota=dict(quota, time_reserved="71900s"))]]:
                call.side_effect = responses
                with self.assertRaises(ValueError):
                    live.preflight(self.job, self.create)
            self.assertNotIn("create_notebook_session", str(call.mock_calls))

    def test_refuse_misdirected_credential(self):
        api, origin, token = live.credentials(CONNECTION)
        self.assertEqual(api, "https://test.kaggle.net/private/api/kernels")
        self.assertEqual(origin, "https://test.kaggle.net")
        self.assertEqual(token, "test-token")
        for host in ["http://test.kaggle.net", "https://test.kaggle.net.example.com",
                     "https://example.com@test.kaggle.net", "https://test.kaggle.net:8080"]:
            with self.assertRaises(ValueError):
                live.credentials(dict(jupyterUrl=host + "/x", tokenizedJupyterUrl=host + "/x?token=y"))
        with self.assertRaises(ValueError):
            live.credentials(dict(CONNECTION, jupyterUrl="https://other.kaggle.net/private/"))

    def test_read_final_verdict_exactly(self):
        for verdict in (True, False):
            data, text = encoded(verdict=verdict)
            self.assertEqual(live.verify(text, RUN), (data, verdict, hashlib.sha256(data).hexdigest()))
        for raw in [text.replace("False", "True"), text[:-5], text + "\n" + text,
                    encoded("unrelated")[1], encoded(size=65536)[1], encoded(verdict=1)[1]]:
            with self.assertRaises((ValueError, Inconclusive)):
                live.verify(raw, RUN)

    def test_only_verified_session_is_cancelled(self):
        event = mock.Mock()
        ready = dict(operation=OP, session_id="123", done=True, connection=CONNECTION)
        for info, result in [(ready, True), (ready, RuntimeError()), (ready, KeyboardInterrupt()),
                             (dict(ready, session_id="124"), ValueError()),
                             (dict(ready, local_state="cancellation_requested"), ValueError()),
                             (dict(ready, operation_error={"code": 1}), ValueError())]:
            def upstream(name, **kwargs):
                return dict(create_notebook_session=CREATED, local_sessions_list={"sessions": [RECORD]},
                            local_session_recover=info, cancel_notebook_session={})[name]
            with mock.patch.object(live, "preflight", return_value={}), \
                    mock.patch.object(live, "call", side_effect=upstream) as mcp, \
                    mock.patch.object(live, "jupyter", side_effect=[result]) as execute:
                if result is True:
                    self.assertTrue(live.run(self.job, self.create, None, event))
                else:
                    with self.assertRaises(type(result)):
                        live.run(self.job, self.create, None, event)
                if info != ready:
                    execute.assert_not_called()
                self.assertEqual(mcp.call_args_list[-2:], [
                    mock.call("cancel_notebook_session", request={"kernelSessionId": 123}),
                    mock.call("get_accelerator_quota", request={})])
                self.assertNotIn("test-token", str(event.mock_calls))

    def test_no_guessing_on_unconfirmed_session(self):
        for data in [dict(CREATED, name=OP + "4"), dict(CREATED, metadata={"kernelSessionId": None})]:
            with mock.patch.object(live, "preflight", return_value={}), \
                    mock.patch.object(live, "call", return_value=data) as mcp:
                with self.assertRaises(ValueError):
                    live.run(self.job, self.create, None, mock.Mock())
                mcp.assert_called_once_with("create_notebook_session", request=self.create)

    def test_delete_kernel_even_when_connect_fails(self):
        requests, ws, event = mock.MagicMock(), mock.Mock(), mock.Mock()
        client = requests.Session.return_value.__enter__.return_value
        client.post.return_value.status_code = 201
        kid = "1" * 32
        client.post.return_value.json.return_value = {"id": kid}
        ws.create_connection.side_effect = TimeoutError()
        client.delete.return_value.status_code = 204
        with mock.patch.dict(sys.modules, requests=requests, websocket=ws), self.assertRaises(TimeoutError):
            live.jupyter(CONNECTION, self.job, None, event)
        self.assertEqual(ws.create_connection.call_args.kwargs["redirect_limit"], 0)
        client.delete.assert_called_once_with("https://test.kaggle.net/private/api/kernels/" + kid,
                                              timeout=20, allow_redirects=False)
        self.assertNotIn("test-token", str(event.mock_calls))

    def test_timeout_cancels_exactly_once(self):
        quota = dict(tpu_quota=dict(time_used="0s", time_reserved="0s", total_time_allowed="72000s"))
        event = mock.Mock()
        with mock.patch.object(live, "preflight", return_value={}), \
                mock.patch.object(live.time, "monotonic", side_effect=[1, 10]), \
                mock.patch.object(live, "call", side_effect=[CREATED, {"sessions": [RECORD]}, {}, quota]) as rpc:
            with self.assertRaises(TimeoutError):
                live.run(self.job, self.create, None, event, 5)
            self.assertEqual(rpc.call_args_list, [
                mock.call("create_notebook_session", request=self.create), mock.call("local_sessions_list"),
                mock.call("cancel_notebook_session", request={"kernelSessionId": 123}),
                mock.call("get_accelerator_quota", request={})])
            self.assertEqual(event.call_args.args[0], "quota_observed")

    def test_read_only_the_current_execution_and_limit_progress(self):
        raw, result = encoded()
        event, ws = mock.Mock(), mock.Mock()

        def packet(parent, kind, **fields):
            return json.dumps(dict(parent_header={"msg_id": parent}, header={"msg_type": kind}, content=fields))

        packets = iter([
            packet("another", "error"), packet("key", "stream", text="do-not-print-this\n"),
            packet("key", "stream", text="Generating 1\n" + result[:12]),
            packet("key", "stream", text=result[12:]),
            packet("key", "status", execution_state="idle"),
        ])
        ws.recv.side_effect = lambda: next(packets)
        with mock.patch.dict(sys.modules, websocket=mock.Mock()), mock.patch.object(live.uuid, "uuid4") as key:
            key.return_value.hex = "key"
            self.assertEqual(live.execute(ws, "client", self.job, event)[0], raw)
            event.assert_called_once_with("progress", message="Generating 1")
            content = json.loads(ws.send.call_args.args[0])["content"]
            self.assertFalse(content["store_history"])
            self.assertFalse(content["allow_stdin"])
            compile(content["code"], "live.py", "exec")
