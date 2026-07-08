import argparse
import dataclasses
import sys
from typing import Optional
from unittest.mock import MagicMock


def _install_vllm_stub():
    """Provide a minimal vllm stub so SmartVLLMServe imports without vllm."""
    try:
        import vllm  # noqa: F401
        return  # real vllm available (Docker test stage) — use it
    except ImportError:
        pass

    @dataclasses.dataclass
    class EngineArgs:
        model: str = "facebook/opt-125m"
        max_model_len: Optional[int] = None
        tensor_parallel_size: int = 1

        @staticmethod
        def add_cli_args(parser):
            parser.add_argument("--model")
            parser.add_argument("--max-model-len", dest="max_model_len", type=int)
            parser.add_argument(
                "--tensor-parallel-size", dest="tensor_parallel_size", type=int, default=1
            )
            return parser

        @classmethod
        def from_cli_args(cls, namespace):
            return cls(
                model=namespace.model,
                max_model_len=namespace.max_model_len,
                tensor_parallel_size=namespace.tensor_parallel_size,
            )

    class FlexibleArgumentParser(argparse.ArgumentParser):
        pass

    vllm_module = MagicMock()
    vllm_module.EngineArgs = EngineArgs
    utils_module = MagicMock()
    argparse_utils_module = MagicMock()
    argparse_utils_module.FlexibleArgumentParser = FlexibleArgumentParser
    sys.modules.setdefault("vllm", vllm_module)
    sys.modules.setdefault("vllm.utils", utils_module)
    sys.modules.setdefault("vllm.utils.argparse_utils", argparse_utils_module)


_install_vllm_stub()

from rzr_aikit.utils.SmartVLLMServe import SmartVLLMServe  # noqa: E402


class TestServerArgsPassthrough:
    def test_unknown_flags_stored_not_rejected(self):
        engine = SmartVLLMServe(
            "m", "--enable-auto-tool-choice", "--tool-call-parser", "gemma4"
        )
        assert engine.server_args == [
            "--enable-auto-tool-choice",
            "--tool-call-parser",
            "gemma4",
        ]

    def test_engine_flags_not_in_server_args(self):
        engine = SmartVLLMServe("m", "--max-model-len", "4096")
        assert engine.server_args == []
        assert engine.engine_args.max_model_len == 4096

    def test_mixed_flags_split_correctly(self):
        engine = SmartVLLMServe(
            "m",
            "--max-model-len",
            "4096",
            "--enable-auto-tool-choice",
            "--tool-call-parser",
            "gemma4",
        )
        assert engine.engine_args.max_model_len == 4096
        assert engine.server_args == [
            "--enable-auto-tool-choice",
            "--tool-call-parser",
            "gemma4",
        ]

    def test_probe_args_exclude_server_args(self):
        engine = SmartVLLMServe(
            "m",
            "--max-model-len",
            "4096",
            "--chat-template",
            "/path/to/template.jinja",
        )
        probe_args = engine.get_cli_args()
        assert "--max-model-len" in probe_args
        assert "--chat-template" not in probe_args
        assert "/path/to/template.jinja" not in probe_args

    def test_serve_command_includes_server_args(self, mocker):
        mock_popen = mocker.patch("subprocess.Popen")
        mocker.patch("builtins.open", mocker.mock_open())

        engine = SmartVLLMServe(
            "m",
            "--max-model-len",
            "4096",
            "--chat-template",
            "/path/to/template.jinja",
        )
        engine.serve()

        assert mock_popen.called
        cmd = mock_popen.call_args[0][0]
        assert cmd[0:2] == ["vllm", "serve"]
        assert "--chat-template" in cmd
        assert "/path/to/template.jinja" in cmd
