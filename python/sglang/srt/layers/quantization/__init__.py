# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://raw.githubusercontent.com/vllm-project/vllm/v0.5.5/vllm/model_executor/layers/quantization/__init__.py
from __future__ import annotations

import builtins
import inspect
from typing import TYPE_CHECKING, Dict, Optional, Type

import torch


# Define empty classes as placeholders when vllm is not available
class DummyConfig:
    def override_quantization_method(self, *args, **kwargs):
        return None


CompressedTensorsConfig = DummyConfig

from sglang.srt.layers.quantization.base_config import QuantizationConfig


def _optional_import(import_fn):
    try:
        return import_fn()
    except ImportError:
        return None


AutoRoundConfig = _optional_import(
    lambda: __import__(
        "sglang.srt.layers.quantization.auto_round",
        fromlist=["AutoRoundConfig"],
    ).AutoRoundConfig
)
_awq_mod = _optional_import(
    lambda: __import__(
        "sglang.srt.layers.quantization.awq",
        fromlist=["AWQConfig", "AWQCPUConfig", "AWQMarlinConfig"],
    )
)
AWQConfig = getattr(_awq_mod, "AWQConfig", None)
AWQCPUConfig = getattr(_awq_mod, "AWQCPUConfig", None)
AWQMarlinConfig = getattr(_awq_mod, "AWQMarlinConfig", None)
BitsAndBytesConfig = _optional_import(
    lambda: __import__(
        "sglang.srt.layers.quantization.bitsandbytes",
        fromlist=["BitsAndBytesConfig"],
    ).BitsAndBytesConfig
)
BlockInt8Config = _optional_import(
    lambda: __import__(
        "sglang.srt.layers.quantization.blockwise_int8",
        fromlist=["BlockInt8Config"],
    ).BlockInt8Config
)
CompressedTensorsConfig = (
    _optional_import(
        lambda: __import__(
            "sglang.srt.layers.quantization.compressed_tensors.compressed_tensors",
            fromlist=["CompressedTensorsConfig"],
        ).CompressedTensorsConfig
    )
    or DummyConfig
)
Fp8Config = _optional_import(
    lambda: __import__(
        "sglang.srt.layers.quantization.fp8", fromlist=["Fp8Config"]
    ).Fp8Config
)
FBGEMMFp8Config = _optional_import(
    lambda: __import__(
        "sglang.srt.layers.quantization.fpgemm_fp8", fromlist=["FBGEMMFp8Config"]
    ).FBGEMMFp8Config
)
GGUFConfig = _optional_import(
    lambda: __import__(
        "sglang.srt.layers.quantization.gguf", fromlist=["GGUFConfig"]
    ).GGUFConfig
)
_gptq_mod = _optional_import(
    lambda: __import__(
        "sglang.srt.layers.quantization.gptq",
        fromlist=["GPTQConfig", "GPTQMarlinConfig"],
    )
)
GPTQConfig = getattr(_gptq_mod, "GPTQConfig", None)
GPTQMarlinConfig = getattr(_gptq_mod, "GPTQMarlinConfig", None)
CPUGPTQConfig = _optional_import(
    lambda: __import__(
        "sglang.srt.layers.quantization.gptq_cpu", fromlist=["CPUGPTQConfig"]
    ).CPUGPTQConfig
)
MlxQuantizationConfig = _optional_import(
    lambda: __import__(
        "sglang.srt.layers.quantization.mlx", fromlist=["MlxQuantizationConfig"]
    ).MlxQuantizationConfig
)
_modelopt_mod = _optional_import(
    lambda: __import__(
        "sglang.srt.layers.quantization.modelopt_quant",
        fromlist=[
            "ModelOptFp4Config",
            "ModelOptFp8Config",
            "ModelOptMixedPrecisionConfig",
        ],
    )
)
ModelOptFp4Config = getattr(_modelopt_mod, "ModelOptFp4Config", None)
ModelOptFp8Config = getattr(_modelopt_mod, "ModelOptFp8Config", None)
ModelOptMixedPrecisionConfig = getattr(
    _modelopt_mod, "ModelOptMixedPrecisionConfig", None
)
ModelSlimConfig = _optional_import(
    lambda: __import__(
        "sglang.srt.layers.quantization.modelslim.modelslim",
        fromlist=["ModelSlimConfig"],
    ).ModelSlimConfig
)
MoeWNA16Config = _optional_import(
    lambda: __import__(
        "sglang.srt.layers.quantization.moe_wna16", fromlist=["MoeWNA16Config"]
    ).MoeWNA16Config
)
Mxfp4Config = _optional_import(
    lambda: __import__(
        "sglang.srt.layers.quantization.mxfp4", fromlist=["Mxfp4Config"]
    ).Mxfp4Config
)
PetitNvFp4Config = _optional_import(
    lambda: __import__(
        "sglang.srt.layers.quantization.petit", fromlist=["PetitNvFp4Config"]
    ).PetitNvFp4Config
)
QoQConfig = _optional_import(
    lambda: __import__("sglang.srt.layers.quantization.qoq", fromlist=["QoQConfig"]).QoQConfig
)
QuarkConfig = _optional_import(
    lambda: __import__(
        "sglang.srt.layers.quantization.quark.quark", fromlist=["QuarkConfig"]
    ).QuarkConfig
)
QuarkInt4Fp8Config = _optional_import(
    lambda: __import__(
        "sglang.srt.layers.quantization.quark_int4fp8_moe",
        fromlist=["QuarkInt4Fp8Config"],
    ).QuarkInt4Fp8Config
)
W4AFp8Config = _optional_import(
    lambda: __import__(
        "sglang.srt.layers.quantization.w4afp8", fromlist=["W4AFp8Config"]
    ).W4AFp8Config
)
W8A8Fp8Config = _optional_import(
    lambda: __import__(
        "sglang.srt.layers.quantization.w8a8_fp8", fromlist=["W8A8Fp8Config"]
    ).W8A8Fp8Config
)
W8A8Int8Config = _optional_import(
    lambda: __import__(
        "sglang.srt.layers.quantization.w8a8_int8", fromlist=["W8A8Int8Config"]
    ).W8A8Int8Config
)
from sglang.srt.utils import (
    cpu_has_amx_support,
    is_cuda,
    is_hip,
    is_mps,
    is_npu,
    mxfp_supported,
)

_is_mxfp_supported = mxfp_supported()

if TYPE_CHECKING:
    from sglang.srt.layers.moe.topk import TopKOutput

# Base quantization methods
BASE_QUANTIZATION_METHODS: Dict[str, Type[QuantizationConfig]] = {
    name: config
    for name, config in {
        "fp8": Fp8Config,
        "mxfp8": Fp8Config,
        "blockwise_int8": BlockInt8Config,
        "modelopt": ModelOptFp8Config,  # Auto-detect, defaults to FP8
        "modelopt_fp8": ModelOptFp8Config,
        "modelopt_fp4": ModelOptFp4Config,
        "modelopt_mixed": ModelOptMixedPrecisionConfig,
        "w8a8_int8": W8A8Int8Config,
        "w8a8_fp8": W8A8Fp8Config,
        "awq": AWQConfig,
        "awq_marlin": AWQMarlinConfig,
        "bitsandbytes": BitsAndBytesConfig,
        "gguf": GGUFConfig,
        "gptq": GPTQConfig,
        "gptq_marlin": GPTQMarlinConfig,
        "moe_wna16": MoeWNA16Config,
        "compressed-tensors": CompressedTensorsConfig,
        "qoq": QoQConfig,
        "w4afp8": W4AFp8Config,
        "petit_nvfp4": PetitNvFp4Config,
        "fbgemm_fp8": FBGEMMFp8Config,
        "quark": QuarkConfig,
        "auto-round": AutoRoundConfig,
        "modelslim": ModelSlimConfig,
        "quark_int4fp8_moe": QuarkInt4Fp8Config,
    }.items()
    if config is not None
}


if is_cuda() or (_is_mxfp_supported and is_hip()):
    if Mxfp4Config is not None:
        BASE_QUANTIZATION_METHODS.update(
            {
                "mxfp4": Mxfp4Config,
            }
        )


if is_mps():
    if MlxQuantizationConfig is not None:
        BASE_QUANTIZATION_METHODS.update(
            {
                "mlx_q4": MlxQuantizationConfig,
                "mlx_q8": MlxQuantizationConfig,
            }
        )

# subset of above quant methods, supported on CPU
CPU_QUANTIZATION_METHODS = {
    name: config
    for name, config in {
        "fp8": Fp8Config,
        "w8a8_int8": W8A8Int8Config,
        "compressed-tensors": CompressedTensorsConfig,
        "awq": AWQCPUConfig,
        "gptq": CPUGPTQConfig,
    }.items()
    if config is not None
}

QUANTIZATION_METHODS = {**BASE_QUANTIZATION_METHODS}


def get_quantization_config(quantization: str) -> Type[QuantizationConfig]:
    if quantization not in QUANTIZATION_METHODS:
        raise ValueError(
            f"Invalid quantization method: {quantization}. "
            f"Available methods: {list(QUANTIZATION_METHODS.keys())}"
        )
    from sglang.srt.utils import is_cpu

    if is_cpu() and cpu_has_amx_support():
        if quantization not in CPU_QUANTIZATION_METHODS:
            raise ValueError(
                f"Invalid quantization method on CPU: {quantization}. "
                f"Available methods on CPU: {list(QUANTIZATION_METHODS.keys())}"
            )
        else:
            return CPU_QUANTIZATION_METHODS[quantization]

    return QUANTIZATION_METHODS[quantization]


original_isinstance = builtins.isinstance
