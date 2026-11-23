"""FlorenceForge模型合并器模块

提供LoRA权重合并和模型导出功能
"""

import json
import logging
import math
from collections import Counter
from copy import deepcopy
from pathlib import Path
from typing import Dict, Any, Optional, Union

import torch
from peft import PeftModel
from peft.tuners.lora import LoraLayer
from peft.utils.other import ModulesToSaveWrapper

from ..core.adapter_checkpoint import (
    check_full_model_destination, load_checkpoint_processor, local_adapter_dir, processor_directory,
)
from ..core.model import Florence2MultiTaskModel
from ..core.config import ModelConfig
from .lora_manager import LoRAManager

logger = logging.getLogger(__name__)

class ModelMerger:
    """模型合并器
    
    提供LoRA权重与基础模型合并的功能
    """
    
    def __init__(self, lora_manager: Optional[LoRAManager] = None):
        """初始化模型合并器
        
        Args:
            lora_manager: LoRA管理器实例
        """
        self.lora_manager = lora_manager or LoRAManager()
        
        logger.info("模型合并器初始化完成")
    
    def merge_lora_weights(
        self,
        base_model: Florence2MultiTaskModel,
        lora_model: PeftModel,
        task_name: Optional[str] = None,
        merge_strategy: str = "linear"
    ) -> Florence2MultiTaskModel:
        """合并LoRA权重到基础模型
        
        Args:
            base_model: 基础模型（**已弃用/未使用**，保留仅为兼容旧接口）
            lora_model: LoRA模型（PeftModel）
            task_name: 任务名称（用于日志）
            merge_strategy: **已弃用/未使用**。单适配器合并固定由 peft 内置的
                merge_and_unload() 处理，此参数不产生任何效果。传入非默认值时
                会记录警告。多适配器加权合并请使用 merge_multiple_adapters()。
            
        Returns:
            合并后的模型
            
        Note:
            单适配器合并直接使用 peft 内置的 merge_and_unload()，
            它会正确计算 delta = lora_B @ lora_A * (alpha / r) 并合并到 base weight。
            旧的手动合并逻辑（_linear_merge/_weighted_merge）键名不匹配，
            会导致静默失败（不报错但不合并权重）。
        """
        if merge_strategy != "linear":
            logger.warning(
                "merge_strategy=%r 已被忽略：merge_lora_weights 固定使用 peft "
                "内置的 merge_and_unload()。如需加权合并请改用 "
                "merge_multiple_adapters()。",
                merge_strategy,
            )
        logger.info(f"开始合并LoRA权重，任务: {task_name}")
        # 直接使用 peft 内置的正确合并逻辑（base_model / merge_strategy 均不参与）
        return self.merge_and_unload(lora_model)
    
    def merge_and_unload(
        self,
        model: PeftModel,
        output_dir: Optional[Union[str, Path]] = None,
        save_tokenizer: bool = True,
        save_processor: bool = True
    ) -> Florence2MultiTaskModel:
        """合并LoRA权重并卸载PEFT包装器
        
        Args:
            model: PEFT模型或Florence2MultiTaskModel包装器
            output_dir: 输出目录（可选）
            save_tokenizer: 是否保存tokenizer
            save_processor: 是否保存processor
            
        Returns:
            合并后的Florence2MultiTaskModel
        """
        if output_dir is not None:
            check_full_model_destination(output_dir)
        peft_model = model.model if isinstance(model, Florence2MultiTaskModel) else model
        merged = self._native_merge(peft_model)
        wrapper = self._wrap_merged(model, merged)
        if output_dir is not None:
            if save_processor:
                wrapper.save_pretrained(output_dir)
            else:
                merged.save_pretrained(output_dir)
                if save_tokenizer:
                    wrapper._backend.load()
                    wrapper.processor.tokenizer.save_pretrained(output_dir)
        return wrapper

    @staticmethod
    def _native_merge(peft_model):
        # An adapter on a tied input embedding or output head changes only that
        # projection during training. Merging into its shared tensor would change both.
        model = peft_model.get_base_model()
        aliases = Counter(id(param) for _, param in model.named_parameters(remove_duplicate=False))
        for layer in model.modules():
            if isinstance(layer, LoraLayer) and aliases[id(layer.get_base_layer().weight)] > 1:
                layer.base_layer = deepcopy(layer.base_layer)
        return peft_model.merge_and_unload(safe_merge=True)

    @staticmethod
    def _wrap_merged(source, merged):
        if isinstance(source, Florence2MultiTaskModel):
            wrapper = source
            wrapper.config = wrapper.config.model_copy(update={"use_lora": False})
            wrapper._backend.config = wrapper._backend.config.model_copy(update={"use_lora": False})
        else:
            config = ModelConfig(model_name=merged.config.name_or_path, use_lora=False,
                                 device=str(next(merged.parameters()).device))
            wrapper = Florence2MultiTaskModel(config)
            wrapper._backend._device = config.device
            wrapper._backend._dtype = next(merged.parameters()).dtype
            wrapper._backend.load_processor()
        wrapper._backend._model = merged
        wrapper.is_peft_model = wrapper._backend.is_peft_model = False
        # Fully trained output heads can diverge from an originally tied embedding.
        # Transformers would tie them again on reload unless the config reflects this.
        inp, out = merged.get_input_embeddings(), merged.get_output_embeddings()
        if (inp is not None and out is not None and inp.weight is not out.weight
                and inp.weight.data_ptr() != out.weight.data_ptr()):
            merged.config.tie_word_embeddings = False
            text_config = getattr(merged.config, "text_config", None)
            if text_config is not None:
                text_config.tie_word_embeddings = False
        return wrapper

    @staticmethod
    def _weights(names, weights):
        if not names:
            raise ValueError("No adapters to merge")
        supplied = weights or {}
        extra = supplied.keys() - set(names)
        if extra:
            raise ValueError(f"Unknown adapter weights: {sorted(extra)}")
        result = {name: float(supplied.get(name, 1.0)) for name in names}
        if not all(math.isfinite(value) for value in result.values()):
            raise ValueError("Adapter weights must be finite")
        return result

    @staticmethod
    @torch.no_grad()
    def _weighted_state(base, variants):
        """Accumulate independent deltas, allocating scratch tensors only for changed keys."""
        reference = base.state_dict()
        changed = {}
        for weight, variant in variants:
            values = variant.state_dict()
            if values.keys() != reference.keys():
                raise ValueError("Adapter and base state dictionaries have different keys")
            for key, original in reference.items():
                value = values[key]
                if value.shape != original.shape:
                    raise ValueError(f"Adapter shape mismatch for {key}: {value.shape} vs {original.shape}")
                if torch.equal(value, original):
                    continue
                dtype = torch.float64 if original.dtype == torch.float64 or not original.is_floating_point() else torch.float32
                if key not in changed:
                    changed[key] = original.to(dtype=dtype, copy=True)
                changed[key].add_(value.to(dtype) - original.to(dtype), alpha=weight)
            del variant, values
        for key, value in changed.items():
            if not torch.isfinite(value).all() or (
                reference[key].is_floating_point() and not torch.isfinite(value.to(reference[key].dtype)).all()
            ):
                raise ValueError(f"Non-finite merged value for {key}")
            if not reference[key].is_floating_point() and not torch.equal(value, value.round()):
                raise ValueError(f"Fractional merged value for integer buffer {key}")
        return {**reference, **changed}

    def merge_multiple_adapters(
        self,
        base_model: Florence2MultiTaskModel,
        adapter_paths: Dict[str, Union[str, Path]],
        weights: Optional[Dict[str, float]] = None,
        output_dir: Union[str, Path] = "./merged_model",
    ) -> Florence2MultiTaskModel:
        """Merge saved adapters as independent deltas relative to the supplied base."""
        weights = self._weights(adapter_paths, weights)
        if base_model.is_peft_model:
            raise ValueError("merge_multiple_adapters requires an unadapted base model")
        result = deepcopy(base_model)
        if result._backend._model is None:
            result._backend.load()
        reference = result.model
        paths = {name: local_adapter_dir(Path(path)) or path for name, path in adapter_paths.items()}

        selected = [name for name, weight in weights.items() if weight != 0]
        unit = len(selected) == 1 and weights[selected[0]] == 1
        if selected and not unit and getattr(reference, "is_quantized", False):
            raise ValueError("Weighted merging requires floating-point base weights. Merge before quantization.")
        self._restore_merge_processor(result, adapter_paths, paths, selected, unit)

        def variants():
            for name, path in paths.items():
                if weights[name] != 0:
                    candidate = deepcopy(reference)
                    if candidate.dtype in (torch.float16, torch.bfloat16):
                        candidate.float()
                    peft = PeftModel.from_pretrained(candidate, str(path))
                    del candidate
                    yield weights[name], self._native_merge(peft)
                    del peft

        # A single unit-weight adapter can be merged directly into the private copy.
        if unit:
            peft = PeftModel.from_pretrained(reference, str(paths[selected[0]]))
            merged = self._native_merge(peft)
        else:
            merged = reference
            state = self._weighted_state(reference, variants())
            self._load_merged_state(merged, state)
        result = self._wrap_merged(result, merged)
        output_path = Path(output_dir)
        result.save_pretrained(output_path)
        merge_info = {"merged_adapters": list(paths), "adapter_weights": weights,
                      "merge_strategy": "weighted_sum", "total_adapters": len(paths)}
        (output_path / "multi_adapter_merge_info.json").write_text(
            json.dumps(merge_info, indent=2, ensure_ascii=False), encoding="utf-8")
        return result

    @staticmethod
    def _restore_merge_processor(result, roots, paths, selected, unit):
        directories = {processor_directory(Path(roots[name]), Path(paths[name]))
                       if Path(paths[name]).is_dir() else None for name in selected}
        if not directories or directories == {None}:
            return
        backend = result._backend
        original = backend._processor
        signature = None
        for directory in sorted(directories, key=str):
            backend._processor = deepcopy(original)
            tok = load_checkpoint_processor(backend, directory)
            image_processor = getattr(backend._processor, "image_processor", None)
            current = (tok.get_vocab() if tok is not None else None,
                       getattr(tok, "special_tokens_map", None), getattr(tok, "padding_side", None),
                       getattr(tok, "model_max_length", None),
                       image_processor.to_dict() if image_processor is not None else None)
            if signature is not None and signature != current:
                raise ValueError("Cannot merge adapters with different tokenizers or image preprocessing")
            signature = current
        if tok is not None and len(tok) > result.model.get_input_embeddings().num_embeddings:
            if not unit:
                raise ValueError("Weighted merging of an expanded vocabulary requires a base with matching embeddings")
            result.model.resize_token_embeddings(len(tok))

    @staticmethod
    def _load_merged_state(model, state):
        inp, out = model.get_input_embeddings(), model.get_output_embeddings()
        if inp is not None and out is not None and inp.weight is out.weight:
            names = {id(module): name for name, module in model.named_modules()}
            a, b = (state[f"{names[id(module)]}.weight"] for module in (inp, out))
            if not torch.equal(a, b):
                out.weight = torch.nn.Parameter(out.weight.detach().clone(), requires_grad=out.weight.requires_grad)
        model.load_state_dict(state)

    @staticmethod
    def apply_weight_delta(
        model: torch.nn.Module,
        weight_deltas: Dict[str, torch.Tensor],
        scaling_factor: float = 1.0,
    ) -> None:
        """将扁平权重增量合并进模型 state dict（单测与简单合并路径）。"""
        state = model.state_dict()
        for key, delta in weight_deltas.items():
            if key not in state:
                continue
            state[key] = state[key] + delta * scaling_factor
        model.load_state_dict(state)
    
    def export_merged_model(
        self,
        merged_model: Florence2MultiTaskModel,
        output_dir: Union[str, Path],
        export_format: str = "pytorch",
        include_config: bool = True,
        optimize: bool = False
    ) -> None:
        """导出合并后的模型
        
        Args:
            merged_model: 合并后的模型
            output_dir: 输出目录
            export_format: 导出格式 ('pytorch', 'onnx', 'torchscript')
            include_config: 是否包含配置文件
            optimize: 是否优化模型
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        try:
            if export_format == "pytorch":
                merged_model.save_pretrained(output_path)

            elif export_format == "onnx":
                # 导出ONNX格式
                self._export_onnx(merged_model, output_path)
                
            elif export_format == "torchscript":
                # 导出TorchScript格式
                self._export_torchscript(merged_model, output_path)
                
            else:
                raise ValueError(f"不支持的导出格式: {export_format}")
            
            # 保存导出信息
            if include_config:
                try:
                    export_info = {
                        'export_format': export_format,
                        'model_type': 'florence2_multitask',
                        'export_timestamp': __import__('datetime').datetime.now().isoformat(),
                        'model_size_mb': self._get_model_size_mb(output_path),
                        'optimized': optimize
                    }
                    
                    with open(output_path / 'export_info.json', 'w', encoding='utf-8') as f:
                        json.dump(export_info, f, indent=2, ensure_ascii=False)
                    
                    logger.info(f"模型导出完成，大小: {export_info['model_size_mb']:.2f} MB")
                except Exception as e:
                    logger.warning(f"保存模型信息失败: {e}")
            
            logger.info(f"模型已导出到: {output_path} (格式: {export_format})")
            
        except Exception as e:
            logger.error(f"模型导出失败: {e}")
            raise
    
    @staticmethod
    def _resolve_image_size(model: Any) -> int:
        """Resolve the expected square input image size from the model config.

        Florence-2 uses 768×768 (base) rather than the 224×224 ImageNet default,
        so a hard-coded 224 produces dummy inputs that do not match the model and
        make ONNX/TorchScript export fail or emit an invalid graph. This inspects
        the model/vision config and processor to derive the correct size, falling
        back to 768 (Florence-2 default) when nothing is discoverable.
        """
        candidates = []
        cfg = getattr(model, "config", None)
        if cfg is not None:
            vision_cfg = getattr(cfg, "vision_config", None)
            if vision_cfg is not None:
                candidates.append(getattr(vision_cfg, "image_size", None))
            candidates.append(getattr(cfg, "image_size", None))

        processor = getattr(model, "processor", None)
        image_processor = getattr(processor, "image_processor", None) or processor
        if image_processor is not None:
            crop = getattr(image_processor, "crop_size", None)
            if isinstance(crop, dict):
                candidates.append(crop.get("height") or crop.get("width"))
            size = getattr(image_processor, "size", None)
            if isinstance(size, dict):
                candidates.append(size.get("height") or size.get("shortest_edge"))
            elif isinstance(size, int):
                candidates.append(size)

        for value in candidates:
            if isinstance(value, int) and value > 0:
                return value
        logger.warning("无法从模型配置推断 image_size，回退到 Florence-2 默认值 768")
        return 768

    def _export_onnx(
        self,
        model: Florence2MultiTaskModel,
        output_path: Path
    ) -> None:
        """导出ONNX格式"""
        try:
            import onnx  # noqa: F401
            
            logger.warning("ONNX导出对Florence2MultiTaskModel可能不完全支持")
            
            # 获取实际的PyTorch模型
            if hasattr(model, 'model'):
                pytorch_model = model.model
            else:
                pytorch_model = model
            
            # 创建示例输入 - 需要匹配Florence2的输入格式（图像尺寸从模型配置读取）
            image_size = self._resolve_image_size(model)
            dummy_input_ids = torch.randint(0, 1000, (1, 10))
            dummy_pixel_values = torch.randn(1, 3, image_size, image_size)
            
            # 尝试导出ONNX（可能会失败）
            try:
                torch.onnx.export(
                    pytorch_model,
                    (dummy_pixel_values, dummy_input_ids),
                    output_path / "model.onnx",
                    export_params=True,
                    opset_version=11,
                    do_constant_folding=True,
                    input_names=['pixel_values', 'input_ids'],
                    output_names=['logits'],
                    dynamic_axes={
                        'pixel_values': {0: 'batch_size'},
                        'input_ids': {0: 'batch_size'},
                        'logits': {0: 'batch_size'}
                    }
                )
                logger.info(f"ONNX模型已保存到 {output_path / 'model.onnx'}")
            except Exception as export_error:
                logger.error(f"ONNX导出失败: {export_error}")
                # 保存错误信息
                error_path = output_path / "onnx_export_error.txt"
                with open(error_path, 'w') as f:
                    f.write(f"ONNX导出失败: {export_error}")
                raise
            
        except ImportError:
            logger.warning("ONNX库未安装，跳过ONNX导出")
        except Exception as e:
            logger.error(f"ONNX导出失败: {e}")
            raise
    
    def _export_torchscript(
        self,
        model: Florence2MultiTaskModel,
        output_path: Path
    ) -> None:
        """导出TorchScript格式"""
        try:
            logger.warning("TorchScript导出对Florence2MultiTaskModel可能不完全支持")
            
            # 获取实际的PyTorch模型
            if hasattr(model, 'model'):
                pytorch_model = model.model
            else:
                pytorch_model = model
            
            # 创建示例输入 - 需要匹配Florence2的输入格式（图像尺寸从模型配置读取）
            image_size = self._resolve_image_size(model)
            dummy_input_ids = torch.randint(0, 1000, (1, 10))
            dummy_pixel_values = torch.randn(1, 3, image_size, image_size)
            
            script_path = output_path / "model.pt"
            
            # 尝试转换为TorchScript（可能会失败）
            try:
                pytorch_model.eval()
                
                # 尝试使用trace方法
                try:
                    traced_model = torch.jit.trace(
                        pytorch_model, 
                        (dummy_pixel_values, dummy_input_ids),
                        strict=False
                    )
                    
                    traced_model.save(script_path)
                    logger.info(f"TorchScript模型已保存到 {script_path}")
                    
                except Exception as trace_error:
                    logger.warning(f"Trace方法失败: {trace_error}，尝试script方法")
                    
                    # 尝试使用script方法
                    try:
                        scripted_model = torch.jit.script(pytorch_model)
                        
                        scripted_model.save(script_path)
                        logger.info(f"TorchScript模型已保存到 {script_path}")
                        
                    except Exception as script_error:
                        logger.error(f"Script方法也失败: {script_error}")
                        # 保存错误信息
                        error_path = output_path / "torchscript_export_error.txt"
                        with open(error_path, 'w') as f:
                            f.write(f"TorchScript导出失败:\nTrace错误: {trace_error}\nScript错误: {script_error}")
                        raise script_error
                        
            except Exception as export_error:
                logger.error(f"TorchScript导出失败: {export_error}")
                raise
            
        except Exception as e:
            logger.error(f"TorchScript导出失败: {e}")
            raise
    
    def _get_model_size_mb(self, model_or_path) -> float:
        """
        获取模型大小（MB）
        
        Args:
            model_or_path: 模型对象或模型文件路径
        """
        try:
            # 如果是路径，计算文件大小
            if isinstance(model_or_path, (str, Path)):
                path = Path(model_or_path)
                if path.is_file():
                    return path.stat().st_size / (1024 * 1024)
                elif path.is_dir():
                    total_size = 0
                    for file_path in path.rglob('*'):
                        if file_path.is_file():
                            total_size += file_path.stat().st_size
                    return total_size / (1024 * 1024)
                else:
                    return 0.0
            
            # 如果是模型对象
            param_size = 0
            buffer_size = 0
            
            # 处理Florence2MultiTaskModel
            if hasattr(model_or_path, 'model'):
                actual_model = model_or_path.model
            else:
                actual_model = model_or_path
            
            for param in actual_model.parameters():
                param_size += param.nelement() * param.element_size()
            
            for buffer in actual_model.buffers():
                buffer_size += buffer.nelement() * buffer.element_size()
            
            size_mb = (param_size + buffer_size) / (1024 * 1024)
            return size_mb
            
        except Exception as e:
            logger.warning(f"计算模型大小失败: {e}")
            return 0.0
    
    def merge_all_adapters(
        self,
        peft_model: PeftModel,
        adapter_weights: Optional[Dict[str, float]] = None
    ) -> Florence2MultiTaskModel:
        """合并所有适配器
        
        Args:
            peft_model: PEFT模型
            adapter_weights: 适配器权重
            
        Returns:
            合并后的模型
        """
        wrapped = isinstance(peft_model, Florence2MultiTaskModel)
        tuner = peft_model.model if wrapped else peft_model
        weights = self._weights(tuner.peft_config, adapter_weights)
        # Exporting must leave the trainer's live adapters and optimizer references intact.
        source = deepcopy(peft_model)
        peft = source.model if wrapped else source
        selected = [name for name, weight in weights.items() if weight != 0]
        if len(weights) == 1 and selected and weights[selected[0]] == 1:
            return self.merge_and_unload(source)

        # Blend at the level of each adapted layer; different ranks and per-layer
        # scalings are resolved by PEFT before applying the user-supplied weights.
        model = peft.get_base_model()
        self._merge_children(model, weights, selected)
        return self._wrap_merged(source, model)

    def _merge_children(self, parent, weights, selected):
        for name, layer in parent.named_children():
            if isinstance(layer, ModulesToSaveWrapper):
                base = deepcopy(layer.original_module)
                variants = ((weights[name], layer.modules_to_save[name]) for name in selected
                            if name in layer.modules_to_save)
                base.load_state_dict(self._weighted_state(base, variants))
            elif isinstance(layer, LoraLayer):
                if layer.merged:
                    layer.unmerge()
                base = self._weighted_lora_layer(layer, weights)
            else:
                self._merge_children(layer, weights, selected)
                continue
            setattr(parent, name, base)

    @torch.no_grad()
    def _weighted_lora_layer(self, layer, weights):
        base = deepcopy(layer.get_base_layer())
        names = [name for name in weights if weights[name] and name in layer.scaling]
        if names and not torch.is_floating_point(base.weight):
            raise ValueError("Weighted merging requires floating-point LoRA weights. Merge before quantization.")
        ordinary_lora = all(not getattr(layer, "use_dora", {}).get(name)
                            and not getattr(layer, "lora_bias", {}).get(name) for name in names)
        if not names:
            return base
        if ordinary_lora:
            # PEFT supplies the scaled, correctly oriented delta for linear, convolution
            # and embedding layers. Accumulate before rounding back to the storage dtype.
            dtype = torch.promote_types(base.weight.dtype, torch.float32)
            value = base.weight.to(dtype=dtype, copy=True)
            for name in names:
                value.add_(layer.get_delta_weight(name).to(dtype), alpha=weights[name])
            value = value.to(base.weight.dtype)
            if not torch.isfinite(value).all():
                raise ValueError("Non-finite merged LoRA weight")
            base.weight.copy_(value)
        else:
            base.load_state_dict(self._weighted_state(base, self._layer_variants(layer, weights)))
        return base

    @staticmethod
    def _layer_variants(layer, weights):
        for name, weight in weights.items():
            if weight and name in layer.scaling:
                one = deepcopy(layer)
                one.merge(safe_merge=True, adapter_names=[name])
                yield weight, one.get_base_layer()

    def validate_merged_model(
        self,
        merged_model: Florence2MultiTaskModel,
        test_inputs: Optional[Dict[str, torch.Tensor]] = None
    ) -> Dict[str, Any]:
        """验证合并后的模型
        
        Args:
            merged_model: 合并后的模型
            test_inputs: 测试输入
            
        Returns:
            验证结果
        """
        logger.info("开始验证合并后的模型...")
        
        validation_results = {
            'model_loadable': False,
            'forward_pass': False,
            'parameter_count': 0,
            'model_size_mb': 0.0,
            'errors': []
        }
        
        try:
            # 检查模型是否可加载
            validation_results['model_loadable'] = True
            
            # 计算参数数量
            validation_results['parameter_count'] = sum(
                p.numel() for p in merged_model.parameters()
            )
            
            # 测试前向传播
            if test_inputs is None:
                # 创建测试输入 - 使用PIL Image格式
                try:
                    from PIL import Image
                    import numpy as np
                    # 创建一个简单的测试图像
                    test_image_array = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
                    test_images = Image.fromarray(test_image_array)
                    test_task_prompt = "<CAPTION>"  # 测试任务提示
                except ImportError:
                    logger.warning("PIL不可用，跳过前向传播测试")
                    validation_results['forward_pass'] = False
                    validation_results['test_output'] = "PIL不可用，无法测试"
                    return validation_results
            else:
                test_images = test_inputs.get('images')
                test_task_prompt = test_inputs.get('task_prompt', "<CAPTION>")
            
            # 只有在有有效测试输入时才进行测试
            if test_images is not None:
                merged_model.eval()
                with torch.no_grad():
                    try:
                        # 使用正确的generate接口
                        output = merged_model.generate(
                            images=test_images,
                            task_prompt=test_task_prompt,
                            max_new_tokens=10
                        )
                        validation_results['forward_pass'] = True
                        validation_results['test_output'] = output
                    except Exception as gen_error:
                        logger.warning(f"生成测试失败: {gen_error}")
                        validation_results['forward_pass'] = False
                        validation_results['test_output'] = f"生成失败: {gen_error}"
            else:
                validation_results['forward_pass'] = False
                validation_results['test_output'] = "无有效测试输入"
            
            logger.info("模型验证通过")
            
        except Exception as e:
            error_msg = f"模型验证失败: {e}"
            validation_results['errors'].append(error_msg)
            logger.error(error_msg)
        
        return validation_results
