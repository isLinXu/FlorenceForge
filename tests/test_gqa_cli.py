"""Parser tests for the reproducible GQA evaluation entry point."""

from florence_forge.cli.main import create_parser


def test_gqa_cli_arguments_parse():
    args = create_parser().parse_args(
        [
            "eval",
            "--benchmark",
            "gqa",
            "--model",
            "model",
            "--backend-name",
            "generic-hf",
            "--data",
            "questions.json",
            "--image-root",
            "images",
            "--output",
            "runs/gqa",
            "--gqa-mode",
            "direct",
            "--gqa-mode",
            "agentic",
            "--max-model-calls",
            "5",
            "--max-new-tokens",
            "16",
            "--num-beams",
            "1",
            "--seed",
            "11",
            "--bootstrap-samples",
            "5000",
            "--confidence-level",
            "0.9",
            "--bootstrap-seed",
            "23",
            "--gqa-max-retries",
            "1",
            "--recovery-strategy",
            "retry",
            "--recovery-strategy",
            "corrective",
            "--fault-rate",
            "0.25",
            "--fault-type",
            "empty",
            "--fault-seed",
            "29",
            "--fault-tool",
            "OD",
            "--fault-all-attempts",
        ]
    )

    assert args.benchmark == "gqa"
    assert args.backend_name == "generic-hf"
    assert args.image_root == "images"
    assert args.gqa_mode == ["direct", "agentic"]
    assert args.max_model_calls == 5
    assert args.max_new_tokens == 16
    assert args.num_beams == 1
    assert args.seed == 11
    assert args.bootstrap_samples == 5000
    assert args.confidence_level == 0.9
    assert args.bootstrap_seed == 23
    assert args.gqa_max_retries == 1
    assert args.recovery_strategy == ["retry", "corrective"]
    assert args.fault_rate == 0.25
    assert args.fault_type == "empty"
    assert args.fault_seed == 29
    assert args.fault_tool == ["OD"]
    assert args.fault_all_attempts is True
