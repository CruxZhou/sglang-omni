import json
from pathlib import Path

import pytest

from sglang_omni.models.ace_music_flash.engine_builder import AceMusicFlashEngineBuilder
from sglang_omni.models.ace_music_flash.loop import expand_layer_types


def make_checkpoint(root: Path, *, depth: int = 2, with_drafter: bool = True) -> Path:
    language_model = root / "models" / "lm"
    (language_model / "loop").mkdir(parents=True)
    if with_drafter:
        (root / "models" / "drafter").mkdir()
    else:
        pass
    (language_model / "config.json").write_text(
        json.dumps(
            {
                "text_config": {
                    "num_hidden_layers": 24,
                    "layer_types": [
                        "full_attention" if (index + 1) % 4 == 0 else "linear_attention"
                        for index in range(24)
                    ],
                }
            }
        ),
        encoding="utf-8",
    )
    (language_model / "loop" / "config.json").write_text(
        json.dumps({"layout": [8, 8, 8], "depth": depth}),
        encoding="utf-8",
    )
    (language_model / "loop" / "weights.safetensors").touch()
    return root / "models"


@pytest.mark.parametrize(("depth", "logical_layers"), [(1, 24), (2, 32), (3, 40)])
def test_loop_depth_uses_a_temporary_config_overlay(
    tmp_path: Path, depth: int, logical_layers: int
) -> None:
    checkpoint = make_checkpoint(tmp_path, depth=depth)
    builder = AceMusicFlashEngineBuilder()

    language_model_path = builder.resolve_checkpoint(str(checkpoint))
    model_config = json.loads(
        (Path(language_model_path) / "config.json").read_text(encoding="utf-8")
    )

    assert Path(language_model_path) != checkpoint / "lm"
    assert model_config["text_config"]["num_hidden_layers"] == logical_layers
    assert len(model_config["text_config"]["layer_types"]) == logical_layers
    assert model_config["text_config"]["layer_types"] == expand_layer_types(
        json.loads((checkpoint / "lm" / "config.json").read_text())["text_config"][
            "layer_types"
        ],
        depth,
    )
    assert (
        json.loads((checkpoint / "lm" / "config.json").read_text())["text_config"][
            "num_hidden_layers"
        ]
        == 24
    )


def test_dspark_uses_the_checkpoint_drafter_and_framework_worker(
    tmp_path: Path,
) -> None:
    checkpoint = make_checkpoint(tmp_path)
    builder = AceMusicFlashEngineBuilder()
    builder.checkpoint_dir = builder.resolve_checkpoint(str(checkpoint))
    overrides = {"speculative_algorithm": "DSPARK", "dtype": "bfloat16"}

    builder.adjust_overrides(overrides)

    assert overrides["speculative_algorithm"] == "DSPARK"
    assert Path(str(overrides["speculative_draft_model_path"])) == (
        checkpoint / "drafter"
    )
    assert builder.speculative_decoding_enabled
    assert builder.infra_kwargs() == {"supports_speculative_decoding": True}


def test_scheduler_shutdown_removes_only_the_checkpoint_overlay(tmp_path: Path) -> None:
    checkpoint = make_checkpoint(tmp_path)
    builder = AceMusicFlashEngineBuilder()
    overlay = Path(builder.resolve_checkpoint(str(checkpoint)))

    builder.extra_scheduler_callbacks()["shutdown_callback"]()

    assert not overlay.parent.exists()
    assert (checkpoint / "lm" / "config.json").is_file()
    assert (checkpoint / "lm" / "loop" / "weights.safetensors").is_file()


def test_dspark_requires_the_checkpoint_drafter(tmp_path: Path) -> None:
    checkpoint = make_checkpoint(tmp_path, with_drafter=False)
    builder = AceMusicFlashEngineBuilder()
    builder.checkpoint_dir = builder.resolve_checkpoint(str(checkpoint))

    with pytest.raises(FileNotFoundError, match="DSpark drafter was not found"):
        builder.adjust_overrides(
            {"speculative_algorithm": "DSPARK", "dtype": "bfloat16"}
        )


def test_builder_rejects_non_dspark_speculation() -> None:
    builder = AceMusicFlashEngineBuilder()

    with pytest.raises(ValueError, match="supports DSPARK"):
        builder.adjust_overrides(
            {"speculative_algorithm": "NGRAM", "dtype": "bfloat16"}
        )


def test_draft_path_requires_a_speculative_algorithm(tmp_path: Path) -> None:
    checkpoint = make_checkpoint(tmp_path)
    builder = AceMusicFlashEngineBuilder()
    builder.checkpoint_dir = builder.resolve_checkpoint(str(checkpoint))

    with pytest.raises(ValueError, match="requires speculative_algorithm=DSPARK"):
        builder.adjust_overrides(
            {
                "dtype": "bfloat16",
                "speculative_draft_model_path": str(checkpoint / "drafter"),
            }
        )


def test_builder_rejects_non_bfloat16_or_quantized_language_models() -> None:
    builder = AceMusicFlashEngineBuilder()

    with pytest.raises(ValueError, match="requires the BF16"):
        builder.adjust_overrides({"dtype": "float16"})

    with pytest.raises(ValueError, match="requires the BF16"):
        builder.adjust_overrides({"dtype": "bfloat16", "quantization": "fp8"})
