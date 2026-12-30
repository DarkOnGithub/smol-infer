import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from smol_infer.model.weight_loader import load_safetensors_weights


class _NestedModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(2, 2, bias=False)
        self.register_buffer("scale", torch.tensor([-1.0, -2.0]))
        self.register_buffer("scratch", torch.tensor([7.0]), persistent=False)


class _ProjectionModel(nn.Module):
    def __init__(self, *, in_features=2, out_features=2):
        super().__init__()
        self.projection = nn.Linear(in_features, out_features, bias=False)


def test_loads_prefixed_nested_parameters_and_persistent_buffers(tmp_path):
    model = _NestedModel()
    parameter = model.encoder.weight
    buffer = model.scale
    original_scratch = model.scratch.clone()
    expected_weight = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    expected_scale = torch.tensor([5.0, 6.0])
    path = tmp_path / "weights.safetensors"
    save_file(
        {
            "checkpoint.encoder.weight": expected_weight,
            "checkpoint.scale": expected_scale,
            "unused.tensor": torch.tensor([99.0]),
        },
        str(path),
    )

    load_safetensors_weights(model, path, prefix="checkpoint")

    assert model.encoder.weight is parameter
    assert model.scale is buffer
    torch.testing.assert_close(model.encoder.weight, expected_weight)
    torch.testing.assert_close(model.scale, expected_scale)
    torch.testing.assert_close(model.scratch, original_scratch)


def test_remap_can_rename_and_transpose_a_checkpoint_tensor(tmp_path):
    model = _ProjectionModel(in_features=3, out_features=2)
    source = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    path = tmp_path / "weights.safetensors"
    save_file({"legacy.projection": source}, str(path))

    def remap(target_name, read_tensor):
        assert target_name == "checkpoint.projection.weight"
        return read_tensor("legacy.projection").transpose(0, 1)

    load_safetensors_weights(model, path, prefix="checkpoint", remap=remap)

    torch.testing.assert_close(model.projection.weight, source.transpose(0, 1))


def test_missing_checkpoint_key_is_named_in_key_error(tmp_path):
    model = _ProjectionModel()
    path = tmp_path / "weights.safetensors"
    save_file({"unrelated": torch.tensor([1.0])}, str(path))

    with pytest.raises(KeyError) as error:
        load_safetensors_weights(model, path)

    assert "projection.weight" in str(error.value)


def test_shape_mismatch_names_target_and_does_not_broadcast(tmp_path):
    model = _ProjectionModel()
    original = model.projection.weight.detach().clone()
    path = tmp_path / "weights.safetensors"
    save_file({"projection.weight": torch.tensor([[8.0, 9.0]])}, str(path))

    with pytest.raises(ValueError) as error:
        load_safetensors_weights(model, path)

    assert "projection.weight" in str(error.value)
    torch.testing.assert_close(model.projection.weight, original)
