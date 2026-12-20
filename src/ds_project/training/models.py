from torch import nn


def build_model(
    model_type: str, num_classes: int, channels: list[int] | None = None
) -> nn.Sequential:
    if model_type == "linear":
        return nn.Sequential(nn.Flatten(), nn.Linear(3 * 32 * 32, num_classes))
    if model_type != "simple_cnn" or channels is None:
        raise ValueError("Expected linear or simple_cnn with two channel sizes")
    first, second = channels
    return nn.Sequential(
        nn.Conv2d(3, first, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(first, second, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(second * 8 * 8, num_classes),
    )
