import torch
from torch import nn


class MyAwesomeModel(nn.Module):
    def __init__(self, hidden_layers_nodes: list = [1, 32, 64, 128], dropout: float = 0.5) -> None:
        super().__init__()
        self.conv_layers = nn.ModuleList()
        for i in range(len(hidden_layers_nodes) - 1):
            self.conv_layers.append(nn.Conv2d(hidden_layers_nodes[i], hidden_layers_nodes[i + 1], 3, 1))
        # self.conv1 = nn.Conv2d(1, 32, 3, 1)
        # self.conv2 = nn.Conv2d(32, 64, 3, 1)
        # self.conv3 = nn.Conv2d(64, 128, 3, 1)
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_layers_nodes[-1], 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for conv_layer in self.conv_layers:
            x = torch.relu(conv_layer(x))
            x = torch.max_pool2d(x, 2, 2)
        # x = torch.relu(self.conv1(x))
        # x = torch.max_pool2d(x, 2, 2)
        # x = torch.relu(self.conv2(x))
        # x = torch.max_pool2d(x, 2, 2)
        # x = torch.relu(self.conv3(x))
        # x = torch.max_pool2d(x, 2, 2)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        return self.fc1(x)


if __name__ == "__main__":
    model = MyAwesomeModel()
    print(f"Model architecture: {model}")
    print(f"Number of parameters: {sum(p.numel() for p in model.parameters())}")

    dummy_input = torch.randn(1, 1, 28, 28)
    output = model(dummy_input)
    print(f"Output shape: {output.shape}")