"""Model definitions used across the tasks."""
import torch
import torch.nn as nn


class MLP(nn.Module):
    """Multi-layer perceptron: the 32x32x3 image is flattened into a vector of 3072 values."""

    def __init__(self, hidden=(1024, 512), dropout=0.0, n_classes=10):
        super().__init__()
        layers = [nn.Flatten()]
        d = 3 * 32 * 32
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

    def first_layer_weights(self):
        return self.net[1].weight  # shape (hidden_1, 3072)


def conv_bn(c_in, c_out, k=3):
    return nn.Sequential(nn.Conv2d(c_in, c_out, k, padding=k // 2, bias=False),
                         nn.BatchNorm2d(c_out), nn.ReLU())


class CNN(nn.Module):
    """CNN with 4 convolutional layers and 2 fully connected layers (6 learnable layers).

    The first layer uses 5x5 kernels (they are easier to visualize than 3x3), the others use 3x3.
    Spatial size: 32 -> 16 -> 8 -> 4.
    """

    def __init__(self, c=32, fc=256, dropout=0.0, n_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            conv_bn(3, c, 5), conv_bn(c, c), nn.MaxPool2d(2),
            conv_bn(c, 2 * c), nn.MaxPool2d(2),
            conv_bn(2 * c, 4 * c), nn.MaxPool2d(2))
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(dropout), nn.Linear(4 * c * 4 * 4, fc), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(fc, n_classes))

    def forward(self, x):
        return self.classifier(self.features(x))

    def conv_layers(self):
        """The four conv blocks, in order (used to show feature maps)."""
        return [self.features[0], self.features[1], self.features[3], self.features[5]]


class LargeCNN(nn.Module):
    """Larger VGG-style CNN for the overfitting task: 3 blocks of 2 conv layers + 3 fully connected layers.

    Dropout: rate p before each hidden fully connected layer and p/2 after each conv block.
    """

    def __init__(self, c=64, fc=1024, dropout=0.0, n_classes=10):
        super().__init__()

        def block(c_in, c_out):
            return [conv_bn(c_in, c_out), conv_bn(c_out, c_out), nn.MaxPool2d(2), nn.Dropout(dropout / 2)]

        self.features = nn.Sequential(*block(3, c), *block(c, 2 * c), *block(2 * c, 4 * c))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(4 * c * 4 * 4, fc), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(fc, fc // 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(fc // 2, n_classes))

    def forward(self, x):
        return self.classifier(self.features(x))


class MixerBlock(nn.Module):
    """MLP-Mixer block. The token-mixing MLP mixes information across spatial positions (global),
    and the channel-mixing MLP mixes information across channels at each position."""

    def __init__(self, n_tokens, dim, token_hidden, channel_hidden, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.token_mlp = nn.Sequential(nn.Linear(n_tokens, token_hidden), nn.GELU(), nn.Dropout(dropout),
                                       nn.Linear(token_hidden, n_tokens))
        self.norm2 = nn.LayerNorm(dim)
        self.channel_mlp = nn.Sequential(nn.Linear(dim, channel_hidden), nn.GELU(), nn.Dropout(dropout),
                                         nn.Linear(channel_hidden, dim))

    def forward(self, x):                                   # x: (B, tokens, dim)
        y = self.norm1(x).transpose(1, 2)                   # (B, dim, tokens)
        x = x + self.token_mlp(y).transpose(1, 2)           # mix across positions
        x = x + self.channel_mlp(self.norm2(x))             # mix across channels
        return x


class HybridCNNMixer(nn.Module):
    """Hybrid network (Task 4): a CNN feature extractor followed by patch-based MLP (Mixer) blocks.

    1. CNN stem (3 conv layers, 2 poolings): 32x32x3 image -> 8x8 grid of 2c-dimensional local features.
    2. Each of the 64 grid cells is treated as a patch token.
    3. Mixer blocks: token-mixing MLPs give every position a global receptive field in one step,
       channel-mixing MLPs combine features at each position.
    4. Global average pooling over tokens + linear classifier.
    n_blocks=0 gives the "CNN stem only" ablation.
    """

    def __init__(self, c=64, n_blocks=4, dropout=0.1, n_classes=10):
        super().__init__()
        dim = 2 * c
        self.stem = nn.Sequential(conv_bn(3, c, 5), conv_bn(c, c), nn.MaxPool2d(2),
                                  conv_bn(c, dim), nn.MaxPool2d(2))
        self.blocks = nn.Sequential(*[MixerBlock(64, dim, 128, 2 * dim, dropout) for _ in range(n_blocks)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, n_classes)

    def forward(self, x):
        f = self.stem(x)                        # (B, dim, 8, 8)
        t = f.flatten(2).transpose(1, 2)        # (B, 64 tokens, dim)
        t = self.blocks(t)
        return self.head(self.norm(t).mean(1))
