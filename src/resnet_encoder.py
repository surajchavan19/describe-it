"""ResNet-18 encoder for Describe-It (Omkar).

Written from scratch, but every parameter name matches torchvision's resnet18,
so ImageNet weights load with load_state_dict (only fc.* is dropped).

Input : (B, 3, 224, 224), normalized with ImageNet mean/std (the dataloader already does this)
Output: (B, 49, 512)  -> the 7x7 final feature map, flattened into 49 tokens
"""
import torch
import torch.nn as nn


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.downsample = None
        if stride != 1 or in_ch != out_ch:
            # names downsample.0 / downsample.1 match torchvision
            self.downsample = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x):
        identity = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


def _make_layer(in_ch, out_ch, stride):
    return nn.Sequential(BasicBlock(in_ch, out_ch, stride), BasicBlock(out_ch, out_ch, 1))


class ResNet18Encoder(nn.Module):
    out_dim = 512   # D_enc
    num_tokens = 49  # N

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        self.layer1 = _make_layer(64, 64, 1)
        self.layer2 = _make_layer(64, 128, 2)
        self.layer3 = _make_layer(128, 256, 2)
        self.layer4 = _make_layer(256, 512, 2)
        self._init_weights()

    def _init_weights(self):
        # same init torchvision uses for training from scratch
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        # zero-init the last BN in each block: helps from-scratch training
        for m in self.modules():
            if isinstance(m, BasicBlock):
                nn.init.zeros_(m.bn2.weight)

    def feature_map(self, x):
        """(B,3,224,224) -> (B,512,7,7). Used by Grad-CAM later."""
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        return self.layer4(x)

    def forward(self, x):
        f = self.feature_map(x)                 # (B,512,7,7)
        return f.flatten(2).transpose(1, 2)     # (B,49,512)

    @classmethod
    def from_pretrained(cls):
        """Build the encoder and load torchvision ImageNet weights (IMAGENET1K_V1)."""
        from torchvision.models import resnet18, ResNet18_Weights
        enc = cls()
        sd = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).state_dict()
        sd = {k: v for k, v in sd.items() if not k.startswith("fc.")}
        enc.load_state_dict(sd, strict=True)  # strict: every name and shape must match
        return enc


if __name__ == "__main__":
    enc = ResNet18Encoder()
    print("params (M):", sum(p.numel() for p in enc.parameters()) / 1e6)
    print("out:", tuple(enc(torch.randn(2, 3, 224, 224)).shape))  # (2, 49, 512)
    try:
        ResNet18Encoder.from_pretrained()
        print("pretrained weights loaded with strict=True")
    except Exception as e:  # no internet / no torchvision
        print("pretrained load skipped:", e)
