"""
=============================================
 Attention U-Net VGG16 — REGULARIZED
=============================================

Same as unfrozen version but adds:
    - Dropout after each encoder block (encoder_dropout)
    - Decoder dropout as before

Usage with train_attention_regularized.py
"""

import torch
import torch.nn as nn
import torchvision.models as models


class AttentionGate(nn.Module):
    def __init__(self, F_g, F_l, F_int):
        super(AttentionGate, self).__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, bias=True),
            nn.BatchNorm2d(F_int),
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, bias=True),
            nn.BatchNorm2d(F_int),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        combined = self.relu(g1 + x1)
        attn = self.psi(combined)
        attended = x * attn
        return attended


class DecoderBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels,
                 num_convs=3, dropout_rate=0.5):
        super(DecoderBlock, self).__init__()
        self.upsample = nn.ConvTranspose2d(
            in_channels=in_channels, out_channels=out_channels,
            kernel_size=3, stride=2, padding=1, output_padding=1,
        )
        self.attention = AttentionGate(
            F_g=out_channels, F_l=skip_channels,
            F_int=skip_channels // 2,
        )
        self.dropout = nn.Dropout2d(p=dropout_rate)
        conv_layers = []
        first_conv_in = out_channels + skip_channels
        for i in range(num_convs):
            in_ch = first_conv_in if i == 0 else out_channels
            conv_layers.append(
                nn.Conv2d(in_ch, out_channels, kernel_size=3, stride=1, padding=1)
            )
            conv_layers.append(nn.ReLU(inplace=True))
        self.convs = nn.Sequential(*conv_layers)

    def forward(self, x, skip):
        x = self.upsample(x)
        skip = self.attention(g=x, x=skip)
        x = torch.cat([x, skip], dim=1)
        x = self.dropout(x)
        x = self.convs(x)
        return x


class UNetVGG16(nn.Module):
    """
    Attention U-Net with VGG16 encoder — REGULARIZED.

    Adds dropout after encoder blocks to reduce overfitting
    when the encoder is unfrozen.

    Parameters
    ----------
    dropout_rate : float
        Dropout rate for decoder blocks.
    encoder_dropout : float
        Dropout rate applied after each encoder block.
        Only active during training. Default 0.1.
    pretrained : bool
        Whether to use pretrained VGG16 weights.
    freeze_encoder : bool
        If True, freeze encoder weights.
    """

    def __init__(self, dropout_rate=0.3, encoder_dropout=0.1,
                 pretrained=True, freeze_encoder=False):
        super(UNetVGG16, self).__init__()

        if pretrained:
            vgg16 = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
        else:
            vgg16 = models.vgg16(weights=None)

        features = list(vgg16.features.children())

        self.enc_block1 = nn.Sequential(*features[0:4])
        self.enc_pool1 = features[4]
        self.enc_block2 = nn.Sequential(*features[5:9])
        self.enc_pool2 = features[9]
        self.enc_block3 = nn.Sequential(*features[10:16])
        self.enc_pool3 = features[16]
        self.enc_block4 = nn.Sequential(*features[17:23])
        self.enc_pool4 = features[23]
        self.enc_block5 = nn.Sequential(*features[24:30])
        self.enc_pool5 = features[30]

        # Encoder dropout — light regularization on encoder features
        self.enc_dropout = nn.Dropout2d(p=encoder_dropout)

        if freeze_encoder:
            for name, param in self.named_parameters():
                if name.startswith("enc_"):
                    param.requires_grad = False

        # Decoder
        self.dec_block5 = DecoderBlock(512, 512, 512, num_convs=3, dropout_rate=dropout_rate)
        self.dec_block4 = DecoderBlock(512, 512, 512, num_convs=3, dropout_rate=dropout_rate)
        self.dec_block3 = DecoderBlock(512, 256, 256, num_convs=3, dropout_rate=dropout_rate)
        self.dec_block2 = DecoderBlock(256, 128, 128, num_convs=2, dropout_rate=dropout_rate)
        self.dec_block1 = DecoderBlock(128, 64, 64, num_convs=2, dropout_rate=dropout_rate)

        self.final_conv = nn.Conv2d(64, 1, kernel_size=3, stride=1, padding=1)
        self.sigmoid = nn.Sigmoid()

    def get_encoder_params(self):
        encoder_names = ["enc_block1", "enc_pool1", "enc_block2", "enc_pool2",
                         "enc_block3", "enc_pool3", "enc_block4", "enc_pool4",
                         "enc_block5", "enc_pool5"]
        params = []
        for name, param in self.named_parameters():
            for enc_name in encoder_names:
                if name.startswith(enc_name):
                    params.append(param)
                    break
        return params

    def get_decoder_params(self):
        encoder_names = ["enc_block1", "enc_pool1", "enc_block2", "enc_pool2",
                         "enc_block3", "enc_pool3", "enc_block4", "enc_pool4",
                         "enc_block5", "enc_pool5"]
        params = []
        for name, param in self.named_parameters():
            is_encoder = False
            for enc_name in encoder_names:
                if name.startswith(enc_name):
                    is_encoder = True
                    break
            if not is_encoder:
                params.append(param)
        return params

    def forward(self, x):
        # Encoder with dropout after each block
        enc1 = self.enc_dropout(self.enc_block1(x))
        enc2 = self.enc_dropout(self.enc_block2(self.enc_pool1(enc1)))
        enc3 = self.enc_dropout(self.enc_block3(self.enc_pool2(enc2)))
        enc4 = self.enc_dropout(self.enc_block4(self.enc_pool3(enc3)))
        enc5 = self.enc_dropout(self.enc_block5(self.enc_pool4(enc4)))

        # Decoder
        bottleneck = self.enc_pool5(enc5)
        d5 = self.dec_block5(bottleneck, enc5)
        d4 = self.dec_block4(d5, enc4)
        d3 = self.dec_block3(d4, enc3)
        d2 = self.dec_block2(d3, enc2)
        d1 = self.dec_block1(d2, enc1)

        output = self.sigmoid(self.final_conv(d1))
        return output
