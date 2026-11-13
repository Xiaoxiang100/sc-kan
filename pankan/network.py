"""PanKAN: independent two-branch feature extraction and conditional fusion."""
import torch
from torch import nn
import torch.nn.functional as F
from .blocks import (HinResBlock, ConvFuse, GDFNFeatureBlock,
                     KANChannelAttentionBlock, Refine, ResnetBlock, SelfAttention,
                     Downsample, Upsample, KANFiLMInjection, CondInjection,
                     LocalKANCompatibilityCondInjection, FastAttnCondInjection)


class FeatureBlock(nn.Module):
    def __init__(self, calibrate=False):
        super().__init__()
        self.gdfn = GDFNFeatureBlock(32, 2.66)
        self.cab = KANChannelAttentionBlock(32) if calibrate else nn.Identity()

    def forward(self, x):
        return self.cab(self.gdfn(x))


class InjectionBlock(nn.Module):
    """Condition interaction, residual processing, optional deepest self-attention."""
    def __init__(self, dim, encoder=True, resolution=8, conditioned=True, attention=False):
        super().__init__()
        self.with_condition = conditioned
        self.res_block = ResnetBlock(32 if conditioned else dim, 32, dropout=0.2, norm_groups=1)
        self.attention = SelfAttention(32, heads=8, norm_groups=1) if attention else nn.Identity()
        if conditioned:
            if encoder:
                self.condition = (KANFiLMInjection(dim, 5, hidden_dim=32) if resolution in (16,8)
                                  else CondInjection(dim, 5, hidden_dim=32, groups=1))
            else:
                self.condition = (LocalKANCompatibilityCondInjection(dim, 5, dim_out=32) if resolution in (16,8)
                                  else FastAttnCondInjection(dim,5,qkv_dim=dim,dim_out=32,groups=1,heads=8,drop_path_probability=0.2))

    def forward(self, x, condition=None):
        if self.with_condition:
            condition = F.interpolate(condition, size=x.shape[-2:], mode='bilinear', align_corners=False)
            x = self.condition(x, condition)
        return self.attention(self.res_block(x))


class ConditionalInjection(nn.Module):
    """Fixed five-scale 128/64/32/16/8 conditional injection path."""
    def __init__(self):
        super().__init__()
        downs = [nn.Conv2d(32,32,3,padding=1)]
        for resolution in (128,64,32,16,8):
            downs.append(InjectionBlock(32,resolution=resolution,attention=resolution==8))
            if resolution!=8:
                downs.append(Downsample(32))
        self.downs = nn.ModuleList(downs)
        self.middle = nn.ModuleList([
            InjectionBlock(32,conditioned=False,attention=True),
            InjectionBlock(32,conditioned=False,attention=False)])
        ups=[]
        for resolution in (8,16,32,64,128):
            ups.extend([InjectionBlock(64,encoder=False,resolution=resolution,attention=resolution==8) for _ in range(2)])
            if resolution!=128:
                ups.append(Upsample(32))
        self.ups = nn.ModuleList(ups)

    def forward(self,x,condition):
        skips=[]
        for layer in self.downs:
            x=layer(x,condition) if isinstance(layer,InjectionBlock) else layer(x)
            skips.append(x)
        for layer in self.middle:
            x=layer(x)
        for layer in self.ups:
            x=layer(torch.cat((x,skips.pop()),1),condition) if isinstance(layer,InjectionBlock) else layer(x)
        assert not skips
        return x


class PanKAN(nn.Module):
    """Four-band x4 model. Historical tensor keys are retained for exact loading."""
    def __init__(self):
        super().__init__()
        self.pan_encoder=nn.Sequential(nn.Conv2d(1,32,3,1,1),*(HinResBlock(32,32) for _ in range(3)))
        self.ms_encoder=nn.Sequential(nn.Conv2d(4,32,3,1,1),*(HinResBlock(32,32) for _ in range(3)))
        self.pan_feature_extraction=nn.Sequential(*(FeatureBlock(i==7) for i in range(8)))
        self.ms_feature_extraction=nn.Sequential(*(FeatureBlock(i==7) for i in range(8)))
        self.deep_fusion=nn.ModuleList(ConvFuse(64,32) for _ in range(5))
        self.output=Refine(32,4)
        self.conditional_unet=ConditionalInjection()

    def forward(self,ms,bms,pan):
        ms_up=F.interpolate(ms,scale_factor=4,mode='nearest')
        condition=torch.cat((ms_up,pan),1)
        x=self.ms_feature_extraction(self.ms_encoder(ms_up))
        p=self.pan_feature_extraction(self.pan_encoder(pan))
        x=self.conditional_unet(x,condition)
        for fusion in self.deep_fusion:
            x=fusion(x,p)
        return self.output(x)+ms_up
