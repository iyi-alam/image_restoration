import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat #type:ignore
from timm.models.layers import DropPath, to_2tuple, trunc_normal_ #type: ignore
import math

# Input Projection
class InputProj(nn.Module):
    def __init__(self, in_channel=3, out_channel=64, kernel_size=3, stride=1, norm_layer=None,act_layer=nn.LeakyReLU):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_channel, out_channel, kernel_size=3, stride=stride, padding=kernel_size//2),
            act_layer(inplace=True)
        )
        if norm_layer is not None:
            self.norm = norm_layer(out_channel)
        else:
            self.norm = None
        self.in_channel = in_channel
        self.out_channel = out_channel

    def forward(self, x):
        B, C, H, W = x.shape
        #print('BCHW: ', B, C, H, W)
        x = self.proj(x).flatten(2).transpose(1, 2).contiguous()  # B H*W C
        #print('flattened x shape: ', x.shape)
        if self.norm is not None:
            x = self.norm(x)
        return x

# Output Projection
class OutputProj(nn.Module):
    def __init__(self, in_channel=64, out_channel=3, kernel_size=3, stride=1, norm_layer=None,act_layer=nn.LeakyReLU):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_channel, out_channel, kernel_size=3, stride=stride, padding=kernel_size//2),
            act_layer(inplace= True)
        )
        # if act_layer is not None:
        #     self.proj.add_module(act_layer(inplace=True))
        if norm_layer is not None:
            self.norm = norm_layer(out_channel)
        else:
            self.norm = None
        self.in_channel = in_channel
        self.out_channel = out_channel

    def forward(self, x):
        B, L, C = x.shape
        H = int(math.sqrt(L))
        W = int(math.sqrt(L))
        x = x.transpose(1, 2).view(B, C, H, W)
        x = self.proj(x)
        if self.norm is not None:
            x = self.norm(x)
        return x

def window_partition(x, win_size, dilation_rate=1):
        B, H, W, C = x.shape
        if dilation_rate !=1:
            x = x.permute(0,3,1,2) # B, C, H, W
            assert type(dilation_rate) is int, 'dilation_rate should be a int'
            x = F.unfold(x, kernel_size=win_size,dilation=dilation_rate,padding=4*(dilation_rate-1),stride=win_size) # B, C*Wh*Ww, H/Wh*W/Ww
            windows = x.permute(0,2,1).contiguous().view(-1, C, win_size, win_size) # B' ,C ,Wh ,Ww
            windows = windows.permute(0,2,3,1).contiguous() # B' ,Wh ,Ww ,C
        else:
            x = x.view(B, H // win_size, win_size, W // win_size, win_size, C)
            #print('Reshaped x: ', x.shape)
            windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, win_size, win_size, C) # B' ,Wh ,Ww ,C
        return windows

def window_reverse(windows, win_size, H, W, dilation_rate=1):
    # B' ,Wh ,Ww ,C
    B = int(windows.shape[0] / (H * W / win_size / win_size))
    x = windows.view(B, H // win_size, W // win_size, win_size, win_size, -1)
    if dilation_rate !=1:
        x = windows.permute(0,5,3,4,1,2).contiguous() # B, C*Wh*Ww, H/Wh*W/Ww
        x = F.fold(x, (H, W), kernel_size=win_size, dilation=dilation_rate, padding=4*(dilation_rate-1),stride=win_size)
    else:
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x

class MSA(nn.Module):
    def __init__(self, embed_dim, num_heads, attn_dropout):
        super().__init__()

        self.multi_head_self_attn = nn.MultiheadAttention(embed_dim = embed_dim, num_heads = num_heads,
                                                          dropout = attn_dropout, batch_first= True)
        self.layernorm = nn.LayerNorm(normalized_shape= embed_dim)

    def forward(self, x):
        x = self.layernorm(x)
        x, _ = self.multi_head_self_attn(query = x, key = x, value = x, need_weights = False) # it returns both attn output and attn weights
        return x


class LeFF(nn.Module):
    def __init__(self, dim=32, hidden_dim=128, act_layer=nn.GELU,drop = 0., use_eca=False):
        super().__init__()
        self.linear1 = nn.Sequential(nn.Linear(dim, hidden_dim),
                                act_layer())
        self.dwconv = nn.Sequential(nn.Conv2d(hidden_dim,hidden_dim,groups=hidden_dim,kernel_size=3,stride=1,padding=1),
                        act_layer())
        self.linear2 = nn.Sequential(nn.Linear(hidden_dim, dim))
        self.dim = dim
        self.hidden_dim = hidden_dim
        #self.eca = eca_layer_1d(dim) if use_eca else nn.Identity()

    def forward(self, x):
        # bs x hw x c
        bs, hw, c = x.size()
        hh = int(math.sqrt(hw))

        x = self.linear1(x)

        # spatial restore
        x = rearrange(x, ' b (h w) (c) -> b c h w ', h = hh, w = hh)
        # bs,hidden_dim,32x32

        x = self.dwconv(x)

        # flaten
        x = rearrange(x, ' b c h w -> b (h w) c', h = hh, w = hh)

        x = self.linear2(x)
        #x = self.eca(x)

        return x
    

# Now starts the assembling of the giant that we call non-electrical transformer that consumes
# lots of electricity

class LeWinTransformerBlock(nn.Module):
    def __init__(self, dim,  win_size, num_heads, shift_size = 0, mlp_hidden_dim = None, attn_dropout = 0., mlp_dropout = 0., 
                 act_layer = nn.ReLU, drop_path = 0., modulator = True):
        super(LeWinTransformerBlock, self).__init__()

        self.dim = dim
        if mlp_hidden_dim is None:
            mlp_hidden_dim = 2*dim
        self.win_size = win_size
        self.num_heads = num_heads
        self.attn_dropout = attn_dropout
        self.shift_size = shift_size

        if modulator:
            self.modulator = nn.Embedding(win_size*win_size, dim) # modulator
        else:
            self.modulator = None 
        self.norm = nn.LayerNorm(self.dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.attention = MSA(self.dim, num_heads, attn_dropout = attn_dropout)
        self.mlp = LeFF(self.dim, mlp_hidden_dim,act_layer=act_layer, drop= mlp_dropout)

    def forward(self, x):
        B, L, C = x.shape
        H, W = int(math.sqrt(L)), int(math.sqrt(L))
        skip_input = x
        x = self.norm(x)
        x = x.view(B, H, W, C)

        # partition windows
        x_windows = window_partition(x, self.win_size)  # nW*B, win_size, win_size, C  N*C->C
        x_windows = x_windows.view(-1, self.win_size * self.win_size, C)  # nW*B, win_size*win_size, C

        # with_modulator
        if self.modulator is not None:
            wmsa_in = x_windows + self.modulator.weight
        else:
            wmsa_in = x_windows
        
        attn_out = self.attention(wmsa_in) # shape: B x L x C
        # merge windows
        attn_windows = attn_out.view(-1, self.win_size, self.win_size, C)
        window_restored = window_reverse(attn_windows, self.win_size, H, W)  # B H' W' C

        # reverse cyclic shift
        if self.shift_size > 0:
            shifted_x = torch.roll(window_restored, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            shifted_x = window_restored

        # Pass it through the drop path and linear layer
        # FFN
        x = shifted_x.view(B, H*W, C)
        x = skip_input + self.drop_path(x)
        x = x + self.drop_path(self.mlp(self.norm(x)))

        return x
    
class Downsample(nn.Module):
    def __init__(self, in_dims, out_dims):
        super().__init__()
        self.dwn = nn.Conv2d(in_dims, out_dims, kernel_size= 4, stride = 2, padding = 1)

    def forward(self, x: torch.tensor):
        B, L, C = x.shape
        H, W = int(math.sqrt(L)), int(math.sqrt(L))
        x = x.transpose(1,2).contiguous().view(B, C, H, W)
        x = self.dwn(x)
        x = x.flatten(2).transpose(1,2).contiguous()
        return x


class Upsample(nn.Module):
    def __init__(self, in_dims, out_dims):
        super().__init__()
        self.ups = nn.ConvTranspose2d(in_dims, out_dims, kernel_size= 2, stride = 2)
    
    def forward(self, x):
        B, L, C = x.shape
        H, W = int(math.sqrt(L)), int(math.sqrt(L))
        x = x.transpose(1,2).contiguous().view(B, C, H, W)
        x = self.ups(x)
        x = x.flatten(2).transpose(1,2).contiguous()
        return x


class LewinLayer(nn.Module):
    def __init__(self, dim, num_heads, win_size, mlp_hidden_dim, num_layers, mlp_dropout = 0.0, drop_path = 0.0):
        super().__init__()
        self.lewin = nn.ModuleList([
            LeWinTransformerBlock(dim = dim, win_size= win_size, num_heads = num_heads,
                                  mlp_hidden_dim= mlp_hidden_dim, mlp_dropout= mlp_dropout,
                                  drop_path= drop_path,
                                  shift_size = 0 if (i % 2 == 0) else win_size //2) for i in range(num_layers)
        ])

    def forward(self, x):
        for block in self.lewin:
            x = block(x)
        return x


class Uformer(nn.Module):
    def __init__(self, in_channel = 3, num_layers = [2,2,2,2,2,2,2,2,2], 
                 initial_channels = 32, num_heads = [1,2,4,8,16,16,8,4,2]):
        super().__init__()
        self.input_projection = InputProj(in_channel, out_channel= initial_channels, norm_layer= nn.LayerNorm)
        self.output_projection = OutputProj(in_channel = 2*initial_channels, out_channel=3, kernel_size=3, stride=1) #, norm_layer=nn.LayerNorm)

        self.encoder_0 = LewinLayer(dim = initial_channels, num_heads= num_heads[0], win_size = 8, mlp_hidden_dim= 128,
                                    num_layers= num_layers[0], mlp_dropout= 0.2, drop_path= 0.2)
        self.dwn_0 = Downsample(in_dims= initial_channels, out_dims = initial_channels*2 )

        self.encoder_1 = LewinLayer(dim = initial_channels*2, num_heads= num_heads[1],  win_size = 8,mlp_hidden_dim= 4*initial_channels,
                                    num_layers= num_layers[1], mlp_dropout= 0.2, drop_path= 0.2)
        self.dwn_1 = Downsample(in_dims= 2*initial_channels, out_dims= 4*initial_channels)

        self.encoder_2 = LewinLayer(dim = initial_channels*4, num_heads= num_heads[2],  win_size = 8,mlp_hidden_dim= 8*initial_channels,
                                    num_layers= num_layers[2], mlp_dropout= 0.2, drop_path= 0.2) 
        self.dwn_2 = Downsample(in_dims= 4*initial_channels, out_dims= 8*initial_channels)

        self.encoder_3 = LewinLayer(dim = initial_channels*8, num_heads= num_heads[3],  win_size = 8, mlp_hidden_dim= 8*initial_channels,
                                    num_layers= num_layers[3], mlp_dropout= 0.2, drop_path= 0.2) 
        self.dwn_3 = Downsample(in_dims= 8*initial_channels, out_dims= 16*initial_channels)

        # Bottleneck layer
        self.bootleneck = LewinLayer(dim = initial_channels*16, num_heads= num_heads[4],  win_size = 8,  mlp_hidden_dim= 8*initial_channels,
                                    num_layers= num_layers[4], mlp_dropout= 0.2, drop_path= 0.2)
        
        # Decoder layers
        self.ups_3 = Upsample(in_dims= 16*initial_channels, out_dims= 8*initial_channels)
        self.decoder_3 = LewinLayer(dim = initial_channels*16, num_heads= num_heads[5],  win_size = 8, mlp_hidden_dim= 8*initial_channels,
                                    num_layers= num_layers[5], mlp_dropout= 0.2, drop_path= 0.2)
        
        self.ups_2 = Upsample(in_dims= 16*initial_channels, out_dims= 4*initial_channels)
        self.decoder_2 = LewinLayer(dim = initial_channels*8, num_heads= num_heads[6],  win_size = 8, mlp_hidden_dim= 8*initial_channels,
                                    num_layers= num_layers[6], mlp_dropout= 0.2, drop_path= 0.2)
        
        self.ups_1 = Upsample(in_dims= 8*initial_channels, out_dims= 2*initial_channels)
        self.decoder_1 = LewinLayer(dim = initial_channels*4, num_heads= num_heads[7],  win_size = 8, mlp_hidden_dim= 8*initial_channels,
                                    num_layers= num_layers[7], mlp_dropout= 0.2, drop_path= 0.2)
        
        self.ups_0 = Upsample(in_dims= 4*initial_channels, out_dims= initial_channels)
        self.decoder_0 = LewinLayer(dim = initial_channels*2, num_heads= num_heads[8],  win_size = 8, mlp_hidden_dim= 8*initial_channels,
                                    num_layers= num_layers[8], mlp_dropout= 0.2, drop_path= 0.2)
        

        
    def forward(self, x):
        
        x = self.input_projection(x)
        #print('Input projection shape: ', x.shape)
        conv0 = self.encoder_0(x)
        pool0 = self.dwn_0(conv0)
        #print('encoder and pool 0: ', pool0.shape)
        conv1 = self.encoder_1(pool0)
        pool1 = self.dwn_1(conv1)
        #print('encoder and pool 1: ', pool1.shape)
        conv2 = self.encoder_2(pool1)
        pool2 = self.dwn_2(conv2)
        #print('encoder and pool 2: ', pool2.shape)
        conv3 = self.encoder_3(pool2)
        pool3 = self.dwn_3(conv3)
        #print('encoder and pool 3: ', pool3.shape)

        bottle = self.bootleneck(pool3)
        ups3 = self.ups_3(bottle)
        #print('Bottleneck and ups 3: ', ups3.shape)
        deconv3 = torch.cat((ups3, conv3), dim = -1)
        deconv3 = self.decoder_3(deconv3)
        #print('decoder and pool 3: ', deconv3.shape)

        ups2 = self.ups_2(deconv3)
        deconv2 = torch.cat((ups2, conv2), dim = -1)
        deconv2 = self.decoder_2(deconv2)
        #print('decoder and pool 2: ', deconv2.shape)


        ups1 = self.ups_1(deconv2)
        deconv1 = torch.cat((ups1, conv1), dim = -1)
        deconv1 = self.decoder_1(deconv1)
        #print('decoder and pool 1: ', deconv1.shape)

        ups0 = self.ups_0(deconv1)
        deconv0 = torch.cat((ups0, conv0), dim = -1)
        deconv0 = self.decoder_0(deconv0)

        y = self.output_projection(deconv0)

        return y


class Uformer_Ablation(nn.Module):
    def __init__(self, in_channel = 3, num_layers = [2,2,2,2,2,2,2,2,2], 
                 initial_channels = 32, num_heads = [1,2,4,8,16,16,8,4,2]):
        super().__init__()
        self.input_projection = InputProj(in_channel, out_channel= initial_channels, norm_layer= nn.LayerNorm)
        self.output_projection = OutputProj(in_channel = 2*initial_channels, out_channel=3, kernel_size=3, stride=1) #, norm_layer=nn.LayerNorm)

        self.encoder_0 = LewinLayer(dim = initial_channels, num_heads= num_heads[0], win_size = 8, mlp_hidden_dim= 128,
                                    num_layers= num_layers[0], mlp_dropout= 0.2, drop_path= 0.2)
        self.dwn_0 = Downsample(in_dims= initial_channels, out_dims = initial_channels*2 )

        self.encoder_1 = LewinLayer(dim = initial_channels*2, num_heads= num_heads[1],  win_size = 8,mlp_hidden_dim= 4*initial_channels,
                                    num_layers= num_layers[1], mlp_dropout= 0.2, drop_path= 0.2)
        self.dwn_1 = Downsample(in_dims= 2*initial_channels, out_dims= 4*initial_channels)

        self.encoder_2 = LewinLayer(dim = initial_channels*4, num_heads= num_heads[2],  win_size = 8,mlp_hidden_dim= 8*initial_channels,
                                    num_layers= num_layers[2], mlp_dropout= 0.2, drop_path= 0.2) 
        self.dwn_2 = Downsample(in_dims= 4*initial_channels, out_dims= 8*initial_channels)

        self.encoder_3 = LewinLayer(dim = initial_channels*8, num_heads= num_heads[3],  win_size = 8, mlp_hidden_dim= 8*initial_channels,
                                    num_layers= num_layers[3], mlp_dropout= 0.2, drop_path= 0.2) 
        self.dwn_3 = Downsample(in_dims= 8*initial_channels, out_dims= 16*initial_channels)

        # Bottleneck layer
        self.bootleneck = LewinLayer(dim = initial_channels*16, num_heads= num_heads[4],  win_size = 8,  mlp_hidden_dim= 8*initial_channels,
                                    num_layers= num_layers[4], mlp_dropout= 0.2, drop_path= 0.2)
        
        # Decoder layers
        self.ups_3 = Upsample(in_dims= 16*initial_channels, out_dims= 8*initial_channels)
        self.decoder_3 = LewinLayer(dim = initial_channels*16, num_heads= num_heads[5],  win_size = 8, mlp_hidden_dim= 8*initial_channels,
                                    num_layers= num_layers[5], mlp_dropout= 0.2, drop_path= 0.2)
        
        self.ups_2 = Upsample(in_dims= 16*initial_channels, out_dims= 4*initial_channels)
        self.decoder_2 = LewinLayer(dim = initial_channels*8, num_heads= num_heads[6],  win_size = 8, mlp_hidden_dim= 8*initial_channels,
                                    num_layers= num_layers[6], mlp_dropout= 0.2, drop_path= 0.2)
        
        self.ups_1 = Upsample(in_dims= 8*initial_channels, out_dims= 2*initial_channels)
        self.decoder_1 = LewinLayer(dim = initial_channels*4, num_heads= num_heads[7],  win_size = 8, mlp_hidden_dim= 8*initial_channels,
                                    num_layers= num_layers[7], mlp_dropout= 0.2, drop_path= 0.2)
        
        self.ups_0 = Upsample(in_dims= 4*initial_channels, out_dims= initial_channels)
        self.decoder_0 = LewinLayer(dim = initial_channels*2, num_heads= num_heads[8],  win_size = 8, mlp_hidden_dim= 8*initial_channels,
                                    num_layers= num_layers[8], mlp_dropout= 0.2, drop_path= 0.2)
        

        
    def forward(self, x):
        
        x = self.input_projection(x)
        #print('Input projection shape: ', x.shape)
        conv0 = self.encoder_0(x)
        pool0 = self.dwn_0(conv0)
        #print('encoder and pool 0: ', pool0.shape)
        conv1 = self.encoder_1(pool0)
        pool1 = self.dwn_1(conv1)
        #print('encoder and pool 1: ', pool1.shape)
        conv2 = self.encoder_2(pool1)
        pool2 = self.dwn_2(conv2)
        #print('encoder and pool 2: ', pool2.shape)
        conv3 = self.encoder_3(pool2)
        pool3 = self.dwn_3(conv3)
        #print('encoder and pool 3: ', pool3.shape)

        bottle = self.bootleneck(pool3)
        ups3 = self.ups_3(bottle)
        #print('Bottleneck and ups 3: ', ups3.shape)
        deconv3 = torch.cat((ups3, conv3), dim = -1)
        deconv3 = self.decoder_3(deconv3)
        #print('decoder and pool 3: ', deconv3.shape)

        ups2 = self.ups_2(deconv3)
        deconv2 = torch.cat((ups2, conv2), dim = -1)
        deconv2 = self.decoder_2(deconv2)
        #print('decoder and pool 2: ', deconv2.shape)


        ups1 = self.ups_1(deconv2)
        deconv1 = torch.cat((ups1, conv1), dim = -1)
        deconv1 = self.decoder_1(deconv1)
        #print('decoder and pool 1: ', deconv1.shape)

        ups0 = self.ups_0(deconv1)
        deconv0 = torch.cat((ups0, conv0), dim = -1)
        deconv0 = self.decoder_0(deconv0)

        y = self.output_projection(deconv0)

        return y+x


if __name__ == '__main__':
    projection = InputProj()
    #B, H, W, C = 8, 256, 256, 64
    device = torch.device('cuda:7' if torch.cuda.is_available() else 'cpu')
    #device = torch.device('cpu')
    x = torch.rand(size = (8, 3, 256, 256)).to(device)

    model = Uformer().to(device)
    y = model(x)
    print('Output shape: ', y.shape)


    