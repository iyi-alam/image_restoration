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
    def __init__(self, embed_dim, num_heads, attn_dropout, qkv_same = True):
        super().__init__()

        self.multi_head_self_attn = nn.MultiheadAttention(embed_dim = embed_dim, num_heads = num_heads,
                                                          dropout = attn_dropout, batch_first= True)
        self.layernorm = nn.LayerNorm(normalized_shape= embed_dim)
        self.qkv_same = qkv_same

    def forward(self, x):
        '''
        If self.qkv_same is False, then x must be tuple of q, k, v
        ''' 
        if self.qkv_same:
            x = self.layernorm(x)
            x, _ = self.multi_head_self_attn(query = x, key = x, value = x, need_weights = False) # it returns both attn output and attn weights
        else:
            q, k, v = self.layernorm(x[0]), self.layernorm(x[1]), self.layernorm(x[2])
            x, _ = self.multi_head_self_attn(query = q, key = k, value = v, need_weights = False)
        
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


class SobelFilter(nn.Module):
    def __init__(self, in_channel, out_channel):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(1.0), requires_grad= True)#.to(device)
        
        # Initialize with Sobel kernels
        sobel_x = torch.tensor([[-1, 0, 1],
                                [-2, 0, 2],
                                [-1, 0, 1]], dtype=torch.float32)
        
        sobel_y = torch.tensor([[-1, -2, -1],
                                [ 0,  0,  0],
                                [ 1,  2,  1]], dtype=torch.float32)
        
        sobel = (sobel_x + sobel_y)/2.0
        self.sobel = nn.Parameter(sobel, requires_grad = False)
        #print(self.sobel.device)
        self.in_channel = in_channel
        self.out_channel = out_channel

    def forward(self, x):
        #breakpoint()
        sobel = self.alpha * self.sobel
        sobel_kernel = sobel.repeat(self.out_channel, self.in_channel, 1, 1)
        y = F.conv2d(x, sobel_kernel, stride = 1, padding = 1)
        return y



def SobelProject(x):
    # x: (B, C, H, W) ---> (B, H*W, C)
    x = x.flatten(2).transpose(1,2).contiguous()
    return x

class SobelDownsample(nn.Module):
    def __init__(self, downsize):
        super().__init__()
        self.downsize = downsize
    
    def forward(self, x):
        # x: (B, C, H, W) ----> (B, 2C, H/2, W/2)
        x = F.interpolate(
        x,
        size= self.downsize,
        #scale_factor=scale_factor,
        mode='nearest'
        )

        # Reapeat channels
        x = x.repeat(1, 2, 1, 1)
        return x

class ScaleFusion(nn.Module):
    def __init__(self, channels_1, channels_2, channels_3, model_dim,  win_size, num_heads, 
                 shift_size = 0, mlp_hidden_dim = None, attn_dropout = 0., mlp_dropout = 0., 
                 act_layer = nn.ReLU, drop_path = 0., modulator = True):
        super(ScaleFusion, self).__init__()
        self.ups2 = nn.Upsample(scale_factor= 2, mode = 'bilinear')
        self.ups3 = nn.Upsample(scale_factor= 4, mode = 'bilinear')
        self.channel_adjust2 = nn.Conv2d(channels_2, channels_1, 1)
        self.channel_adjust3 = nn.Conv2d(channels_3, channels_1, 1)
        self.pointconv_q = nn.Conv2d(channels_1, channels_1, 1, bias = False)
        self.depthconv_q = nn.Conv2d(channels_1, channels_1, 3, 1, 1, bias = False)
        self.pointconv_k = nn.Conv2d(channels_1, channels_1, 1, bias = False)
        self.depthconv_k = nn.Conv2d(channels_1, channels_1, 3, 1, 1, bias = False)
        self.pointconv_v = nn.Conv2d(channels_1, channels_1, 1, bias = False)
        self.depthconv_v = nn.Conv2d(channels_1, channels_1, 3, 1, 1, bias = False)
        self.channel_rev_adjust2 = nn.Conv2d(channels_1, channels_2, 1)
        self.channel_rev_adjust3 = nn.Conv2d(channels_1, channels_3, 1)

        self.dim = model_dim
        if mlp_hidden_dim is None:
            mlp_hidden_dim = 2*model_dim
        self.win_size = win_size
        self.num_heads = num_heads
        self.attn_dropout = attn_dropout
        self.shift_size = shift_size

        if modulator:
            self.modulator = nn.Embedding(win_size*win_size, model_dim) # modulator
        else:
            self.modulator = None 
        self.norm = nn.LayerNorm(self.dim//3)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.attention = MSA(self.dim, num_heads, attn_dropout = attn_dropout, qkv_same= False)
        self.mlp = LeFF(self.dim//3, mlp_hidden_dim//3,act_layer=act_layer, drop= mlp_dropout)


    def tokenToImage(self, x):
        B, L, C = x.shape
        H, W = int(math.sqrt(L)), int(math.sqrt(L))
        x = torch.permute(x, dims = (0,2,1)).contiguous().view(-1, C, H, W)
        return x
    
    def imageToTokens(self, x):
        B, C, H, W = x.shape
        return torch.permute(x, dims = (0,2,3,1)).contiguous().view(-1, H*W, C)
    
    def LinearFFN(self, x, skip_x):
        B, H, W, C = x.shape
        x = x.view(B, H*W, C)
        skip_x = skip_x.view(B, H*W, C)
        x = skip_x + self.drop_path(x)
        x = x + self.drop_path(self.mlp(self.norm(x)))
        return x

    def Interpolate(self, x, scale):
        return F.interpolate(x, scale_factor= scale, mode = 'bilinear')

    def convproject(self, f1, f2, f3):


        # Do convolution projection
        q1 = self.depthconv_q(self.pointconv_q(f1))
        q2 = self.depthconv_q(self.pointconv_q(f2))
        q3 = self.depthconv_q(self.pointconv_q(f3))

        k1 = self.depthconv_k(self.pointconv_k(f1))
        k2 = self.depthconv_k(self.pointconv_k(f2))
        k3 = self.depthconv_k(self.pointconv_k(f3))

        v1 = self.depthconv_v(self.pointconv_v(f1))
        v2 = self.depthconv_v(self.pointconv_v(f2))
        v3 = self.depthconv_v(self.pointconv_v(f3))

        q = torch.cat((q1, q2, q3), dim = 1)
        k = torch.cat((k1, k2, k3), dim = 1)
        v = torch.cat((v1, v2, v3), dim = 1)

        return q, k, v


    def windowproject(self, x):
        B, C, H, W = x.shape
        x =x.view(B, H, W, C)
        # partition windows
        x_windows = window_partition(x, self.win_size)  # nW*B, win_size, win_size, C  N*C->C
        x_windows = x_windows.view(-1, self.win_size * self.win_size, x_windows.shape[-1])  # nW*B, win_size*win_size, C
        return x_windows
        
    def forward(self, f1, f2, f3):

        f1 = self.tokenToImage(f1)
        f2 = self.tokenToImage(f2)
        f3 = self.tokenToImage(f3)

        # upsample the features from deep encoders
        f2 = self.ups2(f2)
        f3 = self.ups3(f3)
        f2 = self.channel_adjust2(f2)
        f3 = self.channel_adjust3(f3)

        #print('f1, f2, f3 Shape: ', f1.shape, f2.shape, f3.shape)

        # Get query, key and value vectors
        q, k, v = self.convproject(f1, f2, f3)
        H, W = q.shape[-2], q.shape[-1]
        #print('Q, K, V Shape: ', q.shape, k.shape, v.shape)
        q = self.windowproject(q) 
        k = self.windowproject(k)
        v = self.windowproject(v)
        #print('Q, K, V Shape: ', q.shape, k.shape, v.shape)
        attn_out = self.attention((q, k, v)) # shape: B x L x C
        # merge windows
        attn_windows = attn_out.view(-1, self.win_size, self.win_size, attn_out.shape[-1])
        window_restored = window_reverse(attn_windows, self.win_size, H, W)  # B H' W' C

        # reverse cyclic shift
        if self.shift_size > 0:
            shifted_x = torch.roll(window_restored, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            shifted_x = window_restored

        #print('Window Restored Shape: ', window_restored.shape)

        # Add skip connections
        skip_f1 = f1.permute(dims = (0,2,3,1)).contiguous()
        skip_f2 = f2.permute(dims = (0,2,3,1)).contiguous()
        skip_f3 = f3.permute(dims = (0,2,3,1)).contiguous()

        #print('Shape of skip parts: ', skip_f1.shape, skip_f2.shape, skip_f3.shape)

        f1_tilde, f2_tilde, f3_tilde = torch.chunk(shifted_x, chunks = 3, dim = -1)
        #print('Size of chunked parts: ', f1_tilde.shape, f2_tilde.shape, f3_tilde.shape)

        f1 = self.LinearFFN(f1_tilde, skip_f1)
        f2 = self.LinearFFN(f2_tilde, skip_f2)
        f3 = self.LinearFFN(f3_tilde, skip_f3)

        #print('Shape after linear out: ', f1.shape, f2.shape, f3.shape)


        # To be restored to original size for concatenation with the decoder output
        # Reverse operation of the upsampling and channel adjust
        f1 = self.tokenToImage(f1)
        f2 = self.tokenToImage(f2)
        f3 = self.tokenToImage(f3)

        #f1 = torch.permute(f1, dims = (0,2,1)).contiguous().view()
        f2 = self.channel_rev_adjust2(f2)
        f3 = self.channel_rev_adjust3(f3)

        # Now do downsampling and we are done
        f2 = self.Interpolate(f2, scale = 0.5)
        f3 = self.Interpolate(f3, scale = 0.25)

        #print('Shape after channel adjust: ', f1.shape, f2.shape, f3.shape)

        # Convert back to tokens
        f1 = self.imageToTokens(f1)
        f2 = self.imageToTokens(f2)
        f3 = self.imageToTokens(f3)
        #print('Shape after tokens: ', f1.shape, f2.shape, f3.shape)

        del skip_f1, skip_f2, skip_f3
        del f1_tilde, f2_tilde, f3_tilde
        del q, k, v

        if torch.cuda.is_available():
            import gc
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

        return f1, f2, f3

    
    def forward1(self, f1, f2, f3):

        # Extract query, key and value from the four scales
        pass

class Uformer(nn.Module):
    def __init__(self, in_channel = 3, num_layers = [2,2,2,2,2,2,2,2,2], 
                 initial_channels = 32, num_heads = [1,2,4,8,16,16,8,4,2],
                 image_res = 256):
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
        

        #Define Sobel Filter
        self.sobel = SobelFilter(in_channel, initial_channels)
        self.sobel_dwn1 = SobelDownsample(downsize = (image_res//2, image_res//2))
        self.sobel_dwn2 = SobelDownsample(downsize= (image_res//4, image_res//4))
        self.sobel_dwn3 = SobelDownsample(downsize= (image_res//8, image_res//8))
        # self.channel_adjust0 = nn.Conv2d(2 * initial_channels, initial_channels)
        # self.channel_adjust1 = nn.Conv2d()

        self.fusion = ScaleFusion(channels_1 = 32, channels_2 = 64, channels_3 = 128, model_dim = 3*32,  win_size = 8, num_heads = 2, 
                 shift_size = 0, mlp_hidden_dim = 3*64, attn_dropout = 0., mlp_dropout = 0., 
                 act_layer = nn.ReLU, drop_path = 0., modulator = False)

        self.print = False
        
    def forward(self, x):
        
        
        proj = self.input_projection(x)
        #x = torch.cat((x, sobel0))

        # Obtain all Sobel outputs once
        sobel0 = self.sobel(x) # B x C x H x W
        sobel1 = self.sobel_dwn1(sobel0)
        sobel2 = self.sobel_dwn2(sobel1)
        sobel3 = self.sobel_dwn3(sobel2)

        sobel0 = SobelProject(sobel0)
        sobel1 = SobelProject(sobel1)
        sobel2 = SobelProject(sobel2)
        sobel3 = SobelProject(sobel3)

        proj = proj + sobel0
        conv0 = self.encoder_0(proj)
        pool0 = self.dwn_0(conv0)
        
        pool0 = pool0 + sobel1
        conv1 = self.encoder_1(pool0)
        pool1 = self.dwn_1(conv1)
        
        pool1 = pool1 + sobel2
        conv2 = self.encoder_2(pool1)
        pool2 = self.dwn_2(conv2)
        
        pool2 = pool2 + sobel3
        conv3 = self.encoder_3(pool2)
        pool3 = self.dwn_3(conv3)
        
        bottle = self.bootleneck(pool3)
        ups3 = self.ups_3(bottle)
        
        deconv3 = torch.cat((ups3, conv3), dim = -1)
        deconv3 = self.decoder_3(deconv3)
        
        # Obtain Cross Channel Attention Output
        conv0, conv1, conv2 = self.fusion(conv0, conv1, conv2)

        ups2 = self.ups_2(deconv3)
        deconv2 = torch.cat((ups2, conv2), dim = -1)
        deconv2 = self.decoder_2(deconv2)
        


        ups1 = self.ups_1(deconv2)
        deconv1 = torch.cat((ups1, conv1), dim = -1)
        deconv1 = self.decoder_1(deconv1)
        

        ups0 = self.ups_0(deconv1)
        deconv0 = torch.cat((ups0, conv0), dim = -1)
        deconv0 = self.decoder_0(deconv0)

        y = self.output_projection(deconv0)

        if self.print:
            print('Input projection shape: ', x.shape)
            print('y shape: ', proj.shape)
            print('encoder and pool 0: ', conv0.shape)
            print('encoder and pool 1: ', conv1.shape)
            print('encoder and pool 2: ', conv2.shape)
            print('encoder and pool 3: ', conv3.shape)
            print('Bottleneck and ups 3: ', ups3.shape)
            print('decoder and pool 3: ', deconv3.shape)
            print('decoder and pool 2: ', deconv2.shape)
            print('decoder and pool 1: ', deconv1.shape)

            print('Sobel Shapes: ')
            print('Sobel0: ', sobel0.shape)
            print('Sobel1: ', sobel1.shape)
            print('Sobel2: ', sobel2.shape)
            print('Sobel3: ', sobel3.shape)

        return y+x


class Uformer_Ablation(nn.Module):
    def __init__(self, in_channel = 3, num_layers = [2,2,2,2,2,2,2,2,2], 
                 initial_channels = 32, num_heads = [1,2,4,8,16,16,8,4,2],
                 image_res = 256):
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
        

        #Define Sobel Filter
        self.sobel = SobelFilter(in_channel, initial_channels)
        self.sobel_dwn1 = SobelDownsample(downsize = (image_res//2, image_res//2))
        self.sobel_dwn2 = SobelDownsample(downsize= (image_res//4, image_res//4))
        self.sobel_dwn3 = SobelDownsample(downsize= (image_res//8, image_res//8))
        # self.channel_adjust0 = nn.Conv2d(2 * initial_channels, initial_channels)
        # self.channel_adjust1 = nn.Conv2d()

        self.print = False
        
    def forward(self, x):
        
        
        proj = self.input_projection(x)
        #x = torch.cat((x, sobel0))

        # Obtain all Sobel outputs once
        sobel0 = self.sobel(x) # B x C x H x W
        sobel1 = self.sobel_dwn1(sobel0)
        sobel2 = self.sobel_dwn2(sobel1)
        sobel3 = self.sobel_dwn3(sobel2)

        sobel0 = SobelProject(sobel0)
        sobel1 = SobelProject(sobel1)
        sobel2 = SobelProject(sobel2)
        sobel3 = SobelProject(sobel3)

        proj = proj + sobel0
        conv0 = self.encoder_0(proj)
        pool0 = self.dwn_0(conv0)
        
        pool0 = pool0 + sobel1
        conv1 = self.encoder_1(pool0)
        pool1 = self.dwn_1(conv1)
        
        pool1 = pool1 + sobel2
        conv2 = self.encoder_2(pool1)
        pool2 = self.dwn_2(conv2)
        
        pool2 = pool2 + sobel3
        conv3 = self.encoder_3(pool2)
        pool3 = self.dwn_3(conv3)
        
        bottle = self.bootleneck(pool3)
        ups3 = self.ups_3(bottle)
        
        deconv3 = torch.cat((ups3, conv3), dim = -1)
        deconv3 = self.decoder_3(deconv3)
        

        ups2 = self.ups_2(deconv3)
        deconv2 = torch.cat((ups2, conv2), dim = -1)
        deconv2 = self.decoder_2(deconv2)
        


        ups1 = self.ups_1(deconv2)
        deconv1 = torch.cat((ups1, conv1), dim = -1)
        deconv1 = self.decoder_1(deconv1)
        

        ups0 = self.ups_0(deconv1)
        deconv0 = torch.cat((ups0, conv0), dim = -1)
        deconv0 = self.decoder_0(deconv0)

        y = self.output_projection(deconv0)

        if self.print:
            print('Input projection shape: ', x.shape)
            print('y shape: ', proj.shape)
            print('encoder and pool 0: ', pool0.shape)
            print('encoder and pool 1: ', pool1.shape)
            print('encoder and pool 2: ', pool2.shape)
            print('encoder and pool 3: ', pool3.shape)
            print('Bottleneck and ups 3: ', ups3.shape)
            print('decoder and pool 3: ', deconv3.shape)
            print('decoder and pool 2: ', deconv2.shape)
            print('decoder and pool 1: ', deconv1.shape)

            print('Sobel Shapes: ')
            print('Sobel0: ', sobel0.shape)
            print('Sobel1: ', sobel1.shape)
            print('Sobel2: ', sobel2.shape)
            print('Sobel3: ', sobel3.shape)


        return y + x


if __name__ == '__main__':
    projection = InputProj()
    #B, H, W, C = 8, 256, 256, 64
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    # device = torch.device('cpu')
    x = torch.rand(size = (8, 3, 256, 256)).to(device)

    model = Uformer().to(device)
    model.print = True
    y = model(x)
    print('Output shape: ', y.shape)

    # f1 = torch.rand(size = (8, 65536, 32)).to(device)
    # f2 = torch.rand(size = (8, 16384, 64)).to(device)
    # f3 = torch.rand(size = (8, 4096, 128)).to(device)
    # print('Input Shape: ', f1.shape, f2.shape, f3.shape)

    # fusion = ScaleFusion(channels_1 = 32, channels_2 = 64, channels_3 = 128, model_dim = 3*32,  win_size = 8, num_heads = 2, 
    #              shift_size = 0, mlp_hidden_dim = 3*64, attn_dropout = 0., mlp_dropout = 0., 
    #              act_layer = nn.ReLU, drop_path = 0., modulator = False).to(device)
    
    # f1, f2, f3 = fusion(f1, f2, f3)
    # print('Attn out shape: ', f1.shape, f2.shape, f3.shape)



    