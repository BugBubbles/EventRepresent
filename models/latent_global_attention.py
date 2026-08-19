import torch
from torch import nn


class GlobalLatentBlock(nn.Module):
    def __init__(self, dim=128, heads=8, dropout=0.1):
        super().__init__()
        self.z_to_f = nn.MultiheadAttention(
            dim, heads, dropout=dropout, batch_first=True
        )
        self.self_attn = nn.MultiheadAttention(
            dim, heads, dropout=dropout, batch_first=True
        )
        self.f_to_z = nn.MultiheadAttention(
            dim, heads, dropout=dropout, batch_first=True
        )
        self.ln = nn.ModuleList([nn.LayerNorm(dim) for _ in range(7)])
        self.ffz_cross = nn.Sequential(
            nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim)
        )
        self.ffz_self = nn.Sequential(
            nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim)
        )
        self.fff = nn.Sequential(
            nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim)
        )
        self.gate = nn.Sequential(nn.Linear(dim * 2, dim), nn.Sigmoid())

    def forward(self, x, z, ptr):
        outs = []
        zs = []
        batch_size = z.shape[0]
        counts = ptr[1:] - ptr[:-1]
        sample_index = torch.repeat_interleave(
            torch.arange(batch_size, device=x.device),
            counts,
            output_size=x.shape[0],
        )
        for b in range(batch_size):
            # Boolean packed selection stays on device; unlike int(ptr[b]) this
            # does not force a CUDA scalar synchronization in every global block.
            f = x[sample_index == b][None]
            zz = z[b : b + 1]
            a = self.z_to_f(
                self.ln[0](zz), self.ln[1](f), self.ln[1](f), need_weights=False
            )[0]
            zz = zz + a
            zz = zz + self.ffz_cross(self.ln[2](zz))
            zz = (
                zz
                + self.self_attn(
                    self.ln[3](zz), self.ln[3](zz), self.ln[3](zz), need_weights=False
                )[0]
            )
            zz = zz + self.ffz_self(self.ln[4](zz))
            g = self.f_to_z(self.ln[5](f), zz, zz, need_weights=False)[0]
            f = f + self.gate(torch.cat((f, g), -1)) * g
            f = f + self.fff(self.ln[6](f))
            outs.append(f[0])
            zs.append(zz[0])
        return torch.cat(outs), torch.stack(zs)
