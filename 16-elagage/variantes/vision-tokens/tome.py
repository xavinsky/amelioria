"""Fusion de tokens (ToMe, Bolya et al. 2022, 2210.09461) pour un ViT de transformers.

À chaque couche, après l'attention, les `r` paires de tokens les plus semblables (clés moyennées sur les têtes) sont fusionnées
par moyenne pondérée de leur taille ; l'attention suivante tient compte des tailles (biais log taille). Le jeton de classe n'est
jamais fusionné. Le témoin `hasard` retire `r` tokens tirés au hasard par couche, sans les fusionner.
"""

import math

import torch
import torch.nn.functional as F


def appariement(metrique: torch.Tensor, r: int):
    """Appariement bipartite doux : renvoie une fonction `fusion(x, mode)` qui réduit de `r` tokens, ou None si r = 0.

    Les tokens sont répartis en deux ensembles alternés A et B ; les `r` tokens de A les plus proches d'un token de B
    (cosinus) y sont fusionnés. Le jeton de classe (position 0, dans A) est protégé."""
    t = metrique.shape[1]
    r = min(r, (t - 1) // 2)
    if r <= 0:
        return None
    with torch.no_grad():
        m = metrique / metrique.norm(dim=-1, keepdim=True)
        a, b = m[:, ::2], m[:, 1::2]
        scores = a @ b.transpose(-1, -2)
        scores[:, 0, :] = -math.inf
        max_, idx = scores.max(dim=-1)
        ordre = max_.argsort(dim=-1, descending=True)[..., None]
        non_fusionnes, sources = ordre[:, r:], ordre[:, :r]
        destinations = idx[..., None].gather(1, sources)
        non_fusionnes = non_fusionnes.sort(dim=1)[0]   # le jeton de classe reste en tête

    def fusion(x, mode="sum"):
        src, dst = x[:, ::2], x[:, 1::2]
        n, t1, c = src.shape
        non = src.gather(1, non_fusionnes.expand(n, t1 - r, c))
        src = src.gather(1, sources.expand(n, r, c))
        dst = dst.scatter_reduce(1, destinations.expand(n, r, c), src, reduce=mode)
        return torch.cat([non, dst], dim=1)

    return fusion


def passe_avant(model, pixels: torch.Tensor, r: int = 0, mode: str = "fusion", graine: int = 0) -> torch.Tensor:
    """Logits d'un `ViTForImageClassification` avec `r` tokens retirés par couche : `fusion` (ToMe) ou `hasard` (témoin)."""
    vit = model.vit
    x = vit.embeddings(pixels)
    taille = torch.ones(x.shape[0], x.shape[1], 1, device=x.device, dtype=x.dtype)
    gen = torch.Generator(device=x.device).manual_seed(graine)
    for couche in vit.layers:
        a = couche.attention
        h = couche.layernorm_before(x)
        n, t, _ = h.shape
        decoupe = lambda z: z.view(n, t, a.num_attention_heads, a.head_dim).transpose(1, 2)
        q, k, v = decoupe(a.q_proj(h)), decoupe(a.k_proj(h)), decoupe(a.v_proj(h))
        biais = taille.log().transpose(1, 2)[:, None] if mode == "fusion" and r > 0 else None   # attention proportionnelle
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=biais.to(q.dtype) if biais is not None else None)
        x = x + a.o_proj(o.transpose(1, 2).reshape(n, t, -1))
        if r > 0:
            if mode == "fusion":
                fusion = appariement(k.mean(1), r)
                if fusion is not None:
                    x = fusion(x * taille) 
                    taille = fusion(taille)
                    x = x / taille
            else:
                garde = max(t - r, 2)
                tirage = torch.rand(n, t - 1, device=x.device, generator=gen).argsort(dim=1)[:, : garde - 1] + 1
                indices = torch.cat([torch.zeros(n, 1, dtype=torch.long, device=x.device), tirage.sort(dim=1)[0]], dim=1)
                x = x.gather(1, indices[..., None].expand(-1, -1, x.shape[-1]))
        x = x + couche.mlp(couche.layernorm_after(x))
    return model.classifier(vit.layernorm(x)[:, 0])
