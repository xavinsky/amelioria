"""Quantification préparée par l'entraînement (QAT) contre quantification après entraînement (PTQ), au même format.

Google publie Gemma 4 E2B en deux versions : l'original, et une version dont l'entraînement a simulé la
quantification q4_0 (« QAT »), aux poids encore en bf16. Le même quantificateur q4_0 (celui de llama.cpp, reproduit
ici) est appliqué aux couches linéaires du décodeur des deux : à format et taille identiques, l'écart entre les deux
modèles 4 bits isole l'effet du QAT. Chaque modèle est aussi mesuré en bf16, pour séparer la perte due à la
quantification de l'écart de départ entre les deux versions.
Mesures, appariées sur les mêmes éléments : perte par token sur des textes Wikipédia, exactitude GSM8K.
Étapes : pour chaque version : bf16 -> mesurer -> q4_0 -> mesurer ; puis comparaisons et critère.
"""

import pathlib
import sys

sys.path.insert(0, str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "commun").is_dir())))

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from commun import config, donnees, evaluation, modeles, preuve, rapport, reprise  # noqa: E402

LINEAIRES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


@torch.no_grad()
def q4_0(w: torch.Tensor) -> torch.Tensor:
    """Quantification puis déquantification q4_0 de llama.cpp : blocs de 32 poids consécutifs d'une ligne, échelle
    d = valeur de plus grande amplitude / −8 (stockée en fp16), entiers de 0 à 15 centrés sur 8."""
    lignes, colonnes = w.shape
    b = w.float().reshape(lignes, colonnes // 32, 32)
    idx = b.abs().argmax(-1, keepdim=True)
    d = b.gather(-1, idx) / -8
    inv = torch.where(d != 0, 1 / d, torch.zeros_like(d))
    q = torch.clamp(torch.floor(b * inv + 8.5), max=15)
    return ((q - 8) * d.half().float()).reshape(lignes, colonnes).to(w.dtype)


@torch.no_grad()
def quantifier(model) -> int:
    """q4_0 sur les couches linéaires du décodeur de texte (attention et MLP) ; renvoie le nombre de poids quantifiés."""
    n = 0
    for nom, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and nom.split(".")[-1] in LINEAIRES and "language_model" in nom and mod.in_features % 32 == 0:
            mod.weight.copy_(q4_0(mod.weight))
            n += mod.weight.numel()
    return n


def charger(cfg, nom):
    model = AutoModelForCausalLM.from_pretrained(nom, dtype=torch.bfloat16).eval()
    dev = modeles.appareil()
    if cfg.get("table_par_couche_sur_cpu") and torch.cuda.is_available():
        lm = model.model.language_model
        table, lm.embed_tokens_per_layer = lm.embed_tokens_per_layer, None   # détachée le temps du transfert
        model.to(dev)
        lm.embed_tokens_per_layer = table
        table.register_forward_pre_hook(lambda m, args: tuple(a.to("cpu") for a in args))
        table.register_forward_hook(lambda m, args, sortie: sortie.to(dev))
    else:
        model.to(dev)
    return model


@torch.no_grad()
def pertes_par_texte(model, tok, textes, longueur) -> list[float]:
    """Perte moyenne par token de chaque texte (la perplexité en est l'exponentielle). Chaque texte commence par le
    token de début de séquence, que le tokenizer de Gemma n'ajoute pas de lui-même et sans lequel le modèle est perdu."""
    dev = modeles.appareil()
    res = []
    for t in textes:
        ids = tok(tok.bos_token + t, return_tensors="pt", truncation=True, max_length=longueur,
                  add_special_tokens=False)["input_ids"].to(dev)
        logits = model(input_ids=ids).logits[0, :-1].float()
        res.append(torch.nn.functional.cross_entropy(logits, ids[0, 1:]).item())
    return res


def mesurer(cfg, model, tok, test, textes) -> dict:
    ev = cfg.evaluation
    pertes = pertes_par_texte(model, tok, textes, ev.longueur)
    return {"perte_par_token": round(sum(pertes) / len(pertes), 4), "pertes": pertes,
            "gsm8k": evaluation.exactitude(model, tok, test, ev.mode, ev.max_new_tokens, ev.systeme, ev.batch)}


def main():
    cfg = config.charger(__file__)
    tok = AutoTokenizer.from_pretrained(cfg.modeles.original)
    test = donnees.charger_qa(cfg.donnees, "test", cfg.evaluation.n)
    textes = donnees.textes_generaux(cfg.evaluation.n_textes, graine=123, split="test")
    res = {}
    for version, nom in (("original", cfg.modeles.original), ("qat", cfg.modeles.qat)):
        def les_deux(nom=nom):
            model = charger(cfg, nom)
            r = {"bf16": mesurer(cfg, model, tok, test, textes)}
            r["poids_quantifies"] = quantifier(model)
            r["q4_0"] = mesurer(cfg, model, tok, test, textes)
            del model
            torch.cuda.empty_cache()
            return r

        r = reprise.etape(f"mesures-{version}", les_deux)
        res[f"{version}_bf16"], res[f"{version}_q4_0"] = r["bf16"], r["q4_0"]
        print(f"[qat] {version} : {r['poids_quantifies'] / 1e9:.2f} milliard de poids en q4_0")

    def ecarts(a, b):
        return {"perte_par_token": preuve.ecart_moyen_apparie(res[a]["pertes"], res[b]["pertes"]),
                "gsm8k": preuve.difference_appariee(res[a]["gsm8k"]["succes"], res[b]["gsm8k"]["succes"])}

    comparaisons = {"qat_q4_0_moins_original_q4_0": ecarts("original_q4_0", "qat_q4_0"),
                    "perte_quantification_original": ecarts("original_bf16", "original_q4_0"),
                    "perte_quantification_qat": ecarts("qat_bf16", "qat_q4_0"),
                    "qat_bf16_moins_original_bf16": ecarts("original_bf16", "qat_bf16")}
    principal = comparaisons["qat_q4_0_moins_original_q4_0"]
    atteint = int(principal["perte_par_token"]["ic95"][1] < 0 and principal["gsm8k"]["ic95"][0] >= -cfg.critere.marge_gsm8k)
    print(f"[critère] QAT − original en q4_0 : perte par token {principal['perte_par_token']['difference']:+.4f} "
          f"{principal['perte_par_token']['ic95']}, GSM8K {principal['gsm8k']['difference']:+.3f} {principal['gsm8k']['ic95']} "
          f"-> {'atteint' if atteint else 'non atteint'}")
    rapport.enregistrer(cfg, **res, ecarts=comparaisons, critere={"atteint": atteint})


if __name__ == "__main__":
    main()
