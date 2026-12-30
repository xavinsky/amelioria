"""Retrait progressif de couches d'un modèle spécialisé : choix des couches, réparation, courbe, durées.

On retire quelques couches (un palier), on répare, on mesure, puis on choisit les suivantes sur le modèle réparé.
Les couches sont désignées partout par leur numéro dans le modèle complet.

Façons de choisir la couche à retirer :
- `essai` : celle dont le retrait change le moins les réponses, mesuré en retirant chaque couche à son tour
  (divergence KL au spécialiste complet, sur les positions de la réponse d'exemples de calibration) ;
- `influence` : celle qui transforme le moins sa représentation (ShortGPT) ;
- `hasard` et `haut` : témoins, au même nombre de couches (tirage à graine fixe ; dernières couches).
"""

from __future__ import annotations

import contextlib
import functools
import json
import pathlib
import random
import statistics
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, Trainer, TrainingArguments

import elagage
from commun import entrainement, modeles, reprise

STRATEGIES = ("essai", "influence", "hasard", "haut")


# --------------------------------------------------------------------------- écart au spécialiste sur les réponses


def lots_reponses(tok, exemples: list[tuple[str, str]], batch: int = 16) -> list[dict]:
    """Lots (prompt, réponse attendue) avec le masque des positions qui prédisent la réponse et sa fin."""
    res = []
    for i in range(0, len(exemples), batch):
        lignes = []
        for prompt, reponse in exemples[i : i + batch]:
            p = tok(prompt, add_special_tokens=False)["input_ids"]
            r = tok(reponse, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
            lignes.append((p + r, len(p) - 1, len(p) + len(r) - 1))
        n = max(len(ids) for ids, _, _ in lignes)
        ids = torch.full((len(lignes), n), tok.pad_token_id)
        attention, positions = torch.zeros_like(ids), torch.zeros_like(ids, dtype=torch.bool)
        for j, (suite, debut, fin) in enumerate(lignes):   # padding à droite
            ids[j, : len(suite)] = torch.tensor(suite)
            attention[j, : len(suite)] = 1
            positions[j, debut:fin] = True
        res.append({"input_ids": ids, "attention_mask": attention, "positions": positions})
    return res


@torch.no_grad()
def log_probs(model, lot: dict) -> torch.Tensor:
    """Log-probabilités aux seules positions de la réponse : la couche de sortie n'est appliquée qu'à elles."""
    modeles.sans_autocast(model).eval()
    dev = next(model.parameters()).device
    h = model.base_model(input_ids=lot["input_ids"].to(dev), attention_mask=lot["attention_mask"].to(dev),
                         use_cache=False).last_hidden_state
    return F.log_softmax(model.get_output_embeddings()(h[lot["positions"].to(dev)]).float(), -1)


def references(enseignant, lots: list[dict]) -> list[torch.Tensor]:
    """Sorties du spécialiste complet, calculées une fois et gardées hors de la carte."""
    return [log_probs(enseignant, lot).half().cpu() for lot in lots]


@torch.no_grad()
def ecart(model, lots: list[dict], refs: list[torch.Tensor]) -> float:
    """KL (spécialiste || modèle) moyenne par position de réponse."""
    total = n = 0
    for lot, ref in zip(lots, refs):
        lp = log_probs(model, lot)
        total += F.kl_div(lp, ref.to(lp.device).float(), log_target=True, reduction="sum").item()
        n += len(lp)
    return total / max(n, 1)


# --------------------------------------------------------------------------- choix et retrait


@contextlib.contextmanager
def sans_couche(model, i: int):
    """Le modèle privé de sa couche `i` (position actuelle), le temps d'une mesure sans cache."""
    couches = model.model.layers
    model.model.layers = torch.nn.ModuleList([c for j, c in enumerate(couches) if j != i])
    try:
        yield model
    finally:
        model.model.layers = couches


def retirer(model, origine: list[int], k: int, strategie: str, lots=None, refs=None, tok=None,
            textes: list[str] | None = None, rng: random.Random | None = None) -> list[dict]:
    """Retire `k` couches de `model`, une à une, chaque choix tenant compte des retraits précédents.

    `origine` donne le numéro d'origine de chaque couche présente ; il est mis à jour en place.
    """
    if strategie not in STRATEGIES:
        raise ValueError(f"stratégie inconnue : {strategie}")
    faits = []
    for _ in range(k):
        n = len(model.model.layers)
        if n != len(origine) or n <= 1:
            raise ValueError(f"{n} couches présentes pour {len(origine)} numéros d'origine")
        detail = {}
        if strategie == "essai":
            scores = []
            for i in range(n):
                with sans_couche(model, i):
                    scores.append(ecart(model, lots, refs))
            choix = min(range(n), key=scores.__getitem__)
            detail = {"ecart": round(scores[choix], 5), "ecarts": {str(origine[i]): round(s, 5) for i, s in enumerate(scores)}}
        elif strategie == "influence":
            modeles.sans_autocast(model).eval()
            with torch.no_grad():
                scores = elagage.importance_couches(model, tok, textes, longueur=1024)
            choix = int(scores.argmin())
            detail = {"influence": round(float(scores[choix]), 5)}
        elif strategie == "hasard":
            choix = rng.randrange(n)
        else:
            choix = n - 1
        faits.append({"couche": origine.pop(choix), **detail})
        elagage.supprimer_couches(model, [choix])
    return faits


# --------------------------------------------------------------------------- réparation


@torch.no_grad()
def cibles_enseignant(enseignant, lots: list[dict], k: int = 32) -> list[dict]:
    """Une ligne par exemple de `lots` : ses tokens, les positions de la réponse et, à chacune, les `k` tokens les plus
    probables du spécialiste complet avec leurs log-probabilités. Calculées une fois, elles servent à tous les paliers :
    le spécialiste n'est pas sur la carte pendant la réparation."""
    res = []
    for lot in lots:
        haut = log_probs(enseignant, lot).topk(k, dim=-1)
        idx, lp, debut = haut.indices.cpu(), haut.values.half().cpu(), 0
        for ids, attention, positions in zip(lot["input_ids"], lot["attention_mask"], lot["positions"]):
            longueur, n = int(attention.sum()), int(positions.sum())
            res.append({"input_ids": ids[:longueur].clone(), "positions": positions[:longueur].clone(),
                        "top_idx": idx[debut : debut + n].clone(), "top_lp": lp[debut : debut + n].clone()})
            debut += n
    return res


def assembler(lignes: list[dict], pad: int) -> dict:
    """Padding à droite ; les cibles sont mises bout à bout, dans l'ordre des positions du lot."""
    remplir = torch.nn.utils.rnn.pad_sequence
    return {"input_ids": remplir([x["input_ids"] for x in lignes], batch_first=True, padding_value=pad),
            "attention_mask": remplir([torch.ones_like(x["input_ids"]) for x in lignes], batch_first=True),
            "positions": remplir([x["positions"] for x in lignes], batch_first=True),
            "top_idx": torch.cat([x["top_idx"] for x in lignes]), "top_lp": torch.cat([x["top_lp"] for x in lignes])}


class TrainerReponses(Trainer):
    """KL (spécialiste || élève) sur les positions de la réponse, restreinte aux tokens gardés du spécialiste et
    renormalisée sur eux. La couche de sortie n'est appliquée qu'à partir de la première réponse du lot."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.model_accepts_loss_kwargs = False   # perte moyenne par micro-lot : le Trainer la divise par l'accumulation

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        positions = inputs["positions"]
        debut = int(positions.int().argmax(1).min())
        sortie = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
                       logits_to_keep=positions.shape[1] - debut, use_cache=False)
        lp = sortie.logits[positions[:, debut:]].float().gather(-1, inputs["top_idx"].long())
        lp = lp - torch.logsumexp(lp, -1, keepdim=True)
        cible = inputs["top_lp"].float()
        cible = cible - torch.logsumexp(cible, -1, keepdim=True)
        perte = (cible.exp() * (cible - lp)).sum(-1).mean()
        return (perte, sortie) if return_outputs else perte


def plongements_8_bits() -> None:
    """Garde en 8 bits l'état de l'optimiseur des plongements : transformers le met en 32 bits, 1,3 Go de plus à 1,5B."""
    import bitsandbytes as bnb

    bnb.optim.GlobalOptimManager.get_instance().register_module_override = lambda *args, **kw: None


def reparer_imitation(model, tok, cibles: list[dict], c, sortie: str):
    """Réparation par imitation du spécialiste complet. `c` : section de réparation (entrainement ; plongements_8_bits ;
    `lora` : adaptateurs LoRA seuls entraînés, fusionnés dans les poids à la fin, pour un modèle trop gros pour un
    entraînement complet sur la carte)."""
    if c.get("plongements_8_bits"):
        plongements_8_bits()
    model.train()
    model.config.use_cache = False
    if c.get("lora"):
        from peft import get_peft_model

        model = get_peft_model(model, entrainement.config_lora(c.lora))
        if c.entrainement.get("gradient_checkpointing"):
            model.enable_input_require_grads()
    trainer = TrainerReponses(
        model=model, args=TrainingArguments(**entrainement.arguments(c.entrainement, sortie, remove_unused_columns=False)),
        train_dataset=cibles, data_collator=functools.partial(assembler, pad=tok.pad_token_id))
    reprise.entrainer(trainer)
    model = entrainement.liberer(trainer).model
    if c.get("lora"):
        model = model.merge_and_unload()
    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    return modeles.sans_autocast(model).eval()


# --------------------------------------------------------------------------- courbe


def courbe(model, tok, paliers: list[int], strategie: str, lots, refs, reparer, evaluer, dossier,
           textes: list[str] | None = None, graine: int = 0):
    """Enchaîne les paliers sur `model` : choisir et retirer, mesurer, réparer, mesurer.

    `reparer(model, i)` renvoie le modèle réparé ; `evaluer(model)` renvoie les mesures. Chaque palier fini est
    sauvegardé dans `dossier` et relu si la configuration est la même. Renvoie (modèle final, liste des paliers).
    """
    dossier = pathlib.Path(dossier)
    origine, resultats, rng = list(range(len(model.model.layers))), [], random.Random(graine)
    dtype, dev = next(model.parameters()).dtype, next(model.parameters()).device
    for i, k in enumerate(paliers):
        palier = dossier / f"palier-{i}"
        fiche = palier / "palier.json"
        if fiche.exists() and reprise.EMPREINTE:
            garde = json.loads(fiche.read_text())
            if garde["empreinte"] == reprise.EMPREINTE:
                model = AutoModelForCausalLM.from_pretrained(palier, dtype=dtype).to(dev).eval()
                origine = garde["restantes"]
                resultats.append(garde["resultat"])
                rng.setstate((garde["alea"][0], tuple(garde["alea"][1]), garde["alea"][2]))
                print(f"[progressif] palier {i} relu")
                continue
        faits = retirer(model, origine, k, strategie, lots, refs, tok, textes, rng)
        res = {"retraits": faits, "retirees": sorted(set(range(len(origine) + sum(paliers[: i + 1]))) - set(origine)),
               "n_couches": len(origine), "parametres_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
               "elague": {"ecart": ecart(model, lots, refs), **evaluer(model)}}
        print(f"[progressif] palier {i} ({strategie}) : couches retirées {res['retirees']}, écart {res['elague']['ecart']:.4f}", flush=True)
        model = reparer(model, i)
        res["repare"] = {"ecart": ecart(model, lots, refs), **evaluer(model)}
        print(f"[progressif] palier {i} réparé : écart {res['repare']['ecart']:.4f}", flush=True)
        resultats.append(res)
        modeles.sauvegarder(model, tok, palier)
        fiche.write_text(json.dumps({"empreinte": reprise.EMPREINTE, "restantes": origine, "alea": rng.getstate(),
                                     "resultat": res}, ensure_ascii=False))
    return model, resultats


# --------------------------------------------------------------------------- durées


def durees(candidats: dict, tok, prompts: list[str], nouveaux_tokens: int, batch: int = 32, repetitions: int = 5,
           echanger: bool = False) -> dict:
    """Durée de génération des mêmes prompts, à travail égal (`nouveaux_tokens` exactement), pour plusieurs modèles.

    Les modèles sont mesurés en alternance, l'ordre tournant à chaque répétition : la dérive de la carte (température,
    fréquence) les touche pareillement. Le premier de `candidats` est la référence des gains, calculés par répétition.
    Avec `echanger`, un seul modèle est sur la carte à la fois (les autres attendent en RAM, hors du temps mesuré) :
    pour des modèles qui ne tiennent pas ensemble en mémoire.
    """
    dev = modeles.appareil()

    def une_fois(model):
        if echanger:
            model.to(dev)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        modeles.generer(model, tok, prompts, max_new_tokens=nouveaux_tokens, min_new_tokens=nouveaux_tokens, batch=batch)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        duree = time.perf_counter() - t0
        if echanger:
            model.to("cpu")
            torch.cuda.empty_cache()
        return duree

    noms = list(candidats)
    for nom in noms:
        une_fois(candidats[nom])   # préchauffage
    temps = {nom: [] for nom in noms}
    for r in range(repetitions):
        d = r % len(noms)
        for nom in noms[d:] + noms[:d]:
            temps[nom].append(une_fois(candidats[nom]))
    ref = noms[0]
    res = {}
    for nom in noms:
        gains = [1 - t / t_ref for t, t_ref in zip(temps[nom], temps[ref])]
        res[nom] = {"secondes_mediane": round(statistics.median(temps[nom]), 4), "secondes": [round(t, 4) for t in temps[nom]],
                    "gain_median": round(statistics.median(gains), 4), "gain_min": round(min(gains), 4),
                    "gain_max": round(max(gains), 4)}
    return res
