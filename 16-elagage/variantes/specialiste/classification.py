"""Classement d'intentions par génération : réponse contrainte aux intentions possibles, perte sur la réponse seule."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from commun import evaluation, modeles, preuve


def arbre_prefixes(tok, etiquettes: list[str]) -> dict:
    """Arbre des suites de tokens des réponses possibles, terminées par EOS."""
    racine: dict = {}
    for e in etiquettes:
        noeud = racine
        for i in tok(e, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]:
            noeud = noeud.setdefault(i, {})
    return racine


def exactitude_contrainte(model, tok, exemples: list[dict], systeme: str, etiquettes: list[str], batch: int = 32) -> dict:
    """Génération gloutonne limitée aux réponses possibles : seul le classement compte, pas le format."""
    arbre = arbre_prefixes(tok, etiquettes)
    longueur = 1 + max(len(tok(e, add_special_tokens=False)["input_ids"]) for e in etiquettes)
    prompts = [modeles.prompt_texte(tok, ex["question"], systeme) for ex in exemples]
    sorties = []
    for i in range(0, len(prompts), batch):
        lot = prompts[i : i + batch]
        with modeles.padding_gauche(tok):
            debut = tok(lot, return_tensors="pt", padding=True, add_special_tokens=False)["input_ids"].shape[1]

        def permis(_, ids, debut=debut):
            noeud = arbre
            for t in ids[debut:].tolist():
                if t not in noeud:   # réponse finie : le reste du lot continue
                    return [tok.eos_token_id]
                noeud = noeud[t]
            return list(noeud) or [tok.eos_token_id]

        sorties += modeles.generer(model, tok, lot, max_new_tokens=longueur, batch=batch, prefix_allowed_tokens_fn=permis,
                                   eos_token_id=tok.eos_token_id, repetition_penalty=1.0)
    return preuve.taux([evaluation.correct(s, ex["cible"], "etiquette") for s, ex in zip(sorties, exemples)])


def perte_sur_la_reponse(trainer, model, inputs, return_outputs=False, num_items_in_batch=None):
    """`compute_loss` d'un lot d'un seul exemple, la couche de sortie n'étant appliquée qu'aux positions de la réponse :
    même valeur que la perte complète, sans les logits de tout le prompt en mémoire."""
    ids, labels = inputs["input_ids"], inputs["labels"]
    assert len(ids) == 1, "un exemple par lot"
    garde = ids.shape[1] - int((labels[0] != -100).nonzero()[0]) + 1
    sortie = model(input_ids=ids, attention_mask=inputs["attention_mask"], logits_to_keep=garde, use_cache=False)
    cibles = labels[0, -(garde - 1):]
    somme = F.cross_entropy(sortie.logits[0, :-1].float(), cibles, ignore_index=-100, reduction="sum")
    perte = somme / (num_items_in_batch if num_items_in_batch is not None else (cibles != -100).sum())
    return (perte, sortie) if return_outputs else perte
