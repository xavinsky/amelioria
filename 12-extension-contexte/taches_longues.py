"""Tâches de récupération en contexte long, notées sur la génération (famille RULER, Hsieh et al. 2024).

Un modèle de base lit un texte long dans lequel sont cachées des informations, puis complète une réponse : la tâche
est réussie quand la sortie générée contient ce qui est attendu (mesure de rappel de RULER). Contrairement au choix
parmi des candidats, la génération oblige le modèle à produire lui-même la valeur.

Familles :
- `une_cle`       : une aiguille « magic number » dans le texte (S-NIAH) ;
- `multi_cles`    : `n_cles` aiguilles de clés différentes, la question porte sur une seule (MK-NIAH) ;
- `multi_valeurs` : une clé qui porte `n_valeurs` valeurs, toutes à redonner (MV-NIAH) ;
- `variables`     : une chaîne d'affectations `VAR B = VAR A` de `sauts` maillons, dont il faut redonner toutes les
                    variables (VT).

Le texte de fond est un livre du jeu PG-19 (split `validation`), jamais vu à l'entraînement. Le prompt fait au plus
`budget` tokens ; les phrases de fond sont retirées par la fin quand il dépasse.
"""

from __future__ import annotations

import random
import re

import torch

from commun import modeles, preuve

ADJECTIFS = ["wise", "brave", "quiet", "bright", "calm", "eager", "gentle", "harsh", "jolly", "keen", "lively", "mellow",
             "noble", "plain", "proud", "rapid", "silent", "tidy", "vivid", "witty"]
NOMS = ["seahorse", "lantern", "meadow", "harbor", "compass", "orchard", "glacier", "falcon", "anchor", "violin", "canyon",
        "thimble", "ribbon", "beacon", "pebble", "walnut", "sparrow", "marble", "tundra", "quartz"]
ENTETE = "Some special magic numbers are hidden within the following text. Make sure to memorize them. I will quiz you about the numbers afterwards.\n"
ENTETE_VARIABLES = "Memorize and track the chain of variable assignments hidden in the following text.\n"


def cle(rng) -> str:
    return f"{rng.choice(ADJECTIFS)}-{rng.choice(NOMS)}"


def valeur(rng) -> str:
    return str(rng.randint(1_000_000, 9_999_999))


def aiguille(k: str, v: str) -> str:
    return f"One of the special magic numbers for {k} is: {v}."


def nom_variable(rng) -> str:
    return "".join(rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ") for _ in range(5))


def fabriquer(famille: dict, rng) -> tuple[list[str], str, list[str], int]:
    """(phrases à cacher dans l'ordre du texte, question terminée par le début de la réponse, chaînes attendues,
    nombre de tokens à générer au plus)."""
    t = famille["type"]
    if t in ("une_cle", "multi_cles"):
        n = 1 if t == "une_cle" else famille["n_cles"]
        cles = []
        while len(cles) < n:
            c = cle(rng)
            if c not in cles:
                cles.append(c)
        valeurs = [valeur(rng) for _ in cles]
        i = rng.randrange(n)
        q = (f"\nWhat is the special magic number for {cles[i]} mentioned in the provided text?\n"
             f"Answer: The special magic number for {cles[i]} mentioned in the provided text is")
        return [aiguille(c, v) for c, v in zip(cles, valeurs)], q, [valeurs[i]], 16
    if t == "multi_valeurs":
        c, n = cle(rng), famille["n_valeurs"]
        valeurs = [valeur(rng) for _ in range(n)]
        q = (f"\nWhat are all the special magic numbers for {c} mentioned in the provided text?\n"
             f"Answer: The special magic numbers for {c} mentioned in the provided text are")
        return [aiguille(c, v) for v in valeurs], q, valeurs, 12 * n + 8
    if t == "variables":
        n = famille["sauts"] + 1
        noms = []
        while len(noms) < n:
            x = nom_variable(rng)
            if x not in noms:
                noms.append(x)
        v = valeur(rng)
        phrases = [f"VAR {noms[0]} = {v}."] + [f"VAR {noms[i]} = VAR {noms[i - 1]}." for i in range(1, n)]
        q = (f"\nQuestion: Find all variables that are assigned the value {v} in the text above.\n"
             f"Answer: According to the chain of variable assignments in the text above, {n} variables are assigned the value {v}, they are:")
        return phrases, q, noms, 8 * n + 8
    raise ValueError(f"famille inconnue : {t}")


def fond(livre: str, nb_caracteres: int, rng) -> list[str]:
    """Phrases d'un extrait de livre, de `nb_caracteres` environ, à un endroit tiré au hasard."""
    texte = re.sub(r"\s+", " ", livre)
    debut = rng.randint(0, max(len(texte) - nb_caracteres, 0))
    return [p for p in re.split(r"(?<=[.!?])\s+", texte[debut : debut + nb_caracteres]) if p]


def prompt(tok, famille: dict, budget: int, graine: int, livres: list[str]) -> dict:
    """Un exemple : prompt de `budget` tokens au plus, chaînes attendues, tokens à générer au plus."""
    rng = random.Random(graine)
    cachees, question, attendus, n_gen = fabriquer(famille, rng)
    entete = ENTETE_VARIABLES if famille["type"] == "variables" else ENTETE
    fixe = len(tok(entete + " ".join(cachees) + question, add_special_tokens=False)["input_ids"]) + 4
    phrases = fond(rng.choice(livres), 6 * budget, rng)
    longueurs = [len(x) + 1 for x in tok(phrases, add_special_tokens=False)["input_ids"]]
    gardees, n = [], fixe
    for p, l in zip(phrases, longueurs):
        if n + l > budget:
            break
        gardees.append(p)
        n += l
    # Les phrases cachées gardent leur ordre (la chaîne de variables en dépend) à des endroits tirés au hasard.
    places = sorted(rng.randint(0, len(gardees)) for _ in cachees)
    texte = []
    suivante = 0
    for i, p in enumerate(gardees + [None]):
        while suivante < len(places) and places[suivante] == i:
            texte.append(cachees[suivante])
            suivante += 1
        if p is not None:
            texte.append(p)
    return {"prompt": entete + " ".join(texte) + question, "attendus": attendus, "n_gen": n_gen}


@torch.no_grad()
def generer(model, tok, prompts: list[str], n_gen: int, batch: int) -> list[str]:
    """Génération gloutonne, prompts à gauche complétés par du padding."""
    modeles.sans_autocast(model).eval()
    dev = next(model.parameters()).device
    sorties = []
    with modeles.padding_gauche(tok):
        for i in range(0, len(prompts), batch):
            enc = tok(prompts[i : i + batch], return_tensors="pt", padding=True).to(dev)
            out = model.generate(**enc, max_new_tokens=n_gen, do_sample=False, temperature=None, top_p=None, top_k=None,
                                 pad_token_id=tok.pad_token_id)
            sorties += tok.batch_decode(out[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
    return sorties


def reussi(sortie: str, attendus: list[str]) -> bool:
    """Rappel de RULER : toutes les chaînes attendues figurent dans la sortie."""
    return all(a in sortie for a in attendus)


def evaluer(model, tok, famille: dict, budget: int, n: int, graine0: int, livres: list[str], budget_lot: int) -> dict:
    """Taux de réussite de `famille` sur `n` questions de `budget` tokens (mêmes questions pour tous les modèles :
    `graine0` et le rang de la question fixent le tirage). Renvoie `preuve.taux` plus la longueur moyenne des prompts."""
    exemples = [prompt(tok, famille, budget, graine0 + i, livres) for i in range(n)]
    n_gen = max(e["n_gen"] for e in exemples)
    sorties = generer(model, tok, [e["prompt"] for e in exemples], n_gen, max(1, budget_lot // budget))
    res = preuve.taux([reussi(s, e["attendus"]) for s, e in zip(sorties, exemples)], "taux")
    res["longueur_moyenne"] = round(sum(len(tok(e["prompt"])["input_ids"]) for e in exemples) / n)
    res["exemple"] = {"prompt_fin": exemples[0]["prompt"][-200:], "attendus": exemples[0]["attendus"], "sortie": sorties[0][:120]}
    return res
