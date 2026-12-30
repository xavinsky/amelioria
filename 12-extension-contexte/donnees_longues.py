"""Données d'extension de contexte : livres entiers (PG-19) pour les textes longs, pages web éducatives (FineWeb-Edu,
la source du pré-entraînement de SmolLM) pour les textes courts.

Un texte long a des dépendances à longue portée réelles (un personnage, un fil d'intrigue) : c'est ce qui manque à des
paragraphes d'encyclopédie mis bout à bout. Mêler du texte court limite la perte de qualité dans la fenêtre d'origine
(ProLong : 60 % de long, 40 % de court). Les blocs sont tokenisés une fois, gardés sur disque et relus par toutes les
exécutions de même graine (recette et témoin lisent exactement les mêmes exemples).
"""

from __future__ import annotations

import hashlib
import pathlib
import random

import numpy as np
import torch

RACINE = pathlib.Path(__file__).resolve().parents[1]
CACHE = RACINE / "logs" / "cache-donnees-longues"


def livres_pg19(split: str, n: int, graine: int) -> list[str]:
    """`n` livres du split PG-19, dans un ordre tiré par `graine` (lecture en flux : pas de téléchargement complet)."""
    from datasets import load_dataset

    ds = load_dataset("emozilla/pg19", split=split, streaming=True).shuffle(seed=graine, buffer_size=64)
    livres = []
    for ex in ds:
        livres.append(ex["text"])
        if len(livres) >= n:
            break
    return livres


def livres_validation(n: int) -> list[str]:
    """Livres de fond des tâches et de la perplexité longue : split `validation`, disjoint de l'entraînement."""
    chemin = CACHE / f"validation-{n}.json"
    if chemin.exists():
        import json

        return json.loads(chemin.read_text(encoding="utf-8"))
    import json

    livres = livres_pg19("validation", n, graine=0)
    CACHE.mkdir(parents=True, exist_ok=True)
    chemin.write_text(json.dumps(livres, ensure_ascii=False), encoding="utf-8")
    return livres


def blocs_livres(tok, longueur: int, n_blocs: int, graine: int, par_livre: int) -> list[np.ndarray]:
    """`n_blocs` blocs consécutifs de `longueur` tokens tirés de livres PG-19 du split `train`, au plus `par_livre`
    par livre (aucun livre ne domine)."""
    from datasets import load_dataset

    ds = load_dataset("emozilla/pg19", split="train", streaming=True).shuffle(seed=graine, buffer_size=64)
    blocs = []
    for ex in ds:
        ids = np.array(tok(ex["text"], add_special_tokens=False)["input_ids"], dtype=np.int32)
        n = min(len(ids) // longueur, par_livre)
        decalage = random.Random(len(blocs)).randint(0, max(len(ids) - n * longueur, 0)) if n else 0
        blocs += [ids[decalage + i * longueur : decalage + (i + 1) * longueur] for i in range(n)]
        if len(blocs) >= n_blocs:
            break
    return blocs[:n_blocs]


def blocs_web(tok, longueur: int, n_blocs: int, graine: int, source: dict) -> list[np.ndarray]:
    """`n_blocs` blocs de `longueur` tokens de documents d'une source (champ `champ`, `text` par défaut), concaténés
    (séparés par EOS) puis découpés : pages web, fichiers de code, articles scientifiques."""
    from datasets import load_dataset

    ds = load_dataset(source["nom"], source.get("config"), split="train", streaming=True).shuffle(seed=graine, buffer_size=1000)
    champ = source.get("champ", "text")
    flux, blocs = [], []
    for ex in ds:
        flux += tok(ex[champ], add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        while len(flux) >= longueur:
            blocs.append(np.array(flux[:longueur], dtype=np.int32))
            flux = flux[longueur:]
        if len(blocs) >= n_blocs:
            break
    return blocs[:n_blocs]


class Exemples(torch.utils.data.Dataset):
    """Exemples de longueurs différentes (lot de 1) ; `positions` donne, pour PoSE, les position_ids de chaque bloc."""

    def __init__(self, blocs: list[np.ndarray], positions: list[list[int]] | None = None):
        self.blocs, self.positions = blocs, positions

    def __len__(self):
        return len(self.blocs)

    def __getitem__(self, i):
        ids = torch.tensor(self.blocs[i], dtype=torch.long)
        ex = {"input_ids": ids, "labels": ids.clone()}
        if self.positions is not None:
            ex["position_ids"] = torch.tensor(self.positions[i])
        return ex


def jeu(tok, d: dict, n: int, graine: int) -> list[np.ndarray]:
    """`n` blocs d'entraînement mélangés : une part `d.part_longue` de blocs de `d.longueur_longue` tokens (livres),
    le reste de blocs de `d.longueur_courte` tokens (pages web). Gardés sur disque : même graine, mêmes blocs."""
    cle = hashlib.sha256(f"{tok.name_or_path}|{len(tok)}|{n}|{graine}|{sorted(d.items())}".encode()).hexdigest()[:16]
    chemin = CACHE / f"jeu-{cle}.npz"
    if chemin.exists():
        z = np.load(chemin)
        return [z[f"b{i}"] for i in range(len(z.files))]
    n_longs = round(n * d["part_longue"])
    if d.get("sources_longues"):
        longs = []
        for s in d["sources_longues"]:   # mélange de sources longues : livres, code, articles (ProLong)
            n_s = round(n_longs * s["part"])
            if s["nom"] == "livres":
                longs += blocs_livres(tok, d["longueur_longue"], n_s, graine, d.get("blocs_par_livre", 12))
            else:
                longs += blocs_web(tok, d["longueur_longue"], n_s, graine, s)
    else:
        longs = blocs_livres(tok, d["longueur_longue"], n_longs, graine, d.get("blocs_par_livre", 12))
    courts = blocs_web(tok, d["longueur_courte"], n - n_longs, graine, d["source_courte"]) if n > n_longs else []
    if len(longs) < n_longs - len(d.get("sources_longues") or []) or len(courts) < n - n_longs:
        raise RuntimeError(f"données insuffisantes : {len(longs)}/{n_longs} longs, {len(courts)}/{n - n_longs} courts")
    blocs = longs + courts
    random.Random(graine).shuffle(blocs)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(chemin, **{f"b{i}": b for i, b in enumerate(blocs)})
    print(f"[donnees] {len(longs)} blocs longs + {len(courts)} courts, {sum(map(len, blocs)) / 1e6:.1f} M tokens -> {chemin.name}")
    return blocs
