"""PoSE (Positional Skip-wisE training, Zhu et al. 2023) : apprendre les positions d'une fenêtre longue sur des blocs courts.

Chaque bloc de `longueur` tokens est coupé en deux morceaux de texte consécutif ; le second reçoit des positions
décalées d'un saut tiré au hasard, de sorte que les positions vues à l'entraînement couvrent toute la fenêtre visée
(`fenetre`) alors que le bloc reste court. La mémoire et le calcul sont ceux d'un bloc court : un contexte de 16 384
positions s'apprend avec des blocs de 2 048 tokens.

Le témoin lit exactement les mêmes blocs avec des positions consécutives (0 … longueur − 1) : l'écart entre les deux
isole l'effet des positions espacées, à texte, nombre de pas et mise à l'échelle égaux.
"""

import random

import torch
from transformers import Trainer, TrainingArguments, default_data_collator

from commun import entrainement, reprise


def positions(longueur: int, fenetre: int, rng) -> list[int]:
    """Positions d'un bloc découpé en deux morceaux : [0, l0) puis [l0 + saut, l0 + saut + l1), saut ∈ [0, fenetre − longueur]."""
    l0 = rng.randint(1, longueur - 1)
    saut = rng.randint(0, fenetre - longueur)
    return list(range(l0)) + list(range(l0 + saut, longueur + saut))


class Blocs(torch.utils.data.Dataset):
    def __init__(self, blocs, positions_):
        self.blocs, self.positions = blocs, positions_

    def __len__(self):
        return len(self.blocs)

    def __getitem__(self, i):
        ids = torch.tensor(self.blocs[i])
        return {"input_ids": ids, "labels": ids.clone(), "position_ids": torch.tensor(self.positions[i])}


def jeu_entrainement(tok, textes: list[str], longueur: int, fenetre: int, graine: int, espacer: bool) -> Blocs:
    """Blocs de `longueur` tokens ; positions espacées (PoSE) ou consécutives (témoin). Mêmes blocs dans les deux cas."""
    blocs = entrainement.blocs_texte(tok, textes, longueur)["input_ids"]
    rng = random.Random(graine)
    pos = [positions(longueur, fenetre, rng) if espacer else list(range(longueur)) for _ in blocs]
    return Blocs(blocs, pos)


def entrainer(model, jeu, e, sortie: str):
    trainer = Trainer(model=model, args=TrainingArguments(**entrainement.arguments(e, sortie)),
                      train_dataset=jeu, data_collator=default_data_collator)
    reprise.entrainer(trainer)
    return entrainement.liberer(trainer)


def critere(c, res) -> dict:
    """Critère fixé dans la config : à la longueur visée, PoSE dépasse nettement la mise à l'échelle seule et le témoin ;
    à la longueur courte, la clé n'est pas perdue par rapport au modèle d'origine (baisse d'au plus `marge_court`)."""
    long_, court = f"cle_varie_{c.longueur}", f"cle_varie_{c.longueur_courte}"
    sur_echelle = res["pose_moins_echelle"][long_]
    sur_temoin = res["pose_moins_temoin"][long_]
    baisse_court = round(res["apres_pose"][court]["taux"] - res["origine"][court]["taux"], 4)
    atteint = int(sur_echelle["ic95"][0] > 0 and sur_temoin["ic95"][0] > 0 and baisse_court >= -c.marge_court)
    print(f"[critère] {long_} : PoSE − échelle seule {sur_echelle['difference']:+.3f} {sur_echelle['ic95']}, PoSE − témoin "
          f"{sur_temoin['difference']:+.3f} {sur_temoin['ic95']} ; {court} : PoSE − origine {baisse_court:+.3f} "
          f"-> {'atteint' if atteint else 'non atteint'}")
    return {"pose_moins_echelle": sur_echelle, "pose_moins_temoin": sur_temoin, "pose_moins_origine_court": baisse_court,
            "atteint": atteint}
