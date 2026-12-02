"""Modèle généraliste multimodal (Gemma 4) utilisé sans entraînement, comme témoin d'un modèle fine-tuné.

Question à laquelle il répond : faut-il fine-tuner un petit modèle spécialisé, ou un gros modèle généraliste qui voit
et entend fait-il aussi bien sans entraînement ? Le généraliste est chargé en 4 bits (NF4) pour tenir sur 12 Go et
répond en génération gloutonne, sur les mêmes exemples de test que le modèle fine-tuné.
"""

from __future__ import annotations

import re

import torch

from . import modeles


class Generaliste:
    def __init__(self, nom: str, quantification: str | None = "4bit"):
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.processeur = AutoProcessor.from_pretrained(nom)
        self.processeur.tokenizer.padding_side = "left"   # génération par lots : le prompt finit au même endroit
        self.model = AutoModelForImageTextToText.from_pretrained(
            nom, dtype=modeles.dtype_calcul(), quantization_config=modeles.config_quantification(quantification),
            device_map={"": modeles.appareil()} if torch.cuda.is_available() else None).eval()

    def _prompt(self, type_media: str, consigne: str) -> str:
        messages = [{"role": "user", "content": [{"type": type_media}, {"type": "text", "text": consigne}]}]
        return self.processeur.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def _generer(self, entrees: dict, max_new_tokens: int) -> list[str]:
        entrees = {k: (v.to(self.model.device) if hasattr(v, "to") else v) for k, v in entrees.items()}
        sortie = self.model.generate(**entrees, max_new_tokens=max_new_tokens, do_sample=False)
        return self.processeur.batch_decode(sortie[:, entrees["input_ids"].shape[1]:], skip_special_tokens=True)

    def classer_images(self, images: list, classes: list[str], consigne: str, batch: int = 16, max_new_tokens: int = 16) -> list[int | None]:
        """Indice de la classe nommée dans la réponse (la première qui apparaît), None si aucune ne l'est."""
        prompt = self._prompt("image", consigne.format(classes=", ".join(classes)))
        res = []
        for i in range(0, len(images), batch):
            lot = [im.convert("RGB") for im in images[i : i + batch]]
            entrees = self.processeur(text=[prompt] * len(lot), images=[[im] for im in lot], return_tensors="pt", padding=True)
            res += [classe_lue(r, classes) for r in self._generer(entrees, max_new_tokens)]
        return res

    def transcrire(self, audios: list, consigne: str, batch: int = 8, max_new_tokens: int = 160) -> list[str]:
        """Transcription de chaque signal (tableaux à 16 kHz)."""
        prompt = self._prompt("audio", consigne)
        res = []
        for i in range(0, len(audios), batch):
            lot = list(audios[i : i + batch])
            entrees = self.processeur(text=[prompt] * len(lot), audio=lot, return_tensors="pt", padding=True)
            res += [r.strip() for r in self._generer(entrees, max_new_tokens)]
        return res

    def liberer(self):
        del self.model
        torch.cuda.empty_cache()


def classe_lue(reponse: str, classes: list[str]) -> int | None:
    """Classe nommée dans la réponse, sans tenir compte de la casse ni des espaces : la plus tôt dans le texte, et à
    position égale la plus longue (une classe peut commencer par le nom d'une autre)."""
    texte = re.sub(r"\s+", "", reponse.lower())
    noms = [re.sub(r"\s+", "", c.lower()) for c in classes]
    trouves = [(texte.find(n), -len(n), i) for i, n in enumerate(noms) if n in texte]
    return min(trouves)[2] if trouves else None
