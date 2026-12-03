"""Modèle généraliste multimodal (Gemma 4) utilisé sans entraînement, comme témoin d'un modèle fine-tuné.

Question à laquelle il répond : faut-il fine-tuner un petit modèle spécialisé, ou un gros modèle généraliste qui voit
et entend fait-il aussi bien sans entraînement ? Le généraliste est chargé en 4 bits (NF4) pour tenir sur 12 Go et
répond en génération gloutonne, sur les mêmes exemples de test que le modèle fine-tuné. Les encodeurs d'images et de
son restent en bf16 (moins de 1 Gio) : en NF4, Gemma n'entend plus. La quantification ne touche pas non plus les tables
d'embeddings : la table par couche de Gemma (environ 5 Gio en bf16 pour E4B) est gardée en RAM, ce qui
laisse sur la carte la place des images et du son.
"""

from __future__ import annotations

import gc
import json
import pathlib
import re

import torch

from . import modeles


ENCODEURS = ["model.vision_tower", "model.audio_tower", "model.embed_vision", "model.embed_audio"]


def resultats_sauves(gabarit: str, graine: int, sections: tuple[str, ...]) -> dict:
    """Sections d'un `resultats.json` déjà calculé (`gabarit` : dossier relatif à la racine, avec `{graine}`), pour
    mesurer le témoin seul, apparié au modèle fine-tuné sans le réentraîner."""
    racine = pathlib.Path(__file__).resolve().parents[1]
    sauves = json.loads((racine / gabarit.format(graine=graine) / "resultats.json").read_text(encoding="utf-8"))
    return {s: sauves[s] for s in sections}


def table_par_couche_en_ram(model) -> None:
    """Déplace la table d'embeddings par couche (une simple lecture de lignes) en RAM : les indices y descendent, les
    lignes lues remontent sur la carte."""
    table = getattr(model.model.language_model, "embed_tokens_per_layer", None)
    if table is None or not torch.cuda.is_available():
        return
    dev = modeles.appareil()
    table.to("cpu")
    table.register_forward_pre_hook(lambda m, args: tuple(a.to("cpu") for a in args))
    table.register_forward_hook(lambda m, args, sortie: sortie.to(dev))
    torch.cuda.empty_cache()


class Generaliste:
    def __init__(self, nom: str, quantification: str | None = "4bit"):
        from transformers import AutoModelForImageTextToText, AutoProcessor

        gc.collect()                    # les modèles entraînés juste avant rendent leur mémoire
        torch.cuda.empty_cache()
        self.processeur = AutoProcessor.from_pretrained(nom)
        self.processeur.tokenizer.padding_side = "left"   # génération par lots : le prompt finit au même endroit
        config = modeles.config_quantification(quantification)
        if config is not None:          # la tête de sortie et les encodeurs ne sont pas quantifiés
            config.llm_int8_skip_modules = ["lm_head", *ENCODEURS]
        self.model = AutoModelForImageTextToText.from_pretrained(
            nom, dtype=modeles.dtype_calcul(), quantization_config=config,
            device_map={"": modeles.appareil()} if torch.cuda.is_available() else None).eval()
        table_par_couche_en_ram(self.model)
        self._memoire("chargé")

    @staticmethod
    def _memoire(etape: str) -> None:
        if torch.cuda.is_available():
            libre, total = torch.cuda.mem_get_info()
            print(f"[généraliste] {etape} : {torch.cuda.memory_allocated() / 2**30:.2f} Gio alloués, "
                  f"pic {torch.cuda.max_memory_allocated() / 2**30:.2f}, libre {libre / 2**30:.2f} sur {total / 2**30:.2f}", flush=True)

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
        self._memoire("fin des réponses")
        del self.model
        torch.cuda.empty_cache()


def classe_lue(reponse: str, classes: list[str]) -> int | None:
    """Classe nommée dans la réponse, sans tenir compte de la casse ni des espaces : la plus tôt dans le texte, et à
    position égale la plus longue (une classe peut commencer par le nom d'une autre)."""
    texte = re.sub(r"\s+", "", reponse.lower())
    noms = [re.sub(r"\s+", "", c.lower()) for c in classes]
    trouves = [(texte.find(n), -len(n), i) for i, n in enumerate(noms) if n in texte]
    return min(trouves)[2] if trouves else None
