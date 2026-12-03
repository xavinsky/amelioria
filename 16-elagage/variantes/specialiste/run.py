"""Élagage d'un petit modèle spécialisé : un modèle qui ne sert qu'à une tâche peut perdre une grande part de ses poids.

Le spécialiste (base fine-tunée sur le routage de messages bancaires) est élagué par plusieurs méthodes, puis cicatrisé
par distillation depuis lui-même, sur des messages de la tâche. Récupérer un modèle généraliste élagué demande des
milliards de tokens à petite taille ; récupérer une seule tâche en demande bien moins (Sanh et al. 2020, Xia et al. 2022).
Chaque modèle est mesuré sur les mêmes 1 000 messages de test : exactitude, paramètres, durée de l'évaluation,
perplexité générale (ce que le modèle élagué perd hors de sa tâche).
Étapes : spécialiste (entraînement) -> pour chaque méthode : élaguer -> mesurer -> cicatriser -> mesurer -> critère.
"""

import copy
import pathlib
import random
import sys

sys.path.insert(0, str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "commun").is_dir())))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, DataCollatorForLanguageModeling, TrainingArguments  # noqa: E402

import cicatrisation  # noqa: E402
import elagage  # noqa: E402
from commun import config, donnees, entrainement, evaluation, modeles, preuve, rapport, reprise  # noqa: E402


def mesurer(cfg, tok, model, test, textes) -> dict:
    """Mesures sur une copie en bf16 : le modèle mesuré ne change pas (il peut encore être entraîné en float32)."""
    m = copy.deepcopy(model).to(modeles.appareil(), dtype=modeles.dtype_calcul()).eval()
    modeles.sans_autocast(m)
    m.gradient_checkpointing_disable()   # après une cicatrisation : la génération doit garder son cache, comme le spécialiste
    m.config.use_cache = True
    ev = cfg.evaluation
    res = {"parametres_M": round(sum(p.numel() for p in m.parameters()) / 1e6, 1),
           "sparsite_lineaires": elagage.sparsite_reelle(m),
           "tache": evaluation.exactitude(m, tok, test, ev.mode, ev.max_new_tokens, evaluation.systeme(cfg), ev.batch,
                                          etiquettes=donnees.etiquettes(cfg.donnees)),
           "perplexite_generale": evaluation.perplexite(m, tok, textes, 256)}
    del m
    torch.cuda.empty_cache()
    return res


def entrainer_specialiste(cfg, tok) -> str:
    """Fine-tune complet de la base sur la tâche ; relit le modèle déjà entraîné avec la même configuration."""
    dossier = pathlib.Path(cfg.sortie) / "specialiste"
    marque = dossier / "empreinte"
    if marque.exists() and marque.read_text().strip() == reprise.EMPREINTE:
        print("[reprise] spécialiste relu")
        return str(dossier)
    d = config.Cfg.envelopper({**cfg.donnees.en_dict(), "graine": cfg.graine})   # sous-ensemble propre à la graine
    train = donnees.charger_qa(d, "train")
    model, _ = modeles.charger_llm(cfg.base.nom, "float32")
    e = cfg.specialiste.entrainement
    trainer = entrainement.sft(model, tok, entrainement.exemples_sft(tok, train, evaluation.systeme(cfg)), e,
                               str(dossier / "trainer"), max_length=e.max_length)
    modeles.sauvegarder(trainer.model, tok, dossier)
    print(f"[specialiste] {len(train)} exemples, {trainer.mesures}")
    del trainer, model
    torch.cuda.empty_cache()
    if reprise.EMPREINTE:
        marque.write_text(reprise.EMPREINTE)
    return str(dossier)


def textes_tache(cfg, tok, n: int, graine: int) -> list[str]:
    """Conversations complètes de la tâche (consigne, message, intention attendue), au format du prompt d'évaluation."""
    d = config.Cfg.envelopper({**cfg.donnees.en_dict(), "graine": graine})
    return [modeles.prompt_texte(tok, ex["question"], evaluation.systeme(cfg)) + ex["reponse"] + tok.eos_token
            for ex in donnees.charger_qa(d, "train", n)]


def elaguer(model, tok, m, calibration) -> list:
    """Élague `model` en place selon la méthode `m` ; renvoie les rappels qui gardent les zéros pendant la cicatrisation."""
    if m.methode in ("wanda", "2:4"):
        normes = elagage.normes_entrees(model, tok, calibration, longueur=1024)
        masques = elagage.elaguer_non_structure(model, "wanda", m.get("sparsite", 0.5), normes, "2:4" if m.methode == "2:4" else None)
        return [elagage.GarderMasques(model, masques)]
    if m.methode == "couches":
        scores = elagage.importance_couches(model, tok, calibration, longueur=1024)
        a_retirer = scores.argsort()[: m.n_couches].tolist()
        print(f"[elagage] {m.nom} : blocs retirés {sorted(a_retirer)}")
        elagage.supprimer_couches(model, a_retirer)
        return []
    if m.methode == "largeur":
        elagage.reduire_largeur(model, elagage.importance_neurones(model, tok, calibration, longueur=1024), m.ratio_largeur)
        return []
    raise ValueError(m.methode)


def methode(cfg, tok, m, chemin_specialiste, test, textes_ppl, calibration, textes_cic) -> dict:
    model = AutoModelForCausalLM.from_pretrained(chemin_specialiste, dtype=torch.float32).to(modeles.appareil())
    with torch.no_grad():
        rappels = elaguer(model, tok, m, calibration)
    res = {"elague": mesurer(cfg, tok, model, test, textes_ppl)}
    enseignant = AutoModelForCausalLM.from_pretrained(chemin_specialiste, dtype=modeles.dtype_calcul()).to(modeles.appareil())
    enseignant.eval().requires_grad_(False)
    c = cfg.cicatrisation
    trainer = cicatrisation.TrainerDistillation(
        model=model, args=TrainingArguments(**entrainement.arguments(c.entrainement, f"{cfg.sortie}/cicatrisation-{m.nom}")),
        train_dataset=entrainement.blocs_texte(tok, textes_cic, c.longueur_bloc),
        data_collator=DataCollatorForLanguageModeling(tok, mlm=False), enseignant=enseignant, tranche=c.get("tranche"),
        callbacks=rappels)
    with entrainement.mesurer() as cout:
        reprise.entrainer(trainer)
    model = entrainement.liberer(trainer).model
    del trainer, enseignant
    torch.cuda.empty_cache()
    res["cicatrise"] = mesurer(cfg, tok, model, test, textes_ppl)
    res["cout_cicatrisation"] = cout
    del model
    torch.cuda.empty_cache()
    return res


def critere(cfg, res) -> dict:
    """Le critère fixé dans la config, appliqué à la méthode désignée."""
    c = cfg.critere
    spe, cic = res["specialiste"], res[c.methode]["cicatrise"]
    ecart = preuve.difference_appariee(spe["tache"]["succes"], cic["tache"]["succes"])
    gain_duree = round(1 - cic["tache"]["secondes"] / spe["tache"]["secondes"], 4)
    gain_parametres = round(1 - cic["parametres_M"] / spe["parametres_M"], 4)
    atteint = int(ecart["ic95"][0] >= -c.marge and max(gain_duree, gain_parametres) >= c.gain_min)
    print(f"[critère] {c.methode} : élagué cicatrisé − spécialiste {ecart['difference']:+.3f} (borne basse {ecart['ic95'][0]:+.3f}, "
          f"seuil {-c.marge:+.3f}) ; gain en durée {gain_duree:.0%}, en paramètres {gain_parametres:.0%} (seuil {c.gain_min:.0%}) "
          f"-> {'atteint' if atteint else 'non atteint'}")
    return {"methode": c.methode, "cicatrise_moins_specialiste": ecart, "gain_duree": gain_duree,
            "gain_parametres": gain_parametres, "atteint": atteint}


def main():
    cfg = config.charger(__file__)
    tok = modeles.charger_tokenizer(cfg.base.nom)
    test = donnees.charger_qa(cfg.donnees, "test", cfg.evaluation.n)
    textes_ppl = donnees.textes_generaux(cfg.evaluation.n_textes_generaux, graine=123, split="test")
    calibration = textes_tache(cfg, tok, cfg.calibration.n, graine=7)
    textes_cic = textes_tache(cfg, tok, cfg.cicatrisation.n_messages, graine=cfg.graine + 1000)
    random.Random(cfg.graine).shuffle(textes_cic)

    chemin = entrainer_specialiste(cfg, tok)
    res = {"specialiste": reprise.etape("mesure-specialiste", lambda: mesurer(
        cfg, tok, AutoModelForCausalLM.from_pretrained(chemin, dtype=torch.float32), test, textes_ppl))}
    for m in cfg.methodes:
        res[m.nom] = reprise.etape(f"methode-{m.nom}", lambda m=m: methode(cfg, tok, m, chemin, test, textes_ppl, calibration, textes_cic))
    for m in cfg.methodes:   # comparaisons appariées au spécialiste, sur les mêmes messages
        for etat in ("elague", "cicatrise"):
            res[m.nom][f"{etat}_moins_specialiste"] = preuve.difference_appariee(res["specialiste"]["tache"]["succes"],
                                                                               res[m.nom][etat]["tache"]["succes"])
    verdict = critere(cfg, res) if cfg.get("critere") and cfg.critere.methode in res else None
    rapport.enregistrer(cfg, **res, **({"critere": verdict} if verdict else {}))


if __name__ == "__main__":
    main()
