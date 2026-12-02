"""Fusion de deux compétences d'une même base, sans réentraîner.

Deux spécialistes sont fine-tunés à partir du même modèle (routage de messages bancaires, extraction des entités
nommées d'une phrase), puis fusionnés par plusieurs méthodes (linéaire, arithmétique des tâches, TIES, DARE-TIES).
Chaque compétence est mesurée sur son propre test, pour la base, chaque spécialiste, chaque fusion et le témoin
multitâche (un fine-tune sur les deux jeux mêlés), sur les mêmes questions : l'écart apparié dit ce que la fusion
garde de chaque spécialiste et ce qu'elle ajoute à la base.
Étapes : base -> spécialistes et témoin (entraînement) -> fusions -> mesures -> critère -> rapport.
"""

import pathlib
import random
import sys

sys.path.insert(0, str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "commun").is_dir())))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import torch  # noqa: E402
from transformers import AutoModelForCausalLM  # noqa: E402

import fusion  # noqa: E402
from commun import config, donnees, entrainement, evaluation, modeles, preuve, rapport, reprise  # noqa: E402


def mesurer(cfg, tok, model, tests) -> dict:
    """Exactitude de chaque compétence sur son test, plus la perplexité générale (oubli)."""
    model.to(modeles.appareil()).eval()
    res = {}
    for comp in cfg.competences:
        ev = comp.evaluation
        res[comp.nom] = evaluation.exactitude(model, tok, tests[comp.nom], ev.mode, ev.max_new_tokens, evaluation.systeme(comp),
                                              ev.get("batch", 32), etiquettes=donnees.etiquettes(comp.donnees))
    textes = donnees.textes_generaux(cfg.evaluation.n_textes_generaux, graine=123, split="test")
    res["perplexite_generale"] = evaluation.perplexite(model, tok, textes, 512)
    model.to("cpu")
    return res


def mesurer_dossier(cfg, tok, dossier, tests) -> dict:
    model = AutoModelForCausalLM.from_pretrained(dossier, dtype=torch.bfloat16)
    res = mesurer(cfg, tok, model, tests)
    del model
    torch.cuda.empty_cache()
    return res


def exemples(cfg, tok, comp) -> list[dict]:
    """Exemples d'entraînement d'une compétence, chacun avec son message système ; sous-ensemble propre à la graine."""
    d = config.Cfg.envelopper({**comp.donnees.en_dict(), "graine": cfg.graine})
    return entrainement.exemples_sft(tok, donnees.charger_qa(d, "train"), evaluation.systeme(comp))


def entrainer(cfg, tok, nom: str, ex: list[dict], e) -> str:
    """Fine-tune complet de la base ; relit le modèle déjà entraîné avec la même configuration."""
    dossier = pathlib.Path(cfg.sortie) / nom
    marque = dossier / "empreinte"
    if marque.exists() and marque.read_text().strip() == reprise.EMPREINTE:
        print(f"[reprise] {nom} relu")
        return str(dossier)
    model, _ = modeles.charger_llm(cfg.base.nom, "float32")
    trainer = entrainement.sft(model, tok, ex, e, str(dossier / "trainer"), max_length=e.max_length)
    modeles.sauvegarder(trainer.model, tok, dossier)
    print(f"[{nom}] {len(ex)} exemples, {trainer.mesures}")
    del trainer, model
    torch.cuda.empty_cache()
    if reprise.EMPREINTE:
        marque.write_text(reprise.EMPREINTE)
    return str(dossier)


def etat(chemin) -> dict:
    m = AutoModelForCausalLM.from_pretrained(chemin, dtype=torch.float32)
    return {k: v.detach() for k, v in m.state_dict().items()}


def critere(cfg, resultats) -> dict:
    """Le critère fixé dans la config, appliqué à la fusion désignée : gain net sur la base et non-infériorité au
    spécialiste (borne basse de fusion − spécialiste ≥ −marge × gain du spécialiste), pour chaque compétence."""
    c = cfg.critere
    fus, base, marge = resultats[f"fusion_{c.fusion}"], resultats["base"], c.marge
    detail = {}
    for comp in cfg.competences:
        spe = resultats[f"specialiste_{comp.nom}"][comp.nom]
        gain = spe["exactitude"] - base[comp.nom]["exactitude"]
        sur_base = preuve.difference_appariee(base[comp.nom]["succes"], fus[comp.nom]["succes"])
        sur_spe = preuve.difference_appariee(spe["succes"], fus[comp.nom]["succes"])
        detail[comp.nom] = {"gain_specialiste": round(gain, 4), "fusion_moins_base": sur_base, "fusion_moins_specialiste": sur_spe,
                            "seuil": round(-marge * gain, 4),
                            "atteint": int(gain > 0 and sur_base["ic95"][0] > 0 and sur_spe["ic95"][0] >= -marge * gain)}
    print(f"[critère] {c.fusion}, marge {marge:.0%} : " + " ; ".join(
        f"{n} : fusion − spécialiste {d['fusion_moins_specialiste']['difference']:+.3f} (borne basse "
        f"{d['fusion_moins_specialiste']['ic95'][0]:+.3f}, seuil {d['seuil']:+.3f}) -> {'atteint' if d['atteint'] else 'non atteint'}"
        for n, d in detail.items()))
    return {"fusion": c.fusion, "marge": marge, **detail, "atteint": int(all(d["atteint"] for d in detail.values()))}


def main():
    cfg = config.charger(__file__)
    tok = modeles.charger_tokenizer(cfg.base.nom)
    tests = {c.nom: donnees.charger_qa(c.donnees, "test", c.evaluation.n) for c in cfg.competences}   # mêmes questions pour tous les modèles
    resultats = {"base": reprise.etape("mesure-base", lambda: mesurer_dossier(cfg, tok, cfg.base.nom, tests))}

    chemins, tous = {}, []
    for comp in cfg.competences:
        ex = exemples(cfg, tok, comp)
        tous += ex
        chemins[comp.nom] = entrainer(cfg, tok, f"specialiste-{comp.nom}", ex, comp.entrainement)
        resultats[f"specialiste_{comp.nom}"] = reprise.etape(f"mesure-{comp.nom}", lambda c=comp: mesurer_dossier(cfg, tok, chemins[c.nom], tests))

    if cfg.get("temoin_multitache"):
        random.Random(cfg.graine).shuffle(tous)
        e = cfg.competences[0].entrainement
        e = config.Cfg.envelopper({**e.en_dict(), "max_length": max(c.entrainement.max_length for c in cfg.competences)})
        chemin = entrainer(cfg, tok, "temoin-multitache", tous, e)
        resultats["temoin_multitache"] = reprise.etape("mesure-multitache", lambda: mesurer_dossier(cfg, tok, chemin, tests))

    etat_base = etat(cfg.base.nom)
    etats = [etat(chemins[c.nom]) for c in cfg.competences]
    for c, e in zip(cfg.competences, etats):
        print(f"[fusion] spécialiste {c.nom} : écart relatif à la base {fusion.ecart_relatif(e, etat_base):.2%}")
    for f in cfg.fusions:
        nom = f"fusion_{f.methode}"
        poids = [f.get("poids", 1.0 / len(etats) if f.methode == "lineaire" else 1.0)] * len(etats)
        fusionne = fusion.fusionner_etats(f.methode, etat_base, etats, poids, f.get("densite", 0.5), 0.5, cfg.graine)

        def evaluer(fusionne=fusionne):
            model = AutoModelForCausalLM.from_pretrained(cfg.base.nom, dtype=torch.float32)
            model.load_state_dict(fusionne, strict=False)
            res = mesurer(cfg, tok, model.to(torch.bfloat16), tests)
            del model
            torch.cuda.empty_cache()
            return res

        resultats[nom] = reprise.etape(f"mesure-{nom}", evaluer)
        del fusionne

    base = resultats["base"]
    conservation, ecarts = {}, {}
    for nom, res in resultats.items():
        if not (nom.startswith("fusion_") or nom == "temoin_multitache"):
            continue
        for comp in cfg.competences:
            spe = resultats[f"specialiste_{comp.nom}"][comp.nom]
            gain_spe = spe["exactitude"] - base[comp.nom]["exactitude"]
            conservation.setdefault(nom, {})[comp.nom] = round((res[comp.nom]["exactitude"] - base[comp.nom]["exactitude"]) / gain_spe, 4) if gain_spe else None
            ecarts.setdefault(nom, {})[comp.nom] = preuve.difference_appariee(spe["succes"], res[comp.nom]["succes"])

    verdict = critere(cfg, resultats) if cfg.get("critere") and f"fusion_{cfg.critere.fusion}" in resultats else None
    rapport.enregistrer(cfg, **resultats, conservation_du_gain_du_specialiste=conservation, ecart_au_specialiste=ecarts,
                        **({"critere": verdict} if verdict else {}))


if __name__ == "__main__":
    main()
