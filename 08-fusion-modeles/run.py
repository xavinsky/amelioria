"""Fusion de deux compétences d'une même base, sans réentraîner.

Deux spécialistes sont fine-tunés à partir du même modèle (routage de messages bancaires, extraction des entités
nommées d'une phrase), puis réunis par arithmétique des tâches : θ = base + Σ λ_i (θ_i − base), avec un poids λ_i par
compétence. Les poids sont choisis sur une grille, sur des exemples d'entraînement qu'aucun spécialiste n'a vus : on
retient la plus forte des plus faibles rétentions (part du gain du spécialiste gardée), puis la plus forte rétention
moyenne.
Chaque compétence est mesurée sur son propre test, sur les mêmes questions pour la base, les spécialistes, la fusion
réglée, la fusion à poids 1 (ce qu'apporte le réglage) et le témoin multitâche (un fine-tune sur les deux jeux mêlés,
le réentraînement que la fusion évite).
La fusion de modèles quelconques, avec les autres méthodes, est dans `fusionner.py`.
Étapes : base -> spécialistes et témoin (entraînement) -> réglage des poids (validation) -> mesures -> critère.
"""

import itertools
import pathlib
import random
import sys

sys.path.insert(0, str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "commun").is_dir())))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import torch  # noqa: E402
from transformers import AutoModelForCausalLM  # noqa: E402

import fusion  # noqa: E402
from commun import config, donnees, entrainement, evaluation, modeles, preuve, rapport, reprise  # noqa: E402


def exactitude(cfg, tok, model, comp, questions) -> dict:
    ev = comp.evaluation
    return evaluation.exactitude(model, tok, questions, ev.mode, ev.max_new_tokens, evaluation.systeme(comp),
                                 ev.get("batch", 32), etiquettes=donnees.etiquettes(comp.donnees))


def mesurer(cfg, tok, model, tests) -> dict:
    """Exactitude de chaque compétence sur son test, plus la perplexité générale (oubli)."""
    model.to(modeles.appareil()).eval()
    res = {}
    for comp in cfg.competences:
        res[comp.nom] = exactitude(cfg, tok, model, comp, tests[comp.nom])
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


def fusionner(etat_base: dict, etats: list[dict], poids: list[float]) -> dict:
    return fusion.fusionner_etats("arithmetique_taches", etat_base, etats, poids)


def regler(cfg, tok, etat_base: dict, etats: list[dict]) -> tuple[list[float], dict]:
    """Un poids par compétence, choisi sur la validation ; renvoie les poids et la rétention qu'ils y obtiennent."""
    noms = [c.nom for c in cfg.competences]
    valid = {}
    for c in cfg.competences:   # les exemples d'entraînement qui suivent ceux qu'ont lus les spécialistes de cette graine
        d = config.Cfg.envelopper({**c.donnees.en_dict(), "graine": cfg.graine})
        valid[c.nom] = donnees.charger_qa(d, "train", d.n_train + cfg.reglage.n_valid)[d.n_train:]
        assert len(valid[c.nom]) == cfg.reglage.n_valid, f"jeu trop court : {c.nom}"
    model = AutoModelForCausalLM.from_pretrained(cfg.base.nom, dtype=torch.bfloat16)

    def sur_validation(etat_modele) -> dict:
        model.load_state_dict(etat_modele, strict=False)
        model.to(modeles.appareil()).eval()
        return {c.nom: exactitude(cfg, tok, model, c, valid[c.nom])["exactitude"] for c in cfg.competences}

    ref = reprise.etape("valid-references", lambda: {
        "base": sur_validation(etat_base), **{n: sur_validation(e)[n] for n, e in zip(noms, etats)}})

    def retentions(poids) -> dict:
        cle = "-".join(f"{w:g}" for w in poids)
        res = reprise.etape(f"valid-{cle}", lambda: sur_validation(fusionner(etat_base, etats, poids)))
        r = {n: (res[n] - ref["base"][n]) / max(ref[n] - ref["base"][n], 1e-9) for n in noms}
        print(f"[validation] λ {cle} : rétention " + ", ".join(f"{n} {v:.3f}" for n, v in r.items()), flush=True)
        return r

    essais = [(list(p), retentions(p)) for p in itertools.product(cfg.reglage.grille, repeat=len(noms))]
    poids, r = max(essais, key=lambda e: (round(min(e[1].values()), 4), round(sum(e[1].values()) / len(noms), 4)))
    return poids, {n: round(v, 4) for n, v in r.items()}


def critere(cfg, resultats) -> dict:
    """Le critère fixé dans la config, appliqué à la fusion réglée : gain net sur la base et non-infériorité au
    spécialiste (borne basse de fusion − spécialiste ≥ −marge × gain du spécialiste), pour chaque compétence."""
    fus, base, marge = resultats["fusion_reglee"], resultats["base"], cfg.critere.marge
    detail = {}
    for comp in cfg.competences:
        spe = resultats[f"specialiste_{comp.nom}"][comp.nom]
        gain = spe["exactitude"] - base[comp.nom]["exactitude"]
        sur_base = preuve.difference_appariee(base[comp.nom]["succes"], fus[comp.nom]["succes"])
        sur_spe = preuve.difference_appariee(spe["succes"], fus[comp.nom]["succes"])
        detail[comp.nom] = {"gain_specialiste": round(gain, 4), "fusion_moins_base": sur_base, "fusion_moins_specialiste": sur_spe,
                            "seuil": round(-marge * gain, 4),
                            "atteint": int(gain > 0 and sur_base["ic95"][0] > 0 and sur_spe["ic95"][0] >= -marge * gain)}
    print(f"[critère] fusion réglée, marge {marge:.0%} : " + " ; ".join(
        f"{n} : fusion − spécialiste {d['fusion_moins_specialiste']['difference']:+.3f} (borne basse "
        f"{d['fusion_moins_specialiste']['ic95'][0]:+.3f}, seuil {d['seuil']:+.3f}) -> {'atteint' if d['atteint'] else 'non atteint'}"
        for n, d in detail.items()))
    return {"marge": marge, **detail, "atteint": int(all(d["atteint"] for d in detail.values()))}


def main():
    cfg = config.charger(__file__)
    tok = modeles.charger_tokenizer(cfg.base.nom)
    tests = {}   # mêmes questions pour tous les modèles
    for c in cfg.competences:
        debut = cfg.evaluation.test_debut
        tests[c.nom] = donnees.charger_qa(c.donnees, "test", debut + c.evaluation.n)[debut:]
        assert len(tests[c.nom]) == c.evaluation.n, f"jeu de test trop court : {c.nom}"
    resultats = {"base": reprise.etape("mesure-base", lambda: mesurer_dossier(cfg, tok, cfg.base.nom, tests))}

    chemins, tous = {}, []
    for comp in cfg.competences:
        ex = exemples(cfg, tok, comp)
        tous += ex
        chemins[comp.nom] = entrainer(cfg, tok, f"specialiste-{comp.nom}", ex, comp.entrainement)
        resultats[f"specialiste_{comp.nom}"] = reprise.etape(f"mesure-{comp.nom}", lambda c=comp: mesurer_dossier(cfg, tok, chemins[c.nom], tests))

    random.Random(cfg.graine).shuffle(tous)
    e = cfg.competences[0].entrainement
    e = config.Cfg.envelopper({**e.en_dict(), "max_length": max(c.entrainement.max_length for c in cfg.competences)})
    chemin = entrainer(cfg, tok, "temoin-multitache", tous, e)
    resultats["temoin_multitache"] = reprise.etape("mesure-multitache", lambda: mesurer_dossier(cfg, tok, chemin, tests))

    etat_base = etat(cfg.base.nom)
    etats = [etat(chemins[c.nom]) for c in cfg.competences]
    for c, e in zip(cfg.competences, etats):
        print(f"[fusion] spécialiste {c.nom} : écart relatif à la base {fusion.ecart_relatif(e, etat_base):.2%}")
    poids, retention = regler(cfg, tok, etat_base, etats)

    def mesurer_fusion(p, dossier: str | None = None):
        model = AutoModelForCausalLM.from_pretrained(cfg.base.nom, dtype=torch.float32)
        model.load_state_dict(fusionner(etat_base, etats, p), strict=False)
        res = mesurer(cfg, tok, model.to(torch.bfloat16), tests)
        if dossier and cfg.get("sauvegarder", True):
            modeles.sauvegarder(model, tok, f"{cfg.sortie}/{dossier}")
        del model
        torch.cuda.empty_cache()
        return res

    resultats["fusion_poids_un"] = reprise.etape("mesure-fusion-poids-un", lambda: mesurer_fusion([1.0] * len(etats)))
    resultats["fusion_reglee"] = reprise.etape("mesure-fusion-reglee", lambda: mesurer_fusion(poids, "modele-fusionne"))

    base = resultats["base"]
    conservation = {}
    for nom in ("temoin_multitache", "fusion_poids_un", "fusion_reglee"):
        for comp in cfg.competences:
            gain_spe = resultats[f"specialiste_{comp.nom}"][comp.nom]["exactitude"] - base[comp.nom]["exactitude"]
            conservation.setdefault(nom, {})[comp.nom] = round((resultats[nom][comp.nom]["exactitude"] - base[comp.nom]["exactitude"]) / gain_spe, 4) if gain_spe else None
    effet = {c.nom: preuve.difference_appariee(resultats["fusion_poids_un"][c.nom]["succes"], resultats["fusion_reglee"][c.nom]["succes"])
             for c in cfg.competences}

    rapport.enregistrer(cfg, **resultats, poids_regles={c.nom: w for c, w in zip(cfg.competences, poids)},
                        retention_validation=retention, effet_du_reglage=effet,
                        conservation_du_gain_du_specialiste=conservation, critere=critere(cfg, resultats))


if __name__ == "__main__":
    main()
