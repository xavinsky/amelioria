"""Décodage spéculatif : un petit modèle (l'assistant) propose plusieurs tokens, le grand (la cible) les vérifie en une
seule passe et garde ceux qu'il aurait choisis. En génération gloutonne, la sortie est celle de la cible seule ; seul
le temps change. Le gain dépend de la part des tokens de l'assistant que la cible accepte.

Après un fine-tuning de la cible, l'assistant d'origine ne prédit plus ses tokens et le gain baisse. On le réaligne
par distillation sur les sorties de la cible fine-tunée (DistillSpec, Zhou et al. 2023), contre un témoin entraîné
sur les mêmes questions avec les solutions humaines que la cible a apprises.
Étapes : cible d'origine seule / assistée -> fine-tuning de la cible -> sorties de la cible fine-tunée ->
deux assistants réalignés -> cible fine-tunée seule / avec chaque assistant -> critère.
"""

import pathlib
import sys
import time

sys.path.insert(0, str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "commun").is_dir())))

import torch  # noqa: E402

from commun import config, donnees, entrainement, evaluation, modeles, preuve, rapport, reprise  # noqa: E402


@torch.no_grad()
def generer_un_par_un(cible, tok, prompts, max_new_tokens, assistant=None) -> list[dict]:
    """Génère chaque prompt seul, en glouton ; mesure le temps, les tokens produits et les passes de la cible."""
    passes = [0]
    crochet = cible.register_forward_hook(lambda *a: passes.__setitem__(0, passes[0] + 1))
    dev = next(cible.parameters()).device
    reglages = dict(max_new_tokens=max_new_tokens, do_sample=False, assistant_model=assistant, pad_token_id=tok.pad_token_id)
    try:
        cible.generate(**tok(prompts[0], return_tensors="pt").to(dev), **reglages)   # préchauffage
        res = []
        for p in prompts:
            enc = tok(p, return_tensors="pt").to(dev)
            passes[0] = 0
            torch.cuda.synchronize() if dev.type == "cuda" else None
            t0 = time.perf_counter()
            ids = cible.generate(**enc, **reglages)[0, enc["input_ids"].shape[1]:]
            torch.cuda.synchronize() if dev.type == "cuda" else None
            n = max(len(ids), 1)
            res.append({"ids": ids.tolist(), "texte": tok.decode(ids, skip_special_tokens=True),
                        "secondes_par_token": (time.perf_counter() - t0) / n, "tokens_par_passe": n / max(passes[0], 1)})
        return res
    finally:
        crochet.remove()


def resume(sorties, test) -> dict:
    ok = [evaluation.correct(s["texte"], q["cible"], "nombre") for s, q in zip(sorties, test)]
    moy = lambda k: round(sum(s[k] for s in sorties) / len(sorties), 4)
    return {**preuve.taux(ok), "secondes_par_token": moy("secondes_par_token"), "tokens_par_passe": moy("tokens_par_passe"),
            "sorties": sorties}


def assistee(seule, avec) -> dict:
    """Ce que change l'assistant, prompt par prompt : temps par token, sorties identiques, exactitude."""
    return {"temps_par_token": preuve.ecart_moyen_apparie([s["secondes_par_token"] for s in seule["sorties"]],
                                                          [s["secondes_par_token"] for s in avec["sorties"]]),
            "acceleration": round(seule["secondes_par_token"] / avec["secondes_par_token"], 3),
            "part_identique": round(sum(a["ids"] == b["ids"] for a, b in zip(seule["sorties"], avec["sorties"])) / len(avec["sorties"]), 4),
            "exactitude": preuve.difference_appariee(seule["succes"], avec["succes"])}


def charger(nom, dtype="bfloat16"):
    model, _ = modeles.charger_llm(nom, dtype)
    return model.eval()


def main():
    cfg = config.charger(__file__)
    tok = modeles.charger_tokenizer(cfg.cible)
    test = donnees.charger_qa(cfg.donnees, "test", cfg.donnees.n_test)
    d = config.Cfg.envelopper({**cfg.donnees.en_dict(), "graine": cfg.graine})   # questions d'entraînement propres à la graine
    train = donnees.charger_qa(d, "train")
    prompts = [modeles.prompt_texte(tok, q["question"], cfg.systeme) for q in test]
    m = cfg.generation.max_new_tokens
    res = {}

    def origine():
        cible, assistant = charger(cfg.cible), charger(cfg.assistant)
        seule = resume(generer_un_par_un(cible, tok, prompts, m), test)
        avec = resume(generer_un_par_un(cible, tok, prompts, m, assistant), test)
        del cible, assistant
        torch.cuda.empty_cache()
        return {"seule": seule, "assistant_origine": avec}

    r = reprise.etape("cible-origine", origine)
    res["origine_seule"], res["origine_avec_assistant"] = r["seule"], r["assistant_origine"]

    def apres_fine_tuning():
        f = cfg.fine_tuning_cible
        model, _ = modeles.charger_llm(cfg.cible, "bfloat16")
        trainer = entrainement.sft(model, tok, entrainement.exemples_sft(tok, train, cfg.systeme), f.entrainement,
                                   f"{cfg.sortie}/cible-lora", peft_config=entrainement.config_lora(f.peft), max_length=f.entrainement.max_length)
        cible = entrainement.liberer(trainer).model.merge_and_unload().eval()
        cible.config.use_cache = True
        del trainer
        torch.cuda.empty_cache()
        # Sorties de la cible fine-tunée sur les questions d'entraînement : les données de la distillation.
        sorties = modeles.generer(cible, tok, [modeles.prompt_texte(tok, q["question"], cfg.systeme) for q in train],
                                  max_new_tokens=m, batch=cfg.realignement.generation_batch)
        cible.to("cpu")
        torch.cuda.empty_cache()
        assistants = {}
        for nom, reponses in (("assistant_distille", sorties), ("assistant_temoin_humain", [q["reponse"] for q in train])):
            a, _ = modeles.charger_llm(cfg.assistant, "float32")
            e = cfg.realignement.entrainement
            ex = entrainement.exemples_sft(tok, [{"question": q["question"], "reponse": r} for q, r in zip(train, reponses)], cfg.systeme)
            t = entrainement.sft(a, tok, ex, e, f"{cfg.sortie}/{nom}", max_length=e.max_length)
            assistants[nom] = entrainement.liberer(t).model.to("cpu", torch.bfloat16).eval()
            assistants[nom].config.use_cache = True
            del t, a
            torch.cuda.empty_cache()
        cible.to(modeles.appareil())
        sortie = {"seule": resume(generer_un_par_un(cible, tok, prompts, m), test)}
        for nom, a in (("assistant_origine", charger(cfg.assistant)), *assistants.items()):
            a.to(modeles.appareil())
            sortie[nom] = resume(generer_un_par_un(cible, tok, prompts, m, a), test)
            a.to("cpu")
        del cible, assistants
        torch.cuda.empty_cache()
        return sortie

    r = reprise.etape("cible-fine-tunee", apres_fine_tuning)
    for k, v in r.items():
        res[f"fine_tunee_{'seule' if k == 'seule' else 'avec_' + k}"] = v

    ecarts = {"origine_assistant": assistee(res["origine_seule"], res["origine_avec_assistant"])}
    for nom in ("assistant_origine", "assistant_distille", "assistant_temoin_humain"):
        ecarts[f"fine_tunee_{nom}"] = assistee(res["fine_tunee_seule"], res[f"fine_tunee_avec_{nom}"])
    passes = lambda k: [s["tokens_par_passe"] for s in res[k]["sorties"]]
    ecarts["distille_moins_origine_tokens_par_passe"] = preuve.ecart_moyen_apparie(passes("fine_tunee_avec_assistant_origine"),
                                                                                  passes("fine_tunee_avec_assistant_distille"))
    ecarts["distille_moins_temoin_tokens_par_passe"] = preuve.ecart_moyen_apparie(passes("fine_tunee_avec_assistant_temoin_humain"),
                                                                                 passes("fine_tunee_avec_assistant_distille"))

    o = ecarts["origine_assistant"]
    a = int(o["temps_par_token"]["ic95"][1] < 0 and o["part_identique"] >= cfg.critere.part_identique and not o["exactitude"]["net"])
    b = int(ecarts["distille_moins_origine_tokens_par_passe"]["ic95"][0] > 0 and ecarts["distille_moins_temoin_tokens_par_passe"]["ic95"][0] > 0)
    print(f"[critère] cible d'origine : accélération ×{o['acceleration']}, sorties identiques {o['part_identique']:.0%} -> "
          f"{'atteint' if a else 'non atteint'} ; réalignement : tokens par passe distillé − origine "
          f"{ecarts['distille_moins_origine_tokens_par_passe']['difference']:+.2f}, distillé − témoin "
          f"{ecarts['distille_moins_temoin_tokens_par_passe']['difference']:+.2f} -> {'atteint' if b else 'non atteint'}")
    for v in res.values():   # identifiants de tokens : utiles aux comparaisons, trop longs pour le rapport
        for s in v["sorties"]:
            s.pop("ids", None)
    rapport.enregistrer(cfg, **res, ecarts=ecarts, critere={"acceleration_sans_changer_les_sorties": a, "realignement": b, "atteint": int(a and b)})


if __name__ == "__main__":
    main()
