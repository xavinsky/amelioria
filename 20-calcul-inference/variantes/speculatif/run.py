"""Décodage spéculatif : un petit modèle (l'assistant) propose plusieurs tokens, le grand (la cible) les vérifie en une
seule passe et garde ceux qu'il aurait choisis. En génération gloutonne, la sortie est celle de la cible seule ; seul
le temps change. Le gain dépend de la part des tokens de l'assistant que la cible accepte.

La cible est mesurée seule et assistée, prompt par prompt, en alternant l'ordre des deux (une dérive de vitesse de la
carte touche les deux également). Trois configurations :
- `config.yaml` : gain utile en production (bf16), jugé sur le temps par token et sur une exactitude équivalente ;
- `config-identite.yaml` : sorties identiques et temps par token en bf16 et float32 ;
  à la première divergence d'une sortie, l'écart entre les logits des deux tokens dit si elle tient à un quasi ex aequo ;
- réalignement de l'assistant après un fine-tuning de la cible (`config-realignement.yaml`) : l'assistant d'origine ne
  prédit plus ses tokens ; distillation sur les sorties de la cible fine-tunée (DistillSpec, Zhou et al. 2023), contre
  un témoin entraîné sur les mêmes questions avec les solutions humaines que la cible a apprises.
"""

import functools
import gc
import pathlib
import sys
import time

sys.path.insert(0, str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "commun").is_dir())))

import torch  # noqa: E402

from commun import config, donnees, entrainement, evaluation, modeles, preuve, rapport, reprise  # noqa: E402


@torch.no_grad()
def generer_un(cible, tok, prompt, max_new_tokens, assistant=None, penalite=None) -> dict:
    """Génère un prompt en glouton ; mesure le temps, les tokens produits et les passes de la cible."""
    passes = [0]
    crochet = cible.register_forward_hook(lambda *a: passes.__setitem__(0, passes[0] + 1))
    dev = next(cible.parameters()).device
    reglages = dict(max_new_tokens=max_new_tokens, do_sample=False, assistant_model=assistant, pad_token_id=tok.pad_token_id)
    if penalite is not None:   # sinon la pénalité de répétition de la config de génération du modèle
        reglages["repetition_penalty"] = penalite
    try:
        enc = tok(prompt, return_tensors="pt").to(dev)
        torch.cuda.synchronize() if dev.type == "cuda" else None
        t0 = time.perf_counter()
        ids = cible.generate(**enc, **reglages)[0, enc["input_ids"].shape[1]:]
        torch.cuda.synchronize() if dev.type == "cuda" else None
        duree = time.perf_counter() - t0
        n = max(len(ids), 1)
        return {"ids": ids.tolist(), "texte": tok.decode(ids, skip_special_tokens=True), "secondes": duree,
                "secondes_par_token": duree / n, "tokens_par_passe": n / max(passes[0], 1)}
    finally:
        crochet.remove()


def generer_un_par_un(cible, tok, prompts, max_new_tokens, assistant=None, penalite=None) -> list[dict]:
    """Chaque prompt seul, après un préchauffage."""
    generer_un(cible, tok, prompts[0], max_new_tokens, assistant, penalite)
    return [generer_un(cible, tok, p, max_new_tokens, assistant, penalite) for p in prompts]


def generer_alterne(cible, assistant, tok, prompts, max_new_tokens, penalite=None, debut=0) -> tuple[list[dict], list[dict]]:
    """Chaque prompt par la cible seule et par la cible assistée, l'ordre des deux alternant d'un prompt à l'autre."""
    aides = (None, assistant)
    for aide in aides:   # préchauffage
        generer_un(cible, tok, prompts[0], max_new_tokens, aide, penalite)
    res = ([], [])
    for i, p in enumerate(prompts, debut):
        for k in ((0, 1) if i % 2 == 0 else (1, 0)):
            res[k].append(generer_un(cible, tok, p, max_new_tokens, aides[k], penalite))
    return res


def resume(sorties, test) -> dict:
    ok = [evaluation.correct(s["texte"], q["cible"], "nombre") for s, q in zip(sorties, test)]
    moy = lambda k: round(sum(s[k] for s in sorties) / len(sorties), 4)
    return {**preuve.taux(ok), "secondes_par_token": moy("secondes_par_token"), "tokens_par_passe": moy("tokens_par_passe"),
            "secondes_par_probleme": moy("secondes"), "sorties": sorties}


def assistee(seule, avec) -> dict:
    """Ce que change l'assistant, prompt par prompt : temps par token, sorties identiques, exactitude."""
    return {"temps_par_token": preuve.ecart_moyen_apparie([s["secondes_par_token"] for s in seule["sorties"]],
                                                          [s["secondes_par_token"] for s in avec["sorties"]]),
            "acceleration": round(seule["secondes_par_token"] / avec["secondes_par_token"], 3),
            "part_identique": round(sum(a["ids"] == b["ids"] for a, b in zip(seule["sorties"], avec["sorties"])) / len(avec["sorties"]), 4),
            "exactitude": preuve.difference_appariee(seule["succes"], avec["succes"])}


@torch.no_grad()
def divergences(cible, tok, prompts, seule, avec) -> list[dict]:
    """Pour chaque sortie qui diffère : la position du premier token différent et, recalculé en une passe sur le préfixe
    commun, l'écart entre les logits de la cible pour le token qu'elle a choisi seule et pour celui obtenu assistée."""
    dev = next(cible.parameters()).device
    res = []
    for p, s, a in zip(prompts, seule["sorties"], avec["sorties"]):
        if s["ids"] == a["ids"]:
            continue
        i = next((k for k, (x, y) in enumerate(zip(s["ids"], a["ids"])) if x != y), min(len(s["ids"]), len(a["ids"])))
        if i >= min(len(s["ids"]), len(a["ids"])):
            res.append({"position": i, "ecart_logits": None})   # l'une des deux sorties s'arrête là
            continue
        ids = torch.cat([tok(p, return_tensors="pt")["input_ids"][0], torch.tensor(s["ids"][:i], dtype=torch.long)])
        logits = cible(input_ids=ids[None].to(dev), use_cache=False).logits[0, -1].float()
        res.append({"position": i, "ecart_logits": round(abs((logits[s["ids"][i]] - logits[a["ids"][i]]).item()), 5)})
    return res


def charger(nom, dtype="bfloat16"):
    model, _ = modeles.charger_llm(nom, dtype)
    return model.eval()


def realignement(cfg, tok, train, test, prompts, m, penalite) -> dict:
    """Fine-tune la cible, entraîne les deux assistants réalignés, puis mesure la cible seule et avec chaque assistant."""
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
    sortie = {"seule": resume(generer_un_par_un(cible, tok, prompts, m, penalite=penalite), test)}
    for nom, a in (("assistant_origine", charger(cfg.assistant)), *assistants.items()):
        a.to(modeles.appareil())
        sortie[nom] = resume(generer_un_par_un(cible, tok, prompts, m, a, penalite), test)
        a.to("cpu")
    del cible, assistants
    torch.cuda.empty_cache()
    return sortie


def juger(c, e: dict) -> dict:
    """Verdict sur la cible d'origine. Le temps par token doit baisser nettement avec l'assistant. Avec `part_identique`,
    les sorties doivent rester celles de la cible seule, sans écart net d'exactitude ; avec `acceleration_min`, le gain
    doit atteindre ce facteur et l'exactitude rester équivalente (perte exclue au-delà de `marge_exactitude`)."""
    plus_vite = e["temps_par_token"]["ic95"][1] < 0
    if c.get("part_identique") is not None:
        nom = "acceleration_sans_changer_les_sorties"
        ok = plus_vite and e["part_identique"] >= c.part_identique and not e["exactitude"]["net"]
    else:
        nom = "acceleration_a_exactitude_equivalente"
        ok = plus_vite and e["acceleration"] >= c.acceleration_min and e["exactitude"]["ic95"][0] >= -c.marge_exactitude
    print(f"[critère] {c.precision} : accélération ×{e['acceleration']}, sorties identiques {e['part_identique']:.0%}, "
          f"exactitude assistée − seule {e['exactitude']['difference']:+.3f} {e['exactitude']['ic95']} -> "
          f"{'atteint' if ok else 'non atteint'}")
    return {nom: int(ok), "atteint": int(ok)}


def main():
    cfg = config.charger(__file__)
    tok = modeles.charger_tokenizer(cfg.cible)
    d = config.Cfg.envelopper({**cfg.donnees.en_dict(), "graine": cfg.graine})   # problèmes tirés selon la graine
    test = donnees.charger_qa(d, "test", cfg.donnees.n_test)
    prompts = [modeles.prompt_texte(tok, q["question"], cfg.systeme) for q in test]
    m, penalite = cfg.generation.max_new_tokens, cfg.generation.get("repetition_penalty")
    res, ecarts, identite = {}, {}, {}

    taille = cfg.get("bloc", 100)
    for precision in cfg.precisions:
        paire = functools.cache(lambda precision=precision: (charger(cfg.cible, precision), charger(cfg.assistant, precision)))

        def bloc(debut, paire=paire):
            cible, assistant = paire()
            seule, avec = generer_alterne(cible, assistant, tok, prompts[debut:debut + taille], m, penalite, debut)
            div = divergences(cible, tok, prompts[debut:debut + taille], {"sorties": seule}, {"sorties": avec})
            print(f"[spéculatif] {precision} : {debut + len(seule)}/{len(prompts)} problèmes", flush=True)
            return {"seule": seule, "assistant": avec, "divergences": div}

        # un point de reprise par bloc de problèmes : une mesure sur tout le jeu dure des heures
        blocs = [reprise.etape(f"cible-origine-{precision}-{d}", lambda d=d: bloc(d)) for d in range(0, len(prompts), taille)]
        del paire, bloc
        gc.collect()
        torch.cuda.empty_cache()
        seule, avec = (resume([s for b in blocs for s in b[k]], test) for k in ("seule", "assistant"))
        divs = [x for b in blocs for x in b["divergences"]]
        res[f"{precision}_seule"], res[f"{precision}_avec_assistant"] = seule, avec
        e = ecarts[f"{precision}_assistant"] = assistee(seule, avec)
        gaps = sorted(x["ecart_logits"] for x in divs if x["ecart_logits"] is not None)
        identite[precision] = {"divergences": divs, "ecart_logits_median": gaps[len(gaps) // 2] if gaps else None}
        print(f"[spéculatif] {precision} : accélération ×{e['acceleration']}, sorties identiques {e['part_identique']:.0%}, "
              f"{len(divs)} divergences, écart de logits médian {identite[precision]['ecart_logits_median']}")

    critere = juger(cfg.critere, ecarts[f"{cfg.critere.precision}_assistant"])

    if cfg.get("fine_tuning_cible"):
        train = donnees.charger_qa(d, "train")
        r = reprise.etape("cible-fine-tunee", lambda: realignement(cfg, tok, train, test, prompts, m, penalite))
        for k, v in r.items():
            res[f"fine_tunee_{'seule' if k == 'seule' else 'avec_' + k}"] = v
        for nom in ("assistant_origine", "assistant_distille", "assistant_temoin_humain"):
            ecarts[f"fine_tunee_{nom}"] = assistee(res["fine_tunee_seule"], res[f"fine_tunee_avec_{nom}"])
        passes = lambda k: [s["tokens_par_passe"] for s in res[k]["sorties"]]
        for nom, autre in (("origine", "assistant_origine"), ("temoin", "assistant_temoin_humain")):
            ecarts[f"distille_moins_{nom}_tokens_par_passe"] = preuve.ecart_moyen_apparie(
                passes(f"fine_tunee_avec_{autre}"), passes("fine_tunee_avec_assistant_distille"))
        do, dt = ecarts["distille_moins_origine_tokens_par_passe"], ecarts["distille_moins_temoin_tokens_par_passe"]
        b = int(do["ic95"][0] > 0 and dt["ic95"][0] > 0)
        critere |= {"realignement": b, "atteint": int(critere["atteint"] and b)}
        print(f"[critère] réalignement : tokens par passe distillé − origine {do['difference']:+.2f}, distillé − témoin "
              f"{dt['difference']:+.2f} -> {'atteint' if b else 'non atteint'}")

    for v in res.values():   # identifiants de tokens : utiles aux comparaisons, trop longs pour le rapport
        for s in v["sorties"]:
            s.pop("ids", None)
    rapport.enregistrer(cfg, **res, ecarts=ecarts, identite=identite, critere=critere)


if __name__ == "__main__":
    main()
