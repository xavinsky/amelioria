"""Extension de contexte démontrée sur des tâches de récupération notées à la génération, avec témoin et critère figé.

Une exécution (une graine) compare quatre modèles sur les mêmes questions :
- `origine`        : le modèle d'origine ;
- `echelle_seule`  : la mise à l'échelle RoPE sans entraînement (ablation, rapportée sans seuil) ;
- `recette`        : mise à l'échelle puis entraînement long (livres PG-19 mêlés de pages web courtes) ;
- `temoin`         : le même entraînement sans la mise à l'échelle (`recette.temoin: sans_echelle`), ou, pour PoSE,
                     les mêmes blocs aux positions consécutives (`positions_consecutives`).

Types de recette (`recette.type`) : `yarn_long` (entraînement aux longueurs visées) et `pose` (blocs courts aux positions
espacées, voir pose.py). Avec `entrainement.lora`, l'entraînement est une LoRA dont plongements et normes restent
entraînables (LongLoRA) ; sans, tous les poids sont entraînés, maintenus en fp32 sous autocast bf16.

Les familles de tâches sont celles que `calibrer` a retenues d'après le seul modèle d'origine (calibrage.json) : le
critère est fixé avant toute mesure de la recette. Le critère (section `critere`) porte sur chaque famille retenue :
1. à la longueur visée, recette − origine a sa borne basse à 95 % au-dessus de 0, et le score de la recette à cette
   longueur vaut au moins `ratio_fenetre` fois celui de l'origine dans sa fenêtre ;
2. recette − témoin a sa borne basse au-dessus de 0 à la longueur visée ;
3. dans la fenêtre d'origine, la recette perd au plus `marge_fenetre` sur l'origine.
Si 1 ou 3 manque, le verdict est fixé : le témoin n'est pas entraîné.
"""

from __future__ import annotations

import gc
import hashlib
import importlib.util
import json
import pathlib
import sys

sys.path.insert(0, str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "commun").is_dir())))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import torch
from transformers import AutoConfig, AutoModelForCausalLM, Trainer, TrainingArguments, default_data_collator

import donnees_longues
import pose
import taches_longues
from commun import config, entrainement, evaluation, modeles, preuve, rapport, reprise

_spec = importlib.util.spec_from_file_location("extension_contexte_run", pathlib.Path(__file__).resolve().parent / "run.py")
_run = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_run)
configurer_rope = _run.configurer_rope

RACINE = pathlib.Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- modèles

def configuration(cfg, echelle: bool):
    """Config du modèle : avec la mise à l'échelle RoPE du bloc `contexte`, ou celle d'origine."""
    conf = AutoConfig.from_pretrained(cfg.modele.nom)
    return configurer_rope(conf, cfg.contexte) if echelle else conf


def charger(cfg, conf, dtype=torch.bfloat16, chemin: str | None = None):
    return AutoModelForCausalLM.from_pretrained(chemin or cfg.modele.nom, config=conf, dtype=dtype).to(modeles.appareil())


def preparer_entrainement(cfg, model):
    """Poids entraînables en fp32 (les mises à jour de pas 2e-5 se perdent dans l'arrondi bf16) ; avec `lora`, adaptateurs
    LoRA plus plongements et normes (LongLoRA)."""
    lora = cfg.entrainement.get("lora")
    if lora:
        from peft import get_peft_model

        model = get_peft_model(model, entrainement.config_lora(lora))
        for nom, p in model.named_parameters():
            if lora.get("plongements_et_normes", True) and ("embed_tokens" in nom or "norm" in nom):
                p.requires_grad = True
    else:
        model.float()
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    if cfg.entrainement.get("gradient_checkpointing"):
        model.enable_input_require_grads()
    return model


def perte_par_blocs(model, input_ids, labels, position_ids=None, bloc: int = 1024):
    """Perte de prédiction du token suivant sans matérialiser les logits de toute la séquence (8 192 × 49 152 en fp32 =
    1,6 Gio, plusieurs fois avec le gradient) : la couche de sortie s'applique par blocs de `bloc` positions, recalculés
    à la rétropropagation."""
    from torch.utils.checkpoint import checkpoint

    nu = model.get_base_model() if hasattr(model, "get_base_model") else model
    # Le calcul se fait ici hors du `forward` du modèle, donc hors de l'autocast que le Trainer y installe : sans lui, les
    # poids fp32 donnent des produits matriciels fp32 quatre fois plus lents.
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available() and modeles.bf16_actif()):
        h = nu.model(input_ids=input_ids, position_ids=position_ids, use_cache=False).last_hidden_state[:, :-1]
        cibles = labels[:, 1:]
        tete = nu.get_output_embeddings()
        somme = h.new_zeros((), dtype=torch.float32)
        for i in range(0, h.shape[1], bloc):
            somme = somme + checkpoint(lambda a, b: torch.nn.functional.cross_entropy(tete(a).float().flatten(0, 1), b.flatten(), ignore_index=-100,
                                                                                      reduction="sum"), h[:, i : i + bloc], cibles[:, i : i + bloc],
                                       use_reentrant=False)
    return somme / (cibles != -100).sum().clamp(min=1)


class TrainerLong(Trainer):
    """Trainer dont la perte est calculée par blocs (voir perte_par_blocs)."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.model_accepts_loss_kwargs = False   # perte moyenne par micro-lot : le Trainer la divise par l'accumulation

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        perte = perte_par_blocs(model, inputs["input_ids"], inputs["labels"], inputs.get("position_ids"))
        return (perte, None) if return_outputs else perte


def entrainer(cfg, nom: str, conf, jeu, tok):
    """Entraîne un modèle sur `jeu` et le renvoie en bf16, prêt à mesurer. Les poids sont gardés dans le dossier de
    sortie : une exécution reprise relit les bras déjà entraînés."""
    dossier = pathlib.Path(cfg.sortie) / nom
    if (dossier / "modele" / "config.json").exists():
        print(f"[reprise] bras « {nom} » relu depuis {dossier / 'modele'}")
        return charger(cfg, conf, chemin=str(dossier / "modele"))
    base_bf16 = cfg.entrainement.get("lora") and modeles.bf16_actif()   # sans autocast bf16 (CPU), tout reste en fp32
    model = charger(cfg, conf, dtype=torch.bfloat16 if base_bf16 else torch.float32)
    model = preparer_entrainement(cfg, model)
    e = cfg.entrainement
    trainer = TrainerLong(model=model, args=TrainingArguments(**entrainement.arguments(e, str(dossier))), train_dataset=jeu,
                          data_collator=default_data_collator)
    with entrainement.mesurer() as m:
        reprise.entrainer(trainer)
    print(f"[entrainement] {nom} : {m}", flush=True)
    model = trainer.model
    if e.get("lora"):
        model = model.merge_and_unload()
    entrainement.liberer(trainer)
    del trainer
    model = modeles.sans_autocast(model).to(torch.bfloat16)
    model.save_pretrained(dossier / "modele")
    gc.collect()
    torch.cuda.empty_cache()
    return model


def jeu_entrainement(cfg, tok, avec_positions_espacees: bool):
    """Exemples d'entraînement de la graine ; PoSE ajoute les position_ids (espacés pour la recette, consécutifs pour le
    témoin sur les mêmes blocs)."""
    e = cfg.entrainement
    n = e.max_steps * e.accumulation * e.get("batch", 1)
    blocs = donnees_longues.jeu(tok, cfg.donnees, n, cfg.graine)
    if cfg.recette.type != "pose":
        return donnees_longues.Exemples(blocs)
    import random

    rng = random.Random(cfg.graine)
    fenetre = int(cfg.contexte.get("original") or AutoConfig.from_pretrained(cfg.modele.nom).max_position_embeddings) * cfg.contexte.facteur
    pos = [pose.positions(len(b), fenetre, rng) if avec_positions_espacees else list(range(len(b))) for b in blocs]
    return donnees_longues.Exemples(blocs, pos)


# ---------------------------------------------------------------- mesures

def familles(cfg, calibrage: dict) -> list[dict]:
    """Familles de tâches retenues par le calibrage, avec leurs paramètres de la config."""
    retenues = set(calibrage["retenues"])
    return [dict(t) for t in cfg.taches if t["nom"] in retenues]


def perplexites(model, tok, cfg, livres):
    """Perplexité à la longueur d'origine (wikitext, test) et à la longueur visée (livres PG-19 de validation)."""
    from commun import donnees

    para = donnees.textes_generaux(240, graine=123, min_caracteres=200, split="test")
    courts = ["\n".join(para[i : i + 12]) for i in range(0, len(para), 12)]
    longueur = cfg.evaluation.longueur_cible
    textes = [tok.decode(tok(l, add_special_tokens=False)["input_ids"][:longueur]) for l in livres[:4]]
    return {"perplexite_fenetre": evaluation.perplexite(model, tok, courts, 2048, batch=1),
            f"perplexite_{longueur}": evaluation.perplexite(model, tok, textes, longueur, batch=1)}


def mesurer(model, tok, cfg, fams, livres, graine0: int, longueurs: list[int], n: int | dict, avec_ppl: bool = False) -> dict:
    """`famille@longueur` -> taux de réussite sur les mêmes questions ; `n` est un nombre ou un dict longueur -> nombre."""
    res = {}
    for f in fams:
        for L in longueurs:
            nL = n[L] if isinstance(n, dict) else n
            cle = f"{f['nom']}@{L}"
            res[cle] = taches_longues.evaluer(model, tok, f, L, nL, graine0, livres, cfg.evaluation.budget_lot)
            print(f"[mesure] {cle} : {res[cle]['taux']:.3f} (n={nL})", flush=True)
    if avec_ppl:
        res.update(perplexites(model, tok, cfg, livres))
    return res


def longueurs_criteres(cfg) -> list[int]:
    return [cfg.evaluation.longueur_fenetre, cfg.evaluation.longueur_cible]


def longueurs_courbe(cfg) -> list[int]:
    return list(cfg.evaluation.get("courbe", []))


def n_par_longueur(cfg) -> dict:
    ev = cfg.evaluation
    return {**{L: ev.n for L in longueurs_criteres(cfg)}, **{L: ev.get("n_courbe", 100) for L in longueurs_courbe(cfg)}}


def partage(cfg, nom: str, fonction):
    """Mesure indépendante de la graine (origine, mise à l'échelle seule) : calculée une fois pour toutes les graines."""
    cle = hashlib.sha256(json.dumps([cfg.modele.nom, cfg.contexte.en_dict(), cfg.evaluation.en_dict(), cfg.taches,
                                     nom], sort_keys=True, default=str).encode()).hexdigest()[:12]
    chemin = RACINE / "sorties" / f"{cfg.methode_dossier.replace('/', '--')}--partage" / f"{nom}-{cle}.json"
    if chemin.exists():
        print(f"[partage] {nom} relu")
        return json.loads(chemin.read_text(encoding="utf-8"))
    res = fonction()
    chemin.parent.mkdir(parents=True, exist_ok=True)
    chemin.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    return res


# ---------------------------------------------------------------- critère

def critere(cfg, fams, res, avec_temoin: bool) -> dict:
    """Critère figé (voir l'en-tête du module) ; sans témoin, il ne juge que les conditions 1 et 3."""
    c, L, W = cfg.critere, cfg.evaluation.longueur_cible, cfg.evaluation.longueur_fenetre
    detail, ok = {}, True
    for f in fams:
        k, kw = f"{f['nom']}@{L}", f"{f['nom']}@{W}"
        vs_origine = preuve.difference_appariee(res["origine"][k]["succes"], res["recette"][k]["succes"])
        ratio = round(res["recette"][k]["taux"] / max(res["origine"][kw]["taux"], 1e-9), 4)
        perte = round(res["origine"][kw]["taux"] - res["recette"][kw]["taux"], 4)
        d = {"recette_moins_origine": vs_origine, "ratio_fenetre": ratio, "perte_fenetre": perte,
             "recette_moins_echelle_seule": preuve.difference_appariee(res["echelle_seule"][k]["succes"], res["recette"][k]["succes"]),
             "condition_1": int(vs_origine["ic95"][0] > 0 and ratio >= c.ratio_fenetre), "condition_3": int(perte <= c.marge_fenetre)}
        if avec_temoin:
            d["recette_moins_temoin"] = preuve.difference_appariee(res["temoin"][k]["succes"], res["recette"][k]["succes"])
            d["condition_2"] = int(d["recette_moins_temoin"]["ic95"][0] > 0)
        ok &= all(d[x] for x in ("condition_1", "condition_3") + (("condition_2",) if avec_temoin else ()))
        detail[f["nom"]] = d
        print(f"[critère] {f['nom']} : recette − origine {vs_origine['difference']:+.3f} {vs_origine['ic95']}, ratio fenêtre {ratio:.2f}, "
              f"perte fenêtre {perte:+.3f}" + (f", recette − témoin {d['recette_moins_temoin']['difference']:+.3f} "
              f"{d['recette_moins_temoin']['ic95']}" if avec_temoin else ""), flush=True)
    # Sans témoin, l'échec est définitif mais la réussite ne l'est pas : le critère n'est atteint qu'avec le témoin.
    atteint = int(ok and avec_temoin)
    verdict = "atteint" if atteint else ("non atteint" if not ok else "conditions 1 et 3 remplies, témoin à mesurer")
    print(f"[critère] graine {cfg.graine} : {verdict}", flush=True)
    return {"familles": detail, "atteint": atteint, "arret_avant_temoin": int(not avec_temoin and not ok), "verdict": verdict}


# ---------------------------------------------------------------- étapes

def chemin_calibrage(cfg, fichier: str) -> pathlib.Path:
    """calibrage.json de la variante ; le test rapide écrit le sien dans le dossier de sortie, sans toucher au calibrage figé."""
    if cfg.quick:
        return pathlib.Path(cfg.sortie) / "calibrage.json"
    return pathlib.Path(fichier).resolve().parent / "calibrage.json"


def lire_calibrage(chemin: pathlib.Path) -> dict:
    if not chemin.exists():
        raise SystemExit(f"{chemin} manque : lancer d'abord `python calibrer.py` de la variante (calibrage sur l'origine seule)")
    return json.loads(chemin.read_text(encoding="utf-8"))


def calibrer(fichier: str):
    """Retient les familles que le modèle d'origine réussit dans sa fenêtre et manque à la longueur visée, sur des
    questions distinctes de celles de la mesure. N'utilise aucun modèle entraîné."""
    cfg = config.charger(fichier)
    tok = modeles.charger_tokenizer(cfg.modele.nom)
    livres = donnees_longues.livres_validation(cfg.evaluation.n_livres)
    origine = charger(cfg, configuration(cfg, echelle=False))
    ca = cfg.calibrage
    res, retenues = {}, []
    for f in cfg.taches:
        r = mesurer(origine, tok, cfg, [f], livres, ca.graine0, longueurs_criteres(cfg), ca.n)
        fen, cib = r[f"{f['nom']}@{cfg.evaluation.longueur_fenetre}"], r[f"{f['nom']}@{cfg.evaluation.longueur_cible}"]
        garde = fen["taux"] >= ca.min_fenetre and cib["taux"] <= ca.max_cible
        res[f["nom"]] = {"fenetre": fen["taux"], "cible": cib["taux"], "retenue": garde}
        if garde:
            retenues.append(f["nom"])
    sortie = chemin_calibrage(cfg, fichier)
    sortie.write_text(json.dumps({"regle": {"fenetre_au_moins": ca.min_fenetre, "cible_au_plus": ca.max_cible, "n": ca.n},
                                  "mesures": res, "retenues": retenues}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=1), f"\nretenues : {retenues} -> {sortie}")


def main(fichier: str):
    cfg = config.charger(fichier)
    tok = modeles.charger_tokenizer(cfg.modele.nom)
    calibrage = lire_calibrage(chemin_calibrage(cfg, fichier))
    fams = familles(cfg, calibrage)
    if not fams:
        raise SystemExit("aucune famille retenue par le calibrage : la tâche est mal calibrée pour ce modèle")
    livres = donnees_longues.livres_validation(cfg.evaluation.n_livres)
    longueurs = longueurs_criteres(cfg) + longueurs_courbe(cfg)
    n = n_par_longueur(cfg)
    res: dict = {}

    def mesure_bras(model, avec_ppl=True, courbe=True):
        return mesurer(model, tok, cfg, fams, livres, 0, longueurs if courbe else longueurs_criteres(cfg), n, avec_ppl)

    def origine_ou_echelle(nom, echelle):
        def f():
            model = charger(cfg, configuration(cfg, echelle))
            r = mesure_bras(model)
            del model
            gc.collect()
            torch.cuda.empty_cache()
            return r
        return partage(cfg, nom, f)

    res["origine"] = origine_ou_echelle("origine", False)
    res["echelle_seule"] = origine_ou_echelle("echelle_seule", True)

    pose_ = cfg.recette.type == "pose"
    modele = entrainer(cfg, "recette", configuration(cfg, True), jeu_entrainement(cfg, tok, True), tok)
    res["recette"] = reprise.etape("mesure_recette", lambda: mesure_bras(modele))
    del modele
    gc.collect()
    torch.cuda.empty_cache()

    res["critere"] = critere(cfg, fams, res, avec_temoin=False)
    if res["critere"]["arret_avant_temoin"]:
        return finir(cfg, res, calibrage)

    # Témoin : même entraînement sans l'ingrédient testé (mise à l'échelle ; ou, pour PoSE, positions espacées).
    temoin_conf = configuration(cfg, echelle=pose_)
    modele = entrainer(cfg, "temoin", temoin_conf, jeu_entrainement(cfg, tok, False), tok)
    res["temoin"] = reprise.etape("mesure_temoin", lambda: mesure_bras(modele, courbe=False))
    del modele
    res["critere"] = critere(cfg, fams, res, avec_temoin=True)
    finir(cfg, res, calibrage)


def finir(cfg, res, calibrage):
    res["calibrage"] = calibrage
    if not cfg.get("garder_modeles", False):
        import shutil

        for nom in ("recette", "temoin"):
            shutil.rmtree(pathlib.Path(cfg.sortie) / nom, ignore_errors=True)
    rapport.enregistrer(cfg, **res)
