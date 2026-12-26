"""Extension locale de moteur-publication : les contenus qu'AmeliorIA génère depuis son dépôt (pages de
méthode, catalogue des exemples, arbre et graphes de décision). Voir catalogue.py et fiches.py."""

import re

import catalogue
import fiches
from moteur_publication.rendu import BuildError, relative, slugify

depot = None
generateur = None


def preparer(cfg):
    global depot, generateur
    depot = catalogue.Catalogue()
    try:
        depot.fiches = fiches.ids_des_methodes(depot)
        depot.github = cfg.github
        depot.verifier_menu(next(p["groups"] for p in cfg.site["pages"] if p["key"] == "methodes"))
    except ValueError as err:
        raise BuildError(str(err)) from None
    generateur = fiches.Generateur(depot)


def entrees(cfg, page, group):
    return generateur.entrees(group) if page == "methodes" else []


def avant(cfg, meta, body, sec_id, path):
    """Repères de la méthode, « Essayer dans le dépôt », compteurs, comparatif, catalogue, références."""
    try:
        if meta.get("dossier"):
            num = str(meta["dossier"])[:2]
            head, sep, rest = body.partition("\n## ")
            body = head.rstrip() + "\n\n" + depot.en_bref(num, path) + (sep + rest if sep else "")
            body = body.rstrip() + "\n\n" + depot.essayer(num, path)
        if meta.get("compteurs"):
            for cle, valeur in depot.compteurs().items():
                body = body.replace("{{" + cle + "}}", str(valeur))
            if "{{" in body:
                raise BuildError(f"{path}: compteur inconnu {re.search(r'{{[^}]*}}', body).group(0)}")
        if meta.get("comparatif"):
            body = body.rstrip() + "\n\n## Comparer les méthodes\n\n" + depot.comparatif(meta["comparatif"])
        if meta.get("catalogue"):
            carte, depot.liens_carte, depot.ancres_carte = depot.carte(meta["id"], slugify)
            intro, titre, suite = body.partition("\n## ")
            body = "\n\n".join([intro.rstrip(), carte, depot.bilan(), (titre + suite).strip(), depot.tableau_complet(),
                                depot.versions_cloud()])
    except ValueError as err:
        raise BuildError(str(err)) from None
    if meta.get("references"):
        body = body.rstrip() + "\n\n## Références\n\n" + "".join(
            f"- [{label}]({url})\n" for label, url in meta["references"].items())
    return body


def apres(cfg, renderer, meta, section, path):
    """Liens de la carte, arbre de décision et graphe de décision en tête de section."""
    source = relative(cfg, path)
    if meta.get("catalogue"):
        renderer.links += [(path, c) for c in depot.liens_carte]
        section["anchors"] += list(dict.fromkeys(depot.ancres_carte))
    for cle, dessin, erreurs, libelle in (("arbre", "arbre", (KeyError, ValueError), "arbre"),
                                          ("decision", "decision", (KeyError, ValueError, TypeError), "graphe de décision")):
        if meta.get(cle):
            try:
                figure, cibles = getattr(depot, dessin)(meta[cle], section["id"], source)
            except erreurs as err:
                raise BuildError(f"{path}: {libelle} mal décrit ({err})") from None
            renderer.links += [(path, c) for c in cibles]
            section["html"] = figure + section["html"]


def motif_titre(cfg, section):
    """Titre des pages de méthode : Concept et Exemple de code."""
    if section["page"] != "methodes":
        return None
    return "{titre} : améliorer un modèle d'IA" if section["nav"] == "Concept" else "{titre}"
