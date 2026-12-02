"""Réflexion contre vote, à coût égal : deux façons de dépenser plus de calcul à l'inférence sur la même question.

Gemma 4 peut réfléchir avant de répondre (réflexion activée par le gabarit de conversation) : une seule réponse,
longue. L'exemple 20 dépense le calcul autrement : plusieurs réponses courtes et un vote. Les deux sont mesurés sur les
mêmes problèmes GSM8K, et le vote est pris sur autant de réponses qu'il en faut pour égaler les tokens de la réflexion.
Coût = tokens générés (la génération domine le temps). Génération par vLLM, dans son propre venv.
"""

import collections
import pathlib
import re
import sys

sys.path.insert(0, str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "commun").is_dir())))

from transformers import AutoTokenizer  # noqa: E402

from commun import config, donnees, evaluation, modeles, preuve, rapport, reprise  # noqa: E402

FIN_REFLEXION = "<channel|>"


def reponse_finale(texte: str) -> str:
    """Ce qui suit la réflexion, sans les marqueurs du gabarit (la réflexion peut contenir des « Answer: » provisoires)."""
    return re.sub(r"<\|?[a-z_]+\|?>", "", texte.rsplit(FIN_REFLEXION, 1)[-1]).strip()


def vote(textes):
    nombres = [n for n in (donnees.extraire_nombre(reponse_finale(t)) for t in textes) if n is not None]
    return collections.Counter(nombres).most_common(1)[0][0] if nombres else ""


def main():
    cfg = config.charger(__file__)
    tok = AutoTokenizer.from_pretrained(cfg.modele)
    qs = donnees.charger_qa(cfg.donnees, "test", cfg.evaluation.n)
    ev, v, e = cfg.evaluation, cfg.vllm, cfg.echantillonnage

    def prompts(reflexion: bool):
        return [tok.apply_chat_template([{"role": "user", "content": f"{q['question']} {cfg.consigne}"}], tokenize=False,
                                        add_generation_prompt=True, enable_thinking=reflexion) for q in qs]

    def generer(reflexion, max_new_tokens, n=1, temperature=0.0, **autres):
        return modeles.generer_vllm(cfg.modele, prompts(reflexion), v.python, max_new_tokens=max_new_tokens, temperature=temperature,
                                    n=n, graine=cfg.graine, texte_brut=False, avec_tokens=True, skip_special_tokens=False,
                                    gpu_memory_utilization=v.gpu_memory_utilization, max_model_len=v.max_model_len,
                                    options_llm=v.get("options_llm"), **autres)

    ok = lambda t, q: evaluation.correct(reponse_finale(t), q["cible"], "nombre")
    res = {}
    textes, tokens = reprise.etape("glouton", lambda: generer(False, ev.max_new_tokens))
    res["glouton"] = {**preuve.taux([ok(t, q) for t, q in zip(textes, qs)]), "tokens_moyens": round(sum(tokens) / len(tokens), 1)}

    textes, tokens = reprise.etape("reflexion", lambda: generer(True, ev.max_new_tokens_reflexion, temperature=e.temperature,
                                                                 top_p=e.top_p, top_k=e.top_k))
    res["reflexion"] = {**preuve.taux([ok(t, q) for t, q in zip(textes, qs)]), "tokens_moyens": round(sum(tokens) / len(tokens), 1),
                        "part_tronquee": round(sum(n >= ev.max_new_tokens_reflexion for n in tokens) / len(tokens), 4),
                        "exemple": textes[0][-600:]}

    N = cfg.n_echantillons
    ech, tok_ech = reprise.etape("echantillons", lambda: generer(False, ev.max_new_tokens, n=N, temperature=e.temperature,
                                                                  top_p=e.top_p, top_k=e.top_k))
    moyenne_ech = sum(map(sum, tok_ech)) / (N * len(qs))
    k = max(1, min(N, round(res["reflexion"]["tokens_moyens"] / moyenne_ech)))   # réponses de même coût que la réflexion
    res["vote_cout_egal"] = {**preuve.taux([vote(r[:k]) == q["cible"] for r, q in zip(ech, qs)]), "k": k,
                             "tokens_moyens": round(sum(sum(t[:k]) for t in tok_ech) / len(qs), 1)}
    res["vote_N"] = {**preuve.taux([vote(r) == q["cible"] for r, q in zip(ech, qs)]), "k": N,
                     "tokens_moyens": round(sum(map(sum, tok_ech)) / len(qs), 1),
                     "courbe": {f"k={j}": round(sum(vote(r[:j]) == q["cible"] for r, q in zip(ech, qs)) / len(qs), 4)
                                for j in (1, 2, 4, 8, 16, 32) if j <= N}}

    ecarts = {"reflexion_moins_glouton": preuve.difference_appariee(res["glouton"]["succes"], res["reflexion"]["succes"]),
              "reflexion_moins_vote_cout_egal": preuve.difference_appariee(res["vote_cout_egal"]["succes"], res["reflexion"]["succes"]),
              "vote_N_moins_glouton": preuve.difference_appariee(res["glouton"]["succes"], res["vote_N"]["succes"])}
    atteint = int(ecarts["reflexion_moins_glouton"]["ic95"][0] > 0)
    print(f"[critère] réflexion − glouton {ecarts['reflexion_moins_glouton']['difference']:+.3f} "
          f"{ecarts['reflexion_moins_glouton']['ic95']} -> {'atteint' if atteint else 'non atteint'} ; réflexion − vote à "
          f"{k} réponses (même coût) {ecarts['reflexion_moins_vote_cout_egal']['difference']:+.3f} {ecarts['reflexion_moins_vote_cout_egal']['ic95']}")
    rapport.enregistrer(cfg, **res, ecarts=ecarts, critere={"atteint": atteint})


if __name__ == "__main__":
    main()
