# 08 — Fusion de modèles (model merging)

> Additionner intelligemment les poids de plusieurs fine-tunes d'un même modèle pour obtenir un modèle qui cumule leurs compétences, **sans entraînement ni GPU**.

| Regroupe | Modifie | Local 12 Go | Test `--quick` |
|---|---|---|---|
| Model soups (moyenne), SLERP, task arithmetic, TIES, DARE (+TIES), fusion évolutionnaire | Tous les poids (combinaison) | ✅ fusion sur CPU/RAM, jusqu'à ~7B avec 64 Go de RAM, 70B+ avec mergekit en mode lazy | ✅ |

## Principe

Schéma : [docs/schemas-methodes.md](../docs/schemas-methodes.md#m08) (ce que la méthode ajoute ou modifie dans le transformer).

Deux fine-tunes d'un même modèle de base restent dans le même « bassin » de l'espace des poids. Leur combinaison donne souvent un modèle qui fonctionne, et qui hérite des deux.

On appelle **vecteur de tâche** la différence `τ_i = θ_i - θ_base` : ce que le fine-tuning i a ajouté.

| `methode` | Formule / idée | Base requise |
|---|---|---|
| `lineaire` | Moyenne pondérée des poids (model soup). Idéal pour des variantes d'un même entraînement | non |
| `slerp` | Interpolation sphérique entre **deux** modèles. Garde mieux la norme des poids | non |
| `arithmetique_taches` | `θ = base + Σ λ_i · τ_i`. On peut aussi *soustraire* une tâche (λ < 0) pour retirer un comportement | oui |
| `ties` | 1) garder les coordonnées de plus forte magnitude de chaque `τ_i` ; 2) élire un signe par coordonnée ; 3) moyenner seulement les valeurs d'accord. Réduit les interférences | oui |
| `dare_ties` | Comme TIES, mais on abandonne les coordonnées **au hasard** et on rééchelonne (`1/densité`) | oui |
| `dare_lineaire` | DARE puis arithmétique des tâches | oui |
| évolutionnaire | Un algorithme évolutionnaire cherche les poids et densités par couche qui maximisent un score (voir l'infra) | oui |

Les implémentations sont dans [`fusion.py`](fusion.py) : environ 100 lignes lisibles, en PyTorch pur, applicables tenseur par tenseur à n'importe quelle architecture.

## Modèles concernés

| Type de modèle | Exemples de modèles | Applicable | Remarques |
|---|---|---|---|
| LLM décodeur : fine-tunes d'un **même** modèle de base | Llama 3, Qwen2.5, Mistral 7B, Gemma 2 | ✅ cas principal | Mêmes formes de tenseurs. Les fusions entre familles différentes (Llama + Qwen) ne marchent pas |
| Adaptateurs LoRA d'une même base | — | ✅ | `peft` : `model.add_weighted_adapter([...], weights, combination_type="ties")` |
| Encodeurs, ViT, CLIP, Whisper | BERT, ViT, CLIP, Whisper | ✅ | Model soups sur CLIP/ViT (papier d'origine), WiSE-FT (fusion modèle fine-tuné / zéro-shot) |
| Diffusion | Stable Diffusion, SDXL | ✅ très courant | Fusion de checkpoints et de LoRA de style (outils : Automatic1111, ComfyUI, `sd-mecha`) |
| Modèles de tailles ou d'architectures différentes | — | ❌ | Il faut passer par la distillation ([SIGN06](../06-distillation)) |
| Modèle fermé via API | GPT-4o, Claude, Gemini | ❌ | Pas d'accès aux poids |

## Quand l'utiliser

- ✅ Plusieurs fine-tunes spécialisés et un seul modèle à déployer : combiner code, maths et instruction.
- ✅ Récupérer des capacités générales perdues pendant un fine-tuning : fusionner le modèle spécialisé avec l'instruct d'origine (WiSE-FT, contre l'oubli).
- ✅ Retirer un comportement : soustraire un vecteur de tâche.
- ✅ Budget GPU nul : quelques minutes de CPU.
- ⚠️ Toujours évaluer : une fusion peut dégrader silencieusement une compétence.

## Composants de l'exemple

```mermaid
flowchart TD
  classDef externe fill:#fed7aa,stroke:#ea580c,color:#7c2d12
  classDef code fill:#ffffff,stroke:#6b7280,color:#1f2937
  classDef gpu fill:#fecaca,stroke:#dc2626,color:#7f1d1d
  classDef disque fill:#dcfce7,stroke:#16a34a,color:#14532d

  Hub["Hugging Face Hub<br/>Qwen2.5-0.5B-Instruct<br/>banking77, CoNLL-2003"]
  Cache[("cache disque<br/>~/.cache/huggingface")]
  subgraph Py["Processus Python"]
    Run["run.py<br/>enchaîne les étapes"]
    En["entrainement.py<br/>fine-tuning"]
    Fu["fusion.py<br/>arithmétique des tâches"]
    Ev["evaluation.py<br/>génération, perplexité"]
  end
  GPU["GPU CUDA, 12 Go"]
  CPU["CPU et RAM"]
  Out[("sorties/<br/>08-fusion-modeles/")]

  Hub -- "① HTTPS GET, 1re fois<br/>poids, jeux de données" --> Cache
  Cache -- "② lecture" --> Run
  Run -- "③ appel Python<br/>2 spécialistes, 1 témoin" --> En
  En -- "④ noyaux CUDA<br/>forward, backward" --> GPU
  En -- "⑤ écriture<br/>des modèles" --> Out
  Run -- "⑥ appel Python<br/>fusionner_etats()" --> Fu
  Fu -- "⑦ calcul CPU<br/>tenseur par tenseur" --> CPU
  Run -- "⑧ appel Python<br/>réglage puis mesures" --> Ev
  Ev -- "⑨ noyaux CUDA<br/>génération, perplexité" --> GPU
  Run -- "⑩ écriture<br/>modèle fusionné, rapport" --> Out

  GPU ~~~ Out
  class Hub externe
  class Run,En,Ev,Fu code
  class GPU,CPU gpu
  class Cache,Out disque
```

`make run EX=EDIT08` vérifie les prérequis (modules, GPU), puis lance `run.py` dans l'environnement `.venv`. Le script lit `config.yaml` : la base commune, les deux compétences (données, entraînement, évaluation), la grille des poids et le critère.

- **① ② Données et base.** Au premier lancement, Qwen2.5-0.5B-Instruct, banking77 et CoNLL-2003 sont téléchargés dans le cache `~/.cache/huggingface`.
- **③ ④ Fine-tuning.** La base est fine-tunée trois fois : un spécialiste du routage, un spécialiste des entités, et un témoin multitâche sur les deux jeux mêlés.
- **⑤ Modèles entraînés**, écrits dans `sorties/08-fusion-modeles/` ; une relance avec la même configuration les relit.
- **⑥ ⑦ Fusion sur le CPU.** `fusion.py` ajoute à la base les deux vecteurs de tâche (spécialiste − base), chacun multiplié par son poids : de l'arithmétique sur les poids, sans passe avant ni gradient.
- **⑧ ⑨ Réglage et mesures sur le GPU.** Chaque couple de poids de la grille est évalué sur la validation ; le couple retenu, la base, les spécialistes, la fusion à poids 1 et le témoin sont mesurés sur les mêmes questions de test.
- **⑩ Écriture** du modèle fusionné (`modele-fusionne/`, sauf `sauvegarder=false`) et de `resultats.json`.

**Ce qui est écrit.**

| Fichier | Contenu |
|---|---|
| `specialiste-routage/`, `specialiste-entites/`, `temoin-multitache/` | Les trois modèles fine-tunés |
| `modele-fusionne/` | La fusion à poids réglés, utilisable comme tout modèle Hugging Face |
| `resultats.json` | Exactitudes et réponses d'exemple de chaque modèle, poids retenus, rétention sur la validation, écarts appariés, verdict du critère |
| `config_effective.yaml` | La configuration réellement utilisée, surcharges comprises |

## Utilisation

```bash
make test EX=EDIT08                                  # test rapide
make graines EX=EDIT08 N=3                           # la démonstration, 3 graines (environ 1 h 10)
python fusionner.py --config infra/config.yaml       # fusion générale de modèles existants, toutes méthodes
```

## Ce que fait l'exemple

**Le besoin** : deux équipes ont fine-tuné la même base chacune sur une tâche (router les messages des clients d'une banque, extraire les entités nommées d'un texte) ; on veut un seul modèle qui garde les deux, sans réentraîner.

`run.py` fine-tune Qwen2.5-0.5B-Instruct deux fois (banking77 et CoNLL-2003, 3 000 exemples chacun, une époque), puis réunit les deux spécialistes par arithmétique des tâches, avec **un poids par compétence**. Les poids sont choisis dans une grille (0,6 à 1,2) sur 1 000 exemples d'entraînement non lus par compétence : on retient la plus forte des plus faibles rétentions, c'est-à-dire des parts du gain du spécialiste gardées. Chaque compétence est mesurée sur 1 000 questions de test, les mêmes pour la base, chaque spécialiste, la fusion réglée, la fusion à poids 1 (ce qu'apporte le réglage) et un témoin multitâche, un seul fine-tune sur les deux jeux mêlés (le réentraînement que la fusion évite).

Critère fixé avant la mesure : sur chaque compétence et chaque graine, la fusion réglée apporte un gain net sur la base, et la borne basse de l'intervalle à 95 % de (fusion − spécialiste) vaut au moins −10 % du gain du spécialiste.

```bash
make graines EX=EDIT08 N=3
```

Moyennes sur 3 graines :

| | Routage | Entités |
|---|---|---|
| Base | 0,238 | 0,054 |
| Spécialiste routage | 0,838 ± 0,004 | 0,002 |
| Spécialiste entités | 0,211 ± 0,022 | 0,772 ± 0,012 |
| Témoin multitâche (réentraînement sur les deux jeux) | 0,834 ± 0,009 | 0,779 ± 0,005 |
| Fusion à poids 1 | 0,816 ± 0,007 | 0,715 ± 0,016 |
| **Fusion à poids réglés** | **0,808 ± 0,004** | **0,736 ± 0,014** |

Fusion réglée contre chaque spécialiste, écart apparié par graine (borne basse de l'intervalle à 95 %, seuil) :

| Graine | Routage | Entités |
|---|---|---|
| 42 | −0,029 (−0,045 ; seuil −0,060) | −0,034 (−0,052 ; seuil −0,073) |
| 43 | −0,029 (−0,044 ; seuil −0,060) | −0,035 (−0,053 ; seuil −0,071) |
| 44 | −0,031 (−0,048 ; seuil −0,060) | −0,039 (−0,055 ; seuil −0,071) |

**Ce qu'on en retient.**

- **Chaque spécialiste n'a qu'une des deux compétences** ; la fusion les réunit dans un seul modèle, sans réentraînement, avec environ 95 % du gain de chacun.
- **Régler un poids par compétence sécurise la compétence la plus faible** : à poids 1, la marge n'est tenue en entités que sur 1 graine sur 3. Le réglage y gagne 1,2 à 2,6 points (net sur 2 graines sur 3) et cède jusqu'à 1,5 point en routage.
- **Réserve : le réentraînement sur les deux jeux fait mieux** (99 % et 101 % des gains, contre 95 % pour la fusion) ; la fusion vaut quand on ne peut ou ne veut pas réentraîner. Elle reste 3 à 4 points sur 100 sous chaque spécialiste.
- **Réserve : le poids retenu pour les entités est le plus grand de la grille** (1,2) sur les 3 graines ; la perplexité hors tâche passe de 22,1 à 25,8.

## Paramètres principaux (`config.yaml`)

| Clé | Rôle |
|---|---|
| `base` | Modèle d'origine commun |
| `competences[]` | Pour chaque compétence : données, fine-tuning du spécialiste, évaluation |
| `reglage.grille`, `reglage.n_valid` | Poids essayés et taille de la validation |
| `critere.marge` | Part du gain du spécialiste que la fusion peut perdre |

Config de `fusionner.py` ([`infra/config.yaml`](infra/config.yaml)) :

| Clé | Rôle |
|---|---|
| `methode` | Voir le tableau du principe |
| `base` | Modèle d'origine commun (`null` pour `lineaire` et `slerp`) |
| `modeles[].poids` | λ de chaque source. Une somme > 1 est courante avec TIES et DARE |
| `densite` | TIES/DARE : part conservée de chaque vecteur de tâche (0,2 à 0,7) |
| `t_slerp` | Position entre les deux modèles |

## Grosse infra

- Pas besoin de cluster pour **fusionner** : [mergekit](https://github.com/arcee-ai/mergekit) fusionne un 70B avec ~32 Go de RAM en chargeant les tenseurs un par un (`--lazy-unpickle`).
- [`infra/ties_70b.yml`](infra/ties_70b.yml) : TIES entre trois fine-tunes de Llama-3.1-70B.
- [`infra/slerp_par_couche.yml`](infra/slerp_par_couche.yml) : SLERP dont le coefficient varie par couche et par type (attention / MLP).
- [`infra/evolve.yml`](infra/evolve.yml) + `mergekit-evolve` : **fusion évolutionnaire**. Des centaines de candidats, chacun évalué : c'est là que les GPU sont nécessaires (vLLM, plusieurs nœuds via Ray).
- [`infra/config.yaml`](infra/config.yaml) : `fusionner.py` sur trois modèles 7B (DARE-TIES).

## Pièges

- **Base commune obligatoire** pour les méthodes à vecteurs de tâche : vérifier l'ascendance des modèles. Le nom ne suffit pas : Qwen2.5-Math-1.5B-Instruct et Qwen2.5-Coder-1.5B-Instruct viennent de Qwen2.5-1.5B, mais après des centaines de milliards de tokens de pré-entraînement continu (et un `rope_theta` différent pour Math). Leurs poids sont à 100 % et 61 % de la base, contre 0,8 % pour Qwen2.5-1.5B-Instruct : leur fusion avec l'Instruct détruit le modèle. `run.py` et `fusionner.py` affichent cet écart relatif pour chaque source.
- **Vocabulaire étendu** : les embeddings de tailles différentes ne se fusionnent pas. `fusionner.py` conserve ceux du premier modèle.
- **Chat templates différents** : choisir explicitement le tokenizer (`tokenizer`).
- **Contamination** des classements : beaucoup de fusions « record » surapprennent les benchmarks. Évaluer sur ses propres tâches.

## Références

- Wortsman et al., *Model Soups* (2022) · Ilharco et al., *Editing Models with Task Arithmetic* (2023)
- Yadav et al., *TIES-Merging* (2023) · Yu et al., *DARE: Language Models are Super Mario* (2024)
- Akiba et al., *Evolutionary Optimization of Model Merging Recipes* (Sakana AI, 2024) · Goddard et al., *mergekit* (2024)
